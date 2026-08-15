"""Convert independent dense 1v1 replay shards into attention BC pairs.

Unlike the legacy sparse-state converter, this pipeline samples each replay on
the live policy's 8-tick (15 Hz) cadence and feeds the preceding sampled action
into the observation.  Entire replay UUIDs are assigned to train or validation,
so adjacent states can never cross the split boundary.  Fixed per-replay output
regions and a small progress memmap make long preprocessing runs resumable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OBS_SIZE = 289
N_ACTIONS = 90
PLAYERS = 2
TICK_COLUMN = 10 + 10 * PLAYERS  # ReplayFrame header followed by GameState.tick_count

_converter = None
_obs_out = None
_labels_out = None
_progress_out = None


def sampled_indices(rows: np.ndarray, tick_skip: int, reset_gap_ticks: float):
    """Return frame indices and flags indicating a new gameplay period."""
    if rows.ndim != 2 or rows.shape[1] != 179:
        raise ValueError(f"expected dense 1v1 shape (N, 179), got {rows.shape}")
    if not np.all(rows[:, 9] == PLAYERS):
        raise ValueError("source shard contains non-1v1 frames")
    ticks = rows[:, TICK_COLUMN]
    picked: list[int] = []
    resets: list[bool] = []
    last_tick = None
    next_tick = None
    reset_pending = True
    for i, tick_value in enumerate(ticks):
        if not np.isfinite(tick_value):
            continue
        tick = float(tick_value)
        reset = (
            last_tick is None
            or tick < last_tick - 1e-3
            or tick - last_tick > reset_gap_ticks
        )
        if reset:
            next_tick = tick
            reset_pending = True
        if tick + 1e-4 >= next_tick:
            picked.append(i)
            resets.append(reset_pending)
            reset_pending = False
            while next_tick <= tick + 1e-4:
                next_tick += tick_skip
        last_tick = tick
    return np.asarray(picked, dtype=np.int32), np.asarray(resets, dtype=np.bool_)


def _load_shard(path: str) -> np.ndarray:
    with np.load(path) as payload:
        if "frames" in payload.files:
            return payload["frames"]
        candidates = [name for name in payload.files if payload[name].ndim == 2]
        if len(candidates) != 1:
            raise ValueError(f"could not identify frame array in {path}: {payload.files}")
        return payload[candidates[0]]


def _count_task(task):
    replay_idx, replay_id, path, tick_skip, reset_gap_ticks = task
    try:
        rows = _load_shard(path)
        picked, _ = sampled_indices(rows, tick_skip, reset_gap_ticks)
        return replay_idx, replay_id, len(rows), len(picked), ""
    except Exception as exc:
        return replay_idx, replay_id, 0, 0, f"{type(exc).__name__}: {exc}"


def _init_worker(out_dir: str):
    global _converter, _obs_out, _labels_out, _progress_out
    try:
        os.nice(15)
    except OSError:
        pass
    from botlib.bc import FrameConverter
    _converter = FrameConverter("attn")
    _obs_out = np.lib.format.open_memmap(os.path.join(out_dir, "obs.npy"), mode="r+")
    _labels_out = np.lib.format.open_memmap(os.path.join(out_dir, "labels.npy"), mode="r+")
    _progress_out = np.lib.format.open_memmap(os.path.join(out_dir, "progress.npy"), mode="r+")


def _process_task(task):
    replay_idx, replay_id, path, start, expected_samples, tick_skip, reset_gap_ticks = task
    try:
        from rlgym_tools.rocket_league.misc.serialize import deserialize_replay_frame

        source = _load_shard(path)
        picked, resets = sampled_indices(source, tick_skip, reset_gap_ticks)
        if len(picked) != expected_samples:
            raise RuntimeError(f"sample count changed: {len(picked)} != {expected_samples}")

        observations = []
        labels = []
        prev_actions = None
        for row_idx, reset in zip(picked, resets):
            frame = deserialize_replay_frame(np.asarray(source[row_idx], dtype=np.float32))
            agents = list(frame.state.cars.keys())
            if reset or prev_actions is None or set(prev_actions) != set(agents):
                prev_actions = {agent: np.zeros(8, dtype=np.float32) for agent in agents}
            pairs = _converter.convert_frame(frame, prev_actions)
            observations.extend(obs for obs, _ in pairs)
            labels.extend(label for _, label in pairs)
            next_actions = {}
            for agent in agents:
                action = np.asarray(frame.actions[agent], dtype=np.float32)
                next_actions[agent] = action if np.isfinite(action).all() else np.zeros(8, dtype=np.float32)
            prev_actions = next_actions

        n = len(observations)
        capacity = expected_samples * PLAYERS
        if n > capacity:
            raise RuntimeError(f"wrote {n} pairs into capacity {capacity}")
        if n:
            _obs_out[start:start + n] = np.asarray(observations, dtype=np.float16)
            _labels_out[start:start + n] = np.asarray(labels, dtype=np.float16)
        _progress_out[replay_idx] = (start, n, expected_samples)
        _progress_out.flush()
        return replay_idx, replay_id, n, expected_samples, ""
    except Exception as exc:
        detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        return replay_idx, replay_id, 0, expected_samples, detail


def _is_validation(replay_id: str, fraction: float) -> bool:
    value = int.from_bytes(hashlib.sha256(replay_id.encode()).digest()[:8], "little")
    return value / 2**64 < fraction


def _write_split_indices(out_dir: Path, replay_ids: list[str], progress: np.ndarray, val_fraction: float):
    is_val = np.asarray([_is_validation(rid, val_fraction) for rid in replay_ids], dtype=np.bool_)
    counts = progress[:, 1].astype(np.int64)
    n_train = int(counts[~is_val].sum())
    n_val = int(counts[is_val].sum())
    train = np.lib.format.open_memmap(out_dir / "train_idx.npy", mode="w+", dtype=np.int64, shape=(n_train,))
    val = np.lib.format.open_memmap(out_dir / "val_idx.npy", mode="w+", dtype=np.int64, shape=(n_val,))
    train_pos = val_pos = 0
    for replay_idx, (start, n, _) in enumerate(progress):
        n = int(n)
        values = np.arange(int(start), int(start) + n, dtype=np.int64)
        if is_val[replay_idx]:
            val[val_pos:val_pos + n] = values
            val_pos += n
        else:
            train[train_pos:train_pos + n] = values
            train_pos += n
    train.flush()
    val.flush()
    np.save(out_dir / "replay_is_val.npy", is_val)
    return n_train, n_val, int(is_val.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/replays/hlrlrd-parsed-new-1v1")
    parser.add_argument("--out-dir", default="data/bc-attn-1v1-new/1v1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tick-skip", type=int, default=8)
    parser.add_argument("--reset-gap-ticks", type=float, default=120.0)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--max-replays", type=int, default=0, help="Deterministic prefix for smoke tests")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.tick_skip < 1 or args.reset_gap_ticks <= args.tick_skip:
        parser.error("invalid workers/tick cadence/reset gap")
    if not 0 < args.val_fraction < 0.5:
        parser.error("val-fraction must be between 0 and 0.5")

    source = Path(args.source).resolve()
    out_dir = Path(args.out_dir).resolve()
    selected_path = source / "SELECTED_IDS.txt"
    if not selected_path.exists():
        raise SystemExit(f"missing deterministic source manifest: {selected_path}")
    replay_ids = [line.strip() for line in open(selected_path) if line.strip()]
    if args.max_replays:
        replay_ids = replay_ids[:args.max_replays]
    paths = [source / "data" / rid[:2] / f"{rid}.npz" for rid in replay_ids]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} selected source shards are missing; first: {missing[0]}")

    ids_hash = hashlib.sha256("\n".join(replay_ids).encode()).hexdigest()
    config = {
        "format_version": 2,
        "source": str(source),
        "replays": len(replay_ids),
        "selected_ids_sha256": ids_hash,
        "tick_skip": args.tick_skip,
        "reset_gap_ticks": args.reset_gap_ticks,
        "val_fraction": args.val_fraction,
        "obs_size": OBS_SIZE,
        "num_actions": N_ACTIONS,
    }
    done_path = out_dir / "DONE.json"
    prep_path = out_dir / "PREPROCESS.json"
    if done_path.exists() and not args.force:
        raise SystemExit(f"already complete: {done_path}")

    resume = prep_path.exists() and not args.force
    if resume:
        existing = json.load(open(prep_path))
        if any(existing.get(key) != value for key, value in config.items()):
            raise SystemExit(f"resume configuration differs from {prep_path}; choose another output or --force")
        counts = np.load(out_dir / "sample_counts.npy")
        offsets = np.load(out_dir / "offsets.npy")
        print(f"resuming {out_dir}", flush=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        count_tasks = [
            (i, rid, str(path), args.tick_skip, args.reset_gap_ticks)
            for i, (rid, path) in enumerate(zip(replay_ids, paths))
        ]
        counts = np.zeros(len(replay_ids), dtype=np.int64)
        source_rows = np.zeros(len(replay_ids), dtype=np.int64)
        errors = []
        print(f"counting 15 Hz samples in {len(replay_ids)} replay shards", flush=True)
        with mp.get_context("spawn").Pool(min(args.workers, 16)) as pool:
            for done, (i, rid, n_rows, n_samples, error) in enumerate(
                pool.imap_unordered(_count_task, count_tasks), 1
            ):
                if error:
                    errors.append((rid, error))
                counts[i] = n_samples
                source_rows[i] = n_rows
                if done % 250 == 0 or done == len(count_tasks):
                    print(f"counted {done}/{len(count_tasks)}", flush=True)
        if errors:
            raise SystemExit(f"{len(errors)} source shards failed counting; first: {errors[0]}")
        offsets = np.zeros(len(counts), dtype=np.int64)
        if len(counts) > 1:
            offsets[1:] = np.cumsum(counts[:-1] * PLAYERS)
        capacity = int((counts * PLAYERS).sum())
        np.save(out_dir / "sample_counts.npy", counts)
        np.save(out_dir / "source_rows.npy", source_rows)
        np.save(out_dir / "offsets.npy", offsets)
        with open(out_dir / "REPLAY_IDS.txt", "w") as f:
            f.writelines(f"{rid}\n" for rid in replay_ids)
        with open(prep_path, "w") as f:
            json.dump({**config, "source_rows": int(source_rows.sum()), "capacity_pairs": capacity}, f, indent=2)
        for name, dtype, shape in (
            ("obs.npy", np.float16, (capacity, OBS_SIZE)),
            ("labels.npy", np.float16, (capacity, N_ACTIONS)),
            ("progress.npy", np.int64, (len(replay_ids), 3)),
        ):
            mapped = np.lib.format.open_memmap(out_dir / name, mode="w+", dtype=dtype, shape=shape)
            if name == "progress.npy":
                mapped[:] = -1
            mapped.flush()
        print(f"allocated capacity for {capacity:,} player-action pairs", flush=True)

    progress = np.lib.format.open_memmap(out_dir / "progress.npy", mode="r")
    pending = [i for i in range(len(replay_ids)) if progress[i, 1] < 0]
    del progress
    tasks = [
        (i, replay_ids[i], str(paths[i]), int(offsets[i]), int(counts[i]),
         args.tick_skip, args.reset_gap_ticks)
        for i in pending
    ]
    print(f"processing {len(tasks)} pending / {len(replay_ids)} total replays", flush=True)
    failures = []
    completed_pairs = 0
    with mp.get_context("spawn").Pool(
        args.workers, initializer=_init_worker, initargs=(str(out_dir),)
    ) as pool:
        for done, (i, rid, n, n_samples, error) in enumerate(
            pool.imap_unordered(_process_task, tasks), 1
        ):
            if error:
                failures.append((rid, error))
                print(f"FAILED {rid}: {error}", flush=True)
            completed_pairs += n
            if done % 25 == 0 or done == len(tasks):
                print(
                    f"replays {done}/{len(tasks)} | new_pairs={completed_pairs:,} "
                    f"failures={len(failures)}",
                    flush=True,
                )
    if failures:
        raise SystemExit(f"{len(failures)} replay conversions failed; rerun unchanged to resume")

    progress = np.asarray(np.lib.format.open_memmap(out_dir / "progress.npy", mode="r"))
    if (progress[:, 1] < 0).any():
        raise SystemExit("preprocessing ended with unfinished replay regions")
    n_train, n_val, val_replays = _write_split_indices(out_dir, replay_ids, progress, args.val_fraction)
    meta = {
        **config,
        "source_rows": int(np.load(out_dir / "source_rows.npy").sum()),
        "sampled_frames": int(progress[:, 2].sum()),
        "pairs": int(progress[:, 1].sum()),
        "dropped_pairs": int((progress[:, 2] * PLAYERS - progress[:, 1]).sum()),
        "train_pairs": n_train,
        "val_pairs": n_val,
        "train_replays": len(replay_ids) - val_replays,
        "val_replays": val_replays,
        "obs_dtype": "float16",
        "labels_dtype": "float16",
        "previous_action": "action from preceding sampled 15 Hz decision; zeroed at gameplay-period resets",
        "split": "whole replay UUID, stable SHA-256 hash",
    }
    with open(done_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
