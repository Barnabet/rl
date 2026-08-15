"""Preprocess SSL replay frames into Stage-C attention BC pairs.

Outputs float16 observations/soft labels plus physical-row split indices under
data/bc-attn/<mode>.  Validation is assigned in blocks of source frames so
nearby frames from the same replay cannot leak between train and validation.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from typing import Iterable

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OBS_SIZE = 289
N_ACTIONS = 90

_converter = None


def _init_worker():
    global _converter
    try:
        os.nice(19)
    except OSError:
        pass
    from botlib.bc import FrameConverter
    _converter = FrameConverter("attn")


def _process_chunk(args):
    mode, frame_indices, out_dir, chunk_id, chunk_frames = args
    src = np.lib.format.open_memmap(
        os.path.join(DATA_DIR, "replays", "state-mutators", f"replay_frames_{mode}.npy"),
        mode="r",
    )
    per_frame = 2 * int(mode[0])
    obs_out = np.lib.format.open_memmap(os.path.join(out_dir, "obs.npy"), mode="r+")
    lab_out = np.lib.format.open_memmap(os.path.join(out_dir, "labels.npy"), mode="r+")
    fid_out = np.lib.format.open_memmap(os.path.join(out_dir, "frame_ids.npy"), mode="r+")

    rows = []
    frame_ids = []
    for fi in frame_indices:
        try:
            converted = _converter.convert(np.asarray(src[fi], dtype=np.float32))
        except Exception:
            continue
        rows.extend(converted)
        frame_ids.extend([fi] * len(converted))

    start = chunk_id * chunk_frames * per_frame
    n = len(rows)
    if n:
        obs_out[start:start + n] = np.asarray([o for o, _ in rows], dtype=np.float16)
        lab_out[start:start + n] = np.asarray([l for _, l in rows], dtype=np.float16)
        fid_out[start:start + n] = np.asarray(frame_ids, dtype=np.int32)
    return chunk_id, start, n


def _iter_valid_indices(regions: np.ndarray, block_rows: int = 1_000_000) -> Iterable[np.ndarray]:
    for start, n in regions:
        for off in range(0, int(n), block_rows):
            yield np.arange(int(start) + off, int(start) + min(int(n), off + block_rows), dtype=np.int64)


def _write_split_indices(out_dir: str, regions: np.ndarray, val_fraction: float, split_block: int):
    frame_ids = np.lib.format.open_memmap(os.path.join(out_dir, "frame_ids.npy"), mode="r")
    train_parts, val_parts = [], []
    threshold = int(round(val_fraction * 10_000))
    for idx in _iter_valid_indices(regions):
        groups = frame_ids[idx].astype(np.uint64) // np.uint64(split_block)
        # Stable multiplicative hash; grouping is the important part here.
        bucket = ((groups * np.uint64(2654435761)) % np.uint64(10_000)).astype(np.int32)
        is_val = bucket < threshold
        train_parts.append(idx[~is_val])
        val_parts.append(idx[is_val])
    train_idx = np.concatenate(train_parts) if train_parts else np.empty(0, dtype=np.int64)
    val_idx = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.int64)
    np.save(os.path.join(out_dir, "train_idx.npy"), train_idx)
    np.save(os.path.join(out_dir, "val_idx.npy"), val_idx)
    return len(train_idx), len(val_idx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("1v1", "2v2", "3v3"), required=True)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-frames", type=int, default=1000)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Sample at most this many source frames (smoke tests)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--split-block", type=int, default=600,
                        help="Adjacent source frames assigned to the same split")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.stride < 1 or args.workers < 1 or args.chunk_frames < 1:
        parser.error("stride, workers, and chunk-frames must be positive")
    if not 0 < args.val_fraction < 0.5:
        parser.error("val-fraction must be between 0 and 0.5")

    src_path = os.path.join(DATA_DIR, "replays", "state-mutators", f"replay_frames_{args.mode}.npy")
    src = np.lib.format.open_memmap(src_path, mode="r")
    frame_indices = np.arange(0, len(src), args.stride, dtype=np.int64)
    if args.max_frames:
        frame_indices = frame_indices[:args.max_frames]
    per_frame = 2 * int(args.mode[0])
    capacity = len(frame_indices) * per_frame
    out_dir = args.out_dir or os.path.join(DATA_DIR, "bc-attn", args.mode)
    done_path = os.path.join(out_dir, "DONE.json")
    if os.path.exists(done_path) and not args.force:
        raise SystemExit(f"already complete: {done_path} (pass --force to rebuild)")
    os.makedirs(out_dir, exist_ok=True)

    for name, dtype, shape in (
        ("obs.npy", np.float16, (capacity, OBS_SIZE)),
        ("labels.npy", np.float16, (capacity, N_ACTIONS)),
        ("frame_ids.npy", np.int32, (capacity,)),
    ):
        np.lib.format.open_memmap(os.path.join(out_dir, name), mode="w+", dtype=dtype, shape=shape).flush()

    chunks = [
        (args.mode, frame_indices[i:i + args.chunk_frames], out_dir, ci, args.chunk_frames)
        for ci, i in enumerate(range(0, len(frame_indices), args.chunk_frames))
    ]
    print(f"{args.mode}: {len(frame_indices)} sampled frames, {len(chunks)} chunks, "
          f"capacity {capacity} pairs", flush=True)

    regions = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool:
        for done, (chunk_id, start, n_written) in enumerate(
            pool.imap_unordered(_process_chunk, chunks), 1
        ):
            regions.append((start, n_written))
            if done % 20 == 0 or done == len(chunks):
                print(f"chunk {done}/{len(chunks)} | pairs {sum(n for _, n in regions)}", flush=True)

    regions = np.asarray(sorted(regions), dtype=np.int64)
    np.save(os.path.join(out_dir, "regions.npy"), regions)
    n_train, n_val = _write_split_indices(out_dir, regions, args.val_fraction, args.split_block)
    meta = {
        "format_version": 1,
        "mode": args.mode,
        "source": src_path,
        "source_frames": int(len(src)),
        "sampled_frames": int(len(frame_indices)),
        "stride": args.stride,
        "pairs": int(regions[:, 1].sum()),
        "train_pairs": n_train,
        "val_pairs": n_val,
        "obs_size": OBS_SIZE,
        "num_actions": N_ACTIONS,
        "obs_dtype": "float16",
        "labels_dtype": "float16",
        "previous_action": "zeroed (not recoverable from ~1 s replay frames)",
        "split_block_source_frames": args.split_block,
    }
    with open(done_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {meta['pairs']} pairs ({n_train} train, {n_val} validation) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
