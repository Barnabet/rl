"""Preprocess replay-state frames into BC training pairs (STRATEGY.md R1).

    python bc_preprocess.py [--mode 1v1] [--stride 3] [--workers 6]

Streams data/replays/state-mutators/replay_frames_<mode>.npy, writes
data/bc/<mode>/obs.npy (N,210) float32, labels.npy (N,90) float16, and
obs_stats.npz (mean/var/count for PPO obs-standardization compatibility).
Run under `nice` — the RL run owns the CPUs; this soaks idle cycles.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

_converter = None


def _init_worker():
    global _converter
    os.nice(19)
    from botlib.bc import FrameConverter
    _converter = FrameConverter()


def _process_chunk(args):
    mode, frame_indices, out_dir, chunk_id, chunk_frames = args
    src = np.lib.format.open_memmap(
        os.path.join(DATA_DIR, "replays", "state-mutators", f"replay_frames_{mode}.npy"), mode="r"
    )
    per_frame = 2 * int(mode[0])  # players per frame
    obs_out = np.lib.format.open_memmap(os.path.join(out_dir, "obs.npy"), mode="r+")
    lab_out = np.lib.format.open_memmap(os.path.join(out_dir, "labels.npy"), mode="r+")

    rows = []
    for fi in frame_indices:
        try:
            rows.extend(_converter.convert(np.asarray(src[fi], dtype=np.float32)))
        except Exception:
            continue
    # Write compacted into this chunk's reserved region (sized by the full
    # chunk_frames so region starts are uniform even for the short last chunk).
    start = chunk_id * chunk_frames * per_frame
    for i, (o, l) in enumerate(rows):
        obs_out[start + i] = o
        lab_out[start + i] = l.astype(np.float16)
    return chunk_id, start, len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="1v1")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-frames", type=int, default=2000)
    args = parser.parse_args()

    from botlib.bc import N_ACTIONS, OBS_SIZE

    src_path = os.path.join(DATA_DIR, "replays", "state-mutators", f"replay_frames_{args.mode}.npy")
    src = np.lib.format.open_memmap(src_path, mode="r")
    n_frames = len(src)
    frame_indices = np.arange(0, n_frames, args.stride)
    per_frame = 2 * int(args.mode[0])
    capacity = len(frame_indices) * per_frame

    out_dir = os.path.join(DATA_DIR, "bc", args.mode)
    os.makedirs(out_dir, exist_ok=True)
    np.lib.format.open_memmap(
        os.path.join(out_dir, "obs.npy"), mode="w+", dtype=np.float32, shape=(capacity, OBS_SIZE)
    ).flush()
    np.lib.format.open_memmap(
        os.path.join(out_dir, "labels.npy"), mode="w+", dtype=np.float16, shape=(capacity, N_ACTIONS)
    ).flush()

    chunks = [
        (args.mode, frame_indices[i:i + args.chunk_frames], out_dir, ci, args.chunk_frames)
        for ci, i in enumerate(range(0, len(frame_indices), args.chunk_frames))
    ]
    print(f"{len(frame_indices)} frames in {len(chunks)} chunks, capacity {capacity} pairs", flush=True)

    regions = []  # (start, n_valid) per chunk for compaction map
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool:
        for done, (chunk_id, start, n_written) in enumerate(
            pool.imap_unordered(_process_chunk, chunks), 1
        ):
            regions.append((start, n_written))
            if done % 20 == 0 or done == len(chunks):
                total = sum(n for _, n in regions)
                print(f"chunk {done}/{len(chunks)} | pairs so far {total}", flush=True)

    regions.sort()
    np.save(os.path.join(out_dir, "regions.npy"), np.asarray(regions, dtype=np.int64))

    # Streaming mean/var over valid rows for obs standardization.
    obs = np.lib.format.open_memmap(os.path.join(out_dir, "obs.npy"), mode="r")
    count = 0
    mean = np.zeros(OBS_SIZE, dtype=np.float64)
    m2 = np.zeros(OBS_SIZE, dtype=np.float64)
    for start, n in regions:
        block = np.asarray(obs[start:start + n], dtype=np.float64)
        if not len(block):
            continue
        b_mean = block.mean(axis=0)
        b_m2 = ((block - b_mean) ** 2).sum(axis=0)
        delta = b_mean - mean
        new_count = count + len(block)
        mean += delta * len(block) / new_count
        m2 += b_m2 + delta ** 2 * count * len(block) / new_count
        count = new_count
    np.savez(
        os.path.join(out_dir, "obs_stats.npz"),
        mean=mean, var=m2, count=count,  # var is sum of squared deviations (Welford style)
    )
    print(f"done: {count} pairs, stats saved", flush=True)


if __name__ == "__main__":
    main()
