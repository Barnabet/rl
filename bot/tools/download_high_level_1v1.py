"""Download independent high-level 1v1 replays from Rolv-Arild's Kaggle set.

The downloader is resumable: existing non-empty replay files are retained, and
only missing/corrupt files are requested again.  By default it selects games
whose ballchasing metadata reports the *minimum* lobby rank as SSL, ensuring
both players were SSL rather than relying only on the dataset's heuristic score.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import random
import sys
import time


HANDLE = "rolvarild/high-level-rocket-league-replay-dataset/versions/3"


def selected_ids(metadata_path: str, min_score: float | None):
    selected = []
    with open(metadata_path) as f:
        for line in f:
            row = json.loads(line)
            min_rank = (row["data"].get("min_rank") or {}).get("id")
            if min_rank != "supersonic-legend":
                continue
            if min_score is not None and float(row["score"]) < min_score:
                continue
            selected.append((row["id"], float(row["score"])))
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retries", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 1:
        parser.error("workers and retries must be positive")

    try:
        import kagglehub
        import kagglehub.clients
    except ImportError:
        raise SystemExit("Install kagglehub first: python3 -m pip install --user kagglehub")

    # KaggleHub creates one tqdm bar per file.  Suppress those here because
    # thousands of concurrent bars obscure the useful aggregate progress.
    kagglehub_tqdm = kagglehub.clients.tqdm
    kagglehub.clients.tqdm = lambda *a, **kw: kagglehub_tqdm(*a, disable=True, **kw)
    logging.getLogger("kagglehub").setLevel(logging.WARNING)

    games = selected_ids(args.metadata, args.min_score)
    # Stable shuffle prevents filesystem/API hotspots and makes --limit an
    # unbiased sample rather than a lexicographic UUID prefix.
    random.Random(args.seed).shuffle(games)
    if args.limit:
        games = games[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    print(f"selected {len(games)} confirmed SSL-vs-SSL replays", flush=True)

    def download(item):
        replay_id, score = item
        rel = f"1v1/{replay_id}.replay"
        target = os.path.join(args.out, rel)
        if os.path.isfile(target) and os.path.getsize(target) > 100_000:
            return replay_id, score, os.path.getsize(target), "cached"
        error = None
        for attempt in range(args.retries):
            try:
                path = kagglehub.dataset_download(HANDLE, path=rel, output_dir=args.out)
                size = os.path.getsize(path)
                if size <= 100_000:
                    raise IOError(f"implausibly small replay ({size} bytes)")
                return replay_id, score, size, "downloaded"
            except Exception as exc:
                error = exc
                time.sleep(min(30, 2 ** attempt))
        return replay_id, score, 0, f"FAILED: {type(error).__name__}: {error}"

    completed = cached = failed = total_bytes = 0
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, item) for item in games]
        for future in concurrent.futures.as_completed(futures):
            _, _, size, status = future.result()
            completed += 1
            total_bytes += size
            cached += status == "cached"
            if status.startswith("FAILED"):
                failed += 1
                print(status, flush=True)
            if completed % 100 == 0 or completed == len(futures):
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"{completed}/{len(futures)} | failed={failed} cached={cached} "
                    f"data={total_bytes / 2**30:.2f} GiB "
                    f"rate={total_bytes / 2**20 / elapsed:.1f} MiB/s",
                    flush=True,
                )
    if failed:
        raise SystemExit(f"{failed} downloads failed; rerun the same command to resume")


if __name__ == "__main__":
    main()
