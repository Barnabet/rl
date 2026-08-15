"""Download dense, genuinely new SSL 1v1 ReplayFrame shards from Hugging Face.

The source mirrors the high-level Kaggle corpus after rlgym-tools conversion.
Selection is driven by the Kaggle metadata, while UUIDs from older replay
collections are excluded explicitly.  Downloads are resumable and preserve the
source's two-character shard layout.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import time
from urllib.parse import quote

import requests


BASE = "https://huggingface.co/datasets/Rolv-Arild/hlrlrd-parsed/resolve/main"
TREE_API = "https://huggingface.co/api/datasets/Rolv-Arild/hlrlrd-parsed/tree/main/data"


def replay_ids(root: str) -> set[str]:
    if not root:
        return set()
    return {p.stem for p in Path(root).rglob("*.replay")}


def selected_ids(metadata: str, excluded: set[str], min_score: float | None) -> list[str]:
    ids = []
    with open(metadata) as f:
        for line in f:
            row = json.loads(line)
            replay_id = row["id"]
            if replay_id in excluded:
                continue
            if (row["data"].get("min_rank") or {}).get("id") != "supersonic-legend":
                continue
            if min_score is not None and float(row["score"]) < min_score:
                continue
            ids.append(replay_id)
    return ids


def available_ids(out: Path, workers: int) -> set[str]:
    """Cache the mirror's UUID index so known parse failures are never selected."""
    cache = out / "SOURCE_IDS.txt"
    if cache.exists():
        with open(cache) as f:
            return {line.strip() for line in f if line.strip()}

    def fetch(prefix: str) -> list[str]:
        response = requests.get(f"{TREE_API}/{prefix}", params={"limit": 1000}, timeout=(15, 120))
        response.raise_for_status()
        rows = response.json()
        if len(rows) >= 1000:
            raise RuntimeError(f"source prefix {prefix} requires pagination")
        return [Path(row["path"]).stem for row in rows
                if row.get("type") == "file" and row["path"].endswith(".npz")]

    prefixes = [f"{i:02x}" for i in range(256)]
    found: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 16)) as pool:
        for ids in pool.map(fetch, prefixes):
            found.update(ids)
    tmp = cache.with_suffix(".txt.tmp")
    with open(tmp, "w") as f:
        f.writelines(f"{replay_id}\n" for replay_id in sorted(found))
    os.replace(tmp, cache)
    print(f"indexed {len(found)} available parsed replay shards", flush=True)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--exclude-replays", action="append", default=[],
                        help="Directory whose .replay UUIDs must not be selected (repeatable)")
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args()
    if args.limit < 0 or args.workers < 1 or args.retries < 1:
        parser.error("limit must be nonnegative; workers and retries must be positive")

    excluded: set[str] = set()
    for root in args.exclude_replays:
        excluded.update(replay_ids(root))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    available = available_ids(out, args.workers)
    ids = [replay_id for replay_id in selected_ids(args.metadata, excluded, args.min_score)
           if replay_id in available]
    random.Random(args.seed).shuffle(ids)
    if args.limit:
        ids = ids[:args.limit]
    selected_path = out / "SELECTED_IDS.txt"
    selected_tmp = selected_path.with_suffix(".txt.tmp")
    with open(selected_tmp, "w") as f:
        f.writelines(f"{replay_id}\n" for replay_id in ids)
    os.replace(selected_tmp, selected_path)
    print(f"selected={len(ids)} excluded={len(excluded)} strict SSL-vs-SSL replays", flush=True)

    def download(replay_id: str):
        rel = f"data/{replay_id[:2]}/{replay_id}.npz"
        target = out / rel
        if target.is_file() and target.stat().st_size > 50_000:
            return target.stat().st_size, "cached"
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".npz.part")
        error = None
        for attempt in range(args.retries):
            try:
                have = partial.stat().st_size if partial.exists() else 0
                headers = {"Range": f"bytes={have}-"} if have else {}
                url = f"{BASE}/{quote(rel)}?download=true"
                with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    append = have > 0 and response.status_code == 206
                    mode = "ab" if append else "wb"
                    with open(partial, mode) as f:
                        for chunk in response.iter_content(1024 * 1024):
                            if chunk:
                                f.write(chunk)
                size = partial.stat().st_size
                if size <= 50_000:
                    raise IOError(f"implausibly small shard ({size} bytes)")
                os.replace(partial, target)
                return size, "downloaded"
            except Exception as exc:
                error = exc
                time.sleep(min(120, 2 ** attempt))
        return 0, f"FAILED {replay_id}: {type(error).__name__}: {error}"

    done = cached = failed = total_bytes = 0
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, replay_id) for replay_id in ids]
        for future in concurrent.futures.as_completed(futures):
            size, status = future.result()
            done += 1
            cached += status == "cached"
            failed += status.startswith("FAILED")
            total_bytes += size
            if status.startswith("FAILED"):
                print(status, flush=True)
            if done % 100 == 0 or done == len(futures):
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"{done}/{len(futures)} failed={failed} cached={cached} "
                    f"data={total_bytes / 2**30:.2f} GiB "
                    f"rate={total_bytes / 2**20 / elapsed:.1f} MiB/s",
                    flush=True,
                )
    if failed:
        raise SystemExit(f"{failed} downloads failed; rerun unchanged to resume")


if __name__ == "__main__":
    main()
