"""Convert the .npy replay-frame datasets (data/replays/state-mutators/) into the
flat binary format read by the C++ ReplayStateSetter (see /workspace/cpp/PORT_PLAN.md
section 3.2).

Keeps only frames with exactly N players and equal team sizes (drops leaver /
one-sided frames that SafeDistributeRewardsWrapper existed for). Output per size:
  replay_frames_<s>v<s>.bin  - raw little-endian float32, [num_kept x frame_width], C-order
  replay_frames_<s>v<s>.json - {"num_frames": N, "frame_width": W, "players_per_team": s}

Usage:
  nice -n 19 python tools/dump_replay_frames.py [--out /workspace/cpp/data/replay_states]
"""
import argparse
import json
import os
import sys

import numpy as np
from numpy.lib.format import open_memmap

REPLAY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "replays", "state-mutators")
CHUNK_ROWS = 100_000


def frame_width(n_players: int) -> int:
    return 67 + 56 * n_players


def dump_size(size: int, out_dir: str) -> None:
    n = 2 * size
    in_path = os.path.join(REPLAY_DIR, f"replay_frames_{size}v{size}.npy")
    arr = open_memmap(in_path, mode="r")
    assert arr.dtype == np.float32, arr.dtype
    width = arr.shape[1]
    assert width == frame_width(n), (width, frame_width(n))

    g = 10 + 10 * n  # serialized GameState start
    team_cols = np.array([g + 57 + i * 46 + 1 for i in range(n)])  # car team_num fields

    out_bin = os.path.join(out_dir, f"replay_frames_{size}v{size}.bin")
    out_meta = os.path.join(out_dir, f"replay_frames_{size}v{size}.json")

    kept = 0
    dropped = 0
    with open(out_bin, "wb") as f:
        for start in range(0, arr.shape[0], CHUNK_ROWS):
            chunk = np.asarray(arr[start:start + CHUNK_ROWS])
            full = chunk[:, 9] == n
            teams = chunk[:, team_cols]
            blue = (teams == 0).sum(axis=1)
            orange = (teams == 1).sum(axis=1)
            mask = full & (blue == size) & (orange == size)
            good = chunk[mask]
            f.write(np.ascontiguousarray(good, dtype="<f4").tobytes())
            kept += int(mask.sum())
            dropped += int((~mask).sum())

    with open(out_meta, "w") as f:
        json.dump({"num_frames": kept, "frame_width": width, "players_per_team": size}, f)

    print(f"{size}v{size}: kept {kept}, dropped {dropped} "
          f"({os.path.getsize(out_bin) / 1e9:.2f} GB) -> {out_bin}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/workspace/cpp/data/replay_states")
    parser.add_argument("--sizes", default="1,2,3")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for size in (int(s) for s in args.sizes.split(",")):
        dump_size(size, args.out)


if __name__ == "__main__":
    sys.exit(main())
