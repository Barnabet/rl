"""Regenerate AttnObsV4's 36 pred-derived globals for a v1 BC dataset.

The v1 rows' own pred samples (0.5s grid, 6 dims each) cannot express the v4
features (1-tick bounce/score scans, re-timed samples), so the ball future is
RE-SIMULATED from each row's stored ball state via `ParityTest --pred-dump`,
which runs the exact AttnObsV4::AppendBallPredGlobals code the training env
uses. Rows store the ball in the acting agent's mirrored frame; the arena is
y-symmetric, so simulating the mirrored state directly is equivalent to
mirroring the simulated physical state (inverted=false in C++).

Pipeline: extract [N,9] ball states from obs.npy -> dedupe exact duplicates
(1v1 rows pair up, ~2x) -> shard across --procs ParityTest processes ->
scatter unique results back to row order -> <dataset>/pred_v4.npy (fp16,
[N,36]) consumed by distill_attn.py --student-obs-v4.

Usage: python tools/pred_regen.py --dataset /workspace/bot/data/bc-attn-1v1-new/1v1
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botlib.obs import AttnObs, AttnObsV4  # noqa: E402

BIN_DEFAULT = "/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-8xp/ParityTest"

# v1 row layout: ball entity is slot 1 (stride ENT_F=31), coef-scaled
_B = AttnObs.ENT_F  # ball entity offset
_POS = slice(_B + 5, _B + 8)
_VEL = slice(_B + 8, _B + 11)
_ANGVEL = slice(_B + 11, _B + 14)


def extract_ball_states(obs_path):
    obs = np.lib.format.open_memmap(obs_path, mode="r")
    n = obs.shape[0]
    assert obs.shape[1] == AttnObs.OBS_SIZE, obs.shape
    ball = np.empty((n, 9), dtype=np.float32)
    chunk = 1_000_000
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        rows = np.asarray(obs[lo:hi], dtype=np.float32)
        ball[lo:hi, 0:3] = rows[:, _POS] * (1.0 / AttnObs.POS_COEF)
        ball[lo:hi, 3:6] = rows[:, _VEL] * (1.0 / AttnObs.LIN_VEL_COEF)
        ball[lo:hi, 6:9] = rows[:, _ANGVEL] * (1.0 / AttnObs.ANG_VEL_COEF)
    return ball


def run_shard(binary, in_path, out_path, states):
    with open(in_path, "wb") as f:
        f.write(np.int64(states.shape[0]).tobytes())
        f.write(np.ascontiguousarray(states, dtype=np.float32).tobytes())
    return subprocess.Popen(
        [binary, "--pred-dump", in_path, out_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="dir containing obs.npy")
    parser.add_argument("--bin", default=BIN_DEFAULT)
    parser.add_argument("--procs", type=int, default=14)
    parser.add_argument("--out", default=None, help="default <dataset>/pred_v4.npy")
    parser.add_argument("--tmp", default=None, help="default <dataset>/pred_regen_tmp")
    args = parser.parse_args()

    out_path = args.out or os.path.join(args.dataset, "pred_v4.npy")
    tmp_dir = args.tmp or os.path.join(args.dataset, "pred_regen_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    assert os.path.exists(args.bin), f"binary not found: {args.bin}"

    t0 = time.time()
    print("extracting ball states from obs.npy ...", flush=True)
    ball = extract_ball_states(os.path.join(args.dataset, "obs.npy"))
    n = ball.shape[0]

    print(f"{n} rows; deduping identical ball states ...", flush=True)
    uniq, inverse = np.unique(ball, axis=0, return_inverse=True)
    print(f"{len(uniq)} unique states ({n / max(len(uniq), 1):.2f}x dedupe), "
          f"{time.time() - t0:.0f}s so far", flush=True)

    # Shard the unique states across ParityTest processes
    bounds = np.linspace(0, len(uniq), args.procs + 1, dtype=np.int64)
    procs = []
    for s in range(args.procs):
        lo, hi = bounds[s], bounds[s + 1]
        if hi <= lo:
            continue
        in_path = os.path.join(tmp_dir, f"in_{s}.bin")
        out_bin = os.path.join(tmp_dir, f"out_{s}.bin")
        procs.append((s, lo, hi, out_bin, run_shard(args.bin, in_path, out_bin, uniq[lo:hi])))
    print(f"launched {len(procs)} ParityTest --pred-dump shards", flush=True)

    f36 = AttnObsV4.PRED_GLOBALS_F
    uniq_out = np.empty((len(uniq), f36), dtype=np.float32)
    for s, lo, hi, out_bin, p in procs:
        rc = p.wait()
        assert rc == 0, f"shard {s} exited {rc}"
        data = np.fromfile(out_bin, dtype=np.float32)
        assert data.size == (hi - lo) * f36, (s, data.size, (hi - lo) * f36)
        uniq_out[lo:hi] = data.reshape(hi - lo, f36)
        print(f"shard {s} done ({hi - lo} states)", flush=True)

    print("scattering back to row order ...", flush=True)
    result = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, f36))
    chunk = 2_000_000
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        result[lo:hi] = uniq_out[inverse[lo:hi]].astype(np.float16)
    result.flush()

    for s, lo, hi, out_bin, _ in procs:
        os.remove(out_bin)
        os.remove(os.path.join(tmp_dir, f"in_{s}.bin"))
    os.rmdir(tmp_dir)
    print(f"wrote {out_path} [{n}, {f36}] fp16 in {time.time() - t0:.0f}s total", flush=True)


if __name__ == "__main__":
    main()
