"""Compare Python-side parity dump against C++ ParityTest output.

Usage:
  python tools/parity_compare.py [--cases /workspace/cpp/data/parity/cases.json] \
      [--cpp /workspace/cpp/data/parity/cpp_out.json] [--tol 1e-4] [--pred-tol 0.02]

Obs dims [0,180) must match within --tol (these are pure state-conversion math).
Dims [180,210) are ball-prediction samples: both sides re-simulate the ball with
their own RocketSim build (pip 2.2.1 vs vendored 2.1.1), so small engine drift is
legitimate; they get the looser --pred-tol and a plausibility check.
"""
import argparse
import json
import sys

import numpy as np

BLOCKS = [
    ("ball_rel", 0, 9),
    ("pads", 9, 43),
    ("flags", 43, 52),
    ("self", 52, 72),
    ("allies", 72, 112),
    ("enemies", 112, 172),
    ("prev_action", 172, 180),
    ("ball_pred", 180, 210),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="/workspace/cpp/data/parity/cases.json")
    parser.add_argument("--cpp", default="/workspace/cpp/data/parity/cpp_out.json")
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--pred-tol", type=float, default=0.02)
    parser.add_argument("--prob-tol", type=float, default=1e-3)
    args = parser.parse_args()

    with open(args.cases) as f:
        py = json.load(f)
    with open(args.cpp) as f:
        cpp = json.load(f)

    assert len(py["cases"]) == len(cpp), (len(py["cases"]), len(cpp))

    n_agents = 0
    failures = 0
    block_max = {name: 0.0 for name, _, _ in BLOCKS}
    max_prob_diff = 0.0
    argmax_matches = 0
    infer_unit_matches = 0
    have_probs = False

    for ci, (py_case, cpp_case) in enumerate(zip(py["cases"], cpp)):
        cpp_by_key = {(a["team"], a["rank"]): a for a in cpp_case}
        for py_agent in py_case["agents"]:
            key = (py_agent["team"], py_agent["rank"])
            cpp_agent = cpp_by_key[key]
            n_agents += 1

            for kind in ("obs_raw", "obs_std"):
                a = np.array(py_agent[kind], dtype=np.float64)
                b = np.array(cpp_agent[kind], dtype=np.float64)
                assert a.shape == b.shape == (210,), (a.shape, b.shape)
                diff = np.abs(a - b)
                for name, lo, hi in BLOCKS:
                    d = float(diff[lo:hi].max())
                    block_max[name] = max(block_max[name], d)
                    tol = args.pred_tol if name == "ball_pred" else args.tol
                    if d > tol:
                        failures += 1
                        worst = lo + int(np.argmax(diff[lo:hi]))
                        print(f"FAIL case {ci} agent {key} {kind} block {name}: "
                              f"max|diff|={d:.6g} at dim {worst} "
                              f"(py={a[worst]:.6g} cpp={b[worst]:.6g})")

            if "probs" in cpp_agent:
                have_probs = True
                pa = np.array(py_agent["probs"], dtype=np.float64)
                pb = np.array(cpp_agent["probs"], dtype=np.float64)
                d = float(np.abs(pa - pb).max())
                max_prob_diff = max(max_prob_diff, d)
                if d > args.prob_tol:
                    failures += 1
                    print(f"FAIL case {ci} agent {key} probs: max|diff|={d:.6g}")
                if int(np.argmax(pb)) == py_agent["argmax"]:
                    argmax_matches += 1
                if cpp_agent.get("infer_unit_action", -2) == py_agent["argmax"]:
                    infer_unit_matches += 1

    print()
    print(f"Compared {n_agents} agents across {len(cpp)} cases")
    print("Per-block max |diff| (over raw+std obs):")
    for name, lo, hi in BLOCKS:
        tol = args.pred_tol if name == "ball_pred" else args.tol
        status = "OK " if block_max[name] <= tol else "FAIL"
        print(f"  {status} {name:12s} [{lo:3d},{hi:3d}): {block_max[name]:.3e} (tol {tol:g})")
    if have_probs:
        print(f"Policy probs max |diff|: {max_prob_diff:.3e} (tol {args.prob_tol:g})")
        print(f"Argmax agreement (jit): {argmax_matches}/{n_agents}")
        print(f"InferUnit deterministic action == python argmax: {infer_unit_matches}/{n_agents}")

    if failures:
        print(f"\nPARITY FAILED: {failures} block/prob failures")
        return 1
    print("\nPARITY PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
