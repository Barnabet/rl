"""Stage-C attention parity harness (C++ AttnObs + AttentionModel vs Python).

Workflow:
  1. python tools/attn_parity.py dump            # writes attn_cases.json (no torch needed)
  2. ./GigaLearnCPP-Leak-rebuild/build/ParityTest --attn \
         /workspace/cpp/data/parity/attn_cases.json \
         /workspace/cpp/data/parity/attn_cpp_out.json <stagecCheckpointDir>
  3. python tools/attn_parity.py compare --checkpoint <stagecCheckpointDir>

compare checks, per agent:
  - obs parity: Python AttnObs vs C++ AttnObs on the identical replay-frame state
    (ball-prediction dims get a looser tolerance: both sides re-simulate the ball
    with their own RocketSim build, same as the V2Obs harness)
  - network parity (the hard gate): Python-rebuilt attention net run on the
    C++-emitted obs batch vs the C++ probs -> max |diff| < 1e-4
  - end-to-end: Python net on Python obs vs C++ probs; argmax agreement incl. the
    C++ InferUnit deterministic action
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CASES_DEFAULT = "/workspace/cpp/data/parity/attn_cases.json"
CPP_OUT_DEFAULT = "/workspace/cpp/data/parity/attn_cpp_out.json"

ENT_NAMES = ["ent_self", "ent_ball", "ent_mate0", "ent_mate1", "ent_opp0", "ent_opp1", "ent_opp2"]
ENT_NAMES_V3 = ENT_NAMES + [f"ent_pad{i}" for i in range(6)]


def obs_builder_cls(version):
    if version == "v4":
        from botlib.obs import AttnObsV4
        return AttnObsV4
    if version == "v3":
        from botlib.obs import AttnObsV3
        return AttnObsV3
    from botlib.obs import AttnObs
    return AttnObs


# Blocks named "ball_pred"/"bounce_scored" compare re-simulated ball futures
# (each language runs its own RocketSim) and get the looser --pred-tol.
def obs_blocks(version="v1"):
    cls = obs_builder_cls(version)
    names = ENT_NAMES if version == "v1" else ENT_NAMES_V3
    blocks = []
    for i, name in enumerate(names):
        blocks.append((name, i * cls.ENT_F, (i + 1) * cls.ENT_F))
    pos = cls.NUM_ENTITIES * cls.ENT_F
    blocks.append(("pads", pos, pos + cls.NUM_PADS))
    pos += cls.NUM_PADS
    if version != "v1":
        near = cls.NUM_NEAR_SMALL * cls.NEAR_SMALL_F
        blocks.append(("near_small", pos, pos + near))
        pos += near
    blocks.append(("prev_action", pos, pos + 8))
    pos += 8
    blocks.append(("ball_pred", pos, pos + cls.NUM_PRED_SAMPLES * 6))
    pos += cls.NUM_PRED_SAMPLES * 6
    if version == "v4":
        # Discrete dims (hasBounce, predScored) can legitimately flip if the two
        # sims disagree on a marginal crossing; if that fails, pick other frames.
        blocks.append(("bounce_scored", pos, pos + cls.NUM_BOUNCE_F + cls.NUM_SCORED_F))
        pos += cls.NUM_BOUNCE_F + cls.NUM_SCORED_F
        blocks.append(("geom_wheel", pos, pos + cls.NUM_GEOM_F + cls.NUM_WHEEL_F))
        pos += cls.NUM_GEOM_F + cls.NUM_WHEEL_F
    assert pos == cls.OBS_SIZE, (pos, cls.OBS_SIZE)
    return blocks


def cmd_dump(args):
    cases = []
    for size in (1, 2, 3):
        meta = json.load(open(os.path.join(args.replay_dir, f"replay_frames_{size}v{size}.json")))
        arr = np.memmap(os.path.join(args.replay_dir, f"replay_frames_{size}v{size}.bin"),
                        dtype="<f4", mode="r", shape=(meta["num_frames"], meta["frame_width"]))
        idxs = np.linspace(0, meta["num_frames"] - 1, args.frames_per_size, dtype=np.int64)
        for frame_idx in idxs:
            frame = np.asarray(arr[frame_idx], dtype=np.float32)
            cases.append({
                "players_per_team": size,
                "frame_idx": int(frame_idx),
                "frame": [float(v) for v in frame],
            })
            print(f"  {size}v{size} frame {frame_idx}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"cases": cases}, f)
    print(f"Wrote {len(cases)} cases to {args.out}")
    return 0


def cmd_compare(args):
    # Engine first: initializes RocketSim with rlgym's bundled meshes
    from rlgym.rocket_league.sim import RocketSimEngine
    RocketSimEngine()

    from rlgym_tools.rocket_league.misc.serialize import deserialize_replay_frame
    from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import BallPredictionProvider

    obs_only = getattr(args, "checkpoint", None) is None
    assert not (args.obs_v3 and args.obs_v4), "--obs-v3 and --obs-v4 are mutually exclusive"
    version = "v4" if args.obs_v4 else ("v3" if args.obs_v3 else "v1")

    with open(args.cases) as f:
        py_cases = json.load(f)["cases"]
    with open(args.cpp) as f:
        cpp_cases = json.load(f)

    assert len(py_cases) == len(cpp_cases), (len(py_cases), len(cpp_cases))

    policy = None
    if not obs_only:
        from botlib.eval import Policy
        policy = Policy.from_cpp_dir(args.checkpoint)
        assert hasattr(policy, "probs"), "Checkpoint did not load as an attention policy (no arch.json?)"
        assert policy.obs_size == obs_builder_cls(version).OBS_SIZE, \
            f"--obs-{version} but checkpoint obs_size {policy.obs_size}"

    obs_cls = obs_builder_cls(version)
    obs_builder = obs_cls()
    blocks = obs_blocks(version)
    block_max = {name: 0.0 for name, _, _ in blocks}
    n_agents = failures = 0
    max_net_diff = 0.0       # Python net on the C++ obs batch (hard gate)
    max_e2e_diff = 0.0       # Python net on Python obs vs C++ probs
    argmax_matches = infer_unit_matches = 0

    for ci, (py_case, cpp_case) in enumerate(zip(py_cases, cpp_cases)):
        frame = np.asarray(py_case["frame"], dtype=np.float32)
        rf = deserialize_replay_frame(frame)
        gs = rf.state
        agents = list(gs.cars.keys())

        provider = BallPredictionProvider(*obs_cls.PRED_PROVIDER_ARGS)
        provider._update_prediction(gs.ball, 0)
        shared_info = {
            "prev_actions": {aid: np.asarray(rf.actions[aid], dtype=np.float32) for aid in agents},
            "ball_prediction": provider.ball_prediction,
        }
        py_obs = obs_builder.build_obs(agents, gs, shared_info)

        cpp_by_key = {(a["team"], a["rank"]): a for a in cpp_case}
        team_counts = {0: 0, 1: 0}
        for aid in agents:
            team = int(gs.cars[aid].team_num)
            rank = team_counts[team]
            team_counts[team] += 1
            cpp_agent = cpp_by_key[(team, rank)]
            n_agents += 1

            a = np.asarray(py_obs[aid], dtype=np.float64)
            b = np.asarray(cpp_agent["obs"], dtype=np.float64)
            assert a.shape == b.shape == (obs_cls.OBS_SIZE,), (a.shape, b.shape)
            diff = np.abs(a - b)
            for name, lo, hi in blocks:
                d = float(diff[lo:hi].max())
                block_max[name] = max(block_max[name], d)
                tol = args.pred_tol if name in ("ball_pred", "bounce_scored") else args.tol
                if d > tol:
                    failures += 1
                    worst = lo + int(np.argmax(diff[lo:hi]))
                    print(f"FAIL case {ci} agent ({team},{rank}) obs block {name}: "
                          f"max|diff|={d:.6g} at dim {worst} "
                          f"(py={a[worst]:.6g} cpp={b[worst]:.6g})")

            if obs_only:
                continue

            cpp_probs = np.asarray(cpp_agent["probs"], dtype=np.float64)

            # Hard gate: identical obs batch through both nets
            net_probs = policy.probs(np.asarray(cpp_agent["obs"], dtype=np.float32))[0]
            d = float(np.abs(net_probs - cpp_probs).max())
            max_net_diff = max(max_net_diff, d)
            if d > args.net_tol:
                failures += 1
                print(f"FAIL case {ci} agent ({team},{rank}) net probs (same obs): max|diff|={d:.6g}")

            # End-to-end (python obs -> python net) vs C++ probs
            e2e_probs = policy.probs(np.asarray(py_obs[aid], dtype=np.float32))[0]
            d = float(np.abs(e2e_probs - cpp_probs).max())
            max_e2e_diff = max(max_e2e_diff, d)
            if d > args.e2e_tol:
                failures += 1
                print(f"FAIL case {ci} agent ({team},{rank}) e2e probs: max|diff|={d:.6g}")

            if int(np.argmax(e2e_probs)) == int(np.argmax(cpp_probs)):
                argmax_matches += 1
            if cpp_agent.get("infer_unit_action", -2) == int(np.argmax(cpp_probs)):
                infer_unit_matches += 1

    print()
    print(f"Compared {n_agents} agents across {len(cpp_cases)} cases")
    print("Per-block max |obs diff|:")
    for name, lo, hi in blocks:
        tol = args.pred_tol if name in ("ball_pred", "bounce_scored") else args.tol
        status = "OK " if block_max[name] <= tol else "FAIL"
        print(f"  {status} {name:12s} [{lo:3d},{hi:3d}): {block_max[name]:.3e} (tol {tol:g})")
    if obs_only:
        print("(obs-only mode: no checkpoint given, net/e2e gates skipped)")
    else:
        print(f"Net probs max |diff| on SAME obs batch: {max_net_diff:.3e} (tol {args.net_tol:g})")
        print(f"End-to-end probs max |diff|:            {max_e2e_diff:.3e} (tol {args.e2e_tol:g})")
        print(f"Argmax agreement (e2e vs cpp): {argmax_matches}/{n_agents}")
        print(f"InferUnit deterministic action == cpp argmax: {infer_unit_matches}/{n_agents}")

    if failures:
        print(f"\nATTN PARITY FAILED: {failures} failures")
        return 1
    print("\nATTN PARITY PASSED")
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump")
    p_dump.add_argument("--replay-dir", default="/workspace/cpp/data/replay_states")
    p_dump.add_argument("--out", default=CASES_DEFAULT)
    p_dump.add_argument("--frames-per-size", type=int, default=3)
    p_dump.set_defaults(fn=cmd_dump)

    p_cmp = sub.add_parser("compare")
    # No --checkpoint = obs-only mode (compare against a ParityTest --obs-v3 dump)
    p_cmp.add_argument("--checkpoint", default=None)
    p_cmp.add_argument("--obs-v3", action="store_true", help="AttnObsV3 (508-dim) layout")
    p_cmp.add_argument("--obs-v4", action="store_true", help="AttnObsV4 (520-dim) layout")
    p_cmp.add_argument("--cases", default=CASES_DEFAULT)
    p_cmp.add_argument("--cpp", default=CPP_OUT_DEFAULT)
    p_cmp.add_argument("--tol", type=float, default=1e-4)
    p_cmp.add_argument("--pred-tol", type=float, default=0.02)
    p_cmp.add_argument("--net-tol", type=float, default=1e-4)
    p_cmp.add_argument("--e2e-tol", type=float, default=1e-3)
    p_cmp.set_defaults(fn=cmd_compare)

    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
