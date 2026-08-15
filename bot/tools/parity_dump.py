"""Dump parity test cases for the C++ V2Obs / policy port.

Picks real replay frames from the dumped flat binaries (the exact bytes the C++
ReplayStateSetter reads), builds the Python-side 210-dim V2Obs for every agent
(with the frame's action rows as prev_actions and a fresh 5s/0.5s ball
prediction), and the policy softmax outputs on the standardized obs.

Output JSON is consumed by the C++ ParityTest binary and tools/parity_compare.py.

Usage:
  nice -n 19 python tools/parity_dump.py [--checkpoint DIR] \
      [--replay-dir /workspace/cpp/data/replay_states] \
      [--out /workspace/cpp/data/parity/cases.json] [--frames-per-size 3]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--replay-dir", default="/workspace/cpp/data/replay_states")
    parser.add_argument("--out", default="/workspace/cpp/data/parity/cases.json")
    parser.add_argument("--frames-per-size", type=int, default=3)
    args = parser.parse_args()

    # Engine first: initializes RocketSim with rlgym's bundled meshes (needed by BallPredictor)
    from rlgym.rocket_league.sim import RocketSimEngine
    RocketSimEngine()

    import RocketSim as rs
    from rlgym_tools.rocket_league.misc.serialize import deserialize_replay_frame
    from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import BallPredictionProvider
    from botlib.obs import V2Obs, PRED_LIMIT_SECONDS, PRED_STEP_SECONDS

    from tools.export_weights import find_latest_checkpoint

    ckpt = args.checkpoint or find_latest_checkpoint()
    assert ckpt, "No checkpoint found"
    print(f"Using checkpoint {ckpt}")

    # Policy (DiscreteFF ends with Softmax -> probs directly)
    import torch
    from rlgym_ppo.ppo import DiscreteFF
    state = torch.load(os.path.join(ckpt, "PPO_POLICY.pt"), map_location="cpu")
    state = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}
    linear_weights = [v for k, v in state.items() if k.endswith(".weight")]
    input_size = linear_weights[0].shape[1]
    layer_sizes = [w.shape[0] for w in linear_weights[:-1]]
    net = DiscreteFF(input_size, linear_weights[-1].shape[0], layer_sizes, "cpu")
    net.load_state_dict({f"model.{k}": v for k, v in state.items()})
    net.eval()

    with open(os.path.join(ckpt, "BOOK_KEEPING_VARS.json")) as f:
        book = json.load(f)
    obs_stats = book["obs_running_stats"]
    mean0 = float(obs_stats["mean"][0])
    var0 = float(obs_stats["var"][0]) / (int(obs_stats["count"]) - 1)
    std0 = float(np.sqrt(var0 if var0 != 0 else 1.0))
    print(f"mean0={mean0:.6f} std0={std0:.6f}")

    obs_builder = V2Obs(zero_padding=3)
    cases = []

    for size in (1, 2, 3):
        n = 2 * size
        meta = json.load(open(os.path.join(args.replay_dir, f"replay_frames_{size}v{size}.json")))
        arr = np.memmap(os.path.join(args.replay_dir, f"replay_frames_{size}v{size}.bin"),
                        dtype="<f4", mode="r", shape=(meta["num_frames"], meta["frame_width"]))
        idxs = np.linspace(0, meta["num_frames"] - 1, args.frames_per_size, dtype=np.int64)

        for frame_idx in idxs:
            frame = np.asarray(arr[frame_idx], dtype=np.float32)
            rf = deserialize_replay_frame(frame)
            gs = rf.state
            agents = list(gs.cars.keys())  # file order (sorted agent ids)

            # Fresh predictor per frame == full re-rollout from this ball state
            provider = BallPredictionProvider(PRED_LIMIT_SECONDS, PRED_STEP_SECONDS)
            provider._update_prediction(gs.ball, 0)
            shared_info = {
                "prev_actions": {aid: np.asarray(rf.actions[aid], dtype=np.float32) for aid in agents},
                "ball_prediction": provider.ball_prediction,
            }

            obs = obs_builder.build_obs(agents, gs, shared_info)

            agents_out = []
            team_counts = {0: 0, 1: 0}
            for aid in agents:
                team = int(gs.cars[aid].team_num)
                rank = team_counts[team]
                team_counts[team] += 1

                raw = np.asarray(obs[aid], dtype=np.float32)
                std = np.clip((raw - mean0) / std0, -5, 5).astype(np.float32)
                with torch.no_grad():
                    probs = net.model(torch.from_numpy(std).view(1, -1)).flatten().numpy()

                agents_out.append({
                    "agent_id": int(aid),
                    "team": team,
                    "rank": rank,
                    "prev_action": [float(v) for v in rf.actions[aid]],
                    "obs_raw": [float(v) for v in raw],
                    "obs_std": [float(v) for v in std],
                    "probs": [float(v) for v in probs],
                    "argmax": int(np.argmax(probs)),
                })

            cases.append({
                "players_per_team": size,
                "frame_idx": int(frame_idx),
                "frame": [float(v) for v in frame],
                "agents": agents_out,
            })
            print(f"  {size}v{size} frame {frame_idx}: {len(agents)} agents")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"mean0": mean0, "std0": std0, "checkpoint": ckpt, "cases": cases}, f)
    print(f"Wrote {len(cases)} cases to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
