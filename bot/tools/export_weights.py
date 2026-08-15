"""Convert an rlgym-ppo checkpoint dir into a GigaLearnCPP checkpoint.

Input dir (default: newest v2-multimode checkpoint):
  PPO_POLICY.pt, PPO_VALUE_NET.pt, BOOK_KEEPING_VARS.json

Output:
  <out>/<cumulative_timesteps>/POLICY.lt   torch.jit Sequential, module indices matching
  <out>/<cumulative_timesteps>/CRITIC.lt   GigaLearn's Model with addLayerNorm=false
  <out>/<cumulative_timesteps>/RUNNING_STATS.json  (return_stat seeded from python stats)
  <obs-stats-out>  frozen scalar obs standardization {mean0, std0} for V2Obs

No optimizer files are produced (optimizers restart fresh).

Usage:
  python tools/export_weights.py [checkpoint_dir] \
      [--out /workspace/cpp/data/checkpoints] \
      [--obs-stats-out /workspace/cpp/data/obs_stats.json]
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import OrderedDict

import torch
import torch.nn as nn

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def find_latest_checkpoint(run_name: str = "v2-multimode"):
    run_dirs = sorted(glob.glob(os.path.join(DATA_DIR, "checkpoints", f"{run_name}-*")))
    candidates = []
    for run_dir in run_dirs:
        for ts_dir in os.listdir(run_dir):
            if ts_dir.isdigit() and os.path.exists(os.path.join(run_dir, ts_dir, "PPO_POLICY.pt")):
                candidates.append((int(ts_dir), os.path.join(run_dir, ts_dir)))
    return max(candidates)[1] if candidates else None


def strip_prefix(state_dict):
    out = OrderedDict()
    for k, v in state_dict.items():
        out[k[len("model."):] if k.startswith("model.") else k] = v
    return out


def build_sequential(state_dict) -> nn.Sequential:
    """Rebuild GigaLearn's plain Sequential(Linear, ReLU, ... , Linear) layout
    (no trailing Softmax - GigaLearn applies softmax outside the model)."""
    weights = [(k, v) for k, v in state_dict.items() if k.endswith(".weight")]
    layers = []
    for i, (k, w) in enumerate(weights):
        layers.append(nn.Linear(w.shape[1], w.shape[0]))
        if i < len(weights) - 1:
            layers.append(nn.ReLU())
    seq = nn.Sequential(*layers)
    # Copy by linear index: python "0.weight" -> C++ seq index 0, 2, 4, 6
    new_state = OrderedDict()
    linear_idxs = [i for i, m in enumerate(seq) if isinstance(m, nn.Linear)]
    for (k, w), idx in zip(weights, linear_idxs):
        new_state[f"{idx}.weight"] = w
        new_state[f"{idx}.bias"] = state_dict[k[:-len("weight")] + "bias"]
    seq.load_state_dict(new_state)
    seq.eval()
    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", nargs="?", default=None)
    parser.add_argument("--out", default="/workspace/cpp/data/checkpoints")
    parser.add_argument("--obs-stats-out", default="/workspace/cpp/data/obs_stats.json")
    args = parser.parse_args()

    ckpt = args.checkpoint_dir or find_latest_checkpoint()
    assert ckpt is not None, "No checkpoint found"
    print(f"Converting {ckpt}")

    with open(os.path.join(ckpt, "BOOK_KEEPING_VARS.json")) as f:
        book = json.load(f)
    total_ts = int(book["cumulative_timesteps"])
    total_iters = int(book.get("epoch", 0))

    policy_sd = strip_prefix(torch.load(os.path.join(ckpt, "PPO_POLICY.pt"), map_location="cpu"))
    critic_sd = strip_prefix(torch.load(os.path.join(ckpt, "PPO_VALUE_NET.pt"), map_location="cpu"))

    policy = build_sequential(policy_sd)
    critic = build_sequential(critic_sd)
    print("Policy:", [m.weight.shape for m in policy if isinstance(m, nn.Linear)])
    print("Critic:", [m.weight.shape for m in critic if isinstance(m, nn.Linear)])

    out_dir = os.path.join(args.out, str(total_ts))
    os.makedirs(out_dir, exist_ok=True)
    torch.jit.save(torch.jit.script(policy), os.path.join(out_dir, "POLICY.lt"))
    torch.jit.save(torch.jit.script(critic), os.path.join(out_dir, "CRITIC.lt"))

    # RUNNING_STATS.json - the C++ LoadStats reads total_timesteps/total_iterations/
    # return_stat unguardedly (WelfordStat: mean = running mean, var = running M2, count).
    ret = book["reward_running_stats"]
    running_stats = {
        "total_timesteps": total_ts,
        "total_iterations": total_iters,
        "return_stat": {
            "mean": float(ret["mean"][0]),
            "var": float(ret["var"][0]),
            "count": int(ret["count"]),
        },
    }
    with open(os.path.join(out_dir, "RUNNING_STATS.json"), "w") as f:
        json.dump(running_stats, f, indent=4)

    # Frozen scalar obs standardization: rlgym-ppo applies mean[0]/std[0] of the
    # per-dim Welford stats to EVERY feature, clip +-5 (batched_agent_manager.py).
    obs_stats = book.get("obs_running_stats")
    assert obs_stats and obs_stats.get("count", 0) >= 2, "No usable obs_running_stats"
    mean0 = float(obs_stats["mean"][0])
    var0 = float(obs_stats["var"][0]) / (int(obs_stats["count"]) - 1)
    std0 = math.sqrt(var0 if var0 != 0 else 1.0)
    with open(args.obs_stats_out, "w") as f:
        json.dump({"mean0": mean0, "std0": std0,
                   "count": int(obs_stats["count"]), "source": ckpt}, f, indent=4)

    print(f"Wrote {out_dir} (POLICY.lt, CRITIC.lt, RUNNING_STATS.json)")
    print(f"Wrote {args.obs_stats_out}: mean0={mean0:.6f} std0={std0:.6f}")


if __name__ == "__main__":
    sys.exit(main())
