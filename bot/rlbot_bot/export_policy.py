#!/usr/bin/env python3
"""Runs ON THE POD: export a GigaLearnCPP checkpoint (POLICY.lt torch::save
parameter archive) to a plain torch state_dict + meta.json that the RLBot bot
package (stageb_bot/policy.py) loads without any torch.jit involvement.

Usage:
  python rlbot_bot/export_policy.py /workspace/cpp/data/checkpoints/stageb/120006980 \
      [--out rlbot_bot/stageb_bot/model] [--stats /workspace/cpp/data/obs_stats.json]

Mirrors Policy.from_cpp_dir (botlib/eval.py lines 104-144): the .lt file is a
parameter archive without a forward graph; we rebuild the equivalent
Linear/ReLU Sequential and save its state_dict."""
import argparse
import json
import os

import torch

DEFAULT_STATS = "/workspace/cpp/data/obs_stats.json"


def build_module_from_lt(ckpt_dir: str):
    """POLICY.lt -> (torch.nn.Sequential in eval mode, hidden_layer_sizes,
    obs_size, n_actions). Identical rebuild logic to Policy.from_cpp_dir."""
    archive = torch.jit.load(os.path.join(ckpt_dir, "POLICY.lt"), map_location="cpu")
    params = dict(archive.named_parameters())
    idxs = sorted({int(k.split(".")[0]) for k in params})
    layers = []
    for pos, i in enumerate(idxs):
        w, b = params[f"{i}.weight"], params[f"{i}.bias"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data, lin.bias.data = w.data.clone(), b.data.clone()
        layers.append(lin)
        if pos < len(idxs) - 1:
            layers.append(torch.nn.ReLU())
    module = torch.nn.Sequential(*layers)
    module.eval()

    linear_weights = [params[f"{i}.weight"] for i in idxs]
    obs_size = int(linear_weights[0].shape[1])
    n_actions = int(linear_weights[-1].shape[0])
    hidden_layer_sizes = [int(w.shape[0]) for w in linear_weights[:-1]]
    return module, hidden_layer_sizes, obs_size, n_actions


def find_obs_stats(ckpt_dir: str, stats_path: str = None) -> str:
    """Same lookup as Policy.from_cpp_dir: <ckpt>/../../obs_stats.json, else
    the canonical pod path."""
    if stats_path:
        return stats_path
    candidate = os.path.join(os.path.dirname(os.path.dirname(ckpt_dir.rstrip("/"))),
                             "obs_stats.json")
    return candidate if os.path.exists(candidate) else DEFAULT_STATS


def export(ckpt_dir: str, out_dir: str, stats_path: str = None) -> dict:
    ckpt_dir = os.path.abspath(ckpt_dir)
    module, hidden_layer_sizes, obs_size, n_actions = build_module_from_lt(ckpt_dir)

    stats_path = find_obs_stats(ckpt_dir, stats_path)
    with open(stats_path) as f:
        stats = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    torch.save(module.state_dict(), os.path.join(out_dir, "model.pt"))
    meta = {
        "obs_size": obs_size,
        "n_actions": n_actions,
        "hidden_layer_sizes": hidden_layer_sizes,
        "mean0": float(stats["mean0"]),
        "std0": float(stats["std0"]),
        "source_ckpt": ckpt_dir,
        "obs_stats_source": os.path.abspath(stats_path),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt_dir", help="GigaLearnCPP checkpoint dir containing POLICY.lt")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "stageb_bot", "model"))
    parser.add_argument("--stats", default=None,
                        help="obs_stats.json path (default: auto-locate like Policy.from_cpp_dir)")
    args = parser.parse_args()
    meta = export(args.ckpt_dir, args.out, args.stats)
    print(f"Exported {args.ckpt_dir} -> {args.out}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
