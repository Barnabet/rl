"""Exact deterministic held-out evaluation for attention replay teachers."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from botlib.attn_teacher import load_teacher


def evaluate(model, path: Path, split: str, batch: int, max_samples: int, device: torch.device):
    obs = np.load(path / "obs.npy", mmap_mode="r")
    labels = np.load(path / "labels.npy", mmap_mode="r")
    indices = np.load(path / f"{split}_idx.npy", mmap_mode="r")
    n = len(indices) if not max_samples else min(len(indices), max_samples)
    class_counts = np.zeros(labels.shape[1], dtype=np.int64)
    total_loss = total_top1 = total_mass = 0.0
    amp = device.type == "cuda"
    with torch.inference_mode():
        for start in range(0, n, batch):
            picked = np.asarray(indices[start:min(n, start + batch)], dtype=np.int64)
            x = torch.from_numpy(np.asarray(obs[picked], dtype=np.float32)).to(device)
            y = torch.from_numpy(np.asarray(labels[picked], dtype=np.float32)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            logp = torch.log_softmax(logits.float(), dim=-1)
            losses = -(y * logp).sum(dim=-1)
            pred = logits.argmax(dim=-1)
            target = y.argmax(dim=-1)
            m = len(picked)
            total_loss += float(losses.sum())
            total_top1 += float((pred == target).sum())
            total_mass += float(y.gather(1, pred[:, None]).sum())
            class_counts += np.bincount(target.cpu().numpy(), minlength=len(class_counts))
    return {
        "samples": n,
        "loss": total_loss / n,
        "top1": total_top1 / n,
        "predicted_label_mass": total_mass / n,
        "majority_top1": int(class_counts.max()) / n,
        "majority_action": int(class_counts.argmax()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--dataset", action="append", required=True,
                        help="NAME=PATH (repeatable)")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    model = load_teacher(args.teacher, device)
    results = {"teacher": os.path.abspath(args.teacher), "split": args.split, "device": str(device),
               "datasets": {}}
    weighted = {"samples": 0, "loss": 0.0, "top1": 0.0, "predicted_label_mass": 0.0}
    for spec in args.dataset:
        if "=" not in spec:
            parser.error(f"dataset must be NAME=PATH: {spec}")
        name, raw_path = spec.split("=", 1)
        result = evaluate(model, Path(raw_path), args.split, args.batch, args.max_samples, device)
        results["datasets"][name] = result
        n = result["samples"]
        weighted["samples"] += n
        for key in ("loss", "top1", "predicted_label_mass"):
            weighted[key] += n * result[key]
        print(f"{name}: {json.dumps(result)}", flush=True)
    n = weighted["samples"]
    for key in ("loss", "top1", "predicted_label_mass"):
        weighted[key] /= n
    results["overall"] = weighted
    print(json.dumps(results, indent=2), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, out)


if __name__ == "__main__":
    main()
