"""Train the Stage-C human-replay attention teacher.

The default sampler is deliberately 2v2-heavy for the championship target while
retaining 1v1/3v3 support.  Checkpoints are resumable and the best model is also
exported in the policy-only GigaLearn checkpoint format.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from botlib.attn_teacher import AttentionTeacher, DEFAULT_ARCH, export_cpp

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NUM_PAD_GLOBALS = 34
PREV_ACTION_DIMS = 8
OBS_PREV_START = DEFAULT_ARCH.numEntities * DEFAULT_ARCH.entFeats + NUM_PAD_GLOBALS


def zero_previous_action_path(model: AttentionTeacher) -> None:
    """Make the exported policy structurally ignore previous-action inputs.

    The attention trunk passes globals straight to the policy head, so zeroing
    these columns in the head's first linear layer remains effective after the
    trunk/head are exported separately for C++ inference.
    """
    head_prev_start = model.arch.embedDim + NUM_PAD_GLOBALS
    first_linear = next(layer for layer in model.head if isinstance(layer, torch.nn.Linear))
    with torch.no_grad():
        first_linear.weight[:, head_prev_start:head_prev_start + PREV_ACTION_DIMS].zero_()


class ModeData:
    def __init__(self, root: str, mode: str, path_override: str | None = None):
        self.mode = mode
        path = path_override or os.path.join(root, mode)
        self.path = os.path.abspath(path)
        with open(os.path.join(path, "DONE.json")) as f:
            self.meta = json.load(f)
        self.obs = np.lib.format.open_memmap(os.path.join(path, "obs.npy"), mode="r")
        self.labels = np.lib.format.open_memmap(os.path.join(path, "labels.npy"), mode="r")
        self.train_idx = np.load(os.path.join(path, "train_idx.npy"), mmap_mode="r")
        self.val_idx = np.load(os.path.join(path, "val_idx.npy"), mmap_mode="r")
        if self.obs.shape[1] != DEFAULT_ARCH.obsSize or self.labels.shape[1] != DEFAULT_ARCH.numActions:
            raise ValueError(f"incompatible {mode} data shapes {self.obs.shape}, {self.labels.shape}")

    def sample(self, split: str, n: int, rng: np.random.Generator, block_size: int = 1):
        catalog = self.train_idx if split == "train" else self.val_idx
        if not len(catalog):
            raise ValueError(f"empty {split} split for {self.mode}")
        block_size = min(block_size, n, len(catalog))
        if block_size == 1:
            positions = rng.integers(0, len(catalog), size=n)
        else:
            n_blocks = math.ceil(n / block_size)
            starts = rng.integers(0, len(catalog) - block_size + 1, size=n_blocks)
            positions = (starts[:, None] + np.arange(block_size)[None, :]).reshape(-1)[:n]
        picked = np.asarray(catalog[positions], dtype=np.int64)
        # Numpy memmap advanced indexing is substantially faster in sorted order;
        # batches are shuffled after modes are concatenated anyway.
        picked.sort()
        return np.asarray(self.obs[picked], dtype=np.float32), np.asarray(self.labels[picked], dtype=np.float32)


def allocate_counts(batch: int, weights: np.ndarray) -> np.ndarray:
    raw = batch * weights
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[:batch - counts.sum()]:
        counts[i] += 1
    return counts


def make_batch(datasets, weights, split, batch, rng, device, sample_block,
               zero_prev_action=False):
    parts_o, parts_l = [], []
    for data, n in zip(datasets, allocate_counts(batch, weights)):
        if n:
            o, l = data.sample(split, int(n), rng, sample_block)
            parts_o.append(o)
            parts_l.append(l)
    order = rng.permutation(batch)
    obs = np.concatenate(parts_o, axis=0)[order]
    if zero_prev_action:
        # Copy because concatenate owns the result, then mask the exact globals
        # tail consumed by AttnObs: 34 pad timers followed by 8 prior controls.
        obs[:, OBS_PREV_START:OBS_PREV_START + PREV_ACTION_DIMS] = 0
    labels = np.concatenate(parts_l, axis=0)[order]
    return (torch.from_numpy(obs).to(device, non_blocking=True),
            torch.from_numpy(labels).to(device, non_blocking=True))


@torch.no_grad()
def validate(model, datasets, weights, batches, batch, rng, device, amp, sample_block,
             zero_prev_action=False):
    model.eval()
    total_loss = total_top1 = total_soft = 0.0
    for _ in range(batches):
        obs, labels = make_batch(datasets, weights, "val", batch, rng, device, sample_block,
                                 zero_prev_action)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(obs)
            logp = torch.log_softmax(logits.float(), dim=-1)
            loss = -(labels * logp).sum(dim=-1).mean()
        pred = logits.argmax(dim=-1)
        total_loss += float(loss)
        total_top1 += float((pred == labels.argmax(dim=-1)).float().mean())
        total_soft += float(labels.gather(1, pred[:, None]).mean())
    model.train()
    return total_loss / batches, total_top1 / batches, total_soft / batches


def save_state(path, model, optimizer, scaler, step, best_val, args):
    payload = {
        "format_version": 1,
        "arch": asdict(model.arch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_val": best_val,
        "args": vars(args),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=os.path.join(DATA_DIR, "bc-attn"))
    parser.add_argument("--out", default=os.path.join(DATA_DIR, "bc-attn", "teacher"))
    parser.add_argument("--modes", default="1v1,2v2,3v3")
    parser.add_argument("--mode-weights", default="0.15,0.70,0.15")
    parser.add_argument("--dataset-paths", default=None,
                        help="Comma-separated exact dataset directories matching --modes")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--sample-block", type=int, default=1,
                        help="Read this many adjacent split rows per random start (faster on network storage)")
    parser.add_argument("--zero-prev-action", action="store_true",
                        help="Zero prior controls and structurally remove their policy-head weights")
    parser.add_argument("--epochs", type=float, default=4.0,
                        help="Weighted passes over the combined training-pair count")
    parser.add_argument("--steps", type=int, default=0, help="Override epochs-derived step count")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--val-per-dataset-batches", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--init", default=None,
                        help="Initialize model weights from a teacher .pt; reset optimizer/schedule")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run-name", default="human-replay-teacher")
    parser.add_argument("--embed", type=int, default=DEFAULT_ARCH.embedDim)
    parser.add_argument("--layers", type=int, default=DEFAULT_ARCH.numLayers)
    parser.add_argument("--heads", type=int, default=DEFAULT_ARCH.numHeads)
    parser.add_argument("--policy-sizes", default=",".join(str(s) for s in DEFAULT_ARCH.policyLayers),
                        help="Comma-separated policy-head hidden sizes")
    args = parser.parse_args()
    if args.batch < 1 or args.epochs <= 0 or args.sample_block < 1:
        parser.error("batch and epochs must be positive")

    modes = args.modes.split(",")
    weights = np.asarray([float(x) for x in args.mode_weights.split(",")], dtype=np.float64)
    if len(modes) != len(weights) or (weights < 0).any() or weights.sum() <= 0:
        parser.error("modes and nonnegative mode-weights must have matching lengths")
    weights /= weights.sum()
    paths = args.dataset_paths.split(",") if args.dataset_paths else [None] * len(modes)
    if len(paths) != len(modes):
        parser.error("dataset-paths must have the same number of entries as modes")
    datasets = [ModeData(args.data_root, mode, path) for mode, path in zip(modes, paths)]
    train_pairs = sum(len(d.train_idx) for d in datasets)
    total_steps = args.steps or math.ceil(args.epochs * train_pairs / args.batch)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    arch = replace(DEFAULT_ARCH, embedDim=args.embed, numLayers=args.layers, numHeads=args.heads,
                   policyLayers=tuple(int(x) for x in args.policy_sizes.split(",")))
    model = AttentionTeacher(arch).to(device)
    if args.init:
        payload = torch.load(args.init, map_location=device, weights_only=False)
        if payload.get("arch") != asdict(model.arch):
            raise ValueError(f"incompatible initialization architecture in {args.init}")
        model.load_state_dict(payload["model"])
        print(f"initialized model weights from {args.init}", flush=True)
    if args.zero_prev_action:
        zero_previous_action_path(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    os.makedirs(args.out, exist_ok=True)
    latest_path = os.path.join(args.out, "latest.pt")
    start_step, best_val = 0, float("inf")
    if args.resume and os.path.exists(latest_path):
        payload = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        start_step, best_val = int(payload["step"]), float(payload["best_val"])
        print(f"resumed step {start_step}, best val {best_val:.5f}", flush=True)
    if args.zero_prev_action:
        zero_previous_action_path(model)

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="rl-bot", group="bc-attn", name=args.run_name,
                         config={**vars(args), "total_steps": total_steps, "train_pairs": train_pairs})

    print(f"device={device} modes={dict(zip(modes, weights))} train_pairs={train_pairs} "
          f"steps={start_step}->{total_steps} params={sum(p.numel() for p in model.parameters())}", flush=True)
    print(f"datasets={dict((d.mode, d.path) for d in datasets)}", flush=True)
    model.train()
    rolling_loss = rolling_top1 = rolling_soft = 0.0
    rolling_n = 0
    started = time.time()

    for step in range(start_step + 1, total_steps + 1):
        if step <= args.warmup:
            lr_mult = step / max(args.warmup, 1)
        else:
            progress = (step - args.warmup) / max(total_steps - args.warmup, 1)
            cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
            lr_mult = args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine
        lr = args.lr * lr_mult
        for group in optimizer.param_groups:
            group["lr"] = lr

        obs, labels = make_batch(datasets, weights, "train", args.batch, rng, device,
                                 args.sample_block, args.zero_prev_action)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(obs)
            logp = torch.log_softmax(logits.float(), dim=-1)
            loss = -(labels * logp).sum(dim=-1).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if args.zero_prev_action:
            # Also protects resumed runs whose optimizer may carry momentum for
            # these columns. Zero is invariant for fresh runs but cheap to enforce.
            zero_previous_action_path(model)

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            top1 = (pred == labels.argmax(dim=-1)).float().mean()
            soft = labels.gather(1, pred[:, None]).mean()
        rolling_loss += loss.detach().item()
        rolling_top1 += top1.item()
        rolling_soft += soft.item()
        rolling_n += 1

        if step % 25 == 0 or step == 1:
            elapsed = max(time.time() - started, 1e-6)
            metrics = {
                "bc/loss": rolling_loss / rolling_n,
                "bc/top1": rolling_top1 / rolling_n,
                "bc/predicted_label_mass": rolling_soft / rolling_n,
                "bc/lr": lr,
                "bc/grad_norm": float(grad_norm),
                "bc/samples_per_second": (step - start_step) * args.batch / elapsed,
            }
            print(f"step {step}/{total_steps} loss={metrics['bc/loss']:.4f} "
                  f"top1={metrics['bc/top1']:.3f} mass={metrics['bc/predicted_label_mass']:.3f} "
                  f"lr={lr:.2e} samples/s={metrics['bc/samples_per_second']:.0f}", flush=True)
            if run:
                run.log(metrics, step=step)
            rolling_loss = rolling_top1 = rolling_soft = 0.0
            rolling_n = 0

        if step % args.val_every == 0 or step == total_steps:
            val_loss, val_top1, val_soft = validate(
                model, datasets, weights, args.val_batches, args.batch, rng, device, amp,
                args.sample_block, args.zero_prev_action
            )
            improved = val_loss < best_val
            best_val = min(best_val, val_loss)
            print(f"validation step {step}: loss={val_loss:.4f} top1={val_top1:.3f} "
                  f"mass={val_soft:.3f}{' BEST' if improved else ''}", flush=True)
            per_dataset_metrics = {}
            for data in datasets:
                if args.val_per_dataset_batches:
                    d_loss, d_top1, d_soft = validate(
                        model, [data], np.ones(1), args.val_per_dataset_batches,
                        args.batch, rng, device, amp, args.sample_block, args.zero_prev_action
                    )
                    print(f"  {data.mode}: loss={d_loss:.4f} top1={d_top1:.3f} mass={d_soft:.3f}", flush=True)
                    per_dataset_metrics.update({
                        f"bc/val_{data.mode}_loss": d_loss,
                        f"bc/val_{data.mode}_top1": d_top1,
                        f"bc/val_{data.mode}_predicted_label_mass": d_soft,
                    })
            save_state(latest_path, model, optimizer, scaler, step, best_val, args)
            if improved:
                best_path = os.path.join(args.out, "teacher.pt")
                save_state(best_path, model, optimizer, scaler, step, best_val, args)
                export_cpp(model, os.path.join(args.out, "cpp"))
                model.to(device).train()
            if run:
                run.log({"bc/val_loss": val_loss, "bc/val_top1": val_top1,
                         "bc/val_predicted_label_mass": val_soft,
                         **per_dataset_metrics}, step=step)

    if run:
        run.finish()
    print(f"finished; best validation loss {best_val:.5f}; outputs in {args.out}", flush=True)


if __name__ == "__main__":
    main()
