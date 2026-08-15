"""Train the BC prior on preprocessed pairs (STRATEGY.md R1).

    python bc_train.py [--mode 1v1] [--epochs 4] [--batch 16384]

Trains DiscreteFF(210, 90, (1024, 1024, 1024)) — the exact rlgym-ppo policy
architecture — with soft-label cross-entropy on standardized obs. Saves
data/bc/<mode>/bc_policy.pt (loadable state dict) alongside the obs stats
needed to make PPO's obs standardization consistent at warm-start.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="1v1")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    args = parser.parse_args()

    from rlgym_ppo.ppo import DiscreteFF
    from botlib.bc import N_ACTIONS, OBS_SIZE

    bc_dir = os.path.join(DATA_DIR, "bc", args.mode)
    obs_mm = np.lib.format.open_memmap(os.path.join(bc_dir, "obs.npy"), mode="r")
    lab_mm = np.lib.format.open_memmap(os.path.join(bc_dir, "labels.npy"), mode="r")
    regions = np.load(os.path.join(bc_dir, "regions.npy"))
    valid_idx = np.concatenate([np.arange(s, s + n) for s, n in regions if n > 0])
    print(f"{len(valid_idx)} training pairs", flush=True)

    stats = np.load(os.path.join(bc_dir, "obs_stats.npz"))
    # Match rlgym-ppo's runtime standardization exactly: SCALAR mean[0]/std[0]
    # applied to all features, clipped to [-5, 5] (batched_agent_manager quirk).
    var_vec = stats["var"] / max(stats["count"] - 1, 1)
    std_vec = np.sqrt(np.where(var_vec == 0, 1.0, var_vec))
    mean = np.float32(stats["mean"][0])
    std = np.float32(std_vec[0])

    rng = np.random.default_rng(0)
    rng.shuffle(valid_idx)
    n_val = int(len(valid_idx) * args.val_fraction)
    val_idx, train_idx = valid_idx[:n_val], valid_idx[n_val:]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = DiscreteFF(OBS_SIZE, N_ACTIONS, (1024, 1024, 1024), device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    t_mean = torch.tensor(float(mean), device=device)
    t_std = torch.tensor(float(std), device=device)

    try:
        import wandb
        run = wandb.init(project="rl-bot", group="stage-a", name=f"bc-prior-{args.mode}")
    except Exception:
        run = None

    def batch_loss(idx_batch):
        obs = torch.as_tensor(np.asarray(obs_mm[idx_batch]), device=device)
        labels = torch.as_tensor(np.asarray(lab_mm[idx_batch], dtype=np.float32), device=device)
        obs = ((obs - t_mean) / t_std).clamp(-5, 5)
        probs = net.get_output(obs).clamp_min(1e-11)
        loss = -(labels * probs.log()).sum(dim=-1).mean()
        top1 = (probs.argmax(-1) == labels.argmax(-1)).float().mean()
        return loss, top1

    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(train_idx)
        for i in range(0, len(train_idx) - args.batch + 1, args.batch):
            idx = np.sort(train_idx[i:i + args.batch])
            loss, top1 = batch_loss(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 25 == 0:
                with torch.no_grad():
                    vloss, vtop1 = batch_loss(np.sort(rng.choice(val_idx, args.batch)))
                msg = (f"epoch {epoch} step {step} | loss {loss.item():.4f} top1 {top1.item():.3f} "
                       f"| val loss {vloss.item():.4f} top1 {vtop1.item():.3f}")
                print(msg, flush=True)
                if run:
                    run.log({"bc/loss": loss.item(), "bc/top1": top1.item(),
                             "bc/val_loss": vloss.item(), "bc/val_top1": vtop1.item()})

    torch.save(net.state_dict(), os.path.join(bc_dir, "bc_policy.pt"))
    print(f"saved {os.path.join(bc_dir, 'bc_policy.pt')}", flush=True)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
