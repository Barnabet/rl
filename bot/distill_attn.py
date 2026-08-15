"""Distill the production Stage-C policy+critic into a (bigger) attention net.

Warm-start tooling for the capacity-jump era: the student matches the teacher's
action distribution (soft cross-entropy == KL up to a constant) and value
estimates (MSE) on human-replay observations, then exports a GigaLearn-format
checkpoint dir (SHARED_HEAD.lt / POLICY.lt / CRITIC_TRUNK.lt / CRITIC.lt +
arch.json) for the C++ trainer to initialize from.

Obs come from the BC dataset (AttnObs rows, the same 289-dim layout the live
policy consumes). No labels are used — the teacher provides all targets.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from botlib.attn_teacher import AttentionArch, AttentionTrunk, DEFAULT_ARCH, make_policy_head
from botlib.eval import _rebuild_mlp_from_lt
from botlib.obs import AttnObsV3, AttnObsV4, attn_obs_v1_to_v3, attn_obs_v1_to_v4

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def make_mlp(sizes) -> torch.nn.Sequential:
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        layers.append(torch.nn.Linear(n_in, n_out))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


class TrunkHead(torch.nn.Module):
    def __init__(self, trunk: torch.nn.Module, head: torch.nn.Module):
        super().__init__()
        self.trunk = trunk
        self.head = head

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(obs))


def load_teacher(ckpt_dir: str, device) -> tuple[TrunkHead, TrunkHead]:
    with open(os.path.join(ckpt_dir, "arch.json")) as f:
        arch_json = json.load(f)
    assert arch_json.get("arch") == "attn" and arch_json.get("separateCriticTrunk"), arch_json
    arch = replace(DEFAULT_ARCH, embedDim=int(arch_json["embedDim"]),
                   numHeads=int(arch_json["numHeads"]), numLayers=int(arch_json["numLayers"]),
                   ffMult=int(arch_json["ffMult"]))

    def load_trunk(fname: str) -> AttentionTrunk:
        trunk = AttentionTrunk(arch)
        archive = torch.jit.load(os.path.join(ckpt_dir, fname), map_location="cpu")
        trunk.load_state_dict({k: v.data.clone() for k, v in archive.named_parameters()})
        return trunk

    policy = TrunkHead(load_trunk("SHARED_HEAD.lt"),
                       _rebuild_mlp_from_lt(os.path.join(ckpt_dir, "POLICY.lt")))
    critic = TrunkHead(load_trunk("CRITIC_TRUNK.lt"),
                       _rebuild_mlp_from_lt(os.path.join(ckpt_dir, "CRITIC.lt")))
    for m in (policy, critic):
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return policy, critic


class ObsData:
    """Observation-only sampler over a BC dataset dir (labels ignored).

    sidecar_path (obs-v4): npy of per-row extra features aligned 1:1 with
    obs.npy rows (the regenerated [pred30, bounce5, scored1] block); sample()
    then returns the matching sidecar rows alongside the obs rows."""

    def __init__(self, path: str, sidecar_path: str = None):
        self.obs = np.lib.format.open_memmap(os.path.join(path, "obs.npy"), mode="r")
        self.train_idx = np.load(os.path.join(path, "train_idx.npy"), mmap_mode="r")
        self.val_idx = np.load(os.path.join(path, "val_idx.npy"), mmap_mode="r")
        assert self.obs.shape[1] == DEFAULT_ARCH.obsSize, self.obs.shape
        self.sidecar = None
        if sidecar_path is not None:
            self.sidecar = np.lib.format.open_memmap(sidecar_path, mode="r")
            assert self.sidecar.shape[0] == self.obs.shape[0], \
                (self.sidecar.shape, self.obs.shape)

    def sample(self, split: str, n: int, rng: np.random.Generator, block: int):
        catalog = self.train_idx if split == "train" else self.val_idx
        n_blocks = math.ceil(n / block)
        starts = rng.integers(0, len(catalog) - block + 1, size=n_blocks)
        positions = (starts[:, None] + np.arange(block)[None, :]).reshape(-1)[:n]
        picked = np.asarray(catalog[positions], dtype=np.int64)
        picked.sort()
        obs = np.asarray(self.obs[picked], dtype=np.float32)
        side = None if self.sidecar is None else np.asarray(self.sidecar[picked], dtype=np.float32)
        return obs, side


def export_checkpoint(out_dir: str, s_policy: TrunkHead, s_critic: TrunkHead,
                      arch: AttentionArch) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for module, fname in ((s_policy.trunk, "SHARED_HEAD.lt"), (s_policy.head, "POLICY.lt"),
                          (s_critic.trunk, "CRITIC_TRUNK.lt"), (s_critic.head, "CRITIC.lt")):
        torch.jit.save(torch.jit.script(module.eval().cpu()), os.path.join(out_dir, fname))
    arch_json = {"arch": "attn", "embedDim": arch.embedDim, "entFeats": arch.entFeats,
                 "ffMult": arch.ffMult, "numEntities": arch.numEntities,
                 "numGlobals": arch.numGlobals, "numHeads": arch.numHeads,
                 "numLayers": arch.numLayers, "obsSize": arch.obsSize,
                 "policyHead": list(arch.policyLayers),
                 "criticHead": [m.out_features for m in s_critic.head
                                if isinstance(m, torch.nn.Linear)][:-1],
                 "separateCriticTrunk": True, "useHalfPrecision": True}
    with open(os.path.join(out_dir, "arch.json"), "w") as f:
        json.dump(arch_json, f, indent=2, sort_keys=True)


@torch.no_grad()
def validate(t_policy, t_critic, s_policy, s_critic, data, batch, batches, rng, device, block,
             student_transform=None):
    stats = np.zeros(4)
    for _ in range(batches):
        obs_np, side_np = data.sample("val", batch, rng, block)
        obs = torch.from_numpy(obs_np).to(device)
        s_obs = obs if student_transform is None else \
            torch.from_numpy(student_transform(obs_np, side_np)).to(device)
        t_logp = torch.log_softmax(t_policy(obs), dim=-1)
        s_logp = torch.log_softmax(s_policy(s_obs), dim=-1)
        p_t = t_logp.exp()
        kl = (p_t * (t_logp - s_logp)).sum(-1).mean()
        agree = (s_logp.argmax(-1) == t_logp.argmax(-1)).float().mean()
        vmse = torch.nn.functional.mse_loss(s_critic(s_obs), t_critic(obs))
        stats += np.array([float(kl), float(agree), float(vmse), 1.0])
    return stats[0] / stats[3], stats[1] / stats[3], stats[2] / stats[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="/workspace/cpp/data/checkpoints/stagec/1430045976")
    parser.add_argument("--dataset", default=os.path.join(DATA_DIR, "bc-attn-1v1-new", "1v1"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--embed", type=int, default=384)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--student-obs-v3", action="store_true",
                        help="Student consumes AttnObsV3 (508-dim, pad perception); "
                             "teacher keeps its own 289-dim rows from the same states")
    parser.add_argument("--student-obs-v4", action="store_true",
                        help="Student consumes AttnObsV4 (520-dim, audit bundle); needs "
                             "--pred-sidecar (regenerated [pred30,bounce5,scored1] rows)")
    parser.add_argument("--pred-sidecar", default=None,
                        help="npy aligned 1:1 with obs.npy rows, [N, 36], from "
                             "tools/pred_regen.py (defaults to <dataset>/pred_v4.npy)")
    parser.add_argument("--policy-sizes", default="384,384")
    parser.add_argument("--critic-sizes", default="768,768")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--sample-block", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    t_policy, t_critic = load_teacher(args.teacher, device)
    arch = replace(DEFAULT_ARCH, embedDim=args.embed, numLayers=args.layers, numHeads=args.heads,
                   policyLayers=tuple(int(x) for x in args.policy_sizes.split(",")))
    assert not (args.student_obs_v3 and args.student_obs_v4), \
        "--student-obs-v3 and --student-obs-v4 are mutually exclusive"
    student_transform = None
    sidecar_path = None
    if args.student_obs_v3:
        arch = replace(arch, numEntities=AttnObsV3.NUM_ENTITIES, entFeats=AttnObsV3.ENT_F,
                       numGlobals=AttnObsV3.NUM_GLOBALS, obsSize=AttnObsV3.OBS_SIZE)
        student_transform = lambda obs_np, side_np: attn_obs_v1_to_v3(obs_np)
    elif args.student_obs_v4:
        arch = replace(arch, numEntities=AttnObsV4.NUM_ENTITIES, entFeats=AttnObsV4.ENT_F,
                       numGlobals=AttnObsV4.NUM_GLOBALS, obsSize=AttnObsV4.OBS_SIZE)
        student_transform = attn_obs_v1_to_v4
        sidecar_path = args.pred_sidecar or os.path.join(args.dataset, "pred_v4.npy")
        assert os.path.exists(sidecar_path), \
            f"--student-obs-v4 needs the pred sidecar; not found: {sidecar_path}"
    in_dim = arch.embedDim + arch.numGlobals
    s_policy = TrunkHead(AttentionTrunk(arch), make_policy_head(arch)).to(device)
    critic_hidden = tuple(int(x) for x in args.critic_sizes.split(","))
    s_critic = TrunkHead(AttentionTrunk(arch), make_mlp((in_dim,) + critic_hidden + (1,))).to(device)

    params = list(s_policy.parameters()) + list(s_critic.parameters())
    n_params = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-5)
    data = ObsData(args.dataset, sidecar_path=sidecar_path)
    os.makedirs(args.out, exist_ok=True)
    print(f"teacher={args.teacher} student embed={args.embed} layers={args.layers} "
          f"heads={args.heads} params={n_params} device={device}", flush=True)

    started = time.time()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr_mult = step / args.warmup
        else:
            progress = (step - args.warmup) / max(args.steps - args.warmup, 1)
            lr_mult = args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_mult

        obs_np, side_np = data.sample("train", args.batch, rng, args.sample_block)
        obs = torch.from_numpy(obs_np).to(device)
        s_obs = obs if student_transform is None else \
            torch.from_numpy(student_transform(obs_np, side_np)).to(device)
        with torch.no_grad():
            p_t = torch.softmax(t_policy(obs), dim=-1)
            v_t = t_critic(obs)
        s_logp = torch.log_softmax(s_policy(s_obs), dim=-1)
        policy_loss = -(p_t * s_logp).sum(-1).mean()
        value_loss = torch.nn.functional.mse_loss(s_critic(s_obs), v_t)
        loss = policy_loss + args.value_weight * value_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        if step % 100 == 0 or step == 1:
            rate = step * args.batch / max(time.time() - started, 1e-6)
            print(f"step {step}/{args.steps} ce={float(policy_loss):.4f} "
                  f"vmse={float(value_loss):.4f} samples/s={rate:.0f}", flush=True)
        if step % args.val_every == 0 or step == args.steps:
            kl, agree, vmse = validate(t_policy, t_critic, s_policy, s_critic, data,
                                       args.batch, args.val_batches, rng, device, args.sample_block,
                                       student_transform)
            print(f"VALIDATION step {step}: kl={kl:.4f} argmax_agree={agree:.4f} "
                  f"value_mse={vmse:.4f}", flush=True)
            torch.save({"arch_embed": args.embed, "arch_layers": args.layers,
                        "arch_heads": args.heads, "policy": s_policy.state_dict(),
                        "critic": s_critic.state_dict(), "step": step, "args": vars(args)},
                       os.path.join(args.out, "latest.pt"))

    export_checkpoint(os.path.join(args.out, "cpp"), s_policy, s_critic, arch)
    print(f"exported C++ checkpoint to {os.path.join(args.out, 'cpp')}", flush=True)


if __name__ == "__main__":
    main()
