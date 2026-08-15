"""Stage-C-compatible entity-attention policy used by replay BC.

The module names and tensor layout deliberately match GigaLearnCPP's
AttentionNet + policy MLP.  This lets a trained teacher be exported as
SHARED_HEAD.lt/POLICY.lt and loaded by the existing C++ guiding-policy path.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch


@dataclass(frozen=True)
class AttentionArch:
    arch: str = "attn"
    embedDim: int = 256
    numHeads: int = 4
    numLayers: int = 2
    ffMult: int = 4
    numEntities: int = 7
    entFeats: int = 31
    numGlobals: int = 72
    obsSize: int = 289
    policyLayers: Tuple[int, ...] = (256, 256)
    numActions: int = 90

    def __post_init__(self):
        expected = self.numEntities * self.entFeats + self.numGlobals
        if self.obsSize != expected:
            raise ValueError(f"obsSize {self.obsSize} != {expected}")
        if self.embedDim % self.numHeads:
            raise ValueError("embedDim must be divisible by numHeads")

    def cpp_dict(self) -> Dict[str, object]:
        # Keep arch.json compatible with Policy.from_cpp_dir and EvalMatch.
        d = asdict(self)
        d.pop("policyLayers")
        d.pop("numActions")
        d["teacher"] = True
        return d


DEFAULT_ARCH = AttentionArch()


class AttentionBlock(torch.nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ff_mult: int):
        super().__init__()
        self.ln1 = torch.nn.LayerNorm(embed_dim)
        self.attn = torch.nn.MultiheadAttention(embed_dim, num_heads)
        self.ln2 = torch.nn.LayerNorm(embed_dim)
        self.ff1 = torch.nn.Linear(embed_dim, embed_dim * ff_mult)
        self.ff2 = torch.nn.Linear(embed_dim * ff_mult, embed_dim)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        return x + self.ff2(torch.relu(self.ff1(self.ln2(x))))


class AttentionTrunk(torch.nn.Module):
    def __init__(self, arch: AttentionArch = DEFAULT_ARCH):
        super().__init__()
        self.num_entities = arch.numEntities
        self.ent_feats = arch.entFeats
        self.num_globals = arch.numGlobals
        self.encoder = torch.nn.Linear(arch.entFeats, arch.embedDim)
        self.blocks = torch.nn.ModuleList(
            AttentionBlock(arch.embedDim, arch.numHeads, arch.ffMult)
            for _ in range(arch.numLayers)
        )
        self.ln_final = torch.nn.LayerNorm(arch.embedDim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        n_ent_feats = self.num_entities * self.ent_feats
        entities = obs[:, :n_ent_feats].reshape(-1, self.num_entities, self.ent_feats)
        globals_tail = obs[:, n_ent_feats:]
        mask = entities[:, :, 0] < 0.5
        # Avoid an in-place slice assignment so tracing/export stays robust.
        self_valid = torch.zeros_like(mask[:, :1])
        mask = torch.cat((self_valid, mask[:, 1:]), dim=1)
        x = self.encoder(entities).transpose(0, 1)
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_final(x)
        return torch.cat((x[0], globals_tail), dim=1)


def make_policy_head(arch: AttentionArch = DEFAULT_ARCH) -> torch.nn.Sequential:
    sizes = (arch.embedDim + arch.numGlobals,) + arch.policyLayers + (arch.numActions,)
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        layers.append(torch.nn.Linear(n_in, n_out))
        if i != len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


class AttentionTeacher(torch.nn.Module):
    def __init__(self, arch: AttentionArch = DEFAULT_ARCH):
        super().__init__()
        self.arch = arch
        self.trunk = AttentionTrunk(arch)
        self.head = make_policy_head(arch)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(obs))


def export_cpp(model: AttentionTeacher, out_dir: str) -> None:
    """Write a policy-only GigaLearn checkpoint plus its architecture marker."""
    os.makedirs(out_dir, exist_ok=True)
    model = model.eval().cpu()
    # C++ torch::load consumes the same parameter archive that torch.jit.load
    # can inspect.  Scripting preserves the C++ module parameter names.
    torch.jit.save(torch.jit.script(model.trunk), os.path.join(out_dir, "SHARED_HEAD.lt"))
    torch.jit.save(torch.jit.script(model.head), os.path.join(out_dir, "POLICY.lt"))
    with open(os.path.join(out_dir, "arch.json"), "w") as f:
        json.dump(model.arch.cpp_dict(), f, indent=2)


def load_teacher(path: str, device: str | torch.device = "cpu") -> AttentionTeacher:
    payload = torch.load(path, map_location=device, weights_only=False)
    arch = AttentionArch(**payload["arch"])
    model = AttentionTeacher(arch).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model
