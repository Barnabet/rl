"""Policy loader for the exported Stage-B checkpoint (model.pt + meta.json,
produced on the pod by rlbot_bot/export_policy.py).

Replicates Policy.from_cpp_dir (botlib/eval.py) exactly:
  x = clip((obs - mean0) / std0, -5, 5)   # SCALAR mean0/std0 from meta.json
  logits = MLP(x)  (Linear/ReLU stack)
  action = multinomial(softmax(logits))   # or argmax if deterministic

Depends only on numpy + torch."""
import json
import os

import numpy as np
import torch


class StageBPolicy:
    def __init__(self, model_dir: str):
        with open(os.path.join(model_dir, "meta.json")) as f:
            meta = json.load(f)
        self.meta = meta
        self.obs_size = int(meta["obs_size"])
        self.n_actions = int(meta["n_actions"])
        self.mean0 = float(meta["mean0"])
        self.std0 = float(meta["std0"])

        sizes = [self.obs_size] + list(meta["hidden_layer_sizes"]) + [self.n_actions]
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(torch.nn.ReLU())
        self.net = torch.nn.Sequential(*layers)
        state = torch.load(os.path.join(model_dir, "model.pt"),
                           map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        torch.set_num_threads(1)

    def warm_up(self):
        """One forward pass so the first real tick doesn't pay lazy-init costs."""
        self.logits(np.zeros(self.obs_size, dtype=np.float32))

    def logits(self, obs: np.ndarray) -> torch.Tensor:
        x = np.clip((obs - self.mean0) / self.std0, -5, 5)
        with torch.no_grad():
            return self.net(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> int:
        probs = torch.softmax(self.logits(obs), dim=-1)
        if deterministic:
            return int(torch.argmax(probs))
        return int(torch.multinomial(probs, 1))
