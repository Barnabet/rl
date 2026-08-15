"""Frozen copy of botlib/obs.py (V2 observation builder, copied 2026-08).
Only change: imports come from the vendored modules instead of rlgym /
rlgym_tools. Total obs: 172 (RelativeDefaultObs, zero_padding=3) + 8 (prev
action) + 30 (ball prediction) = 210 dims.

RelativeDefaultObs (ball/opponents relative to the agent's car, zero-padded to
3v3) extended with:
  - previous parsed action (8 dims) from shared_info["prev_actions"]
  - ball-prediction samples at 0.5/1/2/3/5 s from shared_info["ball_prediction"]
    (BallPredictionProvider with limit 5 s, step 0.5 s), team-mirrored for orange.
"""
from typing import Any, Dict, List

import numpy as np

from .common_values import ORANGE_TEAM
from .relative_default_obs import RelativeDefaultObs

PRED_LIMIT_SECONDS = 5.0
PRED_STEP_SECONDS = 0.5
# Indices into the 0.5s-spaced prediction list: 0.5, 1, 2, 3, 5 seconds ahead.
PRED_SAMPLE_IDXS = (0, 1, 3, 5, 9)
N_PRED_POINTS = len(PRED_SAMPLE_IDXS)
EXTRA_DIMS = 8 + N_PRED_POINTS * 6


class V2Obs(RelativeDefaultObs):
    def get_obs_space(self, agent):
        kind, size = super().get_obs_space(agent)
        return kind, size + EXTRA_DIMS

    def build_obs(self, agents: List, state, shared_info: Dict[str, Any]):
        base = super().build_obs(agents, state, shared_info)
        prev_actions = shared_info.get("prev_actions", {})
        prediction = shared_info.get("ball_prediction") or []
        # The provider's list carries duplicate refs appended past the real
        # prediction horizon; only the first limit/step entries are distinct.
        n_real = int(PRED_LIMIT_SECONDS / PRED_STEP_SECONDS)
        prediction = prediction[:n_real]

        pred_feats = {}
        for mirrored in (False, True):
            feats = np.zeros(N_PRED_POINTS * 6, dtype=np.float32)
            for i, idx in enumerate(PRED_SAMPLE_IDXS):
                if idx < len(prediction):
                    ball = prediction[idx].inverted() if mirrored else prediction[idx]
                    feats[i * 6:i * 6 + 3] = ball.position * self.POS_COEF
                    feats[i * 6 + 3:i * 6 + 6] = ball.linear_velocity * self.LIN_VEL_COEF
            pred_feats[mirrored] = feats

        obs = {}
        for agent in agents:
            mirrored = state.cars[agent].team_num == ORANGE_TEAM
            prev = prev_actions.get(agent)
            if prev is None:
                prev = np.zeros(8, dtype=np.float32)
            obs[agent] = np.concatenate([base[agent], prev, pred_feats[mirrored]])
        return obs
