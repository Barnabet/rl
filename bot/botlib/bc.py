"""Behavioral cloning from replay-state frames (STRATEGY.md R1, Tier 0).

Converts serialized ReplayFrames (the on-disk state-mutator datasets, which
embed reconstructed 8-dim actions) into (obs, soft-label) training pairs:
  obs   = V2Obs (210 dims) with real ball prediction, zeroed prev-action
          (frames are ~1 s apart, so the true previous decision is unknown;
          zeroing avoids leaking the label into the input)
  label = weight distribution over the 90-action lookup table via
          rlgym_tools pick_action.get_weighted_action_options.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rlgym.rocket_league.action_parsers import LookupTableAction

from botlib.obs import PRED_LIMIT_SECONDS, PRED_STEP_SECONDS, V2Obs

# float64: pick_action's dodge-direction math divides in place and breaks on ints
LOOKUP_TABLE = LookupTableAction.make_lookup_table().astype(np.float64)
OBS_SIZE = 210
N_ACTIONS = 90


class FrameConverter:
    """Per-process converter; owns a RocketSim ball predictor and obs builder.

    ``obs_kind="v2"`` preserves the original 210-float MLP pipeline.  The
    attention teacher uses ``obs_kind="attn"`` so its inputs are exactly the
    raw 289-float Stage-C observations used by the live C++ policy.
    """

    def __init__(self, obs_kind: str = "v2"):
        # RocketSimEngine() first: points RocketSim at rlgym's collision meshes.
        from rlgym.rocket_league.sim import RocketSimEngine
        RocketSimEngine()
        from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import (
            BallPredictionProvider,
        )
        self.predictor = BallPredictionProvider(PRED_LIMIT_SECONDS, PRED_STEP_SECONDS)
        if obs_kind == "v2":
            self.obs_builder = V2Obs(zero_padding=3)
        elif obs_kind == "attn":
            from botlib.obs import AttnObs
            self.obs_builder = AttnObs()
        else:
            raise ValueError(f"unknown obs kind {obs_kind!r}")

    def convert_frame(
        self,
        frame,
        prev_actions: Optional[Dict[int, np.ndarray]] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Convert one decoded frame, optionally with chronological actions.

        Sparse state-mutator snapshots call :meth:`convert` and therefore use
        zero previous actions.  Dense replay preprocessing supplies the action
        from the preceding 15 Hz policy decision for each agent.
        """
        from rlgym_tools.rocket_league.replays.pick_action import get_weighted_action_options

        state = frame.state
        agents = list(state.cars.keys())
        if prev_actions is None:
            prev_actions = {a: np.zeros(8, dtype=np.float32) for a in agents}

        self.predictor.prev_tick_count = 0
        self.predictor._update_prediction(state.ball, 1_000_000)
        shared_info: Dict[str, Any] = {
            "ball_prediction": self.predictor.ball_prediction,
            "prev_actions": prev_actions,
        }
        self.obs_builder.reset(agents, state, shared_info)
        obs = self.obs_builder.build_obs(agents, state, shared_info)

        pairs = []
        for agent in agents:
            action = np.asarray(frame.actions[agent], dtype=np.float32)
            if not np.isfinite(action).all() or not np.isfinite(obs[agent]).all():
                continue
            weights = get_weighted_action_options(state.cars[agent], action, LOOKUP_TABLE)
            weights = np.asarray(weights, dtype=np.float32)
            total = weights.sum()
            if total <= 0 or not np.isfinite(total):
                continue
            pairs.append((obs[agent].astype(np.float32), weights / total))
        return pairs

    def convert(self, row: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        from rlgym_tools.rocket_league.misc.serialize import deserialize_replay_frame
        return self.convert_frame(deserialize_replay_frame(row))
