"""Nexto as a fixed eval opponent inside our rlgym 2.0 harness.

Bridges our rlgym 2.0 GameState to the encoded-state row Nexto's batched obs
builder consumes (rlgym v1 layout), and wraps the torch.jit Nexto model behind
our Policy interface (obs_builder + act(obs) -> [action_idx]).

Verified equivalences (see botlib/nexto/README.md):
- rlgym 2.0 BOOST_LOCATIONS / RocketSim pad order == Nexto's v1 pad order.
- rlgym 2.0 quaternion convention (math.rotation_to_quaternion) is
  byte-identical to the v1 convention Nexto's _quats_to_rot_mtx expects,
  so car.physics.quaternion passes straight through.
- Our TrackedLookupAction table == Nexto's lookup table row-for-row
  (asserted at load; NextoPolicy hard-fails on any mismatch).
"""
import os
from typing import Any, Dict, List

import numpy as np
import torch

from botlib.actions import TrackedLookupAction
from botlib.nexto.nexto_obs import (
    BALL_STATE_LENGTH, PLAYER_INFO_LENGTH, NextoObsBuilder, make_lookup_table,
)

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nexto-model.pt")
_N_PADS = 34


def _encode_v2_state(state) -> np.ndarray:
    """Build the rlgym-v1-style encoded state row (shape (1, width)) that
    NextoObsBuilder.batched_build_obs expects, from a rlgym 2.0 GameState.

    Layout: [0, blue_score, orange_score] + 34 pad-active flags + ball(9) +
    inverted ball(9) + per player 38 values. Only the fields batched_build_obs
    actually reads are populated with real data; the rest (scores, car_id,
    inverted car data, ball_touched) are zeros because the builder never
    touches them.
    """
    row = [0.0, 0.0, 0.0]
    # v1 boost_pads = 1.0 while a pad is active; v2 exposes cooldown timers
    # (0 == active). Pad ordering matches v1 (verified vs RocketSim arena).
    row += (np.asarray(state.boost_pad_timers) == 0).astype(np.float64).tolist()
    for ball in (state.ball, state.inverted_ball):
        row += ball.position.tolist()
        row += ball.linear_velocity.tolist()
        row += ball.angular_velocity.tolist()
    for agent_id, car in state.cars.items():
        phys = car.physics
        row += [0.0, float(car.team_num)]           # car_id (unused), team
        row += phys.position.tolist()
        row += phys.quaternion.tolist()             # same convention as v1
        row += phys.linear_velocity.tolist()
        row += phys.angular_velocity.tolist()
        row += [0.0] * 13                           # inverted car data (unused)
        row += [0.0] * 5                            # match stats (unused)
        row += [
            float(car.is_demoed),
            float(car.on_ground),
            0.0,                                    # ball_touched (unused)
            float(car.has_flip),
            float(car.boost_amount) / 100.0,        # v2 is 0-100, v1 was 0-1
        ]
    encoded = np.asarray(row, dtype=np.float64)[None, :]
    expected = 3 + _N_PADS + 2 * (BALL_STATE_LENGTH // 2) + len(state.cars) * PLAYER_INFO_LENGTH
    assert encoded.shape[1] == expected, (encoded.shape, expected)
    return encoded


class NextoV2Obs:
    """rlgym 2.0 ObsBuilder interface producing Nexto's (q, kv, m) obs tuples.

    Previous actions come from shared_info["prev_actions"] (published by our
    TrackedLookupAction), matching how the RLBot Nexto feeds its last 8-dim
    controls back into the obs.
    """

    def __init__(self):
        self._builder = NextoObsBuilder()

    def get_obs_space(self, agent):
        return "real", -1

    def reset(self, agents: List, initial_state, shared_info: Dict[str, Any]) -> None:
        pass

    def build_obs(self, agents: List, state, shared_info: Dict[str, Any]):
        agent_ids = list(state.cars.keys())  # encoding order == dict order
        encoded = _encode_v2_state(state)
        all_obs = self._builder.batched_build_obs(encoded)
        prev_actions = shared_info.get("prev_actions", {})
        obs = {}
        for agent in agents:
            i = agent_ids.index(agent)
            prev = prev_actions.get(agent, np.zeros(8, dtype=np.float32))
            self._builder.add_actions(all_obs, np.asarray(prev, dtype=np.float64), i)
            obs[agent] = all_obs[i]
        return obs


class NextoPolicy:
    """Nexto behind our eval Policy interface (name / obs_builder / act)."""

    def __init__(self, name: str = "nexto", beta: float = 1.0, model_path: str = _MODEL_PATH):
        self.name = name
        self.beta = beta  # 1 = argmax (RLBot default), 0<beta<1 = sampling
        self.obs_builder = NextoV2Obs()
        self.net = None  # unused; play_match only calls act()
        with open(model_path, "rb") as f:
            self.actor = torch.jit.load(f)
        self.actor.eval()
        torch.set_num_threads(1)
        self._action_map = self._build_action_map()

    @staticmethod
    def _build_action_map() -> np.ndarray:
        """Map Nexto action indices -> our TrackedLookupAction indices by
        exact row match over (throttle, steer, pitch, yaw, roll, jump, boost,
        handbrake). Hard-fails if any Nexto row has no unique counterpart."""
        nexto_table = make_lookup_table()
        ours = TrackedLookupAction().parser._lookup_table  # RepeatAction wraps LookupTableAction
        mapping = np.full(len(nexto_table), -1, dtype=np.int64)
        for i, nexto_row in enumerate(nexto_table):
            matches = np.where((ours == nexto_row).all(axis=1))[0]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Nexto action row {i} {nexto_row.tolist()} has {len(matches)} matches "
                    f"in our lookup table — action spaces have diverged, refusing to map."
                )
            mapping[i] = matches[0]
        return mapping

    def act(self, obs) -> np.ndarray:
        q, kv, m = obs
        state = tuple(torch.from_numpy(np.asarray(s)).float() for s in (q, kv, m))
        with torch.no_grad():
            out, _weights = self.actor(state)
        logits = out.squeeze()
        if self.beta >= 1:
            nexto_idx = int(torch.argmax(logits))
        else:
            import math
            scaled = logits * math.log((self.beta + 1) / (1 - self.beta), 3) if self.beta > 0 \
                else torch.zeros_like(logits)
            nexto_idx = int(torch.distributions.Categorical(logits=scaled).sample())
        return np.array([self._action_map[nexto_idx]])
