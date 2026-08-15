"""Action parsing: 90-action lookup table at tick skip 8, with previous-action
tracking so the obs builder can include what each agent last did (Ripple-style
partial-observability fix at 15 Hz)."""
from typing import Any, Dict

import numpy as np
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction

TICK_SKIP = 8


class TrackedLookupAction(RepeatAction):
    """RepeatAction(LookupTableAction) that publishes each agent's parsed 8-dim
    controls to shared_info["prev_actions"] before the engine consumes them."""

    def __init__(self):
        super().__init__(LookupTableAction(), repeats=TICK_SKIP)

    def reset(self, agents, initial_state, shared_info: Dict[str, Any]) -> None:
        super().reset(agents, initial_state, shared_info)
        shared_info["prev_actions"] = {agent: np.zeros(8, dtype=np.float32) for agent in agents}

    def parse_actions(self, actions, state, shared_info: Dict[str, Any]):
        parsed = super().parse_actions(actions, state, shared_info)
        prev = shared_info.setdefault("prev_actions", {})
        for agent, controls in parsed.items():
            # controls is (repeats, 8); every row is identical for RepeatAction
            prev[agent] = np.asarray(controls[0], dtype=np.float32)
        return parsed
