"""Phase-1 reward stack.

Small composable rewards per the project plan (§4.5), combined by
LoggedCombinedReward which tracks per-component means so the metrics logger
can send per-component curves to wandb. Continuous shaping rewards are
normalized to roughly [-1, 1] per step.
"""
from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import (
    BACK_WALL_Y,
    BALL_MAX_SPEED,
    BLUE_TEAM,
    CAR_MAX_SPEED,
)
from rlgym.rocket_league.reward_functions import CombinedReward

# Worker-process-local accumulator read by BotMetricsLogger (same process).
_TRACKER = {"names": [], "sums": None, "abs_sums": None, "count": 0,
            "shots": 0.0, "saves": 0.0, "event_count": 0}

# Goal mouth (uu), shrunk by ball radius; prediction points within 3 s horizon.
_GOAL_Y = 5120.0 - 92.0
_GOAL_HALF_WIDTH = 893.0 - 92.0
_GOAL_HEIGHT = 642.0 - 92.0
_BOUND_HORIZON_POINTS = 6


def _ball_goal_bound(prediction) -> int:
    """+1 if the predicted ball enters the orange-side goal (blue scores),
    -1 for the blue-side goal, 0 if not on target within the horizon."""
    for p in prediction[:_BOUND_HORIZON_POINTS]:
        x, y, z = p.position
        if abs(x) < _GOAL_HALF_WIDTH and z < _GOAL_HEIGHT:
            if y > _GOAL_Y:
                return 1
            if y < -_GOAL_Y:
                return -1
    return 0


class _ShotSaveTracker:
    """Shots = touch that puts the ball on target at the opponent goal.
    Saves = touch that takes an on-target ball off target at own goal.
    Self-play-stationary goal rates hide progress; shots/saves climb with skill."""

    def __init__(self):
        self.prev_bound = 0

    def reset(self):
        self.prev_bound = 0

    def update(self, state, shared_info) -> None:
        prediction = shared_info.get("ball_prediction") or []
        bound = _ball_goal_bound(prediction) if prediction else 0
        for agent, car in state.cars.items():
            if car.ball_touches <= 0:
                continue
            attack_dir = 1 if car.team_num == BLUE_TEAM else -1
            if bound == attack_dir and self.prev_bound != attack_dir:
                _TRACKER["shots"] += 1.0
            if self.prev_bound == -attack_dir and bound != -attack_dir:
                _TRACKER["saves"] += 1.0
        if state.goal_scored:
            bound = 0
        self.prev_bound = bound
        _TRACKER["event_count"] += 1


def pop_shot_save_rates() -> np.ndarray:
    n = max(_TRACKER["event_count"], 1)
    out = np.array([_TRACKER["shots"] / n, _TRACKER["saves"] / n], dtype=np.float32)
    _TRACKER["shots"] = 0.0
    _TRACKER["saves"] = 0.0
    _TRACKER["event_count"] = 0
    return out


def tracked_component_names() -> List[str]:
    return list(_TRACKER["names"])


def pop_component_means() -> np.ndarray:
    """Returns [signed means..., magnitude means...] per component.

    Signed cross-agent means are identically zero for zero-sum components
    (goals!), so the magnitude row is what shows their activity.
    """
    n = len(_TRACKER["names"])
    if _TRACKER["count"] == 0:
        return np.zeros(2 * n, dtype=np.float32)
    means = _TRACKER["sums"] / _TRACKER["count"]
    abs_means = _TRACKER["abs_sums"] / _TRACKER["count"]
    _TRACKER["sums"][:] = 0.0
    _TRACKER["abs_sums"][:] = 0.0
    _TRACKER["count"] = 0
    return np.concatenate([means, abs_means]).astype(np.float32)


class LoggedCombinedReward(CombinedReward):
    """CombinedReward that accumulates weighted per-component means."""

    def __init__(self, *rewards_and_weights):
        super().__init__(*rewards_and_weights)
        # Name wrappers after what they wrap (e.g. DistributeRewardsWrapper(GoalEventReward)).
        self.component_names = [
            type(inner).__name__ + "_team" if (inner := getattr(fn, "reward_fn", None)) is not None
            else type(fn).__name__
            for fn in self.reward_fns
        ]
        _TRACKER["names"] = self.component_names
        _TRACKER["sums"] = np.zeros(len(self.reward_fns), dtype=np.float64)
        _TRACKER["abs_sums"] = np.zeros(len(self.reward_fns), dtype=np.float64)
        _TRACKER["count"] = 0
        self._shot_save = _ShotSaveTracker()

    def reset(self, agents, initial_state, shared_info):
        super().reset(agents, initial_state, shared_info)
        self._shot_save.reset()

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        self._shot_save.update(state, shared_info)
        combined = {agent: 0.0 for agent in agents}
        for i, (reward_fn, weight) in enumerate(zip(self.reward_fns, self.weights)):
            rewards = reward_fn.get_rewards(agents, state, is_terminated, is_truncated, shared_info)
            for agent, reward in rewards.items():
                combined[agent] += reward * weight
            if agents:
                values = list(rewards.values())
                _TRACKER["sums"][i] += weight * sum(values) / len(values)
                _TRACKER["abs_sums"][i] += weight * sum(abs(v) for v in values) / len(values)
        _TRACKER["count"] += 1
        return combined


class SafeDistributeRewardsWrapper(RewardFunction[AgentID, GameState, float]):
    """Team-spirit blend of a wrapped reward, robust to empty teams.

    adjusted = selfishness * own + selflessness * mean(team) [- opp_coef * mean(opp)]
    Replay frames occasionally contain one-sided states (games with leavers);
    rlgym-tools' DistributeRewardsWrapper crashes on those (fmean of []).
    """

    def __init__(self, reward_fn: RewardFunction, selflessness: float = 0.6, opp_coef: float = 0.0):
        self.reward_fn = reward_fn
        self.selflessness = selflessness
        self.opp_coef = opp_coef

    def reset(self, agents, initial_state, shared_info):
        self.reward_fn.reset(agents, initial_state, shared_info)

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        base = self.reward_fn.get_rewards(agents, state, is_terminated, is_truncated, shared_info)
        team_sum = {}
        team_count = {}
        for agent, reward in base.items():
            team = state.cars[agent].team_num
            team_sum[team] = team_sum.get(team, 0.0) + reward
            team_count[team] = team_count.get(team, 0) + 1
        out = {}
        for agent, reward in base.items():
            team = state.cars[agent].team_num
            team_mean = team_sum[team] / team_count[team]
            adjusted = (1.0 - self.selflessness) * reward + self.selflessness * team_mean
            if self.opp_coef:
                opp_terms = [team_sum[t] / team_count[t] for t in team_sum if t != team]
                if opp_terms:
                    adjusted -= self.opp_coef * (sum(opp_terms) / len(opp_terms))
            out[agent] = adjusted
        return out


class SpeedTowardBallReward(RewardFunction[AgentID, GameState, float]):
    """Car velocity projected onto the direction to the ball, / CAR_MAX_SPEED."""

    def __init__(self, include_negative: bool = False):
        self.include_negative = include_negative

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            phys = state.cars[agent].physics
            to_ball = state.ball.position - phys.position
            dist = np.linalg.norm(to_ball)
            if dist < 1e-6:
                rewards[agent] = 0.0
                continue
            speed = float(np.dot(phys.linear_velocity, to_ball / dist)) / CAR_MAX_SPEED
            rewards[agent] = speed if self.include_negative else max(0.0, speed)
        return rewards


class FaceBallReward(RewardFunction[AgentID, GameState, float]):
    """Dot of car forward vector with direction to ball, in [-1, 1]."""

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            phys = state.cars[agent].physics
            to_ball = state.ball.position - phys.position
            dist = np.linalg.norm(to_ball)
            rewards[agent] = 0.0 if dist < 1e-6 else float(np.dot(phys.forward, to_ball / dist))
        return rewards


class InAirReward(RewardFunction[AgentID, GameState, float]):
    """1 while airborne — anti-jump-forgetting shaping."""

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        return {agent: 0.0 if state.cars[agent].on_ground else 1.0 for agent in agents}


class VelocityBallToGoalReward(RewardFunction[AgentID, GameState, float]):
    """Ball velocity projected toward the opponent goal, / BALL_MAX_SPEED."""

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        rewards = {}
        for agent in agents:
            goal_y = BACK_WALL_Y if state.cars[agent].team_num == BLUE_TEAM else -BACK_WALL_Y
            to_goal = np.array([0.0, goal_y, 93.0]) - state.ball.position
            dist = np.linalg.norm(to_goal)
            if dist < 1e-6:
                rewards[agent] = 0.0
                continue
            rewards[agent] = float(np.dot(state.ball.linear_velocity, to_goal / dist)) / BALL_MAX_SPEED
        return rewards


class GoalEventReward(RewardFunction[AgentID, GameState, float]):
    """+1 for scoring, -(1 - aggression_bias) for conceding.

    aggression_bias > 0 makes conceding cheaper than scoring is valuable,
    countering the passivity that 15 Hz defense otherwise induces (plan §4.5).
    """

    def __init__(self, aggression_bias: float = 0.0):
        self.aggression_bias = aggression_bias

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        if not state.goal_scored:
            return {agent: 0.0 for agent in agents}
        return {
            agent: 1.0 if state.scoring_team == state.cars[agent].team_num
            else -(1.0 - self.aggression_bias)
            for agent in agents
        }
