"""Environment factory: RLGym 2.0 + RocketSim per STRATEGY.md R0.

v2 env (default): multi-mode training (1v1/2v2/3v3 mixed per episode) with
upgraded obs (relative frames, previous action, ball prediction) and zero-sum
team-spirit reward distribution. The v1 env (fixed 1v1, DefaultObs) is kept for
loading/evaluating early-run checkpoints.

Reward phases (plan §4.5): "early" = get to the ball; "mid" = strength-scaled
touches, ball-to-goal velocity, boost economy, goals with aggression bias.
State resets (plan §4.6 + R0): ~70% replay states split across modes,
~15% kickoffs, ~15% randomized exploration states.
"""
import os

from rlgym.api import RLGym
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.done_conditions import (
    AnyCondition,
    GoalCondition,
    NoTouchTimeoutCondition,
    TimeoutCondition,
)
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.reward_functions import TouchReward
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import (
    FixedTeamSizeMutator,
    KickoffMutator,
    MutatorSequence,
)
from rlgym_ppo.util import RLGymV2GymWrapper
from rlgym_tools.rocket_league.reward_functions.advanced_touch_reward import AdvancedTouchReward
from rlgym_tools.rocket_league.reward_functions.boost_change_reward import BoostChangeReward
from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import BallPredictionProvider
from rlgym_tools.rocket_league.state_mutators.random_physics_mutator import RandomPhysicsMutator
from rlgym_tools.rocket_league.state_mutators.replay_mutator import ReplayMutator
from rlgym_tools.rocket_league.state_mutators.variable_team_size_mutator import VariableTeamSizeMutator
from rlgym_tools.rocket_league.state_mutators.weighted_sample_mutator import WeightedSampleMutator

from botlib.actions import TICK_SKIP, TrackedLookupAction
from botlib.obs import PRED_LIMIT_SECONDS, PRED_STEP_SECONDS, V2Obs
from botlib.rewards import (
    FaceBallReward,
    SafeDistributeRewardsWrapper,
    GoalEventReward,
    InAirReward,
    LoggedCombinedReward,
    SpeedTowardBallReward,
    VelocityBallToGoalReward,
)

REPLAY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "replays", "state-mutators",
)
# Mode mix: mostly 1v1 for skill density early, 2v2 is the championship format,
# 3v3 for generality (2024 random-modes rules).
MODE_WEIGHTS = {(1, 1): 0.50, (2, 2): 0.35, (3, 3): 0.15}
ZERO_PADDING = 3


def replay_file(size: int) -> str:
    return os.path.join(REPLAY_DIR, f"replay_frames_{size}v{size}.npy")


def build_reward_fn(phase: str) -> LoggedCombinedReward:
    """Individual shaping stays per-agent; event rewards (goals) are distributed
    zero-sum with team spirit so 2s/3s credit assignment works (OpenAI-Five style)."""
    # Blend credit within the team only — GoalEventReward already handles the
    # opponent side, and a zero-sum pass would erase the aggression-bias asymmetry.
    team_goal = SafeDistributeRewardsWrapper(GoalEventReward(), selflessness=0.6)
    if phase == "early":
        return LoggedCombinedReward(
            (TouchReward(), 5.0),
            (SpeedTowardBallReward(), 0.05),
            (FaceBallReward(), 0.01),
            (InAirReward(), 0.0075),
            (team_goal, 10.0),
        )
    if phase == "mid":
        aggressive_goal = SafeDistributeRewardsWrapper(
            GoalEventReward(aggression_bias=0.2), selflessness=0.6
        )
        return LoggedCombinedReward(
            (AdvancedTouchReward(touch_reward=0.5, acceleration_reward=1.0), 2.0),
            (SpeedTowardBallReward(), 0.025),
            (InAirReward(), 0.005),
            (VelocityBallToGoalReward(), 0.1),
            (BoostChangeReward(gain_weight=1.0, lose_weight=0.35), 0.5),
            (aggressive_goal, 10.0),
        )
    if phase == "stageb":
        # Mirror of the Stage-B (GigaLearnCPP) reward config — goal-dominant
        # economics after the touch-hacking incident. Used by the eval probe to
        # measure reward composition; C++ training is the source of truth.
        aggressive_goal = SafeDistributeRewardsWrapper(
            GoalEventReward(aggression_bias=0.2), selflessness=0.6
        )
        return LoggedCombinedReward(
            (AdvancedTouchReward(touch_reward=0.5, acceleration_reward=1.0), 0.3),
            (SpeedTowardBallReward(), 0.04),
            (InAirReward(), 0.0015),
            (VelocityBallToGoalReward(), 0.25),
            (BoostChangeReward(gain_weight=1.0, lose_weight=0.35), 0.02),
            (aggressive_goal, 30.0),
        )
    raise ValueError(f"Unknown phase: {phase}")


def build_state_mutator():
    fresh_modes = VariableTeamSizeMutator(MODE_WEIGHTS)
    mix = [
        (MutatorSequence(fresh_modes, KickoffMutator()), 0.15),
        (MutatorSequence(fresh_modes, RandomPhysicsMutator()), 0.15),
    ]
    for size, weight in ((1, 0.35), (2, 0.25), (3, 0.10)):
        path = replay_file(size)
        if os.path.exists(path):
            mix.append((ReplayMutator(path), weight))
    mutators, weights = zip(*mix)
    return WeightedSampleMutator(mutators, weights)


def build_rlgym_env(phase: str = None):
    phase = phase or os.environ.get("BOT_PHASE", "early")
    # Engine first: its constructor points RocketSim at rlgym's bundled collision
    # meshes, which BallPredictionProvider needs already initialized.
    engine = RocketSimEngine()
    return RLGym(
        state_mutator=build_state_mutator(),
        obs_builder=V2Obs(zero_padding=ZERO_PADDING),
        action_parser=TrackedLookupAction(),
        reward_fn=build_reward_fn(phase),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            TimeoutCondition(timeout_seconds=300.0),
            NoTouchTimeoutCondition(timeout_seconds=30.0),
        ),
        shared_info_provider=BallPredictionProvider(PRED_LIMIT_SECONDS, PRED_STEP_SECONDS),
        transition_engine=engine,
    )


def build_env():
    """Entry point handed to rlgym-ppo workers."""
    return RLGymV2GymWrapper(build_rlgym_env())


# --- v1 config (fixed 1v1, DefaultObs zero_padding=1, obs size 92) ------------
# Kept so the eval harness can run checkpoints from the first `early` run.

def build_v1_rlgym_env():
    return RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1), KickoffMutator()
        ),
        obs_builder=DefaultObs(zero_padding=1),
        action_parser=RepeatAction(LookupTableAction(), repeats=TICK_SKIP),
        reward_fn=LoggedCombinedReward((TouchReward(), 1.0)),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            TimeoutCondition(timeout_seconds=300.0),
            NoTouchTimeoutCondition(timeout_seconds=30.0),
        ),
        transition_engine=RocketSimEngine(),
    )
