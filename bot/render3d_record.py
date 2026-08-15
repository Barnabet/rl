"""Record episodes to a state file for local 3D playback in RLViser.

    python render3d_record.py cpp:/workspace/cpp/data/checkpoints/stageb/<ts> [-n 2]

Writes data/renders/<name>-3d.json.gz — download it plus render3d_play.py
to a machine with a display and follow the instructions in that script.
"""
import argparse
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rlgym.api import RLGym
from rlgym.rocket_league.common_values import BLUE_TEAM
from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence
from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import BallPredictionProvider

from botlib.actions import TrackedLookupAction
from botlib.eval import Policy, _DualObs, _ZeroReward, PRED_LIMIT_SECONDS, PRED_STEP_SECONDS
from render import load


def snap_phys(p):
    return {"pos": list(map(float, p.position)),
            "vel": list(map(float, p.linear_velocity)),
            "ang_vel": list(map(float, p.angular_velocity)),
            # row-major 3x3; player transposes like rlgym's RLViserRenderer
            "rot": [float(x) for x in p.rotation_mtx.flatten()]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("-n", type=int, default=1)
    p.add_argument("--timeout", type=float, default=45.0)
    args = p.parse_args()
    policy = load(args.checkpoint)
    engine = RocketSimEngine()
    episodes = []
    for ep in range(args.n):
        env = RLGym(
            state_mutator=MutatorSequence(FixedTeamSizeMutator(1, 1), KickoffMutator()),
            obs_builder=_DualObs(policy.obs_builder, policy.obs_builder),
            action_parser=TrackedLookupAction(),
            reward_fn=_ZeroReward(),
            termination_cond=GoalCondition(),
            truncation_cond=AnyCondition(
                TimeoutCondition(timeout_seconds=args.timeout),
                NoTouchTimeoutCondition(timeout_seconds=30.0),
            ),
            shared_info_provider=BallPredictionProvider(PRED_LIMIT_SECONDS, PRED_STEP_SECONDS),
            transition_engine=engine,
        )
        obs = env.reset()
        frames = []
        result = "timeout"
        while True:
            actions = {a: policy.act(obs[a]) for a in obs}
            obs, _, term, trunc = env.step(actions)
            s = env.state
            frames.append({
                "ball": snap_phys(s.ball),
                "pads": [float(t) for t in s.boost_pad_timers],
                "cars": [{
                    "team": int(c.team_num),
                    "hitbox": int(c.hitbox_type),
                    "boost": float(c.boost_amount),
                    "on_ground": bool(c.on_ground),
                    "phys": snap_phys(c.physics),
                } for c in s.cars.values()],
            })
            if any(term.values()):
                result = "goal_" + ("blue" if s.scoring_team == BLUE_TEAM else "orange")
                break
            if any(trunc.values()):
                break
        env.close()
        episodes.append({"result": result, "frames": frames})
        print(f"episode {ep + 1}: {len(frames)} frames, {result}")
    os.makedirs("data/renders", exist_ok=True)
    safe = policy.name.replace("/", "_")
    out = f"data/renders/{safe}-3d.json.gz"
    with gzip.open(out, "wt") as f:
        json.dump({"tick_rate": 15.0, "episodes": episodes}, f)
    print(f"wrote {out} ({os.path.getsize(out) // 1024} KB)")


if __name__ == "__main__":
    main()
