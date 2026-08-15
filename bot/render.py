"""Render a bot episode to MP4 (top-down 2D) for eyeballing behavior.

    python render.py cpp:/workspace/cpp/data/checkpoints/stageb/<ts>   # C++ ckpt
    python render.py data/checkpoints/<run>/<ts>                       # python ckpt
    python render.py random                                            # anchor

Plays 1v1 self-play from kickoff (both cars driven by the same policy,
sampled actions), writes data/renders/<name>-<episode>.mp4.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrow, Rectangle

from rlgym.api import RLGym
from rlgym.rocket_league.common_values import BLUE_TEAM
from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence
from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import BallPredictionProvider

from botlib.actions import TrackedLookupAction
from botlib.eval import Policy, _DualObs, _ZeroReward, PRED_LIMIT_SECONDS, PRED_STEP_SECONDS


def load(spec: str, argmax: bool = False) -> Policy:
    if spec == "random":
        return Policy.random_anchor()
    if spec == "nexto":
        from botlib.nexto import NextoPolicy
        return NextoPolicy()
    if spec.startswith("cpp:"):
        return Policy.from_cpp_dir(spec[4:], os.path.basename(spec[4:].rstrip("/")),
                                   argmax=argmax)
    return Policy.from_checkpoint(spec, os.path.basename(spec.rstrip("/")))  # py-era: sampled only


def record_episode(policy: Policy, timeout: float, team_size: int = 1):
    engine = RocketSimEngine()
    env = RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(team_size, team_size), KickoffMutator()),
        obs_builder=_DualObs(policy.obs_builder, policy.obs_builder),
        action_parser=TrackedLookupAction(),
        reward_fn=_ZeroReward(),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            TimeoutCondition(timeout_seconds=timeout),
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
            "ball": s.ball.position.copy(),
            "cars": [
                (c.physics.position.copy(), c.physics.forward.copy(),
                 c.team_num, float(c.boost_amount), not c.on_ground)
                for c in s.cars.values()
            ],
        })
        if any(term.values()):
            result = "GOAL for " + ("BLUE" if s.scoring_team == BLUE_TEAM else "ORANGE")
            break
        if any(trunc.values()):
            break
    env.close()
    return frames, result


def render(frames, result, out_path):
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.set_xlim(-4396, 4396)
    ax.set_ylim(-5720, 5720)
    ax.set_aspect("equal")
    ax.set_facecolor("#1a4a1a")
    ax.add_patch(Rectangle((-4096, -5120), 8192, 10240, fill=False, ec="white", lw=1))
    ax.add_patch(Rectangle((-893, -6013), 1786, 893, fill=False, ec="#6699ff", lw=2))
    ax.add_patch(Rectangle((-893, 5120), 1786, 893, fill=False, ec="#ff9944", lw=2))
    ax.plot([-4096, 4096], [0, 0], color="white", lw=0.5)
    title = ax.set_title("")
    ball = Circle((0, 0), 93, color="#eeeeee")
    ax.add_patch(ball)
    car_artists = []

    def update(i):
        nonlocal car_artists
        f = frames[i]
        ball.center = (f["ball"][0], f["ball"][1])
        for a in car_artists:
            a.remove()
        car_artists = []
        for pos, fwd, team, boost, in_air in f["cars"]:
            color = "#3366ff" if team == BLUE_TEAM else "#ff7722"
            arr = FancyArrow(pos[0], pos[1], fwd[0] * 300, fwd[1] * 300,
                             width=110, head_width=260, head_length=180,
                             color=color, alpha=0.5 if in_air else 1.0)
            ax.add_patch(arr)
            car_artists.append(arr)
            txt = ax.text(pos[0], pos[1] - 320, f"{int(boost)}", color="yellow",
                          fontsize=6, ha="center")
            car_artists.append(txt)
        title.set_text(f"t={i/15:.1f}s  {result if i == len(frames)-1 else ''}")
        return [ball, title, *car_artists]

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / 15)
    anim.save(out_path, writer=animation.FFMpegWriter(fps=15, bitrate=1500))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("-n", type=int, default=1, help="episodes to render")
    p.add_argument("--timeout", type=float, default=45.0)
    p.add_argument("--teams", type=int, default=1, choices=(1, 2, 3), help="cars per team")
    args = p.parse_args()
    policy = load(args.checkpoint)
    os.makedirs("data/renders", exist_ok=True)
    safe = policy.name.replace("/", "_")
    for ep in range(args.n):
        frames, result = record_episode(policy, args.timeout, team_size=args.teams)
        tag = f"-{args.teams}v{args.teams}" if args.teams > 1 else ""
        out = f"data/renders/{safe}-ep{ep + 1}{tag}.mp4"
        render(frames, result, out)
        print(f"{out}  ({len(frames)} frames, {len(frames)/15:.1f}s, {result})")


if __name__ == "__main__":
    main()
