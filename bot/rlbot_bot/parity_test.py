#!/usr/bin/env python3
"""Pod-side parity test (RLBOT_PLAN.md section 5, step 6).

Run from anywhere: python /workspace/bot/rlbot_bot/parity_test.py

Checks, all required to pass:
  1. Vendored 90-action lookup table is bit-identical to rlgym's.
  2. Vendored pure-numpy V2Obs produces BIT-IDENTICAL obs to the rlgym-based
     botlib V2Obs on real GameStates sampled from random-action rollouts in
     1v1 / 2v2 / 3v3 (same states, same shared_info: prev actions + ball
     prediction).
  3. The exported model (stageb_bot/model + stageb_bot/policy.py) produces
     IDENTICAL logits to the POLICY.lt rebuild used by Policy.from_cpp_dir,
     on those same real obs; argmax actions also match Policy.from_cpp_dir
     end-to-end, and normalization constants match obs_stats.json.

Read-only with respect to training state: only reads the checkpoint dir and
obs_stats.json."""
import os
import sys

import numpy as np
import torch

BOT_ROOT = "/workspace/bot"
RLBOT_DIR = os.path.join(BOT_ROOT, "rlbot_bot")
PKG_DIR = os.path.join(RLBOT_DIR, "stageb_bot")
CKPT_DIR = "/workspace/cpp/data/checkpoints/stageb/120006980"

sys.path.insert(0, BOT_ROOT)   # botlib
sys.path.insert(0, RLBOT_DIR)  # export_policy
sys.path.insert(0, PKG_DIR)    # policy, vendored (bot.py-style imports)

from rlgym.api import RLGym
from rlgym.rocket_league.action_parsers import LookupTableAction
from rlgym.rocket_league.done_conditions import (
    AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition,
)
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import (
    FixedTeamSizeMutator, KickoffMutator, MutatorSequence,
)
from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import (
    BallPredictionProvider,
)

from botlib.actions import TrackedLookupAction
from botlib.eval import Policy, _ZeroReward
from botlib.obs import PRED_LIMIT_SECONDS, PRED_STEP_SECONDS, V2Obs as RefV2Obs

from export_policy import build_module_from_lt
from policy import StageBPolicy
from vendored.lookup_table import make_lookup_table as vendored_make_lookup_table
from vendored.v2_obs import V2Obs as VendoredV2Obs

RNG = np.random.default_rng(31)


def test_lookup_table():
    ref = LookupTableAction.make_lookup_table()
    vend = vendored_make_lookup_table()
    assert ref.shape == vend.shape == (90, 8), (ref.shape, vend.shape)
    assert np.array_equal(ref, vend), "lookup tables differ"
    print(f"[1] lookup table: bit-identical ({ref.shape[0]} actions x {ref.shape[1]} dims)")


def rollout_env(team_size: int):
    engine = RocketSimEngine()
    return RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=team_size, orange_size=team_size),
            KickoffMutator(),
        ),
        obs_builder=RefV2Obs(zero_padding=3),
        action_parser=TrackedLookupAction(),
        reward_fn=_ZeroReward(),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            TimeoutCondition(timeout_seconds=60.0),
            NoTouchTimeoutCondition(timeout_seconds=30.0),
        ),
        shared_info_provider=BallPredictionProvider(PRED_LIMIT_SECONDS, PRED_STEP_SECONDS),
        transition_engine=engine,
    )


def test_obs_parity(steps_per_mode=120):
    """Both builders are stateless; feed them the same GameState + shared_info
    and require bit-identical output. Also collect obs for the logits test."""
    ref_builder = RefV2Obs(zero_padding=3)
    vend_builder = VendoredV2Obs(zero_padding=3)
    collected = []
    n_compared = 0
    max_diff = 0.0
    for team_size in (1, 2, 3):
        env = rollout_env(team_size)
        env_obs = env.reset()
        for step in range(steps_per_mode):
            agents = list(env.agents)
            ref = ref_builder.build_obs(agents, env.state, env.shared_info)
            vend = vend_builder.build_obs(agents, env.state, env.shared_info)
            for agent in agents:
                assert ref[agent].shape == vend[agent].shape == (210,), \
                    (team_size, ref[agent].shape, vend[agent].shape)
                assert ref[agent].dtype == vend[agent].dtype, \
                    (ref[agent].dtype, vend[agent].dtype)
                diff = float(np.max(np.abs(ref[agent] - vend[agent]))) \
                    if not np.array_equal(ref[agent], vend[agent]) else 0.0
                max_diff = max(max_diff, diff)
                assert np.array_equal(ref[agent], vend[agent]), \
                    f"obs mismatch (team_size={team_size}, step={step}, " \
                    f"agent={agent}, max abs diff={diff})"
                n_compared += 1
            # Sanity: the env's own returned obs (same builder class) agrees
            # for the post-step states we recompute on.
            if step > 0:
                for agent in agents:
                    assert np.array_equal(env_obs[agent], ref[agent]), \
                        "env-returned obs != recomputed reference obs"
            collected.extend(np.asarray(ref[a], dtype=np.float32) for a in agents)
            actions = {a: np.array([RNG.integers(90)]) for a in agents}
            env_obs, _, term, trunc = env.step(actions)
            if any(term.values()) or any(trunc.values()):
                env_obs = env.reset()
        env.close()
    print(f"[2] obs parity: {n_compared} obs bit-identical across 1v1/2v2/3v3 "
          f"(max abs diff = {max_diff})")
    return collected


def test_policy_parity(real_obs):
    # Reference: the exact rebuild Policy.from_cpp_dir performs on POLICY.lt.
    ref_module, hidden, obs_size, n_actions = build_module_from_lt(CKPT_DIR)
    exported = StageBPolicy(os.path.join(PKG_DIR, "model"))
    assert (obs_size, n_actions) == (exported.obs_size, exported.n_actions)
    assert hidden == list(exported.meta["hidden_layer_sizes"])

    # Normalization constants must equal obs_stats.json (via from_cpp_dir).
    ref_policy = Policy.from_cpp_dir(CKPT_DIR, argmax=True)
    assert exported.mean0 == ref_policy.obs_mean, (exported.mean0, ref_policy.obs_mean)
    assert exported.std0 == ref_policy.obs_std, (exported.std0, ref_policy.obs_std)

    obs_batch = list(real_obs)
    # Add random obs covering the clip range for extra coverage.
    obs_batch += [RNG.normal(0.2, 3.0, size=210).astype(np.float32) for _ in range(200)]

    max_logit_diff = 0.0
    n_argmax_match = 0
    for obs in obs_batch:
        x = np.clip((obs - ref_policy.obs_mean) / ref_policy.obs_std, -5, 5)
        with torch.no_grad():
            ref_logits = ref_module(
                torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0)
        exp_logits = exported.logits(obs)
        diff = float(torch.max(torch.abs(ref_logits - exp_logits)))
        max_logit_diff = max(max_logit_diff, diff)
        assert torch.equal(ref_logits, exp_logits), f"logits differ: max abs diff={diff}"
        # End-to-end vs Policy.from_cpp_dir's own act() (argmax mode).
        ref_action = int(ref_policy.act(obs)[0])
        exp_action = exported.act(obs, deterministic=True)
        assert ref_action == exp_action, (ref_action, exp_action)
        n_argmax_match += 1
    print(f"[3] policy parity: {len(obs_batch)} obs "
          f"({len(real_obs)} real + {len(obs_batch) - len(real_obs)} random), "
          f"logits bit-identical (max abs diff = {max_logit_diff}), "
          f"argmax actions match from_cpp_dir on all {n_argmax_match}")


def main():
    print(f"checkpoint: {CKPT_DIR}")
    test_lookup_table()
    real_obs = test_obs_parity()
    # Cap the number of real obs fed to the network to keep runtime sane.
    idx = RNG.choice(len(real_obs), size=min(300, len(real_obs)), replace=False)
    test_policy_parity([real_obs[i] for i in idx])
    print("ALL PARITY TESTS PASSED")


if __name__ == "__main__":
    main()
