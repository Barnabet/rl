"""TrueSkill eval harness (STRATEGY.md R0).

Loads rlgym-ppo checkpoints (architecture inferred from the policy state dict),
plays headless 1v1 kickoff matches between policies — including policies trained
with different obs versions — and maintains a persistent TrueSkill ladder.
"""
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import trueskill
from rlgym.api import RLGym
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BLUE_TEAM, ORANGE_TEAM
from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence
from rlgym_ppo.ppo import DiscreteFF
from rlgym_tools.rocket_league.shared_info_providers.ball_prediction_provider import BallPredictionProvider

from botlib.actions import TrackedLookupAction
from botlib.obs import PRED_LIMIT_SECONDS, PRED_STEP_SECONDS, AttnObs, AttnObsV3, AttnObsV4, V2Obs


def _pred_provider_for(*obs_builders):
    """One shared BallPredictionProvider sized for these builders' sample grids.
    Mixed grids (AttnObsV4 vs earlier eras) cannot share a provider — those
    matches must run through the C++ EvalMatch binary instead."""
    grids = {
        getattr(type(b), "PRED_PROVIDER_ARGS", (PRED_LIMIT_SECONDS, PRED_STEP_SECONDS))
        for b in obs_builders
    }
    if len(grids) > 1:
        raise ValueError(
            f"obs builders need different ball-pred grids {sorted(grids)}; "
            "python play can't mix them — use the C++ EvalMatch binary")
    return BallPredictionProvider(*grids.pop())

RATINGS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "eval", "ratings.json"
)
N_ACTIONS = 90


class _AttnBlock(torch.nn.Module):
    """Pre-LN transformer block — parameter names match the C++ AttentionBlockImpl
    (ln1/attn/ln2/ff1/ff2) so state dicts load straight from SHARED_HEAD.lt."""

    def __init__(self, embed_dim: int, num_heads: int, ff_mult: int):
        super().__init__()
        self.ln1 = torch.nn.LayerNorm(embed_dim)
        self.attn = torch.nn.MultiheadAttention(embed_dim, num_heads)
        self.ln2 = torch.nn.LayerNorm(embed_dim)
        self.ff1 = torch.nn.Linear(embed_dim, embed_dim * ff_mult)
        self.ff2 = torch.nn.Linear(embed_dim * ff_mult, embed_dim)

    def forward(self, x, key_padding_mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        return x + self.ff2(torch.relu(self.ff1(self.ln2(x))))


class _AttnTrunk(torch.nn.Module):
    """Python mirror of the C++ AttentionNetImpl (GigaLearnCPP AttentionModel):
    entity encoder -> pre-LN blocks (key-padding mask from the exists flag, self
    token forced attendable) -> final LN -> self-token pooling + globals concat."""

    def __init__(self, arch: Dict[str, Any]):
        super().__init__()
        self.num_entities = int(arch["numEntities"])
        self.ent_feats = int(arch["entFeats"])
        self.num_globals = int(arch["numGlobals"])
        d = int(arch["embedDim"])
        self.encoder = torch.nn.Linear(self.ent_feats, d)
        self.blocks = torch.nn.ModuleList(
            _AttnBlock(d, int(arch["numHeads"]), int(arch["ffMult"]))
            for _ in range(int(arch["numLayers"]))
        )
        self.ln_final = torch.nn.LayerNorm(d)

    def forward(self, obs):  # [B, obsSize] -> [B, embedDim + numGlobals]
        n_ent_feats = self.num_entities * self.ent_feats
        entities = obs[:, :n_ent_feats].reshape(-1, self.num_entities, self.ent_feats)
        globals_tail = obs[:, n_ent_feats:]
        mask = entities[:, :, 0] < 0.5
        mask[:, 0] = False  # Self token always attendable (C++ parity)
        x = self.encoder(entities).transpose(0, 1)  # [NE, B, d], MHA is seq-first
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_final(x)
        return torch.cat([x[0], globals_tail], dim=1)


def _rebuild_mlp_from_lt(path: str) -> torch.nn.Sequential:
    """C++ torch::save'd Sequentials are parameter archives without a forward
    graph; rebuild the equivalent MLP (Linear/ReLU stack, no output activation)."""
    archive = torch.jit.load(path, map_location="cpu")
    params = dict(archive.named_parameters())
    idxs = sorted({int(k.split(".")[0]) for k in params})
    layers = []
    for pos, i in enumerate(idxs):
        w, b = params[f"{i}.weight"], params[f"{i}.bias"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data, lin.bias.data = w.data.clone(), b.data.clone()
        layers.append(lin)
        if pos < len(idxs) - 1:
            layers.append(torch.nn.ReLU())
    module = torch.nn.Sequential(*layers)
    module.eval()
    return module


def obs_builder_for_input_size(size: int):
    if size == 92:
        return DefaultObs(zero_padding=1)
    if size == 210:
        return V2Obs(zero_padding=3)
    raise ValueError(f"No obs builder registered for input size {size}")


class Policy:
    """A checkpoint (or the random anchor) plus the obs builder it was trained with."""

    def __init__(self, name: str, net: Optional[DiscreteFF], input_size: int,
                 obs_mean: Optional[np.ndarray] = None, obs_std: Optional[np.ndarray] = None):
        self.name = name
        self.net = net
        self.obs_builder = obs_builder_for_input_size(input_size)
        self.obs_mean = obs_mean
        self.obs_std = obs_std

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str, name: str = None) -> "Policy":
        state = torch.load(
            os.path.join(checkpoint_dir, "PPO_POLICY.pt"), map_location="cpu", weights_only=True
        )
        linear_weights = [v for k, v in state.items() if k.endswith(".weight")]
        input_size = linear_weights[0].shape[1]
        layer_sizes = [w.shape[0] for w in linear_weights[:-1]]
        n_actions = linear_weights[-1].shape[0]
        net = DiscreteFF(input_size, n_actions, layer_sizes, "cpu")
        net.load_state_dict(state)
        net.eval()

        # Replicate the learner's obs standardization (batched_agent_manager.py):
        # obs = (obs - mean) / std, std from Welford stats with zero-var dims -> 1.
        obs_mean = obs_std = None
        book_path = os.path.join(checkpoint_dir, "BOOK_KEEPING_VARS.json")
        if os.path.exists(book_path):
            with open(book_path) as f:
                stats = json.load(f).get("obs_running_stats")
            if stats and stats.get("count", 0) >= 2:
                # rlgym-ppo quirk: the manager standardizes with mean[0]/std[0] —
                # feature 0's SCALAR stats applied to every feature — then clips
                # to [-5, 5]. Replicate exactly (see batched_agent_manager.py).
                mean_vec = np.asarray(stats["mean"]).reshape(-1)
                var_vec = np.asarray(stats["var"]).reshape(-1) / (stats["count"] - 1)
                std_vec = np.sqrt(np.where(var_vec == 0, 1.0, var_vec))
                obs_mean = float(mean_vec[0])
                obs_std = float(std_vec[0])
        return cls(name or checkpoint_dir, net, input_size, obs_mean, obs_std)

    @classmethod
    def from_bc_dir(cls, bc_dir: str, name: str = None) -> "Policy":
        """Load a bc_train.py output dir (bc_policy.pt + obs_stats.npz)."""
        state = torch.load(os.path.join(bc_dir, "bc_policy.pt"), map_location="cpu", weights_only=True)
        linear_weights = [v for k, v in state.items() if k.endswith(".weight")]
        input_size = linear_weights[0].shape[1]
        layer_sizes = [w.shape[0] for w in linear_weights[:-1]]
        net = DiscreteFF(input_size, linear_weights[-1].shape[0], layer_sizes, "cpu")
        net.load_state_dict(state)
        net.eval()
        stats = np.load(os.path.join(bc_dir, "obs_stats.npz"))
        var = stats["var"] / max(int(stats["count"]) - 1, 1)
        std = np.sqrt(np.where(var == 0, 1.0, var))
        return cls(name or "bc-prior", net, input_size,
                   float(stats["mean"][0]), float(std[0]))

    @classmethod
    def random_anchor(cls) -> "Policy":
        return cls("random-anchor", None, 92)

    @classmethod
    def from_cpp_dir(cls, ckpt_dir: str, name: str = None, argmax: bool = False) -> "Policy":
        """Load a GigaLearnCPP checkpoint (POLICY.lt via torch.jit + the frozen
        obs constants the C++ obs builder bakes in from obs_stats.json).
        Stage-C checkpoints carry an arch.json marker ({"arch": "attn", ...}) and
        are rebuilt as entity-attention trunk + MLP head over raw AttnObs."""
        arch_path = os.path.join(ckpt_dir, "arch.json")
        if os.path.exists(arch_path):
            with open(arch_path) as f:
                arch = json.load(f)
            if arch.get("arch") == "attn":
                return cls._from_cpp_attn_dir(ckpt_dir, arch, name=name, argmax=argmax)
            raise ValueError(f"Unknown C++ arch marker {arch.get('arch')!r} in {arch_path}")

        policy = cls.__new__(cls)
        policy.name = name or ckpt_dir
        policy.net = None  # bypass DiscreteFF path; act() overridden below
        policy.obs_builder = obs_builder_for_input_size(210)
        stats_path = os.path.join(os.path.dirname(os.path.dirname(ckpt_dir.rstrip("/"))), "obs_stats.json")
        if not os.path.exists(stats_path):
            stats_path = "/workspace/cpp/data/obs_stats.json"
        with open(stats_path) as f:
            stats = json.load(f)
        policy.obs_mean = float(stats["mean0"])
        policy.obs_std = float(stats["std0"])
        module = _rebuild_mlp_from_lt(os.path.join(ckpt_dir, "POLICY.lt"))

        def act(obs: np.ndarray) -> np.ndarray:
            x = np.clip((obs - policy.obs_mean) / policy.obs_std, -5, 5)
            with torch.no_grad():
                out = module(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0)
            probs = torch.softmax(out, dim=-1)
            if argmax:
                return np.array([int(torch.argmax(probs))])
            return np.array([int(torch.multinomial(probs, 1))])

        policy.act = act
        return policy

    @classmethod
    def _from_cpp_attn_dir(cls, ckpt_dir: str, arch: Dict[str, Any], name: str = None,
                           argmax: bool = False) -> "Policy":
        """Stage-C: rebuild the C++ entity-attention net (SHARED_HEAD.lt trunk +
        POLICY.lt MLP head) and run the identical forward on raw AttnObs obs."""
        policy = cls.__new__(cls)
        policy.name = name or ckpt_dir
        policy.net = None
        # Obs version keyed off arch.json's obsSize (same rule as the C++
        # EvalMatch loader): 289 = AttnObs, 508 = AttnObsV3 (pad-perception era),
        # 520 = AttnObsV4 (audit-fix bundle era)
        obs_size = int(arch["obsSize"])
        if obs_size == AttnObs.OBS_SIZE:
            policy.obs_builder = AttnObs()
        elif obs_size == AttnObsV3.OBS_SIZE:
            policy.obs_builder = AttnObsV3()
        elif obs_size == AttnObsV4.OBS_SIZE:
            policy.obs_builder = AttnObsV4()
        else:
            raise ValueError(f"Unknown attn obsSize {obs_size} in {ckpt_dir}")
        policy.obs_size = obs_size
        policy.obs_mean = policy.obs_std = None  # No standardization in the attn era

        trunk = _AttnTrunk(arch)
        trunk_archive = torch.jit.load(os.path.join(ckpt_dir, "SHARED_HEAD.lt"), map_location="cpu")
        state_dict = {k: v.data.clone() for k, v in trunk_archive.named_parameters()}
        trunk.load_state_dict(state_dict)
        trunk.eval()
        head = _rebuild_mlp_from_lt(os.path.join(ckpt_dir, "POLICY.lt"))

        def probs_fn(obs_batch: np.ndarray) -> np.ndarray:
            x = torch.as_tensor(np.atleast_2d(obs_batch), dtype=torch.float32)
            with torch.no_grad():
                logits = head(trunk(x))
            return torch.softmax(logits, dim=-1).numpy()

        def act(obs: np.ndarray) -> np.ndarray:
            probs = torch.from_numpy(probs_fn(obs)).squeeze(0)
            if argmax:
                return np.array([int(torch.argmax(probs))])
            return np.array([int(torch.multinomial(probs, 1))])

        policy.probs = probs_fn  # Used by tools/attn_parity.py
        policy.act = act
        return policy

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.net is None:
            return np.array([np.random.randint(N_ACTIONS)])
        if self.obs_mean is not None:
            obs = np.clip((obs - self.obs_mean) / self.obs_std, -5, 5)
        with torch.no_grad():
            action, _ = self.net.get_action(obs)
        return np.asarray(action).reshape(1)


class _DualObs:
    """Routes obs building to each policy's own obs builder, by team."""

    def __init__(self, blue_builder, orange_builder):
        self.builders = {BLUE_TEAM: blue_builder, ORANGE_TEAM: orange_builder}

    def get_obs_space(self, agent):
        return "real", -1

    def reset(self, agents, initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        for builder in {id(b): b for b in self.builders.values()}.values():
            builder.reset(agents, initial_state, shared_info)

    def build_obs(self, agents: List, state: GameState, shared_info: Dict[str, Any]):
        obs = {}
        by_team = {}
        for agent in agents:
            by_team.setdefault(state.cars[agent].team_num, []).append(agent)
        for team, team_agents in by_team.items():
            team_obs = self.builders[team].build_obs(team_agents, state, shared_info)
            obs.update(team_obs)
        return obs


class _ZeroReward:
    def reset(self, agents, initial_state, shared_info):
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        return {agent: 0.0 for agent in agents}


def play_match(policy_a: Policy, policy_b: Policy, n_episodes: int = 20,
               episode_timeout: float = 90.0, verbose: bool = False, team_size: int = 1,
               collect_stats: bool = False):
    """Returns (a_wins, b_wins, draws) — plus a stats dict (episode step counts,
    env steps at 15Hz) when collect_stats. Sides alternate every episode.
    team_size=2 plays 2v2 (each policy controls every car on its team)."""
    engine = RocketSimEngine()
    results = [0, 0, 0]
    episode_steps = []
    for episode in range(n_episodes):
        blue, orange = (policy_a, policy_b) if episode % 2 == 0 else (policy_b, policy_a)
        env = RLGym(
            state_mutator=MutatorSequence(FixedTeamSizeMutator(team_size, team_size), KickoffMutator()),
            obs_builder=_DualObs(blue.obs_builder, orange.obs_builder),
            action_parser=TrackedLookupAction(),
            reward_fn=_ZeroReward(),
            termination_cond=GoalCondition(),
            truncation_cond=AnyCondition(
                TimeoutCondition(timeout_seconds=episode_timeout),
                NoTouchTimeoutCondition(timeout_seconds=30.0),
            ),
            shared_info_provider=_pred_provider_for(blue.obs_builder, orange.obs_builder),
            transition_engine=engine,
        )
        obs = env.reset()
        policies = {
            agent: blue if env.state.cars[agent].team_num == BLUE_TEAM else orange
            for agent in env.agents
        }
        winner = None
        steps = 0
        while True:
            actions = {agent: policies[agent].act(obs[agent]) for agent in obs}
            obs, _, term, trunc = env.step(actions)
            steps += 1
            if any(term.values()):
                winner = env.state.scoring_team
                break
            if any(trunc.values()):
                break
        episode_steps.append(steps)
        if winner is None:
            results[2] += 1
        elif (winner == BLUE_TEAM) == (blue is policy_a):
            results[0] += 1
        else:
            results[1] += 1
        if verbose:
            print(f"  episode {episode + 1}/{n_episodes}: "
                  f"A {results[0]} / B {results[1]} / draws {results[2]}", flush=True)
        env.close()
    if collect_stats:
        return (*results, {"episode_steps": episode_steps})
    return tuple(results)


def _se(total: float, total_sq: float, n: int) -> float:
    """Standard error of a mean from running sum / sum-of-squares."""
    if n < 2:
        return 0.0
    mean = total / n
    var = max(0.0, total_sq / n - mean * mean) * n / (n - 1)
    return (var / n) ** 0.5


def probe_game_metrics(policy: Policy, n_episodes: int = 6, episode_timeout: float = 90.0,
                       state_mutator=None) -> Dict[str, float]:
    """Short self-play mirror rollouts measuring the game/* metrics the Python
    trainer used to log (C++ Stage-B training doesn't emit them)."""
    from botlib.env import build_reward_fn
    from botlib.rewards import _ball_goal_bound, pop_component_means

    reward_fn = build_reward_fn("stageb")
    pop_component_means()  # clear tracker
    engine = RocketSimEngine()
    steps = 0
    ball_speed = car_speed = air = touch = 0.0
    goals = shots = saves = 0
    # REWARD_SPEC_V2 instrumentation: the arm comparison is judged on BEHAVIOUR,
    # so we need the behaviours themselves, not proxies. RAMP_HEIGHT matches
    # rlgym-tools AerialDistanceReward, so "aerial touch" here means exactly what
    # that reward pays for.
    RAMP_HEIGHT = 256.0
    # _ball_goal_bound's horizon is a POINT count on the legacy 0.5s pred grid;
    # a fine-grid builder (AttnObsV4) needs the prediction downsampled back to
    # that grid or the shots/saves horizon silently shrinks 60x.
    _, pred_step = getattr(type(policy.obs_builder), "PRED_PROVIDER_ARGS",
                           (PRED_LIMIT_SECONDS, PRED_STEP_SECONDS))
    pred_stride = max(1, round(PRED_STEP_SECONDS / pred_step))
    touch_events = 0
    aerial_touch_events = 0
    touch_height_sum = 0.0   # ball z at moment of touch
    touch_accel_sum = 0.0    # |delta ball velocity| on touch -> hit strength
    # Sum of squares so the probe can report a STANDARD ERROR, not just a mean.
    # Without this an arm reading "+2.8%" is uninterpretable -- which is exactly
    # what happened to arm A1@10M before this was added.
    touch_height_sq = 0.0
    touch_accel_sq = 0.0
    prev_ball_vel = None
    # Boost economy (Louis's observation 2026-08-12: the bot misses pads and does
    # not manage boost). Boost is UPSTREAM of both other symptoms -- max ground
    # speed without boost is ~1410 vs 2300 supersonic, and an aerial is impossible
    # without it. BOOST_FLOOR is roughly the minimum needed to contest a high ball.
    BOOST_FLOOR = 10.0
    boost_sum = 0.0
    boost_starved_steps = 0.0
    boost_gained = 0.0        # total positive boost deltas -> pickups
    boost_spent = 0.0         # total negative deltas -> usage
    prev_boost = None
    for _ in range(n_episodes):
        env = RLGym(
            state_mutator=state_mutator or MutatorSequence(FixedTeamSizeMutator(1, 1), KickoffMutator()),
            obs_builder=_DualObs(policy.obs_builder, policy.obs_builder),
            action_parser=TrackedLookupAction(),
            reward_fn=reward_fn,
            termination_cond=GoalCondition(),
            truncation_cond=AnyCondition(
                TimeoutCondition(timeout_seconds=episode_timeout),
                NoTouchTimeoutCondition(timeout_seconds=30.0),
            ),
            shared_info_provider=_pred_provider_for(policy.obs_builder),
            transition_engine=engine,
        )
        obs = env.reset()
        prev_bound = 0
        prev_ball_vel = np.asarray(env.state.ball.linear_velocity, dtype=float)
        prev_boost = {a: float(c.boost_amount) for a, c in env.state.cars.items()}
        while True:
            actions = {agent: policy.act(obs[agent]) for agent in obs}
            obs, _, term, trunc = env.step(actions)
            state = env.state
            cars = list(state.cars.values())
            steps += 1
            # Per-touch behaviour (counted per event, not per step)
            ball_vel = np.asarray(state.ball.linear_velocity, dtype=float)
            ball_z = float(state.ball.position[2])
            for car in cars:
                if car.ball_touches > 0:
                    accel = float(np.linalg.norm(ball_vel - prev_ball_vel))
                    touch_events += 1
                    touch_height_sum += ball_z
                    touch_height_sq += ball_z * ball_z
                    touch_accel_sum += accel
                    touch_accel_sq += accel * accel
                    if float(car.physics.position[2]) > RAMP_HEIGHT:
                        aerial_touch_events += 1
            prev_ball_vel = ball_vel
            # Boost economy, averaged over cars so it is per-car-per-step
            for agent, car in state.cars.items():
                b = float(car.boost_amount)
                boost_sum += b / len(state.cars)
                if b < BOOST_FLOOR:
                    boost_starved_steps += 1.0 / len(state.cars)
                pb = prev_boost.get(agent, b)
                d = b - pb
                if d > 0:
                    boost_gained += d / len(state.cars)
                else:
                    boost_spent += -d / len(state.cars)
                prev_boost[agent] = b
            ball_speed += float(np.linalg.norm(state.ball.linear_velocity))
            car_speed += float(np.mean([np.linalg.norm(c.physics.linear_velocity) for c in cars]))
            air += float(np.mean([0.0 if c.on_ground else 1.0 for c in cars]))
            touch += float(np.mean([1.0 if c.ball_touches > 0 else 0.0 for c in cars]))
            prediction = env.shared_info.get("ball_prediction") or []
            bound = _ball_goal_bound(prediction[::pred_stride]) if prediction else 0
            for car in cars:
                if car.ball_touches > 0:
                    attack = 1 if car.team_num == BLUE_TEAM else -1
                    if bound == attack and prev_bound != attack:
                        shots += 1
                    if prev_bound == -attack and bound != -attack:
                        saves += 1
            prev_bound = 0 if state.goal_scored else bound
            if any(term.values()):
                goals += 1
                break
            if any(trunc.values()):
                break
        env.close()
    minutes = steps / 900.0
    comp = pop_component_means()
    n_comp = len(reward_fn.component_names)
    comp_metrics = {f"rewards/{name}": float(comp[i])
                    for i, name in enumerate(reward_fn.component_names)}
    comp_metrics.update({f"rewards_mag/{name}": float(comp[n_comp + i])
                         for i, name in enumerate(reward_fn.component_names)})
    # Share of the total reward budget per component (from magnitudes — the
    # goal component is ~zero-sum so its signed mean hides its true share).
    total_mag = float(comp[n_comp:].sum()) or 1.0
    comp_metrics.update({f"rewards_share/{name}": float(comp[n_comp + i]) / total_mag
                         for i, name in enumerate(reward_fn.component_names)})
    return {
        **comp_metrics,
        "game/ball_speed": ball_speed / max(steps, 1),
        "game/car_speed": car_speed / max(steps, 1),
        "game/air_fraction": air / max(steps, 1),
        "game/touch_rate": touch / max(steps, 1),
        "game/goals_per_minute": goals / max(minutes, 1e-9),
        "game/shots_per_minute": shots / max(minutes, 1e-9),
        "game/saves_per_minute": saves / max(minutes, 1e-9),
        # REWARD_SPEC_V2 behavioural metrics — the arm comparison is read off these
        "game/touch_height": touch_height_sum / max(touch_events, 1),
        "game/aerial_touch_rate": aerial_touch_events / max(touch_events, 1),
        "game/touch_accel": touch_accel_sum / max(touch_events, 1),
        "game/touch_events": float(touch_events),
        # Standard errors of the two means above, so arms can be compared with a
        # z-test instead of by eyeballing percentage differences.
        "game/touch_height_se": _se(touch_height_sum, touch_height_sq, touch_events),
        "game/touch_accel_se": _se(touch_accel_sum, touch_accel_sq, touch_events),
        # Binomial SE for the rare-event rate
        "game/aerial_touch_rate_se": (
            (aerial_touch_events / max(touch_events, 1))
            * (1 - aerial_touch_events / max(touch_events, 1)) / max(touch_events, 1)
        ) ** 0.5,
        # Boost economy — boost_starved_frac is the key one: a bot below ~10 boost
        # cannot aerial at all, so a high value means the aerial gap may be a boost
        # problem rather than a skill problem.
        "game/boost_mean": boost_sum / max(steps, 1),
        "game/boost_starved_frac": boost_starved_steps / max(steps, 1),
        "game/boost_gained_per_min": boost_gained / max(minutes, 1e-9),
        "game/boost_spent_per_min": boost_spent / max(minutes, 1e-9),
    }


class Ladder:
    def __init__(self, path: str = RATINGS_FILE):
        self.path = path
        # Early bots draw constantly; tell TrueSkill so updates stay calibrated.
        self.ts = trueskill.TrueSkill(draw_probability=0.30)
        self.ratings: Dict[str, Dict] = {}
        if os.path.exists(path):
            with open(path) as f:
                self.ratings = json.load(f)

    def rating(self, name: str) -> trueskill.Rating:
        r = self.ratings.get(name)
        return self.ts.create_rating(r["mu"], r["sigma"]) if r else self.ts.create_rating()

    def record(self, name_a: str, name_b: str, a_wins: int, b_wins: int, draws: int):
        ra, rb = self.rating(name_a), self.rating(name_b)
        outcomes = [(0, False)] * a_wins + [(1, False)] * b_wins + [(0, True)] * draws
        np.random.shuffle(outcomes)
        for loser_idx, drawn in outcomes:
            if loser_idx == 0 and not drawn:
                ra, rb = trueskill.rate_1vs1(ra, rb, env=self.ts)
            elif drawn:
                ra, rb = trueskill.rate_1vs1(ra, rb, drawn=True, env=self.ts)
            else:
                rb, ra = trueskill.rate_1vs1(rb, ra, env=self.ts)
        for name, rating in ((name_a, ra), (name_b, rb)):
            entry = self.ratings.setdefault(name, {"games": 0})
            entry.update(mu=rating.mu, sigma=rating.sigma)
            entry["games"] += a_wins + b_wins + draws
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.ratings, f, indent=2, sort_keys=True)

    def table(self) -> List:
        rows = [
            (name, r["mu"], r["sigma"], r["games"],)
            for name, r in self.ratings.items()
        ]
        return sorted(rows, key=lambda x: -(x[1] - 3 * x[2]))
