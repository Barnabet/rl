"""V2 observation builder.

RelativeDefaultObs (ball/opponents relative to the agent's car, zero-padded to
3v3) extended with:
  - previous parsed action (8 dims) from shared_info["prev_actions"]
  - ball-prediction samples at 0.5/1/2/3/5 s from shared_info["ball_prediction"]
    (BallPredictionProvider with limit 5 s, step 0.5 s), team-mirrored for orange.
"""
import math
from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import ORANGE_TEAM
from rlgym_tools.rocket_league.obs_builders.relative_default_obs import RelativeDefaultObs

PRED_LIMIT_SECONDS = 5.0
PRED_STEP_SECONDS = 0.5
# Indices into the 0.5s-spaced prediction list: 0.5, 1, 2, 3, 5 seconds ahead.
PRED_SAMPLE_IDXS = (0, 1, 3, 5, 9)
N_PRED_POINTS = len(PRED_SAMPLE_IDXS)
EXTRA_DIMS = 8 + N_PRED_POINTS * 6


class V2Obs(RelativeDefaultObs):
    def get_obs_space(self, agent: AgentID):
        kind, size = super().get_obs_space(agent)
        return kind, size + EXTRA_DIMS

    def build_obs(self, agents: List[AgentID], state: GameState, shared_info: Dict[str, Any]):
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


class AttnObs:
    """Stage-C entity-attention obs builder — Python mirror of the C++ AttnObs
    (GigaLearnCPP-Leak-rebuild/BotMain/src/BotEnv/AttnObs.{h,cpp}); layouts must
    stay bit-identical across languages (see /workspace/cpp/ATTENTION_PLAN.md).

    Entity-major flat layout: 7 entity slots x ENT_F floats
    [self, ball, teammate0, teammate1, opp0, opp1, opp2] (absent slots zeroed,
    exists=0), then a globals tail (34 pad timers + 8 prev action + 5x6 ball
    prediction). All vectors are in the acting player's team-mirrored frame
    (negate x,y for orange). No scalar standardization: physical coefs only.
    """

    NUM_ENTITIES = 7
    ENT_F = 31
    NUM_PADS = 34
    NUM_PRED_SAMPLES = 5
    NUM_GLOBALS = NUM_PADS + 8 + NUM_PRED_SAMPLES * 6
    OBS_SIZE = NUM_ENTITIES * ENT_F + NUM_GLOBALS  # 289

    POS_COEF = 1 / 2300.0
    LIN_VEL_COEF = 1 / 2300.0
    ANG_VEL_COEF = 1 / math.pi
    PAD_TIMER_COEF = 1 / 10.0
    BOOST_COEF = 1 / 100.0

    # BallPredictionProvider(limit_s, step_s) this builder's samples assume.
    # V4 overrides with a 1-tick grid; a match can only share ONE provider, so
    # mixed-grid python matches are impossible (use C++ EvalMatch for those).
    PRED_PROVIDER_ARGS = (PRED_LIMIT_SECONDS, PRED_STEP_SECONDS)

    # Entity type one-hot indices
    ENT_SELF, ENT_BALL, ENT_TEAMMATE, ENT_OPPONENT = range(4)

    def get_obs_space(self, agent: AgentID):
        return "real", self.OBS_SIZE

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def _car_entity(self, type_idx, phys, car, self_phys):
        e = np.zeros(self.ENT_F, dtype=np.float32)
        e[0] = 1.0
        e[1 + type_idx] = 1.0
        e[5:8] = phys.position * self.POS_COEF
        e[8:11] = phys.linear_velocity * self.LIN_VEL_COEF
        e[11:14] = phys.angular_velocity * self.ANG_VEL_COEF
        e[14:17] = phys.forward
        e[17:20] = phys.up
        # C++ parity: has_flip formula matches rlgym's Car.has_flip property
        e[20] = car.boost_amount * self.BOOST_COEF
        e[21] = float(car.on_ground)
        e[22] = float(not car.has_jumped)
        e[23] = float(car.has_flip)
        e[24] = float(car.is_demoed)
        e[25:28] = (phys.position - self_phys.position) * self.POS_COEF
        e[28:31] = (phys.linear_velocity - self_phys.linear_velocity) * self.LIN_VEL_COEF
        return e

    def _ball_entity(self, ball, self_phys):
        e = np.zeros(self.ENT_F, dtype=np.float32)
        e[0] = 1.0
        e[1 + self.ENT_BALL] = 1.0
        e[5:8] = ball.position * self.POS_COEF
        e[8:11] = ball.linear_velocity * self.LIN_VEL_COEF
        e[11:14] = ball.angular_velocity * self.ANG_VEL_COEF
        # Car-only fields [14..24] stay zero
        e[25:28] = (ball.position - self_phys.position) * self.POS_COEF
        e[28:31] = (ball.linear_velocity - self_phys.linear_velocity) * self.LIN_VEL_COEF
        return e

    def build_obs(self, agents: List[AgentID], state: GameState, shared_info: Dict[str, Any]):
        prev_actions = shared_info.get("prev_actions", {})
        prediction = shared_info.get("ball_prediction") or []
        n_real = int(PRED_LIMIT_SECONDS / PRED_STEP_SECONDS)
        prediction = prediction[:n_real]

        # Precompute mirrored/normal ball prediction tails (same quirk as V2Obs:
        # prediction[0] is the CURRENT ball state, samples at 0/0.5/1.5/2.5/4.5s)
        pred_feats = {}
        for mirrored in (False, True):
            feats = np.zeros(self.NUM_PRED_SAMPLES * 6, dtype=np.float32)
            for i, idx in enumerate(PRED_SAMPLE_IDXS):
                if idx < len(prediction):
                    ball = prediction[idx].inverted() if mirrored else prediction[idx]
                    feats[i * 6:i * 6 + 3] = ball.position * self.POS_COEF
                    feats[i * 6 + 3:i * 6 + 6] = ball.linear_velocity * self.LIN_VEL_COEF
            pred_feats[mirrored] = feats

        obs = {}
        for agent in agents:
            car = state.cars[agent]
            mirrored = car.team_num == ORANGE_TEAM
            self_phys = car.inverted_physics if mirrored else car.physics
            ball = state.inverted_ball if mirrored else state.ball
            pads = state.inverted_boost_pad_timers if mirrored else state.boost_pad_timers

            entities = [
                self._car_entity(self.ENT_SELF, self_phys, car, self_phys),
                self._ball_entity(ball, self_phys),
            ]
            # Teammates then opponents, in state.cars dict order (blue creation
            # order first == C++ sort by (team, carId))
            mates = [c for aid, c in state.cars.items() if c.team_num == car.team_num and aid != agent]
            opps = [c for c in state.cars.values() if c.team_num != car.team_num]
            for i in range(2):
                if i < len(mates):
                    other = mates[i]
                    phys = other.inverted_physics if mirrored else other.physics
                    entities.append(self._car_entity(self.ENT_TEAMMATE, phys, other, self_phys))
                else:
                    entities.append(np.zeros(self.ENT_F, dtype=np.float32))
            for i in range(3):
                if i < len(opps):
                    other = opps[i]
                    phys = other.inverted_physics if mirrored else other.physics
                    entities.append(self._car_entity(self.ENT_OPPONENT, phys, other, self_phys))
                else:
                    entities.append(np.zeros(self.ENT_F, dtype=np.float32))

            prev = prev_actions.get(agent)
            if prev is None:
                prev = np.zeros(8, dtype=np.float32)

            obs[agent] = np.concatenate(
                entities
                + [np.asarray(pads, dtype=np.float32) * self.PAD_TIMER_COEF,
                   np.asarray(prev, dtype=np.float32),
                   pred_feats[mirrored]]
            ).astype(np.float32)
            assert obs[agent].shape == (self.OBS_SIZE,)
        return obs


# Canonical pad locations, copied verbatim from RLGymCPP CommonValues.h
# BOOST_LOCATIONS (note the real-game 3310/3308 quirk at index 27).
BOOST_LOCATIONS = np.array([
    [0.0, -4240.0, 70.0], [-1792.0, -4184.0, 70.0], [1792.0, -4184.0, 70.0],
    [-3072.0, -4096.0, 73.0], [3072.0, -4096.0, 73.0], [-940.0, -3308.0, 70.0],
    [940.0, -3308.0, 70.0], [0.0, -2816.0, 70.0], [-3584.0, -2484.0, 70.0],
    [3584.0, -2484.0, 70.0], [-1788.0, -2300.0, 70.0], [1788.0, -2300.0, 70.0],
    [-2048.0, -1036.0, 70.0], [0.0, -1024.0, 70.0], [2048.0, -1036.0, 70.0],
    [-3584.0, 0.0, 73.0], [-1024.0, 0.0, 70.0], [1024.0, 0.0, 70.0],
    [3584.0, 0.0, 73.0], [-2048.0, 1036.0, 70.0], [0.0, 1024.0, 70.0],
    [2048.0, 1036.0, 70.0], [-1788.0, 2300.0, 70.0], [1788.0, 2300.0, 70.0],
    [-3584.0, 2484.0, 70.0], [3584.0, 2484.0, 70.0], [0.0, 2816.0, 70.0],
    [-940.0, 3310.0, 70.0], [940.0, 3308.0, 70.0], [-3072.0, 4096.0, 73.0],
    [3072.0, 4096.0, 73.0], [-1792.0, 4184.0, 70.0], [1792.0, 4184.0, 70.0],
    [0.0, 4240.0, 70.0],
], dtype=np.float32)

_INVERT = np.array([-1.0, -1.0, 1.0], dtype=np.float32)

_BIG_PAD_IDX = (3, 4, 15, 18, 29, 30)
_SMALL_PAD_IDX = tuple(i for i in range(34) if i not in _BIG_PAD_IDX)


def attn_obs_v1_to_v3(x: np.ndarray) -> np.ndarray:
    """Convert a batch of AttnObs rows [N, 289] to AttnObsV3 rows [N, 508].

    V3 is a deterministic function of V1: car/ball fields shift +1 past the
    5-wide type one-hot, pad-entity timers/positions come from the globals
    timers + constant BOOST_LOCATIONS, and relPos/relVel derive from the self
    entity's stored (already coef-scaled) fields. Used by the cross-obs
    distill so the 45M-row BC dataset never needs regenerating.

    Known approximation (verified vs C++ dumps, scratchpad check_v1_to_v3.py):
    BLUE rows are exact (<= 3e-07). ORANGE rows reconstruct the nearest-small
    block in mirrored index space, which is exact except (a) the arena's
    3308/3310 y-quirk on pads 6/27 (~2uu -> ~9e-4 in coef units) and (b) slot
    ORDER among (near-)equidistant small pads: C++ tie-breaks by physical index,
    which is unknowable from a mirrored obs row, so symmetric self positions
    (kickoffs) can emit tied pads in swapped slots. Acceptable for distill
    warm-starts (teacher targets never see these rows; PPO sees exact C++ obs);
    do NOT use where parity-level exactness matters.
    """
    v1 = AttnObs
    v3c = AttnObsV3
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    assert x.shape[1] == v1.OBS_SIZE, x.shape
    ents = x[:, : v1.NUM_ENTITIES * v1.ENT_F].reshape(n, v1.NUM_ENTITIES, v1.ENT_F)
    g0 = v1.NUM_ENTITIES * v1.ENT_F
    timers = x[:, g0 : g0 + 34]                      # already * PAD_TIMER_COEF
    prev_action = x[:, g0 + 34 : g0 + 42]
    ball_pred = x[:, g0 + 42 :]
    self_pos = ents[:, 0, 5:8]                       # already * POS_COEF
    self_vel = ents[:, 0, 8:11]                      # already * LIN_VEL_COEF

    out_ents = np.zeros((n, v3c.NUM_ENTITIES, v3c.ENT_F), dtype=np.float32)
    # Car/ball entities: exists + 4 type flags copy, pad flag stays 0,
    # every post-type field shifts +1
    out_ents[:, :7, 0:5] = ents[:, :, 0:5]
    out_ents[:, :7, 6:32] = ents[:, :, 5:31]

    pad_pos_coef = BOOST_LOCATIONS * AttnObsV3.POS_COEF  # [34, 3]
    for k, idx in enumerate(v3c.BIG_PAD_IDX):
        e = out_ents[:, 7 + k]
        e[:, 0] = 1.0
        e[:, 1 + v3c.ENT_PAD] = 1.0
        e[:, 6:9] = pad_pos_coef[idx]
        e[:, 21] = timers[:, idx]
        e[:, 22] = (timers[:, idx] == 0.0).astype(np.float32)
        e[:, 26:29] = pad_pos_coef[idx] - self_pos
        e[:, 29:32] = -self_vel

    # Nearest-4 small pads in stored (mirrored) index space
    small = np.asarray(v3c.SMALL_PAD_IDX)
    rel = pad_pos_coef[small][None, :, :] - self_pos[:, None, :]     # [N, 28, 3]
    d2 = rel[:, :, 0] ** 2 + rel[:, :, 1] ** 2
    order = np.argsort(d2, axis=1, kind="stable")[:, : v3c.NUM_NEAR_SMALL]
    near = np.zeros((n, v3c.NUM_NEAR_SMALL * v3c.NEAR_SMALL_F), dtype=np.float32)
    rows = np.arange(n)[:, None]
    for k in range(v3c.NUM_NEAR_SMALL):
        sel = order[:, k]
        near[:, k * 5 : k * 5 + 3] = rel[rows[:, 0], sel]
        t = timers[rows[:, 0], small[sel]]
        near[:, k * 5 + 3] = t
        near[:, k * 5 + 4] = (t == 0.0).astype(np.float32)

    return np.concatenate(
        [out_ents.reshape(n, -1), timers, near, prev_action, ball_pred], axis=1
    )


class AttnObsV3(AttnObs):
    """Obs v3 (pad-perception era) — Python mirror of the C++ AttnObsV3
    (BotMain/src/BotEnv/AttnObsV3.{h,cpp}); layouts must stay bit-identical.

    Deltas vs AttnObs: 6 big pads become attention entities (fixed slot order in
    the mirrored frame), 5-wide type one-hot shifts every post-type field +1
    (ENT_F 32), and the globals gain a nearest-4-small-pads block between the 34
    raw timers and the previous action.
    """

    NUM_ENTITIES = 13
    ENT_F = 32
    NUM_BIG_PADS = 6
    # Canonical BOOST_LOCATIONS indices of the big pads (mirror-closed under 33-i)
    BIG_PAD_IDX = _BIG_PAD_IDX
    NUM_NEAR_SMALL = 4
    NEAR_SMALL_F = 5  # relPos(3) + timer(1) + active(1)
    NUM_GLOBALS = AttnObs.NUM_PADS + NUM_NEAR_SMALL * NEAR_SMALL_F + 8 + AttnObs.NUM_PRED_SAMPLES * 6
    OBS_SIZE = NUM_ENTITIES * ENT_F + NUM_GLOBALS  # 508

    # Entity type one-hot indices (5-wide)
    ENT_SELF, ENT_BALL, ENT_TEAMMATE, ENT_OPPONENT, ENT_PAD = range(5)

    SMALL_PAD_IDX = _SMALL_PAD_IDX

    def _car_entity(self, type_idx, phys, car, self_phys):
        e = np.zeros(self.ENT_F, dtype=np.float32)
        e[0] = 1.0
        e[1 + type_idx] = 1.0
        e[6:9] = phys.position * self.POS_COEF
        e[9:12] = phys.linear_velocity * self.LIN_VEL_COEF
        e[12:15] = phys.angular_velocity * self.ANG_VEL_COEF
        e[15:18] = phys.forward
        e[18:21] = phys.up
        e[21] = car.boost_amount * self.BOOST_COEF
        e[22] = float(car.on_ground)
        e[23] = float(not car.has_jumped)
        e[24] = float(car.has_flip)
        e[25] = float(car.is_demoed)
        e[26:29] = (phys.position - self_phys.position) * self.POS_COEF
        e[29:32] = (phys.linear_velocity - self_phys.linear_velocity) * self.LIN_VEL_COEF
        return e

    def _ball_entity(self, ball, self_phys):
        e = np.zeros(self.ENT_F, dtype=np.float32)
        e[0] = 1.0
        e[1 + self.ENT_BALL] = 1.0
        e[6:9] = ball.position * self.POS_COEF
        e[9:12] = ball.linear_velocity * self.LIN_VEL_COEF
        e[12:15] = ball.angular_velocity * self.ANG_VEL_COEF
        # Car-only fields [15..25] stay zero
        e[26:29] = (ball.position - self_phys.position) * self.POS_COEF
        e[29:32] = (ball.linear_velocity - self_phys.linear_velocity) * self.LIN_VEL_COEF
        return e

    def _pad_entity(self, pad_idx, timer, self_phys):
        # Slot position is the FIXED mirrored-frame location BOOST_LOCATIONS[idx];
        # the caller passes the timer from the frame-matching (inverted) array.
        e = np.zeros(self.ENT_F, dtype=np.float32)
        pos = BOOST_LOCATIONS[pad_idx]
        e[0] = 1.0
        e[1 + self.ENT_PAD] = 1.0
        e[6:9] = pos * self.POS_COEF
        e[21] = timer * self.PAD_TIMER_COEF
        e[22] = float(timer == 0.0)
        e[26:29] = (pos - self_phys.position) * self.POS_COEF
        e[29:32] = (0.0 - self_phys.linear_velocity) * self.LIN_VEL_COEF  # closing vel
        return e

    def _near_small_block(self, mirrored, self_phys, physical_timers):
        # Nearest-4 small pads by 2D distance in the mirrored frame. Physical pad
        # i keeps its physical timer; only the position is mirrored. Ties broken
        # by pad index (matches the C++ comparator; kickoff symmetry makes exact
        # ties real).
        entries = []
        for i in self.SMALL_PAD_IDX:
            frame_pos = BOOST_LOCATIONS[i] * _INVERT if mirrored else BOOST_LOCATIONS[i]
            rel = (frame_pos - self_phys.position).astype(np.float32)
            d2 = np.float32(rel[0] * rel[0] + rel[1] * rel[1])
            entries.append((d2, i, rel, np.float32(physical_timers[i])))
        entries.sort(key=lambda t: (t[0], t[1]))
        block = np.zeros(self.NUM_NEAR_SMALL * self.NEAR_SMALL_F, dtype=np.float32)
        for k in range(self.NUM_NEAR_SMALL):
            _, _, rel, timer = entries[k]
            block[k * 5:k * 5 + 3] = rel * self.POS_COEF
            block[k * 5 + 3] = timer * self.PAD_TIMER_COEF
            block[k * 5 + 4] = float(timer == 0.0)
        return block

    def build_obs(self, agents: List[AgentID], state: GameState, shared_info: Dict[str, Any]):
        prev_actions = shared_info.get("prev_actions", {})
        prediction = shared_info.get("ball_prediction") or []
        n_real = int(PRED_LIMIT_SECONDS / PRED_STEP_SECONDS)
        prediction = prediction[:n_real]

        pred_feats = {}
        for mirrored in (False, True):
            feats = np.zeros(self.NUM_PRED_SAMPLES * 6, dtype=np.float32)
            for i, idx in enumerate(PRED_SAMPLE_IDXS):
                if idx < len(prediction):
                    ball = prediction[idx].inverted() if mirrored else prediction[idx]
                    feats[i * 6:i * 6 + 3] = ball.position * self.POS_COEF
                    feats[i * 6 + 3:i * 6 + 6] = ball.linear_velocity * self.LIN_VEL_COEF
            pred_feats[mirrored] = feats

        obs = {}
        for agent in agents:
            car = state.cars[agent]
            mirrored = car.team_num == ORANGE_TEAM
            self_phys = car.inverted_physics if mirrored else car.physics
            ball = state.inverted_ball if mirrored else state.ball
            pads = state.inverted_boost_pad_timers if mirrored else state.boost_pad_timers

            entities = [
                self._car_entity(self.ENT_SELF, self_phys, car, self_phys),
                self._ball_entity(ball, self_phys),
            ]
            mates = [c for aid, c in state.cars.items() if c.team_num == car.team_num and aid != agent]
            opps = [c for c in state.cars.values() if c.team_num != car.team_num]
            for i in range(2):
                if i < len(mates):
                    other = mates[i]
                    phys = other.inverted_physics if mirrored else other.physics
                    entities.append(self._car_entity(self.ENT_TEAMMATE, phys, other, self_phys))
                else:
                    entities.append(np.zeros(self.ENT_F, dtype=np.float32))
            for i in range(3):
                if i < len(opps):
                    other = opps[i]
                    phys = other.inverted_physics if mirrored else other.physics
                    entities.append(self._car_entity(self.ENT_OPPONENT, phys, other, self_phys))
                else:
                    entities.append(np.zeros(self.ENT_F, dtype=np.float32))
            for idx in self.BIG_PAD_IDX:
                entities.append(self._pad_entity(idx, np.float32(pads[idx]), self_phys))

            prev = prev_actions.get(agent)
            if prev is None:
                prev = np.zeros(8, dtype=np.float32)

            obs[agent] = np.concatenate(
                entities
                + [np.asarray(pads, dtype=np.float32) * self.PAD_TIMER_COEF,
                   self._near_small_block(mirrored, self_phys, state.boost_pad_timers),
                   np.asarray(prev, dtype=np.float32),
                   pred_feats[mirrored]]
            ).astype(np.float32)
            assert obs[agent].shape == (self.OBS_SIZE,)
        return obs


class AttnObsV4(AttnObsV3):
    """Obs v4 (2026-08-14 audit bundle) — Python mirror of the C++ AttnObsV4
    (BotMain/src/BotEnv/AttnObsV4.{h,cpp}); layouts must stay bit-identical.

    Deltas vs AttnObsV3 (entity block unchanged):
      - Pred samples at ticks (30, 90, 150, 240, 420) = 0.25/0.75/1.25/2/3.5 s
        (fixes the historical prediction[0]==now off-by-one), FROZEN at the
        first tick the pred crosses the goal-score plane.
      - +12 appended globals: bounce5 [hasBounce, time/4.5, landX, landY,
        postSpeed], predScored1, geom5 [sideWall, ownBackWall(signed),
        oppBackWall(signed), ceiling, inCavity] * POS_COEF from mirrored self
        pos, wheelContact1 (count/4).

    REQUIRES shared_info["ball_prediction"] at 1-TICK resolution:
    BallPredictionProvider(4.5, 1/120) -> 540 states, state[0] = now. The
    coarse 0.5 s provider used by V1/V3 harnesses will NOT work.
    """

    PRED_SAMPLE_TICKS = (30, 90, 150, 240, 420)
    NUM_PRED_SAMPLES = 5
    PRED_SCAN_END = 539  # last usable pred index in both languages

    NUM_BOUNCE_F = 5
    NUM_SCORED_F = 1
    NUM_GEOM_F = 5
    NUM_WHEEL_F = 1
    PRED_GLOBALS_F = NUM_PRED_SAMPLES * 6 + NUM_BOUNCE_F + NUM_SCORED_F  # 36

    NUM_GLOBALS = (AttnObs.NUM_PADS + AttnObsV3.NUM_NEAR_SMALL * AttnObsV3.NEAR_SMALL_F
                   + 8 + PRED_GLOBALS_F + NUM_GEOM_F + NUM_WHEEL_F)  # 104
    OBS_SIZE = 13 * 32 + NUM_GLOBALS  # 520

    BOUNCE_TIME_COEF = 1 / 4.5
    # 540 states at 1-tick resolution, state[0] = now (matches C++ scans/samples,
    # which are capped at tick 539 / 420 exactly so this grid suffices)
    PRED_PROVIDER_ARGS = (4.5, 1 / 120.0)
    # float32(5124.25 + 91.25), the Arena::IsBallScored threshold
    GOAL_SCORE_Y = np.float32(np.float32(5124.25) + np.float32(91.25))
    GROUNDED_Z = 120.0
    BOUNCE_MAX_Z = 150.0

    def _pred_globals(self, prediction, mirrored):
        """[pred30, bounce5, scored1] — mirror of C++ AppendBallPredGlobals."""
        feats = np.zeros(self.PRED_GLOBALS_F, dtype=np.float32)
        if not prediction:
            return feats
        scan_end = min(len(prediction) - 1, self.PRED_SCAN_END)

        # Mirror-invariant (|y| unchanged by inversion): first goal-plane crossing
        score_idx = -1
        for i in range(scan_end + 1):
            if abs(np.float32(prediction[i].position[1])) > self.GOAL_SCORE_Y:
                score_idx = i
                break

        for i, tick in enumerate(self.PRED_SAMPLE_TICKS):
            if 0 <= score_idx < tick:
                tick = score_idx
            if tick < len(prediction):
                ball = prediction[tick].inverted() if mirrored else prediction[tick]
                feats[i * 6:i * 6 + 3] = ball.position * self.POS_COEF
                feats[i * 6 + 3:i * 6 + 6] = ball.linear_velocity * self.LIN_VEL_COEF

        # First floor contact (physical frame; land x,y mirrored at emit)
        has_bounce = False
        bounce_time = 0.0
        post_speed = 0.0
        land = np.zeros(3, dtype=np.float32)
        if prediction[0].position[2] < self.GROUNDED_Z:
            has_bounce = True
            land = np.asarray(prediction[0].position, dtype=np.float32)
            post_speed = float(np.linalg.norm(prediction[0].linear_velocity))
        else:
            end = min(scan_end, score_idx) if score_idx >= 0 else scan_end
            for i in range(1, end + 1):
                if (prediction[i - 1].linear_velocity[2] < 0
                        and prediction[i].linear_velocity[2] >= 0
                        and prediction[i].position[2] < self.BOUNCE_MAX_Z):
                    has_bounce = True
                    bounce_time = i / 120.0
                    land = np.asarray(prediction[i].position, dtype=np.float32)
                    post_speed = float(np.linalg.norm(prediction[i].linear_velocity))
                    break

        b = self.NUM_PRED_SAMPLES * 6
        feats[b] = float(has_bounce)
        feats[b + 1] = bounce_time * self.BOUNCE_TIME_COEF
        feats[b + 2] = (-land[0] if mirrored else land[0]) * self.POS_COEF
        feats[b + 3] = (-land[1] if mirrored else land[1]) * self.POS_COEF
        feats[b + 4] = post_speed * self.LIN_VEL_COEF
        feats[b + 5] = float(score_idx >= 0)
        return feats

    def _geom_wheel(self, car, self_phys):
        g = np.zeros(self.NUM_GEOM_F + self.NUM_WHEEL_F, dtype=np.float32)
        sx, sy, sz = (float(v) for v in self_phys.position)
        g[0] = (4096.0 - abs(sx)) * self.POS_COEF          # side wall
        g[1] = (sy + 5120.0) * self.POS_COEF               # own back wall (neg = in own cavity)
        g[2] = (5120.0 - sy) * self.POS_COEF               # opponent back wall
        g[3] = (2044.0 - sz) * self.POS_COEF               # ceiling
        g[4] = float(abs(sy) > 5120.0)                     # in a goal cavity
        g[5] = sum(car.wheels_with_contact) / 4.0
        return g

    def build_obs(self, agents: List[AgentID], state: GameState, shared_info: Dict[str, Any]):
        prev_actions = shared_info.get("prev_actions", {})
        prediction = shared_info.get("ball_prediction") or []

        pred_feats = {m: self._pred_globals(prediction, m) for m in (False, True)}

        obs = {}
        for agent in agents:
            car = state.cars[agent]
            mirrored = car.team_num == ORANGE_TEAM
            self_phys = car.inverted_physics if mirrored else car.physics
            ball = state.inverted_ball if mirrored else state.ball
            pads = state.inverted_boost_pad_timers if mirrored else state.boost_pad_timers

            entities = [
                self._car_entity(self.ENT_SELF, self_phys, car, self_phys),
                self._ball_entity(ball, self_phys),
            ]
            mates = [c for aid, c in state.cars.items() if c.team_num == car.team_num and aid != agent]
            opps = [c for c in state.cars.values() if c.team_num != car.team_num]
            for i in range(2):
                if i < len(mates):
                    other = mates[i]
                    phys = other.inverted_physics if mirrored else other.physics
                    entities.append(self._car_entity(self.ENT_TEAMMATE, phys, other, self_phys))
                else:
                    entities.append(np.zeros(self.ENT_F, dtype=np.float32))
            for i in range(3):
                if i < len(opps):
                    other = opps[i]
                    phys = other.inverted_physics if mirrored else other.physics
                    entities.append(self._car_entity(self.ENT_OPPONENT, phys, other, self_phys))
                else:
                    entities.append(np.zeros(self.ENT_F, dtype=np.float32))
            for idx in self.BIG_PAD_IDX:
                entities.append(self._pad_entity(idx, np.float32(pads[idx]), self_phys))

            prev = prev_actions.get(agent)
            if prev is None:
                prev = np.zeros(8, dtype=np.float32)

            obs[agent] = np.concatenate(
                entities
                + [np.asarray(pads, dtype=np.float32) * self.PAD_TIMER_COEF,
                   self._near_small_block(mirrored, self_phys, state.boost_pad_timers),
                   np.asarray(prev, dtype=np.float32),
                   pred_feats[mirrored],
                   self._geom_wheel(car, self_phys)]
            ).astype(np.float32)
            assert obs[agent].shape == (self.OBS_SIZE,)
        return obs


def attn_obs_v1_to_v4(x: np.ndarray, pred_globals: np.ndarray) -> np.ndarray:
    """Convert AttnObs rows [N, 289] + regenerated pred globals [N, 36] to
    AttnObsV4 rows [N, 520].

    pred_globals is the [pred30, bounce5, scored1] sidecar produced by
    `ParityTest --pred-dump` from the rows' own (mirrored-frame) ball states —
    the v1 rows' 0.5s-grid pred samples contain too little to rebuild the v4
    pred features, so they are re-simulated. geom5 derives exactly from the
    stored self position; wheelContact1 is APPROXIMATED as the on_ground bit
    (1.0 -> 4/4, 0.0 -> 0/4): 1-3-wheel states read slightly wrong in the
    warm-start data but PPO sees exact C++ obs from step one.

    Inherits attn_obs_v1_to_v3's known orange-row approximations (tie-break
    order, 3308/3310 pad quirk). Distill warm-start use only.
    """
    x = np.asarray(x, dtype=np.float32)
    pred_globals = np.asarray(pred_globals, dtype=np.float32)
    n = x.shape[0]
    assert pred_globals.shape == (n, AttnObsV4.PRED_GLOBALS_F), pred_globals.shape

    v3 = attn_obs_v1_to_v3(x)
    head = v3[:, : v3.shape[1] - N_PRED_POINTS * 6]  # ents + timers + near + prev

    # geom5 from the stored (coef-scaled, mirrored) self position
    self_pos = x[:, 5:8]  # v1 self entity fields, already * POS_COEF
    pos_uu = self_pos * 2300.0
    geom = np.empty((n, 5), dtype=np.float32)
    geom[:, 0] = (4096.0 - np.abs(pos_uu[:, 0])) * AttnObsV4.POS_COEF
    geom[:, 1] = (pos_uu[:, 1] + 5120.0) * AttnObsV4.POS_COEF
    geom[:, 2] = (5120.0 - pos_uu[:, 1]) * AttnObsV4.POS_COEF
    geom[:, 3] = (2044.0 - pos_uu[:, 2]) * AttnObsV4.POS_COEF
    geom[:, 4] = (np.abs(pos_uu[:, 1]) > 5120.0).astype(np.float32)

    wheel = x[:, 21:22]  # v1 self on_ground bit ~ wheels/4

    out = np.concatenate([head, pred_globals, geom, wheel], axis=1)
    assert out.shape == (n, AttnObsV4.OBS_SIZE), out.shape
    return out.astype(np.float32)
