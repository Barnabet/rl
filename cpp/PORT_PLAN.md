# PORT_PLAN — Python rlgym-ppo env (`/workspace/bot/botlib`) → GigaLearnCPP-Leak

Date: 2026-08-09. Companion to `/workspace/cpp/BUILD_NOTES.md`.

> **Current status (2026-08-13):** the port is operational and Stage-C is
> training unguided from checkpoint `1410004084`. The later teacher experiment
> and current artifact locations are documented in
> `/workspace/bot/TEACHER_EXPERIMENT_2026-08-13.md`. In particular, the new
> 5,000-replay 1v1 corpus has not yet been converted into the C++ replay-state
> setter; the live setter still uses the older mixed-mode state corpus.

All C++ paths below are relative to `/workspace/cpp/GigaLearnCPP-Leak/` unless absolute.
Key path shorthands:
- `RLGC src` = `GigaLearnCPP/RLGymCPP/src/RLGymCPP`
- `GGL pub` = `GigaLearnCPP/src/public/GigaLearnCPP`
- `GGL priv` = `GigaLearnCPP/src/private/GigaLearnCPP`
- `RS` = `GigaLearnCPP/RLGymCPP/RocketSim/src`
- `py-tools` = `/usr/local/lib/python3.12/dist-packages/rlgym_tools`
- `py-rlgym` = `/usr/local/lib/python3.12/dist-packages/rlgym`
- `py-ppo` = `/usr/local/lib/python3.12/dist-packages/rlgym_ppo`

---

## 1. Component-by-component mapping

| Python component | C++ interface to implement / reuse | Difficulty |
|---|---|---|
| `RLGym` env + `RLGymV2GymWrapper` + rlgym-ppo proc workers | `GGL::Learner(EnvCreateFn, LearnerConfig, StepCallbackFn)` + `RLGC::EnvSet` (`GGL pub/Learner.h:41`, `RLGC src/EnvSet/EnvSet.h:14-33`) — reuse | trivial (config) |
| `V2Obs` (210-dim, RelativeDefaultObs + prev action + ball pred) | new `class V2Obs : RLGC::ObsBuilder` (`RLGC src/ObsBuilders/ObsBuilder.h:8-14`) | **hard** (the big piece) |
| `BallPredictionProvider` (rlgym_tools, RocketSim rollout) | `RocketSim::BallPredTracker` (`RS/Sim/BallPredTracker/BallPredTracker.h:7-36`) — one per arena, owned by that arena's `V2Obs` | medium |
| `TrackedLookupAction` (90-entry LUT, tick_skip 8, prev-action publish) | `RLGC::DefaultAction` (`RLGC src/ActionParsers/DefaultAction.cpp`) — **table verified identical** (§4); prev action is built-in `Player::prevAction` (`RLGC src/Gamestates/Player.h:28`); `cfg.tickSkip=8`, `cfg.actionDelay=0` (§4) | trivial |
| `shared_info["prev_actions"]` | free: `EnvSet::StepSecondHalf` passes the just-applied action into `Player::UpdateFromCar` (`RLGC src/EnvSet/EnvSet.cpp:147-164`, `Player.cpp:25`) | free |
| `LoggedCombinedReward` (weighted sum + per-component logging) | `std::vector<RLGC::WeightedReward>` in `EnvCreateResult::rewards`; per-component means auto-logged via `cfg.addRewardsToMetrics` + `saveRewards`/`lastRewards` (`GGL pub/LearnerConfig.h:52`, `RLGC src/EnvSet/EnvSet.cpp:196-235`) | easy |
| `SafeDistributeRewardsWrapper(fn, selflessness=0.6)` | `RLGC::ZeroSumReward(child, /*teamSpirit=*/0.6f, /*opponentScale=*/0.f)` — math verified identical incl. self-in-team-mean (`RLGC src/Rewards/ZeroSumReward.cpp:3-31`) | reuse |
| `GoalEventReward(aggression_bias=0.2)` | `RLGC::GoalReward(/*concedeScale=*/-0.8f)` — exact (`RLGC src/Rewards/CommonRewards.h`, `GoalReward`) | reuse |
| `AdvancedTouchReward(0.5, 1.0)` (rlgym_tools) | new `AdvancedTouchReward : RLGC::Reward` (built-in `TouchAccelReward` is NOT equivalent — it only rewards speed-ups; python rewards `|Δball vel|` any direction + touch count) | easy |
| `SpeedTowardBallReward` (clamped ≥0) | new (built-in `VelocityPlayerToBallReward` lacks the `max(0, ·)` clamp) | easy |
| `InAirReward` | `RLGC::AirReward` — exact | reuse |
| `VelocityBallToGoalReward` (target `(0, ±5120, 93)`) | new `VelocityBallToGoalRewardV2` (built-in one targets `GOAL_BACK` consts — slightly different direction vector; port exact for parity) | easy |
| `BoostChangeReward(gain=1.0, lose=0.35)` (sqrt activation) | new `BoostChangeReward : RLGC::Reward` (built-in `PickupBoostReward` covers gains only, no lose weight) | easy |
| `GoalCondition` | `RLGC::GoalScoreCondition` (`RLGC src/TerminalConditions/GoalScoreCondition.h`) | reuse |
| `NoTouchTimeoutCondition(30)` | `RLGC::NoTouchCondition(30)` — truncation, uses `deltaTime` (`NoTouchCondition.h`) | reuse |
| `TimeoutCondition(300)` | new `TimeoutCondition : RLGC::TerminalCondition` (none exists in RLGymCPP) + **raise `cfg.ppo.maxEpisodeDuration` to ≥ 300** (default 120 s truncates trajectories: `GGL pub/Learner.cpp:508`, `GGL pub/PPO/PPOLearnerConfig.h:22`) | easy |
| `WeightedSampleMutator` | `RLGC::CombinedState({{setter, weight}, ...})` (`RLGC src/StateSetters/CombinedState.h`) | reuse |
| `KickoffMutator` | `RLGC::KickoffState` (or `FuzzedKickoffState`) | reuse |
| `RandomPhysicsMutator` | `RLGC::RandomState(true, true, ...)` — similar intent, different distributions (C++ caps pos at ±3500/±4000, python samples differently); accept or port exact | easy/medium |
| `ReplayMutator` (.npy frame datasets) | new `ReplayStateSetter : RLGC::StateSetter` + offline dump of the .npy to a flat mmap-able binary (§3.2) | **medium-hard** |
| `VariableTeamSizeMutator` (per-episode 1v1/2v2/3v3) | **not portable per-episode** — team size is fixed per arena for the whole run (§3.5). Mix modes ACROSS arenas via `EnvCreateFn(index)` | medium (architectural change, harmless) |
| `zero_padding=3` (pad obs to 3v3) | inside custom `V2Obs` (pattern reference: `RLGC src/ObsBuilders/DefaultObsPadded.h`) | included in obs work |
| rlgym-ppo scalar obs standardization (`mean[0]`/`std[0]`, clip ±5) | bake frozen constants into `V2Obs`; set `cfg.standardizeObs=false` (GigaLearn's own scheme is per-dim and incompatible, §5.3) | easy but **critical** |
| wandb metrics (`BotMetricsLogger`, per-component means, shots/saves) | `cfg.sendMetrics` + `MetricSender` (+ `StepCallbackFn` with `Report::AddAvg`, see `src/ExampleMain.cpp:67-94`) | easy |
| PPO hyperparams / model sizes | `LearnerConfig` / `PPOLearnerConfig` (`GGL pub/LearnerConfig.h`, `PPOLearnerConfig.h`); `sharedHead.layerSizes = {}` disables shared head (`GGL priv/PPO/PPOLearner.cpp:54`) | trivial |
| `PPO_POLICY.pt` weight import | converter script → `POLICY.lt` / `CRITIC.lt` + `RUNNING_STATS.json` (§5) | medium |

---

## 2. The 210-dim obs builder

### 2.1 Exact layout (per agent; must match `botlib/obs.py` + `py-tools/rocket_league/obs_builders/relative_default_obs.py`)

Coefs: `POS_COEF = LIN_VEL_COEF = 1/2300`, `ANG_VEL_COEF = 1/π`, `PAD_TIMER_COEF = 1/10`, `BOOST_COEF = 1/100`.
"rel(X)" = X relative to the agent's car **non-inverted** physics (`relative_default_obs.py:69-70` — origin is always `car.physics`, even for orange).
"inv-if-orange" = mirrored (x,y negated) for orange-team agents.

| offset | len | content |
|---|---|---|
| 0 | 3 | rel(ball).pos × POS_COEF |
| 3 | 3 | rel(ball).linvel × LIN_VEL_COEF |
| 6 | 3 | rel(ball).angvel × ANG_VEL_COEF |
| 9 | 34 | boost pad timers (cooldown seconds, **inverted pad order for orange**) × 1/10 |
| 43 | 9 | partial-obs flags of self: is_holding_jump, handbrake, has_jumped, is_jumping, has_flipped, is_flipping, has_double_jumped, can_flip, air_time_since_jump |
| 52 | 20 | self car block, **absolute frame, inv-if-orange** |
| 72 | 40 | up to 2 allies (20 each), **relative frame**, zero-padded |
| 112 | 60 | 3 enemies (20 each), **relative frame**, zero-padded |
| 172 | 8 | previous parsed action (throttle, steer, pitch, yaw, roll, jump, boost, handbrake) |
| 180 | 30 | 5 ball-prediction samples at +0.5/1/2/3/5 s: (pos×POS_COEF, linvel×LIN_VEL_COEF) each, **absolute frame, inv-if-orange** |

20-float car block (`relative_default_obs.py:118-130`): pos×POS_COEF (3), forward (3), up (3), linvel×LIN_VEL_COEF (3), angvel×ANG_VEL_COEF (3), boost×1/100, demo_respawn_timer, on_ground, is_boosting, is_supersonic.

Total: 52 + 20 + 100 + 8 + 30 = **210**. (Base 52+20·3·2 = 172 per `relative_default_obs.py:41`; `EXTRA_DIMS = 8 + 5·6 = 38` per `botlib/obs.py:22`.)

Relative-frame math (`py-tools/rocket_league/math/relative.py:7-17`): with origin rotation matrix M whose **columns** are (forward, right, up):
- `rel_pos = ((p_t − p_o) · f_o, (p_t − p_o) · r_o, (p_t − p_o) · u_o)`; same for linvel (velocity **difference**), angvel (no difference, just rotated: `ω_t · f_o, …`).
- relative rotation: `M_rel = M_target @ M_origin^T`; obs uses `M_rel[:,0]` (forward) and `M_rel[:,2]` (up).
- rlgym's numpy `rotation_mtx` = `rs.RotMat.as_numpy().T` (see `py-tools/.../ball_prediction_provider.py:28,39`), i.e. numpy columns = RocketSim's forward/right/up vectors. **Write a cross-language unit test before trusting any hand-derived formula** (risk R1).

Field mappings Python→`RocketSim::CarState` (`RS/Sim/Car/Car.h:17-97`; rlgym property defs at `py-rlgym/rocket_league/api/car.py:67-92`):
- is_holding_jump → `lastControls.jump`; handbrake → `handbrakeVal`; is_boosting (`boost_active_time>0`) → `timeSpentBoosting > 0` (verify in `py-rlgym/rocket_league/sim/rocketsim_engine.py`, risk R4); is_supersonic (`supersonic_time>0`) → `isSupersonic`; on_ground (≥3 wheels) → `isOnGround`
- is_flipping → `hasFlipped && flipTime < FLIP_TORQUE_TIME`; can_flip → `!isOnGround && !lastControls.jump && has_flip`, where has_flip = `!hasDoubleJumped && !hasFlipped && airTimeSinceJump < DOUBLEJUMP_MAX_DELAY` (constants in `RS/RLConst.h`)
- pads: `state.GetBoostPadTimers(inverted)` already provides cooldown seconds in BOOST_LOCATIONS order with inverted variant (`RLGC src/Gamestates/GameState.h:59-61`, filled at `GameState.cpp:106-107`)
- inversion of a physics object = negate x and y of pos/vel/angvel (angvel: x,y also negated) exactly as rlgym `PhysicsObject.inverted()`; CarState mirroring helper exists in RLGymCPP (`StateUtil.h` — check `InvertPhys`-style helpers before writing your own).

Teammate/enemy ordering: python iterates `state.cars` dict order (blue inserted first by the mutators); C++ iterates `gs.players` (built from `arena->_cars`, an `unordered_set` — `RS/Sim/Arena/Arena.h:66`). Group allies/enemies but **sort by (team, carId)** in the obs builder for a deterministic order matching "blue cars in creation order first" (risk R5).

### 2.2 Signature to implement

```cpp
// V2Obs.h  (drop into RLGC src/ObsBuilders/ or your own dir)
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include "../../RocketSim/src/Sim/BallPredTracker/BallPredTracker.h"

namespace RLGC {
    class V2Obs : public ObsBuilder {
    public:
        static constexpr int ZERO_PADDING = 3;              // per team
        static constexpr int OBS_SIZE = 210;
        static constexpr float PRED_TIMES[5] = { 0.5f, 1.f, 2.f, 3.f, 5.f };

        // Frozen rlgym-ppo standardization (see §5.3); pass NAN,NAN to disable.
        float obsMean0, obsStd0;

        RocketSim::BallPredTracker* predTracker = nullptr;  // owns its own scratch arena
        uint64_t lastPredTickCount = UINT64_MAX;

        V2Obs(float obsMean0, float obsStd0)
            : obsMean0(obsMean0), obsStd0(obsStd0) {}
        ~V2Obs() { delete predTracker; }

        virtual void Reset(const GameState& initialState) override;   // force full re-pred
        virtual FList BuildObs(const Player& player, const GameState& state) override;
    };
}
```

Implementation notes:
- **Per-arena instance**: `EnvCreateFn` returns a fresh `V2Obs` per arena (`EnvSet` keeps one obs builder per arena — `RLGC src/EnvSet/EnvSet.cpp:83`), so the tracker is naturally per-env shared data. (Alternative home for shared data: `EnvCreateResult::userInfo`, `EnvSet.h:22`, surfaced as `GameState::userInfo`.)
- Lazy-create the tracker on first use from `state.lastArena` (`RLGC src/Gamestates/GameState.h:38`; non-null both in `EnvSet` construction probing at `EnvSet.cpp:95-99` and in `ResetArena`/`StepSecondHalf` since the state always comes from `GameState(arena)`/`UpdateFromArena`):
  `predTracker = new RocketSim::BallPredTracker(state.lastArena, /*numPredTicks=*/601);` (601 = 5 s · 120 + 1 so `GetBallStateForTime(5.0f)` is in range).
- Update once per step, not once per player: in `BuildObs`, `if (state.lastTickCount != lastPredTickCount) { predTracker->UpdatePredFromArena(state.lastArena); lastPredTickCount = state.lastTickCount; }`. In `Reset`, call `predTracker->ForceUpdateAllPred(initialState.ball ...)` (or just reset `lastPredTickCount`) so replay-teleported balls re-predict.
- Sample with `predTracker->GetBallStateForTime(PRED_TIMES[i])` (`BallPredTracker.cpp:73-79`).
- Finally apply standardization to the whole vector: `v = clamp((v - obsMean0) / obsStd0, -5.f, 5.f)`.

### 2.3 Ball-prediction feasibility — CONFIRMED

`RocketSim::BallPredTracker` (vendored, `RS/Sim/BallPredTracker/BallPredTracker.{h,cpp}`) does exactly what `rs.BallPredictor` does in Python, but incrementally:
- Its constructor makes its own **car-less scratch arena** via `Arena::Create(arena->gameMode, arena->GetArenaConfig(), arena->GetTickRate())` (`BallPredTracker.cpp:5-12`) — no need to copy arena state; `Arena::Clone(bool copyCallbacks)` also exists if ever needed (`RS/Sim/Arena/Arena.h:126`).
- `UpdatePredFromArena(arena)` reuses previous prediction when the ball followed it (sim ~8 new ticks/step); does a full 600-tick re-rollout only when the ball diverged (touch/reset) (`BallPredTracker.cpp:25-61`). Python's provider re-rolls 600 ticks every step, so C++ is strictly cheaper with identical trajectories (same engine, same tick rate).

---

## 3. Remaining components

### 3.1 Mid reward stack (phase "mid", `botlib/env.py:80-91`)

```cpp
std::vector<RLGC::WeightedReward> MakeMidRewards() {
    return {
        { new AdvancedTouchReward(0.5f, 1.0f),                                2.0f  },
        { new SpeedTowardBallReward(/*includeNegative=*/false),               0.025f},
        { new AirReward(),                                                    0.005f},
        { new VelocityBallToGoalRewardV2(),                                   0.1f  },
        { new BoostChangeReward(/*gainWeight=*/1.0f, /*loseWeight=*/0.35f),   0.5f  },
        { new ZeroSumReward(new GoalReward(/*concedeScale=*/-0.8f),
                            /*teamSpirit=*/0.6f, /*opponentScale=*/0.0f),     10.0f },
    };
}
```

New classes (all one-screen `Reward` subclasses, `RLGC src/Rewards/Reward.h:7-59`):

```cpp
// Port of rlgym_tools AdvancedTouchReward (advanced_touch_reward.py:9-36)
class AdvancedTouchReward : public RLGC::Reward {
    float touchReward, accelReward;
public:
    AdvancedTouchReward(float touchReward, float accelReward)
        : touchReward(touchReward), accelReward(accelReward) {}
    virtual float GetReward(const Player& p, const GameState& s, bool isFinal) override {
        if (!p.ballTouchedStep || !s.prev) return 0;
        float accel = (s.ball.vel - s.prev->ball.vel).Length() / CommonValues::BALL_MAX_SPEED;
        return touchReward /* ×1: no per-tick touch count in RLGymCPP, see risk R6 */
             + accel * accelReward;
    }
};

// botlib/rewards.py:176-196 (include_negative=False)
class SpeedTowardBallReward : public RLGC::Reward {
    bool includeNegative;
public:
    SpeedTowardBallReward(bool includeNegative) : includeNegative(includeNegative) {}
    virtual float GetReward(const Player& p, const GameState& s, bool isFinal) override {
        Vec toBall = s.ball.pos - p.pos;
        float dist = toBall.Length();
        if (dist < 1e-6f) return 0;
        float speed = p.vel.Dot(toBall / dist) / CommonValues::CAR_MAX_SPEED;
        return includeNegative ? speed : RS_MAX(0.f, speed);
    }
};

// botlib/rewards.py:225-241 — target point (0, ±BACK_WALL_Y, 93), NOT the GOAL_BACK consts
class VelocityBallToGoalRewardV2 : public RLGC::Reward {
public:
    virtual float GetReward(const Player& p, const GameState& s, bool isFinal) override {
        float goalY = (p.team == Team::BLUE) ? CommonValues::BACK_WALL_Y : -CommonValues::BACK_WALL_Y;
        Vec toGoal = Vec(0, goalY, 93.f) - s.ball.pos;
        float dist = toGoal.Length();
        if (dist < 1e-6f) return 0;
        return s.ball.vel.Dot(toGoal / dist) / CommonValues::BALL_MAX_SPEED;
    }
};

// Port of rlgym_tools BoostChangeReward (boost_change_reward.py:8-45); boost is 0-100 both sides
class BoostChangeReward : public RLGC::Reward {
    float gainWeight, loseWeight;
public:
    BoostChangeReward(float gainWeight, float loseWeight)
        : gainWeight(gainWeight), loseWeight(loseWeight) {}
    virtual float GetReward(const Player& p, const GameState& s, bool isFinal) override {
        if (!p.prev) return 0;   // Player::prev chain, RLGC src/Gamestates/Player.h:17
        float delta = sqrtf(0.01f * p.boost) - sqrtf(0.01f * p.prev->boost);
        return delta * (delta > 0 ? gainWeight : loseWeight);
    }
};
```

Notes:
- `ZeroSumReward(child, 0.6, 0)` ≡ `SafeDistributeRewardsWrapper(child, selflessness=0.6)`: per-player = `own·0.4 + teamMean·0.6` with teamMean including self (`ZeroSumReward.cpp:19-28`) — exactly `botlib/rewards.py:155-172`. With fixed arena team sizes there are no empty teams, so the "Safe" part is moot (that wrapper existed because replay frames could be one-sided; the C++ preprocessing filters those out, §3.2).
- `GoalReward(concedeScale=-0.8)` ≡ `GoalEventReward(aggression_bias=0.2)` (`CommonRewards.h`, `GoalReward`; `botlib/rewards.py:244-264`).
- Per-component logging comes free (`cfg.addRewardsToMetrics`); the Python `_ShotSaveTracker` prediction-based shots/saves metric can be re-done in `StepCallbackFn` by reading the tracker via the obs builder, or replaced with GigaLearn's built-in shot/save events (`EnvSet.cpp:17-29` + `Player::eventState`) — different definition, metrics-only.

### 3.2 Replay-state reset loader

**Verified real data** (`/workspace/bot/data/replays/state-mutators/`): `replay_frames_1v1.npy` shape (3261526, 179), `2v2` (3357494, 291), `3v3` (3766595, 403), all float32. Widths = `67 + 56·n` for n = 2/4/6 total players — matches the rlgym_tools serialization exactly.

**Per-frame layout** (all indices from `py-tools/rocket_league/misc/serialize.py`; `n` = num players; ReplayFrame indices lines 300-307, GameState lines 51-58, Car lines 138-166, PhysicsObject lines 241-245):

| offset | len | field |
|---|---|---|
| 0 | 6 | scoreboard (game_timer, kickoff_timer, blue_score, orange_score, go_to_kickoff, is_over) |
| 6 | 1 | episode_seconds_remaining |
| 7 | 1 | next_scoring_team (−1 = none) |
| 8 | 1 | winning_team (−1 = none) |
| 9 | 1 | num_players n |
| 10 | n | agent ids |
| 10+n | n | update ages |
| 10+2n | 8n | actions (n × 8: throttle, steer, pitch, yaw, roll, jump, boost, handbrake) |
| **G** = 10+10n | — | serialized GameState begins |
| G+0 | 1 | tick_count |
| G+1 | 1 | goal_scored |
| G+2 | 3 | config: gravity, boost_consumption, dodge_deadzone |
| G+5 | 18 | ball physics: pos(3), linvel(3), angvel(3), rot_mtx row-major (9) |
| G+23 | 34 | boost pad timers, rlgym `BOOST_LOCATIONS` order (== `CommonValues::BOOST_LOCATIONS` order, verified against `RLGC src/CommonValues.h:44-79`) |
| G+57 | 46·n | cars: [agent_id(1), car(45)] × n |

45-float car (`serialize.py:139-166`): team_num, hitbox_type, ball_touches, bump_victim_id(−1=none), demo_respawn_timer, wheels_with_contact(4), supersonic_time, boost_amount(0-100), boost_active_time, handbrake, has_jumped, is_holding_jump, is_jumping, jump_time, has_flipped, has_double_jumped, air_time_since_jump, flip_time, flip_torque(3), is_autoflipping, autoflip_timer, autoflip_direction, physics(18: pos, linvel, angvel, rot_mtx row-major).

So the frame widths: n=2 → 10+20+37(wait, see math) — concretely `10 + 2n + 8n + (57 + 46n)` = `67 + 56n` → 179 / 291 / 403. ✓

**Preprocessing step** (Python, run `nice -n 19`, one-off): for each team size, memmap the `.npy` (`numpy.lib.format.open_memmap`), keep only rows where `row[9] == 2s` and blue count == orange count == s (team_num at car offset 0; drops leaver/one-sided frames that `SafeDistributeRewardsWrapper` existed for), and write:
- `replay_frames_<s>v<s>.bin` — raw little-endian float32, `[numKept × frameWidth]`, C-order (essentially the .npy minus its header; you may even mmap the .npy directly at `offset=128` after verifying `header_length`, but a raw dump + sidecar is more robust)
- `replay_frames_<s>v<s>.json` — `{ "num_frames": N, "frame_width": W, "players_per_team": s }`

**C++ signature:**

```cpp
class ReplayStateSetter : public RLGC::StateSetter {
public:
    const float* frames;    // mmap'd, read-only (open + mmap(PROT_READ, MAP_SHARED))
    size_t numFrames, frameWidth;
    int playersPerTeam;

    ReplayStateSetter(const std::filesystem::path& binPath,
                      const std::filesystem::path& metaJsonPath);

    virtual void ResetArena(Arena* arena) override;
    // 1. idx = Math::RandInt(0, numFrames); const float* f = frames + idx*frameWidth;
    // 2. arena->ResetToRandomKickoff() first (resets pads/ball cleanly), then overwrite:
    // 3. ball: BallState{pos, vel, angVel, rotMat} from f[G+5..G+23]
    //    (row-major numpy mtx, columns = fwd/right/up — same convention caveat as obs, risk R1)
    // 4. cars: partition arena->_cars into blue/orange (sorted by car id), partition frame cars
    //    by team_num (file order), assign in order; fill CarState:
    //    pos/vel/angVel/rotMat, boost=boost_amount, timeSpentBoosting=boost_active_time,
    //    handbrakeVal=handbrake, hasJumped/isJumping/jumpTime, hasFlipped/hasDoubleJumped,
    //    airTimeSinceJump, flipTime, flipRelTorque, supersonicTime,
    //    wheelsWithContact[4] (+ isOnGround = count>=3), demoRespawnTimer (+ isDemoed = timer>0),
    //    lastControls = frame action row for that agent id (gives correct is_holding_jump obs);
    //    car->SetState(cs);      // see RandomState.cpp:36-60 for the pattern
    // 5. pads: for each i in 0..33 with timer t = f[G+23+i]:
    //    pad->SetState({ .isActive = (t == 0), .cooldown = t });
    //    map arena->GetBoostPads() order -> BOOST_LOCATIONS order by nearest position,
    //    same as _BuildBoostPadIndexMap (RLGC src/Gamestates/GameState.cpp:7-40).
    // (config floats f[G+2..5] are ignored — all our replays are standard soccar; per-frame
    //  MutatorConfig switching is possible via arena->SetMutatorConfig but unnecessary.)
};
```

RAM/IO: mmap keeps the 2.3-6 GB files off-heap; random single-frame reads (~1 KB) are page-cache friendly. Do NOT `read()` whole files (12 GB total).

### 3.3 Terminals

```cpp
class TimeoutCondition : public RLGC::TerminalCondition {
    float elapsed = 0, maxTime;
public:
    TimeoutCondition(float maxTimeSeconds) : maxTime(maxTimeSeconds) {}
    virtual void Reset(const GameState&) override { elapsed = 0; }
    virtual bool IsTerminal(const GameState& s) override {
        elapsed += s.deltaTime;          // GameState.h:24, seconds per step
        return elapsed >= maxTime;
    }
    virtual bool IsTruncation() override { return true; }
};

result.terminalConditions = {
    new GoalScoreCondition(),        // termination (bootstrap off)
    new TimeoutCondition(300.f),     // truncation
    new NoTouchCondition(30.f),      // truncation
};
```

Terminal-vs-truncation semantics are handled by `EnvSet::StepSecondHalf` (`EnvSet.cpp:167-188`). **Must also set `cfg.ppo.maxEpisodeDuration = 300` (or higher)** — the default 120 s silently truncates trajectories at `maxEpisodeDuration·(120/tickSkip)` steps (`GGL pub/Learner.cpp:508`).

### 3.4 Zero-padding

Handled entirely inside `V2Obs` (append `20`-float zero blocks up to 2 allies / 3 enemies, §2.1). `EnvSet` only requires that every arena's obs builder emits the same width — obs size is probed once from arena 0 (`EnvSet.cpp:93-103`), so padded obs is exactly what makes mixed team sizes work.

### 3.5 Variable team sizes — verdict: mix across arenas, fixed per arena

- `EnvState::Resize` runs **once**, in the `EnvSet` constructor, capturing each arena's car count and building fixed `arenaPlayerStartIdx` offsets (`RLGC src/EnvSet/EnvSet.h:47-59`, called at `EnvSet.cpp:91`); obs/actionMask buffers are `numPlayers × obsSize` fixed (`EnvSet.cpp:100-102`). A state setter that added/removed cars would corrupt the flat player indexing — there is no re-size path on reset (`EnvSet.cpp:257-289`).
- Therefore: **per-episode mode switching is impossible; per-arena mixing is fully supported** (different arenas can have different car counts; all indexing is per-arena).

Weight math (fold `VariableTeamSizeMutator`'s 0.30 kickoff/random mass into per-size totals; `botlib/env.py:58, 95-106`):
- episode share per size: 1v1 = 0.30·0.50 + 0.35 = **0.500**; 2v2 = 0.30·0.35 + 0.25 = **0.355**; 3v3 = 0.30·0.15 + 0.10 = **0.145**.

```cpp
EnvCreateResult EnvCreateFunc(int index) {
    int playersPerTeam;
    float f = index / (float)NUM_GAMES;          // e.g. cfg.numGames = 200
    if      (f < 0.500f) playersPerTeam = 1;
    else if (f < 0.855f) playersPerTeam = 2;
    else                 playersPerTeam = 3;

    auto arena = Arena::Create(GameMode::SOCCAR);
    for (int i = 0; i < playersPerTeam; i++) arena->AddCar(Team::BLUE);
    for (int i = 0; i < playersPerTeam; i++) arena->AddCar(Team::ORANGE);

    result.stateSetter = new CombinedState({
        { new ReplayStateSetter(binPath(playersPerTeam), metaPath(playersPerTeam)), 0.70f },
        { new KickoffState(),                                                       0.15f },
        { new RandomState(true, true, false),                                       0.15f },
    });  // within-arena replay share ≈ 0.35/0.50 ≈ 0.25/0.355 ≈ 0.10/0.145 ≈ 0.70 for every size
    ...
}
```

(Blue cars added before orange keeps a deterministic team layout; combine with the sorted-ordering rule in §2.1.)

---

## 4. Action table verdict: EXACT MATCH — reuse `DefaultAction` (with masking disabled for parity)

Compared programmatically: rlgym's `LookupTableAction.make_lookup_table()` (`py-rlgym/rocket_league/action_parsers/lookup_table_action.py:38-62`) vs a transcription of `RLGC::DefaultAction::DefaultAction()` (`RLGC src/ActionParsers/DefaultAction.cpp:3-59`): **both are 90×8 and identical index-for-index** (`np.array_equal == True`). No permutation needed. The only textual difference — Python's ground `throttle or boost` vs C++ plain `throttle` — is a no-op because the `boost==1 && throttle!=1` skip forces `throttle==1` whenever `boost==1`. Loop nesting orders and skip rules are identical; C++ `Action` field order `{throttle, steer, pitch, yaw, roll, jump, boost, handbrake}` (`RLGC src/BasicTypes/Action.h:5-10`) matches the 8-dim rlgym control vector.

Two behavioral deltas to handle:
1. **Action masking**: `DefaultAction::GetActionMask` masks ground/air/jump/boost actions (`DefaultAction.cpp:91-118`) and the learner applies it in the softmax (`GGL priv/PPO/PPOLearner.cpp:83-90`). Python training never masked. For imported-policy parity use:
   ```cpp
   class UnmaskedDefaultAction : public RLGC::DefaultAction {
       virtual std::vector<uint8_t> GetActionMask(const Player&, const GameState&) override {
           return std::vector<uint8_t>(GetActionAmount(), true);
       }
   };
   ```
   (Enabling the mask later is a legitimate training upgrade, but do the import/eval unmasked first.)
2. **Action delay**: Python `RepeatAction(LookupTableAction, repeats=8)` applies the new action for all 8 ticks ⇒ equivalent to `cfg.actionDelay = 0` (allowed: assert at `EnvSet.cpp:49`; first-half then steps 0 ticks). GigaLearn's example uses `actionDelay = 7` (`src/ExampleMain.cpp:107`) which delays the new action by 7 ticks — a different POMDP. Cost of `actionDelay=0`: the inference/sim overlap of `StepFirstHalf` disappears (some SPS loss). Use 0 for the port; revisit only with retraining.

`Player::prevAction` is exactly the Python `shared_info["prev_actions"]` semantics: `StepSecondHalf` stores the action applied during the step into the post-step state (`EnvSet.cpp:147-164`, `Player.cpp:25`), which is what the next `BuildObs` sees — same as `TrackedLookupAction` publishing before the engine consumes (`botlib/actions.py:23-29`). Zero after reset: `GameState(arena)` uses default-constructed actions (`GameState.h:51-53`) → prevAction = zeros, matching `botlib/actions.py:19-21`.

---

## 5. Weight import path (rlgym-ppo → GigaLearn checkpoint)

Target: `PPO_POLICY.pt` = DiscreteFF 210 → 1024×3 → 90 (`/workspace/bot/train.py:97`), `PPO_VALUE_NET.pt` = 2048/2048/1024 → 1 (`train.py:98`).

### 5.1 Architecture match

- rlgym-ppo `DiscreteFF.model` = `Sequential(Linear, ReLU, Linear, ReLU, Linear, ReLU, Linear, Softmax)` (`py-ppo/ppo/discrete_policy.py:21-30`); `ValueEstimator.model` same minus Softmax, output 1 (`py-ppo/ppo/value_estimator.py:14-28`).
- GigaLearn `GGL::Model` builds `Sequential(Linear, [LayerNorm], ReLU) × n + Linear` (`GGL priv/Util/Models.cpp:16-29`) and applies softmax **outside** the model (`GGL priv/PPO/PPOLearner.cpp:87-90`).
- ⇒ set in C++ config: `cfg.ppo.sharedHead.layerSizes = {}` (skipped via `IsValid()` check, `PPOLearner.cpp:54`, `GGL pub/Util/ModelConfig.h:29-31`); `policy.layerSizes = {1024,1024,1024}`; `critic.layerSizes = {2048,2048,1024}`; **`policy.addLayerNorm = critic.addLayerNorm = false`** (default is TRUE — `ModelConfig.h:26` — forgetting this makes module indices mismatch and load fails/garbles); activation RELU. With that, module index layout `0:Linear …6:Linear` matches DiscreteFF's exactly (Softmax is parameterless).

### 5.2 Conversion steps

1. Write `tools/convert_botlib_checkpoint.py` (adapt `tools/checkpoint_converter.py`, which already proves the torch.jit route works but predates GigaLearn's filenames):
   - Load `PPO_POLICY.pt` / `PPO_VALUE_NET.pt` state dicts from the rlgym-ppo checkpoint folder.
   - Rebuild plain `nn.Sequential`s **without** the trailing Softmax (indices 0-6 exactly as §5.1), copy weights (`model.0.weight` → `0.weight`, etc.).
   - `torch.jit.save(torch.jit.script(seq), out)` to:
     - `checkpoints/<total_ts>/POLICY.lt`
     - `checkpoints/<total_ts>/CRITIC.lt`
     (Filenames = model name uppercased + `.lt`, `GGL priv/Util/Models.h:107-117`; model names "policy"/"critic" from `PPOLearner.cpp:68,71`. No `SHARED_HEAD.lt` — no shared_head model exists when the config is empty.)
   - Do **not** produce `*_OPTIM.lt` — optimizer restarts fresh (a few recovery iterations, as the old converter warns).
2. Write `checkpoints/<total_ts>/RUNNING_STATS.json` by hand:
   ```json
   { "total_timesteps": <N>, "total_iterations": <M>,
     "return_stat": { "mean": 0.0, "var": 0.0, "count": 0 } }
   ```
   `LoadStats` unconditionally reads `j["return_stat"]` when `standardizeReturns` (default true) (`GGL pub/Learner.cpp:202-203`); format is `{mean, var, count}` (`GGL priv/Util/WelfordStat.h:46-58`). Omit `obs_stat` (we run `standardizeObs=false`). (Optionally seed mean/var/count from the Python return stats for smoother resumption.)
3. `Learner::Load()` auto-picks the highest-numbered checkpoint dir (`Learner.cpp:249-259`) and hard-errors on any parameter-size mismatch (`Models.cpp:130-143`) — a good self-check.

### 5.3 Obs standardization — must live in the obs builder

Python applies, at inference time in the worker: `obs = clip((obs − mean[0]) / std[0], −5, 5)` where `mean`/`std` come from a per-dim WelfordRunningStat but **only element [0] is used as a scalar for every feature** (`py-ppo/batched_agents/batched_agent_manager.py:234-235, 313-314`; confirmed quirk documented in `/workspace/bot/botlib/eval.py:73-77, 107`). The frozen scalars live in the rlgym-ppo checkpoint's `BOOK_KEEPING_VARS.json` under `obs_running_stats` (`py-ppo/learner.py:428-429, 536-538`).

GigaLearn's `standardizeObs` is different and incompatible: per-dim running stats, mean clamped to ±3, std floored at 0.1, **no ±5 output clip**, and it keeps adapting (`GGL pub/Learner.cpp:584-604`, `GGL pub/LearnerConfig.h:42-45`). Therefore:
- set `cfg.standardizeObs = false`,
- bake the frozen `(mean0, std0, clip ±5)` into `V2Obs` (§2.2) so the network sees bit-equivalent inputs forever (train and infer).

### 5.4 Parity validation

Use `GGL::InferUnit` (`GGL pub/Util/InferUnit.h:6-24`): construct with `new V2Obs(mean0, std0)`, `obsSize=210`, `new UnmaskedDefaultAction()`, `sharedHeadConfig={}` and the converted models folder; feed a handful of hand-set states and compare `deterministic=true` actions + softmax probs against the Python policy on the same states (export obs vectors from Python via `botlib/eval.py` plumbing). Do this **before** any training run.

---

## 6. Learner config summary for the port

```cpp
cfg.tickSkip = 8;  cfg.actionDelay = 0;                    // §4
cfg.ppo.maxEpisodeDuration = 300;                          // §3.3 (default 120 truncates!)
cfg.standardizeObs = false;                                // §5.3
cfg.ppo.sharedHead.layerSizes = {};                        // no shared head
cfg.ppo.policy.layerSizes = {1024,1024,1024};
cfg.ppo.critic.layerSizes = {2048,2048,1024};
cfg.ppo.policy.addLayerNorm = cfg.ppo.critic.addLayerNorm = false;
cfg.ppo.maskEntropy = false;                               // moot with unmasked actions
RocketSim::Init("/workspace/cpp/collision_meshes");        // per BUILD_NOTES
```

---

## 7. Open risks / unknowns

| # | Risk | Check next |
|---|---|---|
| R1 | **Rotation-matrix convention** (numpy `rotation_mtx` columns = f/r/u vs RocketSim `RotMat` storage) could silently scramble the 6 relative-rotation dims per car and the replay/ball rotm restores. | `RS/Math/MathTypes.h` (`RotMat` member layout, `operator*`, `Transpose`) and `py-rlgym/rocket_league/sim/rocketsim_engine.py` (its `rot_mat` ↔ numpy conversion); then a cross-language unit test on one hand-built state. |
| R2 | `RUNNING_STATS.json` hand-written fields: `LoadStats` uses unguarded `j["return_stat"]` / `j["total_timesteps"]` — any missing/mistyped key throws at startup; also `run_id` interplay with `sendMetrics`. | `GGL pub/Learner.cpp:185-209`; simplest mitigation: run the smoke config 1 iteration, copy its generated JSON as a template. |
| R3 | Sim-version drift: pip-rlgym's bundled RocketSim (Python training) vs vendored RocketSim 2.1.1 — boost usage, dodge deadzone, sticky-forces details change on-policy behavior slightly after import. | `python3 -c "import RocketSim; print(RocketSim.__version__)"` vs `RS/CHANGELOG.md` / git log; accept small drift, a few PPO iterations re-adapt. |
| R4 | Obs flag fidelity: `is_boosting` (= `boost_active_time > 0`) mapped to `timeSpentBoosting > 0`, and `handbrake` float vs `handbrakeVal` — engine mapping must be confirmed, else 2 of 20 dims per car block are subtly wrong. | `py-rlgym/rocket_league/sim/rocketsim_engine.py` (car state conversion) vs `RS/Sim/Car/Car.h:63-75`. |
| R5 | Player ordering: `arena->_cars` is an `unordered_set` (`RS/Sim/Arena/Arena.h:66`) — iteration order is stable per-arena in practice (pointer-hash), but ally/enemy obs order and replay car assignment must not depend on it. Mitigated by explicit sort-by-(team, carId) in §2.1/§3.2 — verify `GameState::UpdateFromArena` preserves one consistent order for `players[]`. | `RLGC src/Gamestates/GameState.cpp` (player fill loop). |
| R6 | `AdvancedTouchReward` touch count: Python multiplies by `car.ball_touches` (ticks-touched count); C++ only has booleans `ballTouchedStep`/`ballTouchedTick` (`Player.h:25-26`, set from single `ballHitInfo.tickCountWhenHit` at `Player.cpp:17-23`) → we use 1. Small reward-scale difference on multi-tick touches. | If it matters: count touches via `Car::_internalState.ballHitInfo` per tick — needs a per-tick callback; probably not worth it. |
| R7 | `arena->Step(0)` path for `actionDelay=0` — assumed no-op. | `RS/Sim/Arena/Arena.cpp` `Step()` loop bounds; smoke-test one iteration with `actionDelay=0`. |
| R8 | Replay frames may set `lastControls`-dependent obs (`is_holding_jump`) wrong on the first post-reset step if `CarState::lastControls` isn't restored from the frame's action block (§3.2 does restore it — keep it). Also `ResetToRandomKickoff` before overwrite must not leave stale `ballHitInfo`. | `RS/Sim/Car/Car.h:97`, `RS/Sim/BallHitInfo` reset behavior in `Arena::ResetToRandomKickoff`. |
| R9 | Boost-pad index mapping duplicates `_BuildBoostPadIndexMap`'s static map (it's file-static in `GameState.cpp:7-40`, not exported). Re-implement by nearest-position match; note the `(-940, 3310)` vs `(940, 3308)` asymmetric entry in `CommonValues.h:67-68` — position-match with tolerance ≥ 3 uu. | `RLGC src/Gamestates/GameState.cpp:10-40`. |
| R10 | Metrics parity: Python logged per-component signed+magnitude means and prediction-based shots/saves; GigaLearn logs sampled per-component reward means + event-tracker shots/saves (different definitions). wandb curves will not be directly comparable across the switch. | `GGL pub/Util/MetricSender.cpp` + `GigaLearnCPP/python_scripts/metric_receiver.py`; also verify the Python-3.13-embedded-interpreter gotcha from BUILD_NOTES before a long run. |

---

## 8. Suggested build order

1. `UnmaskedDefaultAction` + `TimeoutCondition` + reward classes (½ day, all trivial).
2. `V2Obs` without ball pred (172+8 dims zero-padded) + R1 unit test vs Python.
3. BallPredTracker integration (+ parity spot-check of the 30 pred dims).
4. Replay preprocessing script + `ReplayStateSetter` (+ round-trip test: dump one frame from Python, restore in C++, re-serialize state, diff).
5. `EnvCreateFunc` with mixed arena sizes; fresh-training smoke run (proves stability).
6. Weight converter + `RUNNING_STATS.json` + InferUnit parity check; then resume training on imported weights.


---

## 9. Implementation log (2026-08-09) — PORT COMPLETE, PARITY PASSED

### What was built

C++ (new target dir `BotMain/`, wired into the top-level CMake via `add_subdirectory(BotMain)`):

| file | content |
|---|---|
| `BotMain/src/BotEnv/V2Obs.{h,cpp}` | 210-dim obs builder per §2, per-arena `BallPredTracker(541 ticks)`, frozen scalar standardization (mean0/std0, clip ±5) |
| `BotMain/src/BotEnv/BotRewards.h` | `AdvancedTouchReward`, `SpeedTowardBallReward`, `VelocityBallToGoalRewardV2`, `BoostChangeReward` (all with reset-state handling for the first post-reset step) |
| `BotMain/src/BotEnv/TimeoutCondition.h` | 300 s truncation |
| `BotMain/src/BotEnv/UnmaskedDefaultAction.h` | DefaultAction with all-true mask |
| `BotMain/src/BotEnv/ReplayFrames.{h,cpp}` | mmap'd flat frame sets (shared per-path registry, `MADV_RANDOM`), frame layout constants, `ApplyReplayFrame()` (ball/cars/pads restore incl. boost-pad index map) |
| `BotMain/src/BotEnv/ReplayStateSetter.h` | uniform random frame per reset |
| `BotMain/src/BotEnv/EnvFactory.{h,cpp}` | mid reward stack (§3.1 weights), arena mode mix 0.500/0.355/0.145, per-arena CombinedState {replay .70, kickoff .15, random .15}, obs-stats JSON loading |
| `BotMain/main/BotMain.cpp` → binary **`BotTrain`** | full LearnerConfig per §6 (binary named BotTrain — `BotMain` collides with the build subdir) |
| `BotMain/main/ParityTest.cpp` → binary **`ParityTest`** | loads dumped cases, rebuilds states, emits C++ obs + policy softmax (torch::jit path AND GigaLearn InferUnit/ModelSet::Load path) |

Python (`/workspace/bot/tools/`):
- `dump_replay_frames.py` — .npy → `.bin`+`.json` (filters non-full/unequal-team frames; kept 3,261,184 / 3,357,494 / 3,766,595 frames; 342 dropped in 1v1, 0 elsewhere; 12.3 GB total in `/workspace/cpp/data/replay_states/`)
- `export_weights.py` — rlgym-ppo ckpt → `POLICY.lt`/`CRITIC.lt` (torch.jit.script'd plain Sequential, no Softmax, layernorm-free indices) + `RUNNING_STATS.json` (return_stat seeded from `reward_running_stats`) + `/workspace/cpp/data/obs_stats.json` (frozen mean0/std0)
- `parity_dump.py` / `parity_compare.py` — the §5.4 parity harness

### Parity results (checkpoint 130015318, 9 states × all team sizes, 36 agents)

Max |diff| per obs block, over raw AND standardized obs:
ball_rel 2.4e-7 · pads 0 · flags 0 · self 2.4e-7 · allies 4.8e-7 · enemies 4.8e-7 · prev_action 0 · **ball_pred 2.4e-7** (pip RocketSim 2.2.1 vs vendored 2.1.1 produced bit-near-identical rollouts — risk R3 did not materialize on these states).
Policy softmax max |diff| 2.6e-8; argmax agreement 36/36 via torch::jit AND via GigaLearn's `ModelSet::Load`+InferUnit deterministic action. **PARITY PASSED** at float32 epsilon; no dims needed the loose tolerance.

### Spec deviations found/made (IMPORTANT)

1. **§2 pred times are wrong in the plan (and in botlib/obs.py's comment)**: python `BallPredictionProvider`'s list has `prediction[0] == CURRENT ball state` (verified empirically), so `PRED_SAMPLE_IDXS (0,1,3,5,9)` = **t = 0, 0.5, 1.5, 2.5, 4.5 s** — not 0.5/1/2/3/5. C++ uses predData ticks {0, 60, 180, 300, 540}, tracker length 541.
2. **`GameState::GetBoostPadTimers(inverted)` is swapped** in this GigaLearn version (returns Inv for non-inverted and vice versa). V2Obs reads the `boostPadTimers`/`boostPadTimersInv` fields directly.
3. `ApplyReplayFrame` restores **only `lastControls.jump`** from the frame's `is_holding_jump` (not the whole action row §3.2 suggested) — exactly matching python's `RocketSimEngine._set_car_state`.
4. `cfg.ppo.entropyScale = 0.01 × ln(90) ≈ 0.045`: GigaLearn normalizes entropy by log(numActions); python's `ppo_ent_coef=0.01` is on raw nats. This keeps the effective entropy loss identical.
5. `AdvancedTouchReward` uses touch count 1 (known R6 limitation).
6. Smoke config epochs/minibatch are CLI-overridable; defaults epochs=3, miniBatch=25k, tsPerItr=50k match train.py.
7. `cfg.ppo.maxEpisodeDuration = 320` (> the 300 s TimeoutCondition).

### Smoke train (PASS)

`BotTrain --games 24 --ts-per-itr 12000 --minibatch 6000 --epochs 1`, nice -19, 7 min, alongside the live Python run + eval daemon:
- Loaded `/workspace/cpp/data/checkpoints/130015318` (optimizer-reset warnings expected), obs size 210, action amount 90, resumed totals at 130M.
- **Collection ~26.5-28.4k SPS, Overall ~17.4-22.3k SPS** (~7.7M steps in 7 min with the tiny debug batch).
- Average Step Reward ≈ +0.008, Policy Update Magnitude ≈ 0.0065 (small ⇒ near the loaded optimum, consistent with a genuine resume; note the run's real policy entropy is legitimately ~0.96 normalized — verified against python probs).
- Auto-save at 135,001,936 worked (models+optims+stats); that smoke checkpoint was deleted afterwards so real runs resume from the clean import.
- Note: GigaLearn only trains on completed episodes per iteration, so tiny smoke iterations bias episode stats; not meaningful vs python's `policy_average_reward`.

### How to run

```bash
# 0) Build (top-level CMake now includes BotMain/)
cd /workspace/cpp/GigaLearnCPP-Leak/build
nice -n 19 cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
nice -n 19 make -j3 BotTrain ParityTest

# 1) Replay datasets (.npy -> flat bin, ~3 min, once)
nice -n 19 ionice -c3 python3 tools/dump_replay_frames.py

# 2) Convert newest rlgym-ppo checkpoint (writes /workspace/cpp/data/checkpoints/<ts>/ + obs_stats.json)
cd /workspace/bot && nice -n 19 python3 tools/export_weights.py            # or pass a specific ckpt dir

# 3) Parity check (rerun after any obs/state-restore change!)
cd /workspace/bot && nice -n 19 python3 tools/parity_dump.py --checkpoint <same ckpt dir as step 2>
cd /workspace/cpp && nice -n 19 ./GigaLearnCPP-Leak/build/ParityTest \
  data/parity/cases.json data/parity/cpp_out.json data/checkpoints/<ts>
python3 /workspace/bot/tools/parity_compare.py   # exits 0 + "PARITY PASSED" on success

# 4) Train (auto-resumes newest checkpoint in /workspace/cpp/data/checkpoints)
cd /workspace/cpp && nice -n 19 ./GigaLearnCPP-Leak/build/BotTrain 2>&1 | grep -v tcsetattr
#    smoke variant: --games 24 --ts-per-itr 12000 --minibatch 6000 --epochs 1
#    flags: --games N --ts-per-itr N --minibatch N --epochs N --ts-per-save N
#           --send-metrics 0/1 --checkpoints DIR --obs-stats PATH --replay-dir DIR
#    headless: no TTY -> no 'Q' quit; rely on tsPerSave + kill (tcsetattr spam is harmless)
```

Remaining known gaps: `sendMetrics` untested (Python 3.13 embedded-interpreter gotcha from BUILD_NOTES still unverified); shots/saves metric not ported (GigaLearn's built-in event tracker differs by definition); R6 touch-count scale.


---

## 10. Stage-B run (2026-08-09) — fresh weights, goal-dominant rewards

Python run stopped; pod dedicated to C++ training. Launched `BotTrain` FRESH (empty
checkpoint dir — the 130M import at `data/checkpoints/130015318` is deliberately NOT
loaded; it lives outside the stageb folder). Rationale: reward economics were
touch-dominated ~50:1 over goals for the bot's whole life.

### Config changes vs §9 (as compiled in BotMain/main/BotMain.cpp + EnvFactory.cpp)

Reward stack (`MakeStageBRewards`, same components, inverted weights):
| component | weight (was) |
|---|---|
| ZeroSumReward(GoalReward(-0.8), teamSpirit 0.6, opp 0) | **30** (10) |
| AdvancedTouchReward(0.5, 1.0) | **0.3** (2.0) |
| VelocityBallToGoalRewardV2 | **0.5** (0.1) |
| SpeedTowardBallReward(clamped>=0) | **0.05** (0.025) |
| AirReward | **0.0075** (0.005) |
| BoostChangeReward(1.0, 0.35) | **0.25** (0.5) |

- gamma 0.9953897 (10 s half-life at 15 Hz; was 0.99080)
- numGames 144 (golden-ratio interleaved modes: 73 1v1 / 51 2v2 / 20 3v3 = 470 players/step;
  interleave replaces the contiguous §3.5 split so the skill tracker's small EnvSet
  gets a mode mix too — aggregate proportions unchanged)
- checkpoints: `/workspace/cpp/data/checkpoints/stageb/`, tsPerSave 10M, checkpointsToKeep -1 (keep all)
- everything else per §6/§9: obs 210 + frozen mean0=0.2087/std0=0.5446, 90 actions unmasked,
  tickSkip 8, actionDelay 0, entropyScale 0.045, lr 3e-4, policy 1024x3 / critic 2048/2048/1024,
  epochs 3, tsPerItr 50k, miniBatch 25k, replay .70/kickoff .15/random .15

### Opponent pool findings (GigaLearn leak)

The leak has TWO related mechanisms, both enabled:
1. **Past-self opponents** — `savePolicyVersions` + `tsPerVersion=10M` + `maxOldVersions=32`
   (pool persisted under `<checkpoints>/stageb/policy_versions/<ts>/`), plus
   `trainAgainstOldVersions=true` + `trainAgainstOldChance=0.15`: each iteration has a 15%
   chance that ONE uniformly-random past version plays one whole team in all arenas; only
   current-policy players' experience enters PPO.
2. **ELO skill tracker** — `skillTracker.enabled=true` (numArenas 12, updateInterval 16,
   simTime 45 s, ratingInc 5): separate eval EnvSet (fuzzed kickoffs, goal-only terminals)
   plays current vs a random past version and maintains per-mode ELO ("Rating/1v1" etc.),
   persisted in RUNNING_STATS.json / policy_versions STATS.json.

**No ELO-GATED opponent selection exists in the leak**: opponent choice is uniform over the
saved pool (Learner.cpp:534 and PolicyVersionManager.cpp:181 both `Math::RandInt`); ELO is
measurement-only. Enabled the above as the closest supported combination.

### Checkpoint layout (for the Python eval harness watching the dir)

`/workspace/cpp/data/checkpoints/stageb/<total_timesteps>/`:
- `POLICY.lt` — torch.jit-loadable policy (Linear 210->1024->1024->1024->90, ReLU, NO softmax — apply softmax over the 90 logits; obs must be standardized with obs_stats.json: clip((obs-mean0)/std0, ±5))
- `CRITIC.lt`, `POLICY_OPTIM.lt`, `CRITIC_OPTIM.lt`, `RUNNING_STATS.json` (total_timesteps, total_iterations, return_stat, skill_ratings)
Plus `policy_versions/<ts>/{POLICY.lt, STATS.json}` for the opponent pool.

### Launch

```bash
cd /workspace/cpp && nohup bash -c \
  './GigaLearnCPP-Leak/build/BotTrain 2>&1 | stdbuf -oL grep -v tcsetattr > /workspace/cpp/data/stageb.log' &
```
Startup verified: "No checkpoints found, starting new model", "Loaded 0 versions(s)",
obs 210 / actions 90, CUDA. SPS: see log; early iterations ~29k overall.


### 10.1 Telemetry + config patches (2026-08-09, second restart)

**Root cause found for "silent" skill tracker**: the leak's `KeyPressDetector` busy-loops
without a TTY, perror-flooding stderr with "tcsetattr" lines; merged pipe output produced
stdout log lines containing "tcsetattr", which the `grep -v tcsetattr` launcher filter then
DELETED — ~97% of RG_LOG lines were being destroyed (measured 2/69 marker lines surviving).
The opponent pool + ELO skill tracker had been running correctly the whole time.
Fixed at the source: `KeyPressDetector.cpp` now sleeps forever when `!isatty(0)`; launcher
no longer pipes through grep; logs are complete.

Changes:
- `BotMain/main/BotMain.cpp` StepCallback: per-component reward telemetry — per step/arena,
  weight x mean-over-agents (signed and |.|) of each component re-evaluated on the post-step
  state (all components are pure), averaged per iteration (python LoggedCombinedReward semantics).
- `Learner.cpp` (patch): after each iteration report block, prints sorted parseable lines
  `Reward/<Name>: <x.xxxxxx>` and `RewardMag/<Name>: <x.xxxxxx>` (fixed 6 decimals).
  Names: GoalReward, AdvancedTouch, VelocityBallToGoal, SpeedTowardBall, InAir, BoostChange.
- Reward weights now load from `/workspace/cpp/data/reward_weights.json` (flat keys = names
  above + `concedeScale`, `teamSpirit`); missing file/keys -> hardcoded defaults + WARNING.
  Effective weights printed at startup as `RewardWeight/<Name>: <value>`. Anneal = edit JSON
  + restart (auto-resumes); `--reward-weights PATH` overrides the file path.
- Bootstrap weights (current file + defaults): GoalReward 30, **AdvancedTouch 2.5**,
  VelocityBallToGoal 0.5, SpeedTowardBall 0.05, InAir 0.0075, **BoostChange 0.05**,
  concedeScale -0.8, teamSpirit 0.6. (Touch raised / boost slashed after probes showed
  touch_rate 0.0 at 40M — boost shaping was 52% of the reward budget.)
- `PolicyVersionManager.cpp`: startup + first-iteration diagnostics (pool/skill settings).

Restart verified: resumed from `stageb/50047245`, "Loaded 6 versions(s)", skill tracker
ENABLED, Reward/RewardMag lines in every iteration report, zero tcsetattr lines.
Launcher is now: `cd /workspace/cpp && nohup ./GigaLearnCPP-Leak/build/BotTrain > /workspace/cpp/data/stageb.log 2>&1 &`
(previous log rotated to stageb.log.1).
