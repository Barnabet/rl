# Public reward configurations — mined 2026-08-12

Sources: Necto's `training/reward.py` (Rolv-Arild), ZealanL's RLGym-PPO-Guide
(`rewards.md`, `making_a_good_bot.md`). Both cited in overall-project-plan.md §9.

## Necto — actual shipped weights

**ATTRIBUTION CORRECTED:** I first labelled this "GC1-tier, ~250,000 hours". That
is **Nexto's** stat. Necto is the 2022 RLBot champion at roughly **Diamond**.
Necto's weights are therefore NOT a target to copy. What survives the correction
is stronger anyway: a *weak* 2022 bot could hit hard and aerial, and ours cannot
at 1.19B steps — so we are missing basics, not top-tier secrets.

| component | weight | note |
|---|---|---|
| goal | **10** | |
| win_prob | 10 | score differential × time remaining |
| goal_dist | 10 | exponential decay, ball→opponent net |
| goal_speed_bonus | 2.5 | |
| goal_dist_bonus | 2.5 | |
| demo | 8 | split +4 / −4 |
| **touch_height** | **3** | *"ball is ~z=150 on top of car, so 1s of dribbling = 1 reward"*; × wall-distance factor |
| **touch_accel** | **0.5** | ball Δvelocity magnitude / max speed |
| flip_reset | 10 | |
| boost_gain | 1.5 | sqrt-normalized |
| boost_lose | 0.8 | penalty below goal height |
| dist (to ball) | 0.25 | |
| align | 0.25 | |
| ang_vel | 0.005 | |
| **touch_grass** | 0.005 | **penalty** for ground contact at low height |
| opponent_punish | 1 | |
| team_spirit | 0.6 | same as ours |

**Two things to sit with.**

1. **Necto weights touch HEIGHT 6× more than touch ACCELERATION** (3 vs 0.5), and
   additionally *penalises* being on the ground. That combination is the aerial
   pressure. We have neither component, and never did — `MakeStageBRewards` has no
   height term at all.

2. **Necto never strips shaping**, and neither does Seer (16 components, kept to
   the end, goal weight *raised* gradually rather than others removed). Our plan's
   "Late (2B+): strip shaping progressively" is not what either reference
   implementation actually does.

## ZealanL's RLGym-PPO-Guide

Example combined reward:

    InAirReward()             0.002
    SpeedTowardBallReward()   0.01
    VelocityBallToGoalReward()0.1
    EventReward(team_goal=1, concede=-1, demo=0.1)  10.0

Aerial reward (the `min` is the anti-farm trick — you must have BOTH air time and
ball height, so jumping in place pays nothing and a high ball you aren't going for
pays nothing):

    MAX_TIME_IN_AIR = 1.75
    air_time_frac = min(player.air_time, MAX_TIME_IN_AIR) / MAX_TIME_IN_AIR
    height_frac   = ball.position[2] / CEILING_Z
    reward        = min(air_time_frac, height_frac)

Direct quotes bearing on our situation:

- **"Don't give massive goal rewards!"** — weighting goals too heavily *"slows down
  learning and decreases exploration."*
- **"If your bot stops jumping, increase the AirReward!"** — *"bots naturally abandon
  difficult aerial mechanics unless incentivized."*
- Hard hits: use **velocity-based touch scaling** — *"slight pushes yield minimal
  reward; a strong shot will give lots of reward."*
- Every component should output in [-1, 1] so its weight alone sets its influence.
- Middle stage: drop LR to ~1e-4 (we are at 5e-5 via the controller — consistent).
- Plateaus: *"no changes on the graphs often means it is slowly improving at
  everything"*; measure with old-vs-current external evals (we do — kpi270c/nexto).

## Ours, for comparison (reward_weights_goalonly.json, live since 660M)

    GoalReward 30.0   AdvancedTouch 0   VelocityBallToGoal 0   SpeedTowardBall 0
    FaceBall 0        InAir 0           BoostChange 0
    concedeScale -0.8   teamSpirit 0.6

**Goal weight 30 as 100% of the signal, versus Necto's 10 as one of sixteen
components.** By the guide's own rule this is the "massive goal reward" that
*decreases exploration* — which is the symptom we are actually observing
(plateau + no mechanics), not a coincidence.

We DID have hit-strength scaling and deleted it: `EnvFactory.cpp:98` constructs
`AdvancedTouchReward(0.5f, 1.0f)` — flat touch 0.5, **accel-scaled 1.0** — and the
goal-only file zeroes the whole component. Louis's objection was touch-farming, but
the accel term IS the anti-farming mechanism; zeroing `touchReward` and keeping
`accelReward` gives exactly what he wanted.

## Gaps, ranked by how directly they explain "can't hit hard, can't aerial"

1. **No hit-strength reward** (had it, deleted it at 660M) → can't hit hard.
2. **No touch-height reward** (never had it; Necto's is weighted 3, its largest
   non-event term) → no aerial pressure.
3. **No air reward** (`InAir` zeroed) → guide says bots abandon aerials without it.
4. **Goal weight 30 as the sole signal** → guide says this suppresses exploration.
5. **No drill states** — plan §4.6 wants ~15% aerial/save/wall drills; we run 15%
   `RandomState` instead. Seer implements exactly this (AirPractice / GoaliePractice
   / WallPractice, 5% each) — see the second sweep below.
   **WITHDRAWN:** the plan's claim that *"the ETH Seer never learned aerials in 20
   simulated years"* is unverified. I read the thesis's exploration and conclusion
   sections and found no such statement; what is there is an AirPractice setter
   explicitly for aerial training. I cited that line as evidence twice before
   checking it. Do not reuse it.

---

# Second sweep (2026-08-12, after Louis pushed back that the first was shallow)

The first pass was two pages and two failed fetches. It missed the current
standard library and everything post-2022. Corrected below.

## rlgym-tools — the CURRENT standard reward library

`rlgym_tools/rocket_league/reward_functions/` contains:

    advanced_touch_reward.py     aerial_distance_reward.py    ball_travel_reward.py
    boost_change_reward.py       boost_keep_reward.py         demo_reward.py
    episode_end_reward.py        flip_reset_reward.py         goal_prob_reward.py
    stack_reward.py              wavedash_reward.py           velocity_player_to_ball_reward.py
    distribute_rewards_wrapper.py    auto_reward_normalizer/

**Mechanical-skill rewards exist and are maintained: aerial, flip reset,
wavedash.** We have none of them. There is also an `auto_reward_normalizer`,
which is directly relevant to eiddor's warning that rewards fight each other.

### AerialDistanceReward — the direct answer to "can't aerial"

    RAMP_HEIGHT = 256
    touch_height_weight=1.0, car_distance_weight=1.0, ball_distance_weight=1.0
    distance_normalization = 1 / BACK_WALL_Y

    - First aerial touch rewarded by HEIGHT: max(0, weighted_avg(car_z, ball_z) - RAMP_HEIGHT)
    - CONSECUTIVE touches by the same agent rewarded by DISTANCE TRAVELLED
      (car distance + ball distance) accumulated since the last aerial touch
    - Resets to 0 when the car drops below RAMP_HEIGHT, or another player touches

The second clause is effectively an **air-dribble reward**: it only pays if you
stay airborne AND keep travelling with the ball. Much better than the plan's
"height x air-time" — height alone can be farmed by hitting high balls off the
wall, this cannot.

### AdvancedTouchReward (current upstream)

    touch_reward=1.0, acceleration_reward=0.0, use_touch_count=True

Upstream defaults acceleration OFF. Our port used `(0.5f, 1.0f)` — flat 0.5,
accel 1.0 — which is a *better* configuration than upstream's default, and we
deleted it at 660M.

## Seer thesis (2022, ETH, Neville Walo) — full text now read

**State setters, Table 3.6 — the exploration half of the answer:**

    Replay 0.70 | Kickoff 0.10 | GoaliePractice 0.05 | WallPractice 0.05
    AirPractice 0.05 | Random 0.05

> **AirPractice**: "the game is reset to a state in which the ball is flying in
> the air and the cars are positioned on the ground. This reset is intended to
> promote aerial training."

Ours: Replay 0.70 / Kickoff 0.15 / **Random 0.15**. Seer spends that last 15% on
three targeted drills; we spend it on random states.

**Reward table — 16 components, never stripped:**

    GoalScored 1.25->1.45 [0,1.5]   BoostDifference 0.1   BallTouch 0.1   Demo 0.3
    DistancePlayerBall 0.0025   DistanceBallGoal 0.0025   AlignBallGoal 0.0025
    ForwardVelocity 0.0015   ClosestToBall/TouchedLast/BehindBall/
    VelocityPlayerToBall/BoostAmount 0.00125   FacingBall/Velocity 0.000625
    Kickoff 0.1

Per-step weights look negligible next to a 1.25 goal, but they pay EVERY step:
0.0025 x ~450 steps/episode ~= 1.1, i.e. goal-comparable. **The stack is balanced,
not goal-dominated.** Goal weight was RAISED gradually 1.25 -> 1.45 across
training; dense rewards were never removed.

**The unfarmable "hit it hard" signal:**

    R_goal = 1.0 + 0.5 * ||v_ball||^2 / v_ball_max^2

Pays more for scoring with a fast ball. Cannot be farmed, because it only pays on
goals — no touch-farming, no dribble-milking. This is what Louis wanted from
AdvancedTouch without the failure mode he objected to.

Entropy coefficient: 0.01 -> 0.005 over training (ours at 0.008 sits inside that).

**CORRECTION:** our plan claims Seer "never learned aerials in 20 simulated
years". I read the exploration and conclusion sections and found no such claim —
what is there is an AirPractice setter explicitly for aerial training. I had been
citing that line as evidence; it is WITHDRAWN as unverified. The thesis's own
future work says the key lever is COMPUTE SCALE and explicitly disclaims that its
rewards/architecture are optimal.

## Post-2022 — what actually changed

- **Replay pretraining is the current edge** (Rolv-Arild/replay-pretraining).
  Learn controls from human replays -> BC prior -> continue with PPO, optionally
  with a KL penalty toward the prior to keep SSL-like actions. Used most notably
  by **Ripple**. Public repos exist (RLCarInputSolver for input recovery, large
  public replay corpora).
- **Lucy-SKG (2023)** — reward-design work: Kinesthetic Reward Combination
  `R_c = sgn(r) * n-th-root(prod|R_i|)` instead of linear sums, plus "Touch
  Ball-to-Goal Acceleration" replacing Necto's Touch Ball Acceleration.
  **NUMBERS CORRECTED after Louis flagged them as alarming — my first pass was
  wrong and the corrected version is far less dramatic:**
    * Trained **1B steps**, NOT 200M. (The "beat a 1B-step Necto by step 200M,
      ~5x sample efficiency" line was a page-summariser garble of a learning
      curve.) We are at 1.19B — **comparable scale, not 6x behind.**
    * Evaluation is **300 single-goal 2v2 matches, first scorer wins** — a
      kickoff-to-first-goal sprint, not a real match. It rewards whoever is
      fastest off kickoff and compresses rotation/defence/recovery out of the
      measurement. 300-4 vs Nexto and 300-54 vs Necto are MATCH WINS in that
      format; the weaker bot (Necto) stealing more sprints than the stronger one
      (Nexto) is itself a sign the metric is noisy about real skill.
    * **Authors' own caveat:** *"in-game behaviors of such models are not yet
      challenging for humans"* — which is why they never evaluated against humans.
  LESSON: do not quote a headline number from a summariser without reading the
  evaluation protocol. KRC remains worth an A/B (the plan already lists it as an
  experiment track); it is NOT evidence that others are 5x more sample-efficient.
- **Slater (2025 champion) and LeBot+ (2024)**: NO public technical detail found.
  Confirms the plan's claim that this tier lives in Discord only.

## Bottom line for our situation

The bot cannot hit hard or aerial because **no signal has ever rewarded either**,
and since 660M no signal has rewarded anything except the goal itself. Three
independent sources converge on the same fix, in this order:

1. **Drill state setters** (Seer's AirPractice/Goalie/Wall) — pure exploration
   change, touches no reward interactions, so it is the safe first move.
2. **AerialDistanceReward** from rlgym-tools — the aerial/air-dribble signal.
3. **Goal speed bonus** `1.0 + 0.5*(v/vmax)^2` — unfarmable power signal.

Sequenced one at a time per eiddor (RLGym Discord): *"everything works with or
against everything else. A reward can be good but if you have another reward
that is telling the agent something different, then you will have a problem."*
