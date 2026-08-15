# Reward stack v2 — spec for the aerial/power fix

> **Current-lineage note (2026-08-13):** reward weights remain
> `reward_weights_v3.json`, but the canonical run is now unguided
> `stagec-r12-no-teacher` from `stagec/1410004084`. The replay-teacher trial did
> not change this reward decision. Its guided checkpoint is isolated under
> `stagec-teacher`; see `TEACHER_EXPERIMENT_2026-08-13.md`.

Written 2026-08-12 after the research sweep (`research/public/reward-configs-mined.md`).
Purpose: give the bot signals for the two things it demonstrably cannot do — **hit
the ball hard** and **play in the air** — without reintroducing the touch-farming
that goal-only was adopted to escape.

**Approach: warm-start, not restart.** ZealanL's guide: *"Add complex rewards
(flip resets) only when bot has baseline competency."* Our bot has that — it
scores, saves, and beats its own 270M ancestor ~85%. This is the moment the
community says to add mechanical rewards, so restarting would mean spending ~20
days rebuilding ground play to arrive back here.

---

## Design rules (each with its source)

1. **Every component outputs in [-1, 1]** so its weight alone determines influence.
   (ZealanL)
2. **Zero-sum only where the opponent benefits from preventing it** — goals yes;
   movement/mechanics no. A wrongly zero-summed reward "adds noise and slows
   learning." (ZealanL)
3. **Never strip components; anneal weights instead.** Seer kept all 16 to the end
   and raised the goal weight 1.25 → 1.45. Necto never strips either. Our
   strip-to-goal-only at 660M is the thing being undone here.
4. **Per-step rewards must be sized against episode length, not against event
   rewards.** At 430 steps/episode a weight of `w` yields `430w` income per
   episode; a goal yields 30. So `w = 0.007` ≈ 10% of goal income. Seer's
   "negligible" 0.0025 weights integrate to ~1.1 vs a 1.25 goal — parity, by design.
5. **Change one thing at a time.** eiddor (RLGym Discord): *"everything works with
   or against everything else. A reward can be good but if you have another reward
   telling the agent something different, then you will have a problem."*

## Measured baseline (1220M, goal-only) — what the arms must beat

    ball_speed 890      car_speed 971      air_fraction 0.199
    touch_rate 0.0126   goals/min 2.06     shots/min 2.89   saves/min 2.06
    episode 430 steps   ~5.4 touches/episode   ~86 air-steps/episode
    kpi270c 88.5%       nexto 11.5%

---

## Components

### Keep (already implemented)

| component | weight | rationale |
|---|---|---|
| `GoalReward` (zero-sum, teamSpirit 0.6) | **30** | established scale; concedeScale −0.8 = plan's aggression bias `−goal×(1−b)`, b=0.2 |

### Modify

**`GoalReward` + speed bonus** — Seer eq. 3.1:

    R_goal = 1.0 + 0.5 * ||v_ball||^2 / v_ball_max^2      (scored)
    R_goal = concedeScale                                  (conceded)

Range [0, 1.5] scored. **This is the unfarmable power signal**: it pays for
scoring *hard*, and cannot be farmed because it only pays on goals. It is what
Louis wanted from AdvancedTouch without the failure mode he rejected.

**`AdvancedTouchReward(0.0f, 1.0f)` — accel only, flat touch ZEROED.**
We ran `(0.5f, 1.0f)` until 660M and deleted the whole component. The flat 0.5 is
what enabled touch-farming; the accel term is the anti-farm mechanism. Keeping
accel alone gives hit-strength with no farming incentive.
Output ≈ [0, 1] (|Δv_ball|/BALL_MAX_SPEED). At 5.4 touches/episode and mean accel
~0.25, weight `w` yields ~1.35w income.
**Proposed weight 2.0** → ~2.7/episode ≈ 9% of goal income.

### Port from rlgym-tools (new C++ work)

**`AerialDistanceReward`** — the aerial/air-dribble signal.

    RAMP_HEIGHT = 256, distance_normalization = 1/BACK_WALL_Y (5120)
    first aerial touch  -> max(0, weighted_avg(car_z, ball_z) - 256) / 5120
    consecutive touches -> (car_dist + ball_dist travelled since last) / 5120
    resets when the car drops below 256, or another player touches

Range ≈ [0, 2]. Height alone can be farmed off wall-shots; the distance clause
cannot — it only pays if you *stay* airborne and keep travelling with the ball.
**Proposed weight 3.0.** Income starts at ~0 (we never touch high) and grows as
the behaviour appears, so this weight is a pull, not a subsidy.

**`AirReward`** (exists, currently zeroed) — anti-jump-forgetting only.
ZealanL: *"If your bot stops jumping, increase the AirReward."*
Output [0,1]/step. At 86 air-steps/episode, weight `w` yields 86w.
**Proposed weight 0.01** → ~0.86/episode ≈ 3% of goal. Deliberately small: the
plan warns height/air rewards cause jump-spam and wall-shot farming.

**`AirPracticeState`** (new state setter) — Seer §3.10: *"the ball is flying in
the air and the cars are positioned on the ground; intended to promote aerial
training."* This is the half that reward alone cannot supply: it **forces** aerial
situations regardless of what the policy currently prefers.

    current:  Replay 0.70 | Kickoff 0.15 | Random 0.15
    proposed: Replay 0.70 | Kickoff 0.10 | AirPractice 0.10 | Random 0.10

(Seer also has GoaliePractice and WallPractice at 0.05 each. Deferred — aerial is
the identified gap, and one new state class is cheaper to validate than three.)

### Explicitly NOT included, with reasons

- **Flat touch reward** — the farming mechanism Louis rejected. Accel-only covers it.
- **`SpeedTowardBall`** — Louis: teaches ball-chasing. Not needed at baseline competency.
- **`VelocityBallToGoal`** — we established it is a raw velocity projection at the
  goal centre that pays for blasting at the keeper. If reinstated it should be
  Lucy-SKG's **Touch Ball-to-Goal Acceleration** instead (accel *toward* goal),
  which is a different component and a separate experiment.
- **`FaceBall`, `BoostChange`** — held for a later arm; boost matters for aerials
  but adding it now confounds the aerial test.

---

## The arms (each ~20M steps ≈ 1 h, all warm-started from the same checkpoint)

| arm | rewards | state setters | tests |
|---|---|---|---|
| **0** control | goal 30 (no bonus) | current | baseline — already measured, no run needed |
| **A** power | goal 30 **+speed bonus**, AdvTouch(0,1) w=2 | current | does it hit harder? |
| **B** aerial | goal 30, AerialDistance w=3, Air w=0.01 | **+AirPractice 0.10** | does it go up? |
| **C** both | A + B | +AirPractice 0.10 | do they interact badly? (eiddor's warning) |

Run A and B before C. If either alone fails, C tells us nothing.

## How the arms are judged — behaviour, not win rate

Win rate needs ~100M steps and 4-hour pooled windows. **Behaviour moves in 10–20M
steps and has far lower noise**, which is what makes this affordable.

| metric | baseline | success looks like |
|---|---|---|
| `game/ball_speed` | 890 | **↑** for arm A |
| `game/touch_height` *(NEW — must instrument)* | — | **↑** for arm B |
| `game/aerial_touch_rate` *(NEW — touches above RAMP_HEIGHT)* | ~0 | **↑** for arm B |
| `game/air_fraction` | 0.199 | ↑ modestly; **>0.45 = jump-spam, reject** |
| `game/touch_rate` | 0.0126 | **flat** — a large rise means farming |
| `game/goals_per_minute` | 2.06 | **not down** |
| `kpi270c` (200 games) | 88.5% | **not below ~80%** — guards against wrecking ground play |

**Required instrumentation before any arm runs:** touch height and aerial-touch
rate. Without them arm B is unreadable, and shipping a change we cannot measure is
the mistake that produced this whole situation.

## After the arms

Commit to the winning mix and run long. Per rule 3 the stack then stays fixed and
only *weights* anneal — specifically the goal weight rises over training (Seer's
1.25 → 1.45 pattern), and nothing gets removed.

## Open questions for Louis

1. `AerialDistanceReward` weight 3.0 is a guess — its income is ~0 today and grows
   with the behaviour, so it is self-limiting, but it is the least-grounded number
   in this spec.
2. Keep `--ent 0.008`? Entropy is now 0.509. Higher entropy helps discover a new
   skill; Seer ran 0.01 → 0.005. Current setting sits inside that range.
3. Which checkpoint to warm-start all arms from. Recommend the latest — most
   trained, and its raised entropy is an advantage for learning something new.

---

# RESULTS AND DECISION — 2026-08-13 02:xxZ

Six arms, each 20M steps warm-started from `stagec/1230013476`, identical
hyperparameters and opponent pool, judged on 200-episode behavioural probes
against a **3-run control noise floor**.

## What was actually measured

| arm | extra signal | density | touch_accel vs control | other real effects |
|---|---|---|---|---|
| control | — | 1/episode | 1467.1 (sd 9.5 over 3 probes) | — |
| **B2** | aerial reward | *(inert — see bug)* | ~0 | air_fraction +0.014 |
| **B1** | AirPractice state setter | 1/episode | **+37** | none |
| **C1** | boost | most steps | **+104** | touch_height +4.9 |
| **A3** | goal-directed touch accel | ~5/episode | **+180** | none |
| **D1** | boost | most steps | **+196** | shots +0.50, saves +0.49 |
| **A1** | goal speed bonus | 1/episode | **null** | none |

Skill (`vs_warm`, 200 games, 50% = no change): 55.0 / 54.0 / 50.5 / 46.0 / 44.5.
Mean ~50%. **No arm demonstrably made the bot stronger.**

## Three findings that outlast the arms

1. **DENSITY, NOT CONTENT.** Two unrelated dense rewards — boost throughput and
   goal-directed touch acceleration — produced statistically indistinguishable
   touch_accel gains (+104..+196 vs +180), while the only arm without a working
   dense term moved +37 and the sparse ones moved nothing. D1 changed play
   quality with **zero** change to any boost metric, which is very hard to read
   as boost instruction and easy to read as variance reduction in the advantage
   estimate — goal-only gives the critic ~1 event per 430-step episode.

2. **TRAINING-RUN VARIANCE DWARFS PROBE VARIANCE.** C1's aerial term was inert,
   so C1 and D1 were the SAME configuration — and they differ by **92** on
   touch_accel against a within-probe SE of ~10. Every z-score computed from
   probe spread alone is therefore overstated. To compare two arms properly you
   need repeat *training* runs, not repeat probes.

3. **THE AERIAL REWARD CANNOT BOOTSTRAP AERIALS.** `AerialDistanceReward` pays
   `max(0, (car_z+ball_z)/2 - 256)`. Measured mean touch height is 137 with the
   car at 17-50, so it clamps to **zero on virtually every touch**. It only pays
   once the bot already aerials. Structural, not a tuning problem. B1 (forcing
   airborne situations via state setter, unaffected by any bug) independently
   found no aerial effect either.

## Bug that invalidated two arms

Rewards overriding `GetAllRewards()` silently returned exactly 0.000000. Proven
side-by-side: AdvancedTouch 0.000054, VelocityBallToGoal 0.030,
TouchBallToGoalAccel **0.000000** in the same run. Rewriting to `GetReward()`
with `s.prev` fixed it (0.000552). **B2 and C1 therefore never tested the aerial
reward** — B2 was effectively a control duplicate, C1 a D1 duplicate, and both
behaved exactly as those duplicates should, which is why it hid so well.
**RULE: new rewards use `GetReward()`; never override `GetAllRewards()`; always
confirm `RewardMag/<component>` is nonzero in the first iterations.**

## HISTORICAL DECISION — stagec-r11 at 1230013476

This section records the configuration selected at that time. It is no longer
the live run; see the current-lineage notice at the top of this document.

    GoalReward 30, TouchBallToGoalAccel 3.0, concedeScale -0.8, teamSpirit 0.6
    --ent 0.008  --gamma 0.99539  --lr 5.1e-5  --epochs 2  --kl-target 0.018
    opponent pool 24 / 0.35

**Why a dense term at all:** goal-only is the configuration that demonstrably
plateaued for 300M steps, and no reference implementation runs it.
**Why this one:** the candidates are statistically indistinguishable, so the
choice is on principle — its content is aligned with scoring, it cannot be farmed
by weak touches (it needs goalward velocity change), and it is from the one
published system that beat both Necto and Nexto.
**Why not boost as well:** two simultaneous changes is exactly what made the 660M
transition uninterpretable. One change.
**Honest caveat:** no arm improved *skill*, only behaviour. This is a bet that a
denser learning signal helps over hundreds of millions of steps, resting on the
plateau evidence and on every reference implementation carrying dense rewards —
not on a measured win-rate gain.

Arm policies kept at `/workspace/cpp/data/arms/<ARM>/` (final checkpoint only)
for render inspection.
