# Stage-C: Entity-Attention Architecture Port (Phase 3)

> **Implementation status:** the attention port is complete and is the live
> Stage-C architecture. The later 2026-08-13 replay-teacher experiment is
> documented in `/workspace/bot/TEACHER_EXPERIMENT_2026-08-13.md`. Its first
> previous-action teacher was invalid; the corrected teacher was tested as a
> weak PPO guide and the first guided checkpoint underperformed. Guidance is
> currently disabled. Canonical PPO checkpoints remain in `stagec`; experimental
> guided checkpoints are isolated in `stagec-teacher`.

Goal: swap the flat MLP for an EARL/Necto-style entity-attention network inside
GigaLearnCPP-Leak-rebuild, as an OPT-IN path that does not disturb the running
Stage-B trainer or its checkpoint format.

## Why this design

The leak already factors models as sharedHead (trunk, `addOutputLayer=false`)
+ policy/critic MLP heads (`PPOLearner::MakeModels`). The attention net slots in
as an alternative shared head; the heads stay MLPs over the pooled embedding.
Obs stay flat float vectors (EnvSet/ExperienceBuffer unchanged) — the attention
model views them as `[B, NUM_ENTITIES, ENT_F]` + globals tail.

## 1. AttnObs (BotMain/src/BotEnv/AttnObs.{h,cpp})

Entity-major flat layout, fixed for 3v3 max padding (works 1v1/2v2/3v3):

- 7 entity slots x ENT_F: `[self, ball, teammate0, teammate1, opp0, opp1, opp2]`
  (pad absent slots with zeros, exists=0).
- Per-entity features (all in the acting player's team-mirrored frame, same
  mirroring convention as V2Obs): exists flag, type one-hot (self/ball/mate/opp),
  pos * POS_COEF, linVel * LIN_VEL_COEF, angVel * ANG_VEL_COEF, forward, up,
  boost * BOOST_COEF, onGround, hasJump, hasFlip, isDemoed, pos relative to self
  * POS_COEF, vel relative to self * LIN_VEL_COEF. (Ball: car-only fields zero.)
- Globals tail (mirror V2Obs content — read V2Obs.cpp and replicate): ball
  prediction samples at PRED_SAMPLE_TICKS {0,60,180,300,540} (pos+vel each,
  same coefs), previous action (8 floats), boost pad timers if V2Obs has them.
- NO frozen scalar standardization (obsMean0/std0 rlgym-ppo quirk) — that was
  Stage-A checkpoint-continuity baggage. Fresh era = physical coefs only.
- Export layout constants (NUM_ENTITIES=7, ENT_F, NUM_GLOBALS, OBS_SIZE) in the
  header; a static_assert ties OBS_SIZE = NUM_ENTITIES*ENT_F + NUM_GLOBALS.

## 2. AttentionModel (GigaLearnCPP/src/private/GigaLearnCPP/Util/AttentionModel.{h,cpp})

`class AttentionModel : public Model`:

- Config: new `AttentionConfig` struct in ModelConfig.h: embedDim=256, numHeads=4,
  numLayers=2, ffMult=4, numEntities, entFeats, numGlobals. Keep it POD-simple.
- Forward(input, halfPrec): split input -> entities `[B,7,ENT_F]` + globals
  `[B,G]`; Linear entity encoder ENT_F->d; `numLayers` pre-LN transformer blocks
  (MultiheadAttention + FF, residuals) with key_padding_mask built from the
  exists flag (entity feature 0); take the SELF token's output (index 0) as the
  pooled embedding; output `concat([selfTok, globals]) -> [B, d+G]`.
  Model config numOutputs = d+G so heads size themselves off it as they already
  do for sharedHead.
- halfPrec: acceptable to ignore (run fp32) for v1 — guard so it never crashes;
  note the perf implication in the report.
- Base-class integration: `Model::MakeEmptyClone`/`MakeClone` are non-virtual and
  build `new Model(...)` — virtualize them (and audit every clone/Save/Load/
  CopyParams call site: OpponentPool, PolicyVersionManager, Learner frozen
  groups, InferUnit) so attention models round-trip through the pool, freezing,
  checkpoint save/load, and the Python-facing .lt archive identically to MLPs.
- Save/Load: register all submodules under one root so the existing
  torch::save(seq)-style path either works as-is or is overridden cleanly; keep
  size-mismatch guard behavior.

## 3. Wiring

- PPOLearnerConfig: `bool useAttention=false; AttentionConfig attention;`
- PPOLearner::MakeModels: when useAttention, shared head = AttentionModel,
  policy/critic = existing MLP heads over d+G. Critic gets its OWN attention
  trunk? NO — share one trunk like the existing sharedHead path does (v1;
  simpler, cheaper; revisit if value/policy interference shows).
- BotMain: new `--stage c` mode (default remains Stage B untouched):
  - checkpoints dir `data/checkpoints/stagec`, run id `stagec-r1`.
  - AttnObs, useAttention, fresh start (no checkpoint load).
  - Keep: multimode PlayersPerTeamForIndex mix, reward stack via
    data/reward_weights.json, opponent pool via data/opponent_pool.json but with
    `checkpoints_dir` pointing at stagec (write a separate
    data/opponent_pool_stagec.json), replay-state resets, entropy flag.
  - Arch marker: write `arch.json` {"arch":"attn", embedDim, numHeads, numLayers,
    ffMult, numEntities, entFeats, numGlobals, obsSize} into every checkpoint
    save dir (hook where POLICY.lt is written).

## 4. Python eval loader (/workspace/bot/botlib/eval.py)

- `Policy.from_cpp_dir`: if `arch.json` exists in the checkpoint dir, rebuild the
  attention net in PyTorch from the .lt archives (same technique as the MLP
  rebuild) and run the identical forward. Must work for selfladder.py, eval.py,
  render3d.py unchanged.

## 5. Verification gates (all must pass before reporting done)

1. Build clean; existing ParityTest still passes for MLP path.
2. Attention parity test: C++ InferUnit forward vs Python loader forward on the
   same obs batch -> max abs diff < 1e-4 (add to ParityTest or a new test mode).
3. Smoke train `--stage c` ~200 iterations: no NaN (tripwire stays armed),
   entropy sane (~ln(90) start), reward telemetry flowing, checkpoint saves.
4. Save/load cycle: restart from a stagec checkpoint, resumes without reset
   warnings; opponent pool loads a frozen stagec checkpoint successfully.
5. Report SPS vs Stage B's 11-13k (same env count). If attention lands < 2.5k
   SPS, note it prominently — we may shrink to d=192/L=2 before the long run.
6. Stage B untouched: running trainer (PID 378652) must NOT be killed or its
   data dirs modified; `--ent`-style default behavior for Stage B resume
   byte-identical (default path still MLP + V2Obs + stageb dir).

## 6. Safety rails (post-deletion lessons)

- `git init` in GigaLearnCPP-Leak-rebuild + commit BEFORE changes, commit after.
- tar the modified source (no build/) into /workspace/bot/data/backups/ when done.
- Never `pkill` by pattern; kill only exact PIDs after `readlink /proc/PID/exe`.

## Out of scope (later)

- Drill-state generator (next work item after arch lands).
- TransferLearn distillation MLP->attn (kept in the drawer for a warm-start A/B).
- Half-precision attention inference; separate critic trunk; boost pads as
  entities; cross-attention Perceiver pooling.

## Stage-C reward curriculum (added after false start on late-stage weights)

Stage B did NOT bootstrap on the goal-30 shape — it walked build_reward_fn()'s
phases (botlib/env.py): early (Touch 5.0-dominant, goal 10) -> mid (AdvancedTouch
2.0, goal 10 + aggression) -> late/goal-30 (only after shots were consistent;
"goal-dominant economics after the touch-hacking incident"). Stage C replicates
that via --reward-weights:

1. data/reward_weights_stagec.json (CURRENT, from 0 steps) = the PROVEN r3-r7
   C++ bootstrap shape (see project memory "MECHANISM AUDIT"): GoalReward 10,
   AdvancedTouch 6.0, VelocityBallToGoal 0.5, SpeedTowardBall 0.05,
   FaceBall 0.01, InAir 0.0075, BoostChange 0.05. AdvancedTouch is
   strength-scaled — the touch-hacking lesson stays baked in.
2. Phase-2 trim at touch>=8% AND KPI>=15 (r7 triggers): AdvancedTouch 6->1.5,
   FaceBall -> 0.
3. Late shape = reward_weights.json values (goal 30) at KPI>=18 twice running.
   Weight changes are config-file swaps + restart.

False start note: first stagec-r1 launch (2026-08-09 ~22:4x) ran ~40 min on the
late shape from scratch; checkpoints wiped, wandb run deleted, log preserved at
data/stagec.log.false-start.
