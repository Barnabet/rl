# Human-replay teacher experiment — 2026-08-13

This is the source of truth for the 5,000-replay 1v1 teacher experiment, its
failures, and the current production state. Do not infer the result from the
older roadmap documents: the measurements below supersede their untested
expectations.

## Current production state

- **Live training is ordinary Stage-C PPO with no teacher or guiding loss.**
- Canonical normal checkpoints: `/workspace/cpp/data/checkpoints/stagec/`.
- Final restart seed: `stagec/1410004084`. The live unguided run has since
  advanced beyond that checkpoint; resolve the latest complete numeric
  directory under `stagec/` at evaluation time.
- Canonical guided experiment checkpoints:
  `/workspace/cpp/data/checkpoints/stagec-teacher/`.
- The guided 1.420B checkpoint is `stagec-teacher/1420030708`.
- Normal W&B lineage after the final restart:
  `stagec-r12-no-teacher`
  (https://wandb.ai/louis-giraud31/rl-bot/runs/stagec-r12-no-teacher).
- `/workspace/cpp/data/trainer_cmd.sh` is the only restart command. It contains
  no `--guiding-policy`, no `--guiding-strength`, and no experimental checkpoint
  override.

The temporary `stagec-control-1410` directory was removed after its seed files
were verified to be hard links to the canonical `stagec/1410004084` files.

## Independent SSL 1v1 replay corpus

The independent extension lives at
`/workspace/bot/data/replays/hlrlrd-parsed-new-1v1/`. It contains 5,000
confirmed SSL-vs-SSL 1v1 matches, excluding every Season 13 UUID and the newer
raw replay IDs already held locally. `AUDIT.json` records:

- 44,227,949 dense source rows;
- 523.15 match-hours;
- 10.93 GiB;
- no UUID overlap with the old Season 13 source.

Dense preprocessing sampled at the live 8-tick cadence and produced:

- 22,471,126 sampled frames;
- 44,942,252 player/action pairs;
- 43,962,810 train pairs and 979,442 validation pairs;
- whole-replay split: 4,892 train replays and 108 validation replays.

The processed dataset is
`/workspace/bot/data/bc-attn-1v1-new/1v1/`.

## Failure 1: previous-action teacher forcing

The first dense teacher received the human's true action from the preceding
sampled frame as an observation feature. Consecutive human controls are highly
correlated, so the model learned the shortcut `previous action -> repeat it`
instead of a stronger `game state -> action` mapping.

Misleading teacher-forced result on all 979,442 unseen new decisions:

- old teacher: 40.92% top-1;
- defective dense teacher: 50.17% top-1;
- majority-action baseline: 18.83%.

The decisive ablation zeroed the eight previous-action inputs at evaluation:

- defective dense teacher: **39.98%**, below the old teacher.

Closed-loop evidence agreed:

- new vs old teacher: 48 wins, 83 losses, 69 draws;
- new teacher vs Stage-C PPO `1410004084`: 0 wins, 200 losses;
- at kickoff, injecting reverse made reverse self-reinforce; injecting forward
  made forward self-reinforce.

The apparent +9.25 percentage-point improvement was therefore rejected as
label-history leakage/exposure bias, not learned Rocket League skill. The
defective checkpoint remains only as an audit artifact at
`data/bc-attn-1v1-new/teacher/` and must not guide PPO.

## Corrected teacher: previous actions structurally disabled

`bc_attn_train.py --zero-prev-action` now does both of the following:

1. zeroes observation dimensions 251:259 in every training and validation
   batch;
2. zeros the matching columns of the policy head's first linear layer after
   every optimizer step.

The second measure makes exported inference invariant to live previous-action
values. The measured maximum probability change across varied previous-action
inputs is exactly `0.0`.

The corrected teacher was initialized from the old sparse teacher and trained
for 6,147 updates over the combined old/new 1v1 data. Artifacts live at
`/workspace/bot/data/bc-attn-1v1-new/teacher-zero-prev/`.

Exact held-out results:

| dataset | old teacher | corrected teacher | change |
|---|---:|---:|---:|
| new 1v1, 979,442 decisions | 40.92% | 41.86% | +0.94 pp |
| old 1v1, 132,000 decisions | 40.62% | 41.21% | +0.59 pp |

Corrected teacher vs old teacher closed-loop: 75 wins, 73 losses, 52 draws.
This is statistically a tie. The corrected teacher no longer action-locks, but
it is still not a competent standalone policy; behavioral cloning does not
train recovery from its own off-distribution mistakes.

## Guided PPO experiment

The C++ learner already contained a frozen guiding-policy loss:

`mean(abs(teacher_probs - ppo_probs)) * guidingStrength`

Command-line wiring for `--guiding-policy` and `--guiding-strength` was added to
`BotMain.cpp`. An isolated smoke test confirmed that actual PPO minibatches can
load and use the corrected teacher.

Production was then resumed from `stagec/1410004084` with strength `0.03`.
Training health looked normal (KL around the 0.018 target, entropy around 0.63,
no NaNs), but the first saved guided checkpoint was unfavorable:

- guided checkpoint: `stagec-teacher/1420030708`;
- vs pre-guide `stagec/1410004084`, 400 games:
  **174 wins, 215 losses, 11 draws**;
- decisive-game rate: 44.7% for the guided checkpoint.

On 32,768 held-out human replay states, guidance did move PPO slightly toward
the teacher, but only weakly:

- teacher total-variation distance: 0.8243 -> 0.8224;
- human top-1 agreement: 3.37% -> 3.50%;
- Stage-C policy argmax agreement between 1.410B and 1.420B: 51.1%.

Interpretation: the guide was active, but the first gameplay result was
negative. A single before/after checkpoint does not isolate guidance from
ordinary PPO drift, so a proper causal test would require matched arms from the
same seed (`0`, `0.01`, `0.03`). Guidance is disabled pending such a test.

## Important state-setter and mode mismatch

The 5,000 new SSL replays were used only for the BC dataset. They were **not**
converted into the C++ PPO replay-state setter.

Live PPO still reads `/workspace/cpp/data/replay_states/`, generated on August 9
from the older state-mutator arrays:

- 1v1: 3,261,184 frames;
- 2v2: 3,357,494 frames;
- 3v3: 3,766,595 frames.

Each environment reset is 70% old replay state, 15% kickoff, and 15% random.
The arena mix is 50.0% 1v1, 35.5% 2v2, and 14.5% 3v3. The corrected teacher is
1v1-only, while the first guiding implementation applied it to PPO minibatches
from all modes. This is a major mismatch and a plausible contributor to the
negative guided result.

Before another guidance experiment:

1. convert a diverse subset of the new SSL corpus into a separate C++ 1v1
   state-setter file;
2. make guidance conditional on 1v1 observations;
3. run matched arms from one immutable seed;
4. evaluate every arm against identical frozen anchors and report gameplay,
   teacher distance, touches, goals, survival, and timeouts.

## Operational incident and confounds

Checkpoint ownership was temporarily inverted: the unguided control was sent
to `stagec-control-1410` while the guided 1.420B checkpoint remained in normal
`stagec`. This was corrected on 2026-08-13:

- guided `1420030708` and its policy-version snapshot were moved to
  `stagec-teacher`;
- normal `stagec` was restored as the canonical unguided lineage;
- `trainer_cmd.sh` was restored to normal `stagec` with no guide flags;
- the temporary directory was removed.

The unguided temporary run reached approximately 1.41994B without crossing a
checkpoint save. Stopping it discarded about 9.94M unsaved steps. Normal PPO
was restarted from `stagec/1410004084` and must redo them. Do not compare wall
clock or append-only log segments across these rewinds without anchoring on the
last `Loading checkpoint` banner.

The aborted/mixed W&B control run is not canonical. The clean post-correction
run is `stagec-r12-no-teacher`, whose log offset begins at the final canonical
`stagec/1410004084` restart.

## Acceptance rules learned from this experiment

- Never accept teacher-forced validation alone.
- Always ablate temporal/history inputs and test exported invariance.
- Render and inspect actual action sequences before declaring success.
- Compare sampled-vs-sampled or argmax-vs-argmax; the earlier blue-argmax versus
  orange-sampled render was not a fair behavioral comparison.
- A teacher can be useful as a prior without being a playable standalone bot,
  but guided PPO still requires a matched no-guide control.
- Before stopping or relocating training, wait for and verify a fresh complete
  checkpoint unless the process is unhealthy.
- Experimental checkpoints never belong in the canonical production directory.
