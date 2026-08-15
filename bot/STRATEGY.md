# Strategy v2 — Beating LeBot+/Slater on a $47 Budget

> **Execution update, 2026-08-13:** Tier-1 data acquisition was completed with
> 5,000 independent SSL-vs-SSL 1v1 replays. The first dense teacher's 50.17%
> validation score was invalid because it copied the human previous-action
> input. A corrected zero-previous-action teacher reached 41.86% vs the old
> teacher's 40.92%, but guided PPO at strength 0.03 produced a 1.420B checkpoint
> that lost 174-215 (11 draws) to the 1.410B seed. Guidance is disabled and
> normal PPO is running. See `TEACHER_EXPERIMENT_2026-08-13.md`; its measured
> results supersede any roadmap language below that treats replay guidance as
> already proven for this project.

*Rethink of `/workspace/overall-project-plan.md` after deep research, 2026-08-08.
Three research sweeps: learner throughput, frontier bot intel, BC pipeline feasibility.*

## What the evidence actually says

1. **Pure self-play at our scale is a dead end — its own creators say so.**
   Tecko (Necto v3, from-scratch RL by the Nexto team) was *cancelled for lack of
   improvement*. Rolv's lineage moved to replay-pretrained Ripple. The Seer thesis
   (Neville Walo = UltrawideGC, the 2023 AND 2024 champion — Seer and LeBot+ are the
   same author) explicitly centers on **human-replay-accelerated PPO**. The only two
   documented above-Nexto recipes both revolve around replay priors + KL-regularized
   PPO. Slater (2025) is fully closed; no public intel beyond VODs.
2. **The championship format is 2v2** (2025 bracket; 2024 was random 1s/2s/3s per
   game). A 1v1-only bot cannot win the thing we're aiming at. Qualification bar is
   trivial (beat Psyonix Pro); the bracket is the fight.
3. **Steps-per-dollar ladder**: rlgym-ppo (~7k SPS, ours) → rlgym-learn (~1.5–3×,
   drop-in with our v2 code, unbenchmarked) → RLGymPPO_CPP (~5×, frozen, proven,
   two-way PyTorch converter) → GigaLearn leak forks (~10×, what SSL-tier trainers
   actually use in 2025–26, action masking + ELO tracker, but archived leak,
   Windows-leaning, awkward export).
4. **The BC pipeline is nearly free for us.** The replay datasets already on disk
   embed reconstructed actions (columns [14:30] of each 179-float frame): 3.26M SSL
   1v1 state→action pairs + 2v2/3v3 equivalents. rlgym-tools ships the discretizer
   (`pick_action.get_weighted_action_options`) onto our exact 90-action table, and a
   bundled Linux carball binary parses raw replays at 30 Hz for dense data (Kaggle
   SSL dumps, 60k replays). KL-to-prior is a ~10-line PPO loss edit (reference:
   Rolv's rocket-learn `ppo.py`, exponential-decay coefficient).

## The core tension and how we resolve it

C++ learners give 5–10× steps but make custom losses (KL-to-BC) and fast iteration
hard; Python gives flexibility but ~7k SPS. Champions need both. So: **two-stage
hybrid** —

- **Stage A (Python, flexible, sample-efficient)**: build the prior and the recipe.
  BC-pretrain on GPU (idle during RL anyway), warm-start PPO with annealed KL,
  iterate on rewards/obs at 7k SPS where a mistake costs hours, not the budget.
- **Stage B (C++, frozen recipe, scale)**: once the KL has annealed to zero the loss
  is vanilla PPO — exactly what the C++ learners do well. Port the env config,
  import the Stage-A weights, burn the bulk of the budget at 40–70k SPS.

## Revised roadmap

**R0 — Measurement + multi-mode foundation (now).**
- TrueSkill eval harness: round-robin checkpoints + fixed anchors, headless episodes.
  Nothing ships to the main run without beating control on this ladder.
- Switch training env to `zero_padding=3` obs + `VariableTeamSizeMutator` mixing
  1s/2s/3s (weights ~50/35/15 early), team_spirit reward distribution ready for 2s.
  One policy for all modes (2024 random-mode format demands it; attention comes later).
- Obs upgrades that are cheap and proven (Ripple deltas): previous-action feature,
  ball-prediction features via RocketSim rollout (1 s / 5 s), left-right mirror
  normalization.

**R1 — BC prior (GPU, parallel with RL run).**
- Tier 0: supervised training on the on-disk 1v1+2v2+3v3 frames (soft labels over
  the 90-action table). Evaluate the BC bot directly on the ladder vs the RL baseline.
- Tier 1 (only if Tier 0 shows signal): Kaggle SSL replay dump → carball → dense
  30 Hz sequences with action history.

**R2 — KL warm-start A/B (the kill test).**
- Fork rlgym-ppo's PPO loss: `loss += kl_coef(t) * KL(frozen_bc || policy)`,
  half-life decay to zero. Run BC-init vs scratch-init at equal steps.
- Kill criterion: if BC-init doesn't clearly lead on TrueSkill at equal steps,
  drop the prior track entirely and put everything into scale + curriculum.

**R3 — Scale-out (bulk of budget).**
- Benchmark rlgym-learn (1 h, drop-in). Then attempt GigaLearn fork Linux build
  (1 day cap); fallback RLGymPPO_CPP (proven, clean two-way converter).
- Port env config, import Stage-A weights, run the long self-play grind with
  opponent pool (GigaLearn has ELO tracking built in) + curriculum stripping +
  aggression bias.

**R4 — Championship polish.**
- RLBot v5 deployment bridge, Psyonix Pro qualification check, 2v2-focused
  fine-tuning, kickoff specialist only if eval shows a kickoff deficit (Opti-style).

## Budget allocation (~190 pod-hours)

- R0–R2 (Python stage): ~40–50 h (RL keeps running through all of it; BC uses idle GPU).
- R3 build + validation: ~10 h.
- R3 long run: ~100–120 h at 40–70k SPS → 15–30B steps.
- Reserve: ~20 h for eval, deployment, re-runs.

## What we explicitly do NOT do

- No persistent KL tether (human ceiling tax) — warm-start + anneal only.
- No action-delay queue (Ripple's human-likeness constraint; we optimize strength).
- No attention architecture until the MLP demonstrably plateaus on the ladder —
  attention costs SPS, and SPS is the budget.
- No IDM training (rlgym-tools analytic reconstruction supersedes it).
- No 276-action space for now (90 is the equilibrium; revisit at R3 with masking).

## Key sources

- Ripple wandb report (KL schedule, obs engineering, TrueSkill pool):
  https://wandb.ai/rolv-arild/ripple/reports/Ripple--VmlldzozNDE5NzE4
- Seer thesis (the 2023/24 champion's documented approach):
  https://nevillewalo.ch/assets/docs/MA_Neville_Walo_Seer_RLRL.pdf
- GigaLearn community guide: https://github.com/PiggyVevo/GigalearnGuide
- RLGymPPO_CPP: https://github.com/ZealanL/RLGymPPO_CPP
- 2025 championship rules: rlbot.org/tournament
