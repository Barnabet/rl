# Project Plan — Building a Competitive Deep-RL Rocket League Bot

> **Project-status addendum (2026-08-13):** Phase 3 attention PPO is live. A
> Phase-4 1v1 replay-prior trial acquired 5,000 independent SSL matches, exposed
> and fixed a previous-action-copying failure, then tested weak guided PPO. The
> corrected teacher improved held-out imitation modestly (40.92% -> 41.86%), but
> the first guided 1.420B checkpoint lost 174-215 with 11 draws to its unguided
> 1.410B seed. Guidance is disabled pending matched arms and 1v1-only routing.
> PPO's state setter still uses the older replay-state bins, not the expanded
> corpus. Full evidence: `/workspace/bot/TEACHER_EXPERIMENT_2026-08-13.md`.

*Research-driven plan, August 2026. Goal: train a bot of your own that can compete with the top ML bots (Nexto/Element/Opti-tier and beyond).*

---

## 1. Executive summary

The Rocket League ML scene has converged hard on one recipe, and every top bot of the last three years is a variation of it: **PPO self-play running on RocketSim** (a headless C++ reimplementation of the game's physics that simulates ~950× real time per CPU core), with an **entity-attention network**, a **discrete ~90-action lookup table**, decisions at **15 Hz (tick skip 8)**, a **staged reward curriculum**, and **past-version opponent pools** to keep self-play stable. What separates the very top bots (Seer, Ripple, Slater) from the mid-tier is not a secret algorithm — it's training scale (tens of billions of steps), disciplined reward/curriculum engineering, and, in the newest generation, **pretraining on human replays** before RL.

The plan below takes the best from each world:

| Ingredient | Taken from | Why |
|---|---|---|
| RLGym 2.0 + RocketSim + rlgym-ppo → RLGymPPO_CPP | Community standard (ZealanL, AechPro) | Fastest proven path; 10k SPS in Python, 70k+ SPS in C++ on modest hardware |
| Entity-attention obs (EARL/Perceiver-style) | Necto/Nexto, Ripple | Permutation-invariant, one model for 1v1/2v2/3v3 |
| ~90-action discrete lookup table, tick skip 8 | Nexto | Community equilibrium; tractable exploration for PPO |
| Staged reward curriculum + aggression bias | ZealanL's RLGym-PPO-Guide | The documented playbook that took bots from Diamond to SSL-level |
| Replay-state resets (70/15/15 mix) | Seer thesis | Dramatically better state diversity than kickoff-only resets |
| Past-version opponent pool + TrueSkill ladder | rocket-learn, Seer | Prevents self-play policy collapse; gives you a real skill signal |
| (Phase 4, optional) Replay BC pretraining + KL-regularized RL | Ripple (Rolv-Arild) | The current frontier technique for human-like, stronger play |
| KRC-style multiplicative reward combination (experiment) | Lucy-SKG paper | Claims ~2× sample efficiency over Necto-style linear reward sums |

**Training compute:** this workload is **CPU-bound, not GPU-bound** — the bottleneck is environment stepping across many parallel RocketSim processes, while the networks are small (3–10M params). From your RunPod screenshot, the best fit is the **RTX A4000 — $0.25/hr with 16 vCPU and 62 GB RAM** — the highest vCPU-per-dollar option on the page. Your $47.79 balance buys ~190 hours, enough for roughly **5–7B steps with the Python learner or 20–30B+ steps with the C++ learner** — real "good bot" territory.

One ground rule up front: ML bots are **banned from online ranked play** (Psyonix ban-waved Nexto cheaters in Jan 2023). Your bot competes offline — vs other bots, in RLBot Championship ML division, and in supervised human-vs-bot setups.

---

## 2. What the research says: the landscape

### 2.1 The bots that define the ladder

- **Necto → Nexto** (Rolv-Arild Braaten & RLGym community): distributed PPO (rocket-learn, Redis workers), EARL attention architecture. Necto ≈ Diamond, won RLBot Championship 2022. Nexto ≈ GC1 (top ~0.1–1% of humans), trained on ~250,000 hours (~29 years) of self-play. The lineage ended with the cancelled Tecko; the code is public and remains the best-documented reference implementation.
- **Seer** (closed, pseudonymous creator — not the identically-named ETH thesis): beat SSLs and held its own vs RLCS pros; won RLBot Championship 2023 ML division. Never released; proof of what the recipe achieves at scale.
- **Opti** (Kaiyotech): hierarchical "options" agent — separately trained sub-models (kickoff, aerial, pinch, general play) with a learned selector. Beyond-Nexto tier. Public repo.
- **Ripple** (Rolv-Arild, current gen): the frontier of the *human-priors* approach — an inverse-dynamics model labels ~37,000 hours of SSL/pro replays for behavioral-cloning pretraining, then distributed PPO fine-tunes with a KL penalty toward the imitation policy. PerceiverIO-like attention, 276 discrete actions.
- **LeBot+ (2024) and Slater (2025)**: recent RLBot Championship ML division winners; Slater beat Spacestation Gaming pros in a showmatch. Details live in the RLGym Discord rather than the public web.
- **Academic anchors**: the ETH "Seer" thesis (BC from 820k ballchasing replays + recurrent PPO — reached Platinum, never learned aerials; a cautionary tale about exploration), Lucy-SKG (arXiv 2305.15801 — beat Necto/Nexto baselines with ~2× sample efficiency via Kinesthetic Reward Combination), and the sim-to-sim transfer paper (arXiv 2205.05061 — near-100% saves after sim→game transfer, validating that sim training transfers).

### 2.2 What actually separates top bots from mid-tier

Research points to five factors, in rough order of importance: **(1) total training steps** — good bots are measured in billions, top bots in tens of billions; **(2) reward & curriculum engineering** — staged schedules, strength-scaled touch rewards, aggression bias; **(3) self-play infrastructure** — past-version pools, TrueSkill checkpoint ladders, replay-state resets; **(4) architecture** — attention over entities beats flat MLPs at the top end; **(5) human priors** — replay pretraining is the newest edge (Ripple). Nothing on this list requires exotic hardware; it requires steps, iteration, and discipline.

---

## 3. Technology stack (the concrete choices)

| Layer | Choice | Alternative / when to switch |
|---|---|---|
| Physics sim | **RocketSim v2.2+** (headless, ~114k ticks/sec/thread) | — (universal choice; the real game is only for deployment) |
| Environment API | **RLGym 2.0** (`pip install rlgym-rocket-league[all]`) | rlgym-sim (v1 API) only if following older tutorials |
| Learner, Phase 1 | **rlgym-ppo** (AechPro) — simple, wandb-integrated, ~10k SPS | **rlgym-learn** (JPK314) — newer, Rust shared-memory parallelism, better checkpointing |
| Learner, Phase 3+ | **RLGymPPO_CPP** (ZealanL) — ~5× faster (70k+ SPS on an i5 + 3060 Ti) | GigaLearnCPP; stay in Python if iteration speed on code matters more than SPS |
| ML framework | PyTorch + CUDA | — |
| Visualization | **rlviser** (VirxEC) via `render=True` + `rlviser-py` | RocketSimVis |
| Experiment tracking | **Weights & Biases** (built into rlgym-ppo) | TensorBoard |
| Replay tooling (Phase 4) | **rlgym-tools** (`ParsedReplay`, `ReplayMutator`), ballchasing.com API, Rolv's `replay-pretraining` (IDM) | carball |
| Deployment to real game | **RLBot v5** + RLGym-PPO-RLBot-Example / Rlgym-v2-to-rlbot-v5 bridge | BakkesMod plugins for local testing |
| Training host | **RunPod pod, RTX A4000 16 vCPU** (see §6) | A4500/A5000 if A4000 unavailable |

Key repos and guides, all verified live: `ZealanL/RLGym-PPO-Guide` (the playbook — read it fully before writing code), `AechPro/rlgym-ppo`, `ZealanL/RLGymPPO_CPP`, `Rolv-Arild/Necto` (reference obs/action/reward code), `Kaiyotech/Opti`, `RLGym/rlgym-tools`, `ZealanL/RocketSim`, `VirxEC/rlviser`, rlgym.org docs, and the RLGym Discord (where Element/Slater-tier knowledge actually lives — join it early).

---

## 4. Bot design (research-backed defaults)

### 4.1 Observations
Start with the stock obs builder to get moving, then switch to an **entity-attention obs** modeled on Necto's `NectoObsBuilder`: per-entity feature vectors (ball, players, 34 boost pads) with position/velocity/orientation/flags, relative features, team-perspective mirroring (orange sees a flipped field so one policy serves both teams), masking for empty player slots so one network handles 1v1→3v3. Normalize: positions by field scale, velocities /2300, angular velocity /5.5. Include previous-action history.

### 4.2 Action space
Discrete lookup table à la Nexto (~90 actions): ground = throttle × steer × boost × handbrake minus invalid combos; aerial = pitch × yaw × roll × jump × boost minus redundancies. **Tick skip 8** (decisions at 15 Hz). Community trick: duplicate jump-containing actions early in training so the bot doesn't "forget how to jump."

### 4.3 Network
Phase 1: rlgym-ppo default MLP (3×256), grow toward [2048, 2048, 1024, 1024] (~10M params) as SPS budget allows. Phase 3: EARL/Perceiver-style attention model (see `Rolv-Arild/EARL-pytorch`). Bigger critic than policy is fine — the critic is free at inference time.

### 4.4 PPO hyperparameters (community-converged values)
Gamma 0.99–0.995, GAE λ 0.95, clip 0.2, entropy coef ~0.01 (the "golden value"; watch entropy ≈ 2 as a health metric), LR 2e-4 early → 1e-4 mid → ≤0.8e-4 late, ts_per_iteration 50k growing to 300k as the bot improves, experience buffer 2–3× that, minibatch 25–50k, 2–3 epochs.

### 4.5 Rewards — the staged curriculum (this is where bots are won or lost)
- **Early (0 → ~100M steps):** big ball-touch reward, speed-toward-ball (~small weight, continuous rewards normalized to [-1,1]), face-ball, small air-time reward (~0.15, anti-jump-forgetting). Do **not** use a large goal reward yet — it drowns everything and is pure noise before the bot can reach the ball.
- **Middle (~100M → ~2B):** scale touch reward by hit strength (kills weak-touch farming), aerial touch = height × air-time (kills wall-shot spam), sqrt-scaled boost pickup reward, goal/concede/demo event rewards at weight ~10, `team_spirit` blending (~0.6, OpenAI-Five-style: `(1-τ)·own + τ·team_mean − enemy_mean`). Zero-sum rule: a reward is zero-sum only if the opponent benefits from preventing it.
- **Late (2B+):** strip shaping progressively; let self-play drive learning. Add **aggression bias**: `concede_penalty = −goal_reward × (1 − b)` with b ≈ 0.2, because 15 Hz reaction time makes defense too easy and bots turn passive.
- **Experiment track:** Lucy-SKG's multiplicative Kinesthetic Reward Combination instead of linear sums — published ~2× sample-efficiency gain; worth an A/B on your second run.

### 4.6 State resets & curriculum
Use rlgym-tools' `WeightedSampleMutator` to mix: **~70% replay-sampled states** (rlgym-tools ships pre-built high-rank replay-state datasets for 1s/2s/3s), **~10–15% kickoffs**, **~15% drill setups** (aerial balls, defensive saves, wall plays) — this is the Seer thesis reset distribution and vastly beats kickoff-only training. Train 1v1 first; the attention obs lets you mix in 2v2/3v3 later with `VariableTeamSizeMutator`.

### 4.7 Self-play
80% of games vs the current policy, ~20% vs a pool of past checkpoints (prevents strategy collapse/cycling). Track skill with a **TrueSkill ladder over checkpoints** — self-play reward is *not* a skill signal; periodic fixed-opponent evals (e.g., vs Necto/Nexto weights, which are public) are your ground truth.

---

## 5. Phased roadmap

**Phase 0 — Setup & first steps (days 1–3, local or cheapest pod).**
Install stack, run ZealanL's guide end-to-end, get a default bot training with rlviser rendering and wandb logging. Exit criteria: a bot that chases and touches the ball (~tens of millions of steps), checkpoint save/load proven, you understand SPS/entropy/reward curves.

**Phase 1 — Solid 1v1 bot (weeks 1–3, ~500M–2B steps).**
Custom reward stack (early+middle stages above), Nexto action parser, replay-state resets, past-version self-play, TrueSkill evals. Exit criteria: consistent shots, saves, boost management, basic aerials; beats stock RLBot pack bots reliably. This alone typically lands around high-Diamond/Champ-level play.

**Phase 2 — Scale the learner (weeks 3–5).**
Port the environment config to **RLGymPPO_CPP** (or rlgym-learn) for the ~5× SPS jump; grow the network; move ts_per_iteration toward 300k. Exit criteria: sustained 40–70k+ SPS on the pod, stable training at 1B+ steps/week.

**Phase 3 — Attention architecture + multi-team (weeks 5–10, 5–20B steps).**
Swap in the EARL-style attention model, mix 2v2/3v3 into training, add team_spirit, late-stage reward stripping, aggression bias tuning. Exit criteria: GC-level 1v1 play by eval vs public Nexto weights; entered into bot-vs-bot ladders / RLBot events.

**Phase 4 — The frontier edge (months 3+, optional but where the top is).**
Replay pretraining à la Ripple: pull SSL/pro replays from ballchasing.com, train an inverse-dynamics model (Rolv's `replay-pretraining` repo) to label actions, behavioral-clone a prior, then continue PPO with a KL penalty toward the prior. Also: Opti-style specialist sub-models (kickoff net) if specific game phases lag. Exit criteria: measurably beats your Phase-3 bot and public Nexto; compete in RLBot Championship ML division.

**Deployment (parallel, any time after Phase 1):** wrap checkpoints with the RLGym→RLBot v5 bridge, watch it play in the real game (120 fps, VSync off), verify sim-to-game behavior matches.

---

## 6. Training hardware: the RunPod choice

The research is unambiguous: **collection is CPU-bound; the GPU is nearly idle-class for this workload.** Networks are 3–10M params (Seer was 2M; Lucy-SKG's SOTA run used a single RTX 3090; no known RLGym project used A100/H100-class hardware). rlgym-ppo's own guidance is "increase process count until CPU is maxed." So the metric that matters on your screenshot is **vCPU per dollar**, with any modern GPU being sufficient.

From your screenshot:

| Pod | $/hr | vCPU | vCPU per $/hr | Verdict |
|---|---|---|---|---|
| **RTX A4000, 16 GB** | **$0.25** | **16** | **64** | ✅ **Best fit** — cheapest 16-vCPU pod on the page; 62 GB RAM is plenty |
| RTX A4500, 20 GB | $0.25 | 12 | 48 | Backup #1 (A4000 shows "Low" availability, 1 max) |
| RTX A5000, 24 GB | $0.27 | 9 | 33 | Backup #2 |
| RTX PRO 4000 | $0.57 | 12 | 21 | Medium availability, but 2× the price |
| L40S, 48 GB | $0.99 | 16 | 16 | Same vCPUs as A4000 at 4× price — GPU muscle you won't use |
| RTX 5090 / 4090 | $0.99 / $0.74 | 15 / 5 | 15 / 7 | 4090's 5 vCPU actively starves collection |
| A100 / H100 / H200 / B300 | $1.39+ | — | — | Wrong tool: built for large-model training, not CPU-bound RL rollouts |

**Recommendation: RTX A4000 ($0.25/hr, 16 vCPU, 62 GB RAM); fall back to A4500 → A5000 if unavailable.** The 16 GB VRAM is far more than a 10M-param PPO learner needs (manage minibatch size if you ever grow past that).

**Budget math on your $47.79 balance:** ~190 pod-hours at $0.25/hr.
- Python rlgym-ppo at ~8–12k SPS → ~30–43M steps/hr → **~6–8B steps total**.
- RLGymPPO_CPP at ~40–70k SPS (16 vCPU) → ~150–250M steps/hr → **~28–47B steps total** — genuinely top-bot-scale step counts, though realistically you'll spend some of it on failed experiments.

Cost-efficiency tips: develop and debug **locally** (RocketSim runs on any machine — only burn pod-hours on long training runs); use **spot/community pricing** where offered; **checkpoint to persistent volume or push to wandb/cloud storage** every ~30 min so an interrupted pod costs nothing; stop the pod between experiments; top up ~$25–50/month if you continue past the first balance — a serious multi-month effort to top-tier is realistically a **$100–300 total compute budget** with the C++ learner, which is remarkable versus the community-distributed compute Nexto needed.

---

## 7. Risks & known pitfalls (all observed in the wild)

**Reward hacking** (height rewards → wall-shot spam; unscaled touch rewards → weak-touch farming; punishing retreat → broken rotations) — fix with strength-scaled and composite rewards. **Jump forgetting** — air-time reward or duplicated jump actions. **Goal-reward drowning** early — keep event rewards out until the bot reliably touches the ball. **Self-play collapse/cycling** — past-version pools are non-negotiable. **Passivity** — aggression bias. **Exploration walls** — the ETH Seer never learned aerials in 20 simulated years; drill-state resets and staged aerial rewards are the countermeasure. **No skill signal** — TrueSkill ladder + fixed public opponents (Nexto weights) from day one. **Sim-to-game gaps** — RocketSim is not tick-perfect but proven sufficient to SSL level; verify in-game via RLBot periodically. **ToS** — offline only, ever; online use = ban wave (Jan 2023 precedent).

---

## 8. First week, concretely

1. Join the RLGym Discord and RLBot Discord (the real knowledge base for top-tier details).
2. Read `ZealanL/RLGym-PPO-Guide` in full (~1–2 hours).
3. Local install: `pip install rlgym-rocket-league[all] rlgym-ppo rlviser-py`, run the v2 example, watch it in rlviser.
4. Wire up wandb; learn to read SPS, entropy, and per-component reward curves.
5. Port Necto's obs builder / action parser patterns to RLGym v2 (or take rlgym-tools' equivalents).
6. Build your Phase-1 reward stack as small composable classes with per-component wandb logging.
7. Spin up the A4000 pod, rsync the project, launch the first overnight run, checkpoint to persistent storage.

---

## Appendix: primary sources

- RLGym docs & training guide: https://rlgym.org · https://rlgym.org/Rocket%20League/training_an_agent/
- ZealanL's RLGym-PPO-Guide (the playbook): https://github.com/ZealanL/RLGym-PPO-Guide
- RocketSim: https://github.com/ZealanL/RocketSim · RLGymPPO_CPP: https://github.com/ZealanL/RLGymPPO_CPP
- rlgym-ppo: https://github.com/AechPro/rlgym-ppo · rlgym-learn: https://github.com/JPK314/rlgym-learn
- Necto/Nexto (reference code): https://github.com/Rolv-Arild/Necto · rocket-learn: https://github.com/Rolv-Arild/rocket-learn · EARL: https://github.com/Rolv-Arild/EARL-pytorch
- Ripple W&B report (replay-pretraining + KL fine-tuning): https://wandb.ai/rolv-arild/ripple/reports/Ripple--VmlldzozNDE5NzE4 · https://github.com/Rolv-Arild/replay-pretraining
- Opti (hierarchical options): https://github.com/Kaiyotech/Opti
- rlgym-tools (replay mutators, extra rewards): https://github.com/RLGym/rlgym-tools
- rlviser: https://github.com/VirxEC/rlviser
- Seer thesis (ETH, BC+RL): https://nevillewalo.ch/assets/docs/MA_Neville_Walo_Seer_RLRL.pdf
- Lucy-SKG (sample-efficient rewards): https://arxiv.org/abs/2305.15801 · Sim-to-sim transfer: https://arxiv.org/abs/2205.05061
- RLBot framework & championships: https://rlbot.org · https://rlbot.org/tournament/ · ML FAQ: https://wiki.rlbot.org/v4/botmaking/machine-learning-faq/
- Deploy bridge examples: https://github.com/ZealanL/RLGym-PPO-RLBot-Example · https://github.com/Martico2432/Rlgym-v2-to-rlbot-v5
