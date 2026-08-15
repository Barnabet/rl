# stagec-8xp Cutover Runbook (obs-v4 audit-fix bundle era)

**Status: EXECUTED 2026-08-15 ~02:20 UTC (autonomous, per Louis's 2026-08-14
pre-authorization). Era is LIVE. Gate results:**

- Distill (teacher 140031912): VALIDATION kl=0.4043, argmax_agree=0.4750,
  value_mse=0.0108 — best teacher-student agreement ever (8x era: 0.669/31.4%).
- Export parity: all 520 dims ≤4.8e-7, net probs ≤5.4e-7, argmax 36/36 — PASS.
  (Note: ParityTest `--attn` arg order is `<cases> <output> <checkpointDir>`.)
- Anchor eval: export 81W-108L-11D over 200 games vs 140M teacher (40.5%) —
  in the expected near-parity band, not collapsed — PASS.
- Boost-hold probe (10M steps, ~1h45): Reward/BoostHold 0.118 → ~0.69
  (target 0.4+), entropy 0.63, KL at target, no NaN, save+resume verified —
  PASS, decisively. Probe artifacts deleted.
- Launch: obs-v4 banner OK, reward block byte-identical to 8x (+BoostPickup 0,
  BoostHold 0 inert lines), first iterations sane (ent 0.73, KL ramping to
  target). Old daemons retired, c8xp daemons up, sentinel removed,
  health monitor re-armed.
- First-checkpoint end-to-end verified at ckpt 20031548 (10M skipped by the
  20M cadence): ladder_self mu 25.41 (fresh ladder seed), kpi270c 0.825,
  kpi1430c 0.425, kpi8xt 0.415 (≈ the 40.5% launch anchor — the A/B baseline),
  nextoc 0.005 (1-199; 140M teacher was 0.050 — tail-event wins, expect
  recovery with training), wandb stagec8xp-r1 syncing. Era entropy settling
  ~0.55 at ent 0.005 (8x sat at 0.64). Known issue: the `eval.py kpi` battery
  stage fails on v4 checkpoints (ball-pred-grid guard; python play can't mix
  grids) — non-blocking, C++ probes unaffected, tracked as task #17.
- 2026-08-15 addendum — SPS accounting settled: 8xp runs ~28s PPO learn /
  ~1,600 SPS vs the 8x teacher's 15.7s / ~2,870. The fp32-residual-leak theory
  was falsified by a controlled restart at 40M (cast fix in binary: 28.2s →
  28.1s, no change; autocast bf16-casts matmul inputs regardless of residual
  dtype, so the leak never touched the heavy ops). Real cause: obs-v4 is
  numEntities 13 vs v1's 7 → ≈1.9× compute per step across both trunks. This
  is the era's honest speed, by design, not a regression to chase. (The cast
  fix is kept — harmless, parity 36/36.) 40M battery: ladder mu 29.66,
  kpi270c 0.815, kpi1430c 0.590 (ALL-TIME HIGH vs 8x era's 0.535 peak),
  kpi8xt 0.455, nextoc 0.08 (recovered past teacher's 0.050).

## What this era is

The 2026-08-14 training audit found the bot's precision/bounce-reading/goal
problems trace to concrete defects. Louis: "we fix them now" — everything is
bundled into ONE era instead of an obs-only A/B:

- **AttnObsV4 (520-dim)** — entity block identical to V3 (pad perception kept),
  globals gain: 5 ball-prediction samples at 0.25/0.75/1.25/2.0/3.5s (frozen at
  goal-plane crossing — fixes both the prediction[0]==now off-by-one and
  post-goal garbage), first-bounce block (has/time/landing xy/post-speed),
  scored flag, arena-geometry distances (side wall, own/opp back wall signed
  for the goal cavity, ceiling, in-cavity flag — the "tripping in goals" fix),
  wheel-contact fraction.
- **Trainer numerics fixes** (in build-8xp only; build-bf16 untouched):
  fp32 critic inference for GAE; logprob recompute at collection time so
  epoch-0 PPO ratios are exactly 1 under bf16; guiding-loss × batchSizeRatio
  (was ~64× too strong); fp32-force under bf16 autocast for the entity encoder
  and policy/critic heads (obs no longer round to ~9-18uu before the net).
- **REWARDS UNCHANGED** (`reward_weights_v3.json` byte-identical; BoostPickup
  compiled-in, inert). Action grid / tick skip untouched (own future era).
- **--ent 0.005 at launch** (not 0.008): the student inherits the teacher's
  annealed entropy; 8x is already running trimmed at 0.005 on Louis's order.

## Gates already PASSED (2026-08-14, rebuilt binary 20:15)

- v4 obs parity: all 520 dims C++ vs Python ≤ 4.8e-07 across 1v1/2v2/3v3.
- v3 regression parity on the same rebuilt binary: PASSED.
- `--pred-dump` micro-test: C++ sidecar path vs python `_pred_globals`
  bit-exact (max diff 0.000000, 288 elements).
- `strings` check: `--obs-v4` and `--pred-dump` present in fresh binaries.

## Remaining gates (in execution order at cutover)

0. **Pred sidecar** `pred_v4.npy` for `bc-attn-1v1-new/1v1` — running since
   ~20:20 (6 nice'd procs, log `/workspace/cpp/data/pred_regen_v4.log`).
   Sanity: row count == 44,942,252 and a spot-check batch matches python.
1. **Production distill** (teacher = NEWEST 8x ckpt at cutover; refresh
   anchors/8x-teacher to the same one):
   ```
   cd /workspace/bot && python -u distill_attn.py \
     --teacher /workspace/cpp/data/checkpoints/stagec-8x/<NEWEST> \
     --out data/distill/8xp-v4 --student-obs-v4 \
     --embed 512 --layers 4 --heads 8 \
     --policy-sizes 512,512 --critic-sizes 1024,1024 \
     --steps 20000 --batch 1024
   ```
   GPU is free during this (trainer stopped first — the accepted idle window).
   Export lands at `data/distill/8xp-v4/cpp`. Meter: argmax agreement; val KL
   should land near the v3 smoke numbers.
2. **Parity gate on the real export**: ParityTest checkpoint dump + `tools/
   attn_parity.py compare --checkpoint data/distill/8xp-v4/cpp --obs-v4`.
3. **Anchor gate**: export vs 8x teacher via `build-8xp/BotTrain --eval-match`
   — near-parity, definitely not collapsed.
4. **Boost-hold learning probe (Louis 2026-08-14) — replaces/upgrades the smoke
   gate**: ~10M steps (~1h) on a THROWAWAY copy of the distill export, real 8xp
   flags except `--reward-weights reward_weights_boost_probe.json` (all zeros +
   BoostHold 1.0 — new per-step reward = 0.01·boost, compiled into build-8xp,
   absent from era files) and scratch `--checkpoints` + a scratch COPY of the
   opponent pool JSON (the pool file is written during training — never point
   the probe at the era's file). Purpose: verify the fixed stack can learn a
   LARGE behavior change from reward alone — the agent currently dumps boost
   instantly; if Reward/BoostHold per-step climbs from ~0.05 toward 0.4+ within
   10M steps, the training machinery demonstrably reshapes behavior fast.
   Degenerate play (pad-camping hoarder) is EXPECTED and fine — it's a probe.
   Also serves as the smoke gate: KL/entropy in normal bands, no NaN,
   save+resume works. Probe artifacts are deleted afterward; the real era
   launches from the untouched distill export.

## Cutover sequence

1. `touch /workspace/cpp/data/NO_AUTORESTART` (watchdog sentinel).
2. Wait for save quiescence on the live trainer (arch.json present + 15s mtime
   quiet — memory `checkpoint-save-race`), then kill the 8x trainer
   (`pgrep -x BotTrain`, verify exe is build-bf16, NOT an eval pid).
3. Freeze the teacher anchor from the NEWEST checkpoint:
   `cp -r .../stagec-8x/<NEWEST> .../checkpoints/anchors/8x-teacher`
   (replace the stale copy; autoeval_stagec8xp.sh probes it as `kpi8xt`).
4. Run gates 1-4 above (GPU idle window).
5. Activate the new cmd (temp+mv, never edit in place): keep old file as
   `trainer_cmd_8x-era.sh.bak`, then
   `cp trainer_cmd_8xp.sh trainer_cmd.sh.new && mv trainer_cmd.sh.new trainer_cmd.sh`.
6. Stop old eval daemons: autoeval_stagec.sh, selfladder watch (stage c),
   wandb_sidecar (stage c). Leave backup_latest.sh + watchdog running.
7. Start the trainer via `bash /workspace/cpp/data/trainer_cmd.sh` — confirm
   the obs-v4 banner in stagec-8xp.log, RewardWeight lines byte-identical to
   the 8x block (BoostPickup 0), first iterations sane (KL, entropy, SPS).
8. Start new daemons from /workspace/bot:
   `nohup taskset -c 0,1 nice -n 19 bash tools/autoeval_stagec8xp.sh >> data/eval/autoeval_stagec8xp.log 2>&1 &`
   `nohup python -u selfladder.py watch --stage c8xp >> data/eval/selfladder_watch_c8xp.log 2>&1 &`
   `nohup python3 wandb_sidecar.py --stage c8xp >> data/eval/sidecar_c8xp.log 2>&1 &`
9. `rm /workspace/cpp/data/NO_AUTORESTART`.
10. Watch the first checkpoint end-to-end: save → autoeval kpi/kpi270c/
    kpi1430c/kpi8xt/nexto rows in metrics_c8xp.jsonl → wandb run stagec8xp-r1.

## Rollback

The 8x era stays intact: checkpoints/stagec-8x untouched, binary build-bf16
untouched (numerics edits live in shared SOURCES but build-bf16 was never
rebuilt — do not rebuild it), old cmd preserved as trainer_cmd_8x-era.sh.bak.
Rollback = sentinel, kill trainer, mv the .bak back over trainer_cmd.sh,
restart, re-arm old daemons. 8x-era evals keep working throughout.
