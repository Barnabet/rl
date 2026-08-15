# Rocket League Bot — Stage-C Training

> **Current status (2026-08-13):** ordinary Stage-C PPO is running without a
> human-replay guide. Normal checkpoints live only in
> `/workspace/cpp/data/checkpoints/stagec`; the rejected guided 1.420B experiment
> lives in `stagec-teacher`. W&B: `stagec-r12-no-teacher`. See
> [TEACHER_EXPERIMENT_2026-08-13.md](TEACHER_EXPERIMENT_2026-08-13.md) for the
> complete measurements, failure analysis, and checkpoint history.

Implements `STRATEGY.md` (see also the original `/workspace/overall-project-plan.md`):
PPO self-play on RocketSim via RLGym 2.0 + rlgym-ppo, aimed at the RLBot
Championship ML division (2v2 / random modes).

## Layout

- `train.py` — entry point. `python3 train.py --phase early` (auto-resumes latest
  checkpoint of the same `--run-name`).
- `eval.py` — TrueSkill ladder CLI: `match A B`, `rate DIR`, `table`.
  Ratings persist in `data/eval/ratings.json`.
- `botlib/env.py` — v2 env factory: multi-mode (1v1/2v2/3v3 mixed per episode),
  90-action lookup at tick skip 8 (15 Hz), goal termination, 30 s no-touch /
  300 s timeout truncation. State resets: ~70% high-rank replay states (per-mode
  files) / 15% kickoff / 15% random-physics exploration. `build_v1_rlgym_env` kept
  for evaluating old 92-dim checkpoints.
- `botlib/obs.py` — V2Obs: RelativeDefaultObs (zero-padded 3v3) + previous action
  + ball-prediction samples (0.5/1/2/3/5 s), 210 dims.
- `botlib/actions.py` — TrackedLookupAction (publishes prev actions to shared_info).
- `botlib/eval.py` — checkpoint loading (arch inferred from state dict, obs
  standardization replicated), match runner, TrueSkill ladder.
- `botlib/rewards.py` — composable reward stack with per-component wandb logging.
  Phases: `early` (touch, speed-to-ball, face-ball, in-air, team goals) → `mid`
  (strength-scaled touch, ball-to-goal velocity, boost economy, goals with
  aggression bias 0.2). Team goals use spirit-blended distribution (selflessness 0.6).
- `botlib/metrics.py` — logs `rewards/*` component means and `game/*` health
  metrics (ball speed, car speed, air fraction, touch rate).
- `data/replays/state-mutators/` — replay-state datasets (1v1/2v2/3v3) from the
  rlgym-tools Drive folder.
- `data/checkpoints/<phase>/` — checkpoints every 10M steps, 30 kept.
- `data/train-early.log` — live run log.

## Operating the run

- wandb runs offline unless `WANDB_API_KEY` is set; sync with
  `wandb sync data/wandb/wandb/offline-run-*`.
- Health signals: entropy ≈ 2 and slowly declining; SPS steady; per-component
  reward curves (touch rate should climb first).
- Switch to `--phase mid` once ball touches are consistent (~100M+ steps).

## Next steps (per master plan)

1. Past-version opponent pool + TrueSkill checkpoint ladder (Phase 1 completion).
2. Port config to RLGymPPO_CPP for ~5× SPS (Phase 2).
3. EARL-style attention obs + variable team size (Phase 3).
4. Replay BC pretraining + KL-regularized PPO (Phase 4).

## Stage-C human-replay teacher

The current attention-compatible BC pipeline is separate from the legacy
210-feature/1v1 `bc_preprocess.py` experiment:

```bash
nice -n 19 ionice -c3 python3 bc_attn_preprocess.py --mode 1v1 --workers 6
nice -n 19 ionice -c3 python3 bc_attn_preprocess.py --mode 2v2 --workers 6
nice -n 19 ionice -c3 python3 bc_attn_preprocess.py --mode 3v3 --workers 6
python3 bc_attn_train.py --batch 1024 --epochs 4
```

The trainer defaults to a 15% 1v1 / 70% 2v2 / 15% 3v3 sampler. It writes a
resumable checkpoint to `data/bc-attn/teacher/latest.pt`, the best validation
checkpoint to `teacher.pt`, and C++-loadable policy archives under
`data/bc-attn/teacher/cpp/`. Validation is split by blocks of adjacent source
frames rather than individual car observations.

For the independent dense 1v1 experiment, use
`bc_attn_preprocess_dense.py` and train with `--zero-prev-action`. That flag is
mandatory: the first dense model saw the human's real previous action and
learned to repeat it, producing a misleading 50.17% teacher-forced score and
broken closed-loop behavior. The corrected export is structurally invariant to
previous actions and reaches 41.86% on the 979,442-decision new validation set.
It is an experimental prior, not a standalone game policy.

### External 1v1 corpus

`data/replays/season13-ssl/ranked-duels/` contains 8,019 Season 13 ranked-SSL
1v1 replays (833 match-hours).  Its `__ballchasing.ijson` sidecar records the
source metadata.  State-position fingerprinting proved that this archive is the
source of the older `state-mutators/replay_frames_1v1.npy`; it provides denser
chronology and real previous-action history, but is not independent training
data.

The independent 1v1 extension is
`data/replays/hlrlrd-parsed-new-1v1/`: 5,000 confirmed SSL-vs-SSL matches from
the newer high-level corpus, explicitly excluding every Season 13 UUID and all
newer raw replays already held locally.  `SELECTED_IDS.txt` fixes the exact
sample and `AUDIT.json` records 10.93 GiB / 44,227,949 dense ReplayFrames / 523.15
match-hours, with all 5,000 files readable and the expected 179-float 1v1 width.
At the live 15 Hz policy rate this represents about 56.5M new player decisions.

Reproduce or extend that deterministic, resumable selection with:

```bash
python3 tools/download_hlrlrd_parsed_1v1.py \
  --metadata data/replays/external-high-level-sample/1v1/metadata.jsonl \
  --out data/replays/hlrlrd-parsed-new-1v1 \
  --exclude-replays data/replays/season13-ssl/ranked-duels \
  --exclude-replays data/replays/high-level-1v1/1v1 \
  --limit 5000 --workers 16
```

The downloader admits only games whose metadata reports the minimum lobby rank
as Supersonic Legend, indexes only shards that parsed successfully upstream,
and retains already completed files across reruns.

### PPO state-setter caveat

The external 5,000-replay corpus is **not yet used by PPO's state setter**.
PPO still reads the older `/workspace/cpp/data/replay_states` bins (3.26M 1v1,
3.36M 2v2, 3.77M 3v3 frames). Converting a diverse new-SSL subset is a separate
future experiment; do not describe the current live PPO run as resetting from
the expanded corpus.
