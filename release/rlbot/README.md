# RLBot deployment map — stagec-8xp (AttnObsV4) policy

Everything needed to run `release/checkpoints/stagec-8xp-best/` in real Rocket
League via RLBot v5 is in this repo. This file maps the pieces.

## The model
`release/checkpoints/stagec-8xp-best/` — POLICY.lt + SHARED_HEAD.lt +
arch.json + RUNNING_STATS.json (see PROVENANCE.json for source step).
Load in python: `botlib.eval.Policy.from_cpp_dir(dir)` (keys on
arch.json obsSize 520 and rebuilds trunk+heads from the .lt files).

## The obs — AttnObsV4, 520 dims, 13 entities
- Python reference: `bot/botlib/obs.py` → `class AttnObsV4` — documented as a
  bit-identical mirror of the C++ builder.
- C++ source of truth: `cpp/GigaLearnCPP-Leak-rebuild/.../BotEnv/AttnObsV4.{h,cpp}`.
- Layout: 13 entities × 32 feats + 104 globals. Entities include the V3 pad
  entities — pad indexing must match RocketSim's boost-pad ordering.
- Ball-prediction globals use the v4 grid (4.5s horizon, 1-tick step source);
  RLBot's built-in ball prediction can supply the samples — verify grid times
  match `AttnObsV4.PRED_*` constants.

## The actions — 90-entry lookup table, tick skip 8
- `bot/botlib/actions.py` (and the stage-B bot's
  `bot/rlbot_bot/stageb_bot/vendored/lookup_table.py` for the deployment-side
  pattern). Policy outputs a 90-way categorical; each entry is a full
  controller state. Hold each chosen action for 8 physics ticks (15 Hz).

## The wiring template
`bot/rlbot_bot/stageb_bot/` is a complete, previously-working RLBot v5 bot
(TCP/flatbuffers loop, bot.toml, packet→obs adapter, torch policy in-process)
built for the retired 210-dim stage-B policy. To deploy 8xp: keep bot.py's
frame/loop structure, replace the vendored v2 obs with an adapter that fills
`AttnObsV4` from the GamePacket (car/ball physics, boost pads, ball-pred
samples), swap the model loading for `Policy.from_cpp_dir`, keep tick skip 8.
`bot/RLBOT_PLAN.md` documents the RLBot v5 architecture research (status note
at top predates this era — the framework sections still apply, the obs/model
sections don't).

## Gotchas
- Sample from the policy distribution (training deployment mode); argmax play
  is measurably different.
- RUNNING_STATS.json must be applied exactly as `botlib/eval.py` does.
- Team mirroring: AttnObsV4 handles orange-side mirroring internally (see the
  C++ builder); the adapter must pass raw field coordinates, not pre-mirrored.
- Parity harness: `bot/rlbot_bot/parity_test.py` compared stage-B deployment
  obs vs training obs — adapt it for v4 before trusting live play.
