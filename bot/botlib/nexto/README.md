# Nexto eval opponent

Fixed external benchmark: the public **Nexto** bot (SSL-level, Necto family)
playing inside our rlgym 2.0 / RocketSim eval harness, so any checkpoint can
run a "vs Nexto" series via:

    python eval.py match nexto cpp:/workspace/cpp/data/checkpoints/stageb/<ts> -n 16

## What's pinned

- Upstream: github.com/Rolv-Arild/Necto @ `2e6ed7d6ed2b352e8ff529d4a12a0c9c70c28cca`
  (clone at /workspace/nexto), files `rlbot-support/Nexto/{nexto-model.pt, nexto_obs.py, agent.py, bot.py}`.
- `nexto-model.pt` — torch.jit attention actor, copied verbatim into this dir.
- `nexto_obs.py` — vendored batched obs-builder core + their action lookup
  table (numerics byte-for-byte upstream; v1 rlgym_compat plumbing stripped).
- License: **CC BY-NC-SA 4.0** (non-commercial). Fine for internal eval; do
  not ship the model or derivatives commercially.

## How the adapter works (adapter.py)

- `_encode_v2_state` builds the rlgym-v1 encoded-state row their builder
  consumes, straight from our rlgym 2.0 `GameState`. Only fields their
  `batched_build_obs` actually reads are populated: pad-active flags, ball
  pos/lin/ang vel, per-car pos/quat/linvel/angvel, team, is_demoed, on_ground,
  has_flip, boost. Scores, car_id, inverted ball/car data, ball_touched are
  zeroed (verified unread).
- `NextoV2Obs` implements the rlgym 2.0 ObsBuilder interface returning their
  `(q, kv, m)` tuples; previous 8-dim controls come from
  `shared_info["prev_actions"]` (published by our `TrackedLookupAction`),
  matching how RLBot Nexto feeds its last action back in.
- `NextoPolicy.act` runs the jit model (default beta=1, i.e. argmax — RLBot's
  default) and maps the chosen Nexto action index to our env action index.

## Verified equivalences (no remapping needed)

- **Action table**: our `LookupTableAction` table is row-for-row identical to
  Nexto's (`_build_action_map` asserts exact unique row matches at load and
  raises if the spaces ever diverge; today the map is the identity).
- **Boost pads**: rlgym 2.0 `BOOST_LOCATIONS` and the RocketSim arena pad
  order match Nexto's v1 `BOOST_LOCATIONS` in-order (max XY delta 2uu — the
  known 3308/3310 constant quirk on one small pad). v2 `boost_pad_timers`
  cooldown==0 maps to v1's "pad active" flag.
- **Rotations**: rlgym 2.0 `rotation_to_quaternion`/`quat_to_rot_mtx` are
  byte-identical to the v1 functions Nexto's `_quats_to_rot_mtx` inverts, so
  `car.physics.quaternion` passes through with no conversion.
- **Scales**: v2 `boost_amount` is 0-100, divided by 100 to v1's 0-1.
- **Tick skip**: both act every 8 ticks.

## Known approximations

- No hardcoded kickoffs: RLBot Nexto scripts its kickoffs (speedflip) and
  samples stochastically (beta=0.5) during kickoff pauses; here the raw policy
  plays kickoffs deterministically. Slightly weakens its kickoff only.
- Demo timers / boost timers: upstream feeds 0/1 flags where timers were
  intended (their own FIXME) — we replicate that behavior exactly.
- `has_flip` uses v2's property (jump/dodge window semantics match v1 closely
  but not bit-exactly during edge cases like autoflip).
- No "toxic" quickchats. Tragically.

## Validation (2026-08-09)

- nexto vs random, 6 games: **6-0** nexto
- nexto vs stageb/50037375 (50M), 6 games: **6-0** nexto
- nexto vs stageb/130033960 (130M, current best), 16 games: **16-0** nexto.
  Expected — Nexto is SSL-level; this is the yardstick, not a verdict. None of
  these runs touched the TrueSkill ladder (played via play_match directly);
  the main session decides cadence/recording.
