# StageB — RLBot v5 bot

> **Retired-lineage notice (2026-08-13):** this is a preserved Stage-B
> deployment package, not the live training policy. Current Stage-C uses a
> 289-dimensional observation and requires a different export/deployment
> bridge. Do not substitute the guided `1420030708` experiment. See
> `/workspace/bot/TEACHER_EXPERIMENT_2026-08-13.md` and
> `/workspace/bot/RLBOT_PLAN.md` before updating this package.

The Stage-B PPO policy (GigaLearnCPP self-play, 210-dim `V2Obs`, 90-action
lookup table, acting at 15 Hz) packaged as an offline RLBot v5 bot. See
`/workspace/bot/RLBOT_PLAN.md` for the full design.

This folder is self-contained: pure-numpy vendored obs/action code
(`vendored/`), an exported plain-torch policy (`model/model.pt` +
`model/meta.json`), and the bridge itself (`bot.py`). At runtime it needs
only `rlbot`, `rlgym-compat`, `numpy`, `torch` (CPU) — no rlgym / RocketSim.

## Windows setup

1. Install **Python 3.11 or 3.12** from python.org (check "Add to PATH").
   `rlbot` requires >=3.11; do NOT use the Microsoft Store build.
2. Copy this `stageb_bot/` folder somewhere, e.g. `C:\rlbot\stageb_bot\`.
3. Create a venv **next to** the folder (bot.toml expects `..\venv`):
   ```bat
   cd C:\rlbot
   python -m venv venv
   venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
   venv\Scripts\pip install -r stageb_bot\requirements.txt
   ```
4. Install the **RLBot GUI v5** from https://rlbot.org/v5 (it manages
   RLBotServer and the botpack; Nexto is in the botpack via the NectoFamily
   v5 port).
5. GUI → Add → Load `stageb_bot\bot.toml` → drag StageB onto a team → start an
   exhibition match (Steam and Epic both work; offline only).

Environment toggles (set before launching the GUI, or in a wrapper script):

- `STAGEB_ARGMAX=1` — deterministic argmax play instead of sampling
  (sampling is the default and matches training/eval behavior).
- `STAGEB_FIX_PAD_TIMERS=0` — disable the boost-pad timer semantic
  correction (see checklist item 2).

## First-run checklist (TODO(windows) markers in bot.py)

Nothing below could be verified on the Linux training pod (no game, no
RLBotServer, and rlbot/rlgym-compat are deliberately not installed there).
Grep `bot.py` for `TODO(windows)`:

1. **compat state construction** — `GameState.create_compat_game_state(field_info)`
   signature against the installed rlgym-compat 2.3.6, and the car-dict key
   (`_resolve_agent_key`: tries `player.player_id`, then `self.index`).
2. **R1 boost-pad timers** — v5 packets report seconds *since* pickup, rlgym
   wants seconds *until* available. `bot.py` recomputes them from the packet
   (`_fix_boost_pad_timers`). If the installed rlgym-compat already converts,
   the fix would double-convert: check `state.boost_pad_timers` right after a
   pickup (should count *down* from 10/4 to 0) and set
   `STAGEB_FIX_PAD_TIMERS=0` if compat alone is already correct.
3. **R3 ball prediction indexing** — verify `ball_prediction.slices[0]` is the
   current tick, so `slices[60*(i+1)]` is (i+1)*0.5 s ahead
   (`_build_ball_prediction`).
4. **MatchPhase gating** — confirm `MatchPhase.Kickoff` / `MatchPhase.Active`
   member names in the installed `rlbot.flat` build (beta API churn, risk R4).
5. **In-game sanity** (plan section 5.8): kickoff behavior, boost-pad
   awareness, no spin-outs (would indicate mirroring/rotation bugs), in-game
   performance meter near 100%.

## Updating the model

On the pod:

```bash
python /workspace/bot/rlbot_bot/export_policy.py \
    /workspace/cpp/data/checkpoints/stageb/<checkpoint_id>
python /workspace/bot/rlbot_bot/parity_test.py   # must pass bit-identical
```

then copy the refreshed `model/model.pt` + `model/meta.json` to Windows.
`model/meta.json` records which checkpoint is packaged (`source_ckpt`).

## What's in the box

| File | Purpose |
|---|---|
| `bot.py` | RLBot v5 `Bot` subclass: rlgym-compat state, tick-skip 8, inference |
| `policy.py` | rebuilds the MLP from `model/` and replicates training normalization: `clip((obs-mean0)/std0, -5, 5)` |
| `vendored/` | frozen pure-numpy copies of the rlgym/rlgym_tools/botlib obs + action-table code (see `vendored/__init__.py`) |
| `model/` | exported checkpoint (`model.pt` state_dict + `meta.json`) |
| `bot.toml` / `loadout.toml` | RLBot GUI config / cosmetics |
