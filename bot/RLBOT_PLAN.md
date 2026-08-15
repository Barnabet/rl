# RLBot v5 Deployment Plan

> **Status note (2026-08-13):** this plan was written for the retired Stage-B
> 210-dimensional policy. The current Stage-C policy uses a 289-dimensional
> observation and needs a matching deployment bridge. Do not deploy the guided
> `1420030708` artifact as the canonical bot; it is retained under
> `/workspace/cpp/data/checkpoints/stagec-teacher` as an experiment. Current
> lineage: `/workspace/bot/TEACHER_EXPERIMENT_2026-08-13.md`.

Goal: run our Stage-B policy (GigaLearnCPP checkpoint, 210-dim V2Obs, 90-action
lookup table, tick skip 8) as an offline RLBot v5 bot on the user's Windows PC —
exhibition matches vs Nexto/botpack bots and vs the user.

This document is self-contained: a fresh agent should be able to implement the
bridge from this doc plus the referenced source files.

---

## 1. RLBot v5 in a nutshell (researched 2026-08)

- **Architecture**: A match orchestrator (RLBot GUI v5, download at
  https://rlbot.org/v5) starts **RLBotServer** (core, uses closed-source
  Bridge.dll wrapping the official Psyonix API), which launches Rocket League
  with `-rlbot` and spawns each bot as its **own OS process**. Bots talk to the
  server over **TCP sockets with flatbuffers** messages. Server → bot:
  `GamePacket` each tick; bot → server: `PlayerInput{player_index,
  controller_state}`. Docs: https://wiki.rlbot.org/v5/framework/architecture/
- **Tick rate**: physics is 120 Hz; bots receive a `GamePacket` and their
  `get_output()` is called at `min(game_fps, 120)` Hz. Bots that respond too
  slowly miss ticks (in-game performance meter shows <100%). We act every 8
  ticks (15 Hz) and hold controls in between — well within budget.
- **Python API** (`pip install rlbot==2.0.0b53` — still beta as of Aug 2026, pin
  the exact version; requires **Python 3.11+**). Package repo:
  https://github.com/RLBot/python-interface ; canonical example:
  https://github.com/RLBot/python-example (`src/bot.py`, `src/bot.toml`).
  ```python
  from rlbot.flat import ControllerState, GamePacket
  from rlbot.managers import Bot

  class MyBot(Bot):
      def initialize(self):            # called once, self.field_info available
          ...
      def get_output(self, packet: GamePacket) -> ControllerState:
          ...
  if __name__ == "__main__":
      MyBot("louis/stageb_bot").run()   # arg must equal bot.toml agent_id
  ```
  Useful attributes on `Bot`: `self.index` (our index into `packet.players`),
  `self.team` (0 blue / 1 orange), `self.field_info` (static boost pad list),
  `self.ball_prediction` (see §3.8), `self.match_config`.
- **Bot config** (`bot.toml`, schema https://rlbot.org/schemas/agent.json):
  `[settings]` name, `agent_id`, `run_command = "..\\venv\\Scripts\\python bot.py"`,
  `run_command_linux`, `loadout_file`; `[details]` description/developer/language.
  The GUI loads the toml, user picks teams, starts an exhibition match. Nexto is
  in the v5 botpack (port: https://github.com/VirxEC/NectoFamily).
- **Packaging**: for distribution the community compiles bots to standalone
  executables with PyInstaller + "Bob" (Docker). **Not needed for us** — for one
  user's own PC, a folder + venv + `bot.toml` pointing at the venv's python is
  the supported and simplest path.

## 2. Recommended approach

Reuse, don't reimplement:

1. **`rlgym-compat` 2.3.6** (PyPI, Python >=3.11, dep: numpy only; repo
   https://github.com/RLGym/rlgym-compat) maintained by the RLGym devs
   specifically for this bridge. It rebuilds a **rlgym 2.0 API `GameState`**
   (same `Car`/`PhysicsObject` field names our obs builder reads) from v5
   `FieldInfo` + `GamePacket`, including euler→rotation-matrix conversion,
   boost-pad reordering to `BOOST_LOCATIONS` order (spatial matching, atol=2),
   handbrake ramp reconstruction, air-state → `on_ground`/`is_jumping` mapping,
   `air_time_since_jump` from `dodge_timeout`, and inverted properties.
   `GameState.create_compat_game_state(field_info, ...)` then
   `state.update(packet)` each tick.
2. **Vendor** (copy into the bot package, frozen) the pure-numpy obs code:
   `botlib/obs.py` (`V2Obs`), rlgym_tools' `RelativeDefaultObs` +
   `relative_physics`, and rlgym's `common_values` constants — so the user's
   machine needs **no rlgym / rlgym_tools / RocketSim install**, only
   `rlbot`, `rlgym-compat`, `numpy`, `torch` (CPU).
3. **Export the policy on the pod** to a plain `state_dict` + JSON meta
   (layer sizes, `mean0`, `std0`) instead of shipping the C++ `POLICY.lt`
   jit archive — removes any cross-platform `torch.jit.load` risk. The MLP
   rebuild logic already exists in `Policy.from_cpp_dir()`
   (/workspace/bot/botlib/eval.py, lines 104–144).

Good parity news found during research:
- rlgym's `RocketSimEngine` defaults to `rlbot_delay=True` (1-tick action
  delay), i.e. **training already matched RLBot's inherent input delay**.
- The 8-dim parsed action order `[throttle, steer, pitch, yaw, roll, jump,
  boost, handbrake]` maps **1:1 by name** onto v5 `ControllerState` fields.
- v5's ball prediction is RocketSim-based (720 slices, 6 s @ 120 Hz,
  `slices[0]` = current state) — same simulator as our
  `BallPredictionProvider`, so predicted trajectories match closely.

## 3. Obs / action parity checklist (rlgym source → RLBot v5 source)

Our obs is 210 dims: `V2Obs` = `RelativeDefaultObs(zero_padding=3)` (172) +
prev action (8) + ball prediction (30). Layout and per-field mapping. Coefs:
POS=1/2300, LIN_VEL=1/2300, ANG_VEL=1/π, PAD=1/10, BOOST=1/100.

| Idx | Field (rlgym source) | RLBot v5 source / handling |
|---|---|---|
| 0–2 | rel ball position, agent-car-local frame, ×1/2300 (`relative_physics(car.physics, state.ball)` — world frame, NOT team-inverted, for both teams) | compat `state.ball` + compat `car.physics`; reuse vendored `relative_physics` (rotation matrix from euler via rlgym-compat) |
| 3–5 | rel ball linear velocity ×1/2300 | same |
| 6–8 | rel ball angular velocity ×1/π | same |
| 9–42 | 34 boost pad timers = **seconds until pad is available** (0 = active), ×1/10, ordered per `rlgym.rocket_league.common_values.BOOST_LOCATIONS`, array **reversed** for orange | `packet.boost_pads[i].timer` = **seconds SINCE pickup** (0 = active!) + `is_active`; pads ordered by (y, x); `field_info.boost_pads[i].is_full_boost` for cooldown. rlgym-compat reorders to BOOST_LOCATIONS but (per source read 2026-08) assigns `timer` **directly without semantic conversion** → **must verify / correct**: `rlgym_timer = 0 if is_active else max((10 if big else 4) - timer, 0)`. See §6 risk R1. Orange reversal handled by compat `inverted_boost_pad_timers`. |
| 43–51 | agent flags: `is_holding_jump, handbrake(ramped float), has_jumped, is_jumping, has_flipped, is_flipping, has_double_jumped, can_flip, air_time_since_jump` | rlgym-compat Car: `last_input.jump`; handbrake ramp reconstructed (POWERSLIDE rise/fall rates); `has_jumped`; air_state==Jumping (with 6-tick ground grace); `has_dodged`; derived `has_flipped and flip_time < FLIP_TORQUE_TIME`; `has_double_jumped`; derived property; `DOUBLEJUMP_MAX_DELAY − dodge_timeout` (reset on ground) |
| 52–71 | self car, absolute frame, **team-mirrored for orange** (`car.inverted_physics`): pos×1/2300, forward(3), up(3), linvel×1/2300, angvel×1/π, boost×1/100, demo_respawn_timer, on_ground, is_boosting, is_supersonic | compat `car.physics` / `car.inverted_physics` (negate x,y). `boost` is 0–100 in both (no rescale). `demo_respawn_timer = 0 if demolished_timeout == −1 else demolished_timeout`. `on_ground` from air_state. `is_boosting`: rlgym = `boost_active_time > 0` — compat reconstructs; verify it matches `last_input.boost and boost>0` behavior (risk R2). `is_supersonic` direct. |
| 72–111 | 2 ally slots × 20: same 20-dim block but physics **relative to agent car** (world-frame `relative_physics`), zero-padded | same vendored code over compat cars; iterate `state.cars` skipping self, group by `team_num` |
| 112–171 | 3 enemy slots × 20, relative, zero-padded | same |
| 172–179 | previous parsed action, 8 dims `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]` (from `shared_info["prev_actions"]`, zeros on reset) | bot tracks its own last lookup-table row; zeros at match start / after goal reset (mirror `TrackedLookupAction.reset`) |
| 180–209 | ball prediction: 5 samples at **0.5/1/2/3/5 s ahead** × (pos×1/2300, linvel×1/2300), **team-mirrored for orange** via `PhysicsObject.inverted()`. Provider list: entry *i* = (i+1)×0.5 s ahead; `PRED_SAMPLE_IDXS=(0,1,3,5,9)` | `self.ball_prediction.slices` (720 slices, 6 s @120 Hz, `slices[0]` = now, per gamedata.fbs) → sample `slices[60], [120], [240], [360], [600]`; wrap in minimal PhysicsObject with `.inverted()`. Verify off-by-one empirically (risk R3). |

Post-obs normalization (must replicate exactly, from `Policy.from_cpp_dir`):
`x = clip((obs − mean0) / std0, −5, 5)` with **scalar** `mean0=0.20869953942979091`,
`std0=0.544583251982284` from `/workspace/cpp/data/obs_stats.json` (bake into
exported meta.json; do not hardcode elsewhere).

Action side: policy outputs logits over **90 actions**; table is
`LookupTableAction.make_lookup_table()` (vendor a frozen copy — 90×8 array,
same generation code as `rlgym.rocket_league.action_parsers.lookup_table_action`).
Row → `ControllerState(throttle=r[0], steer=r[1], pitch=r[2], yaw=r[3],
roll=r[4], jump=bool(r[5]), boost=bool(r[6]), handbrake=bool(r[7]))`.
Confirmed identical semantics to training (`rocketsim_engine.py` lines 83–91).

Coordinate/units parity: both sides use Unreal units (uu), z-up, blue goal at
y=−5120, gravity −650; v5 `Rotator` pitch/yaw/roll in radians → rotation matrix
handled by rlgym-compat's math (same convention rlgym uses).

Tick skip: training = `RepeatAction(..., repeats=8)` → act at 15 Hz. In the
bot: accumulate `packet.match_info.frame_num` deltas; when ≥8 ticks have
elapsed since last inference, run the policy and update held controls;
otherwise return the held `ControllerState`. (Packets can skip frames —
`frame_num` may advance >1 per packet; use deltas, not a packet counter.)

## 4. File layout (new, under /workspace/bot/rlbot_bot/)

```
rlbot_bot/
├── stageb_bot/                  # the folder the user copies to Windows
│   ├── bot.toml                 # agent_id "louis/stageb_bot"; run_command → venv python bot.py
│   ├── loadout.toml             # car cosmetics (copy from python-example, optional)
│   ├── requirements.txt         # rlbot==2.0.0b53, rlgym-compat==2.3.6, numpy<3, torch (CPU)
│   ├── README.md                # Windows setup steps (§5.7)
│   ├── bot.py                   # Bot subclass: compat GameState, tick-skip loop, inference
│   ├── policy.py                # MLP rebuild from model.pt + meta.json; normalize+softmax(+argmax flag)
│   ├── vendored/
│   │   ├── __init__.py
│   │   ├── common_values.py     # BOOST_LOCATIONS, team consts (frozen copy from rlgym)
│   │   ├── relative.py          # relative_physics (frozen copy from rlgym_tools)
│   │   ├── relative_default_obs.py  # frozen RelativeDefaultObs (rlgym imports → rlgym_compat)
│   │   ├── v2_obs.py            # frozen botlib/obs.py V2Obs (same import swap)
│   │   └── lookup_table.py      # frozen 90-action make_lookup_table()
│   └── model/
│       ├── model.pt             # exported state_dict (created by export script)
│       └── meta.json            # layer sizes, n_actions=90, obs_size=210, mean0, std0, checkpoint id
└── export_policy.py             # runs ON THE POD: POLICY.lt → model.pt + meta.json
```

## 5. Implementation steps

Status (2026-08-09): pod-side work (steps 1–3, 5, 6) is DONE — package at
`/workspace/bot/rlbot_bot/`, parity test passing bit-identically (obs and
logits max abs diff = 0.0, 1440 obs across 1v1/2v2/3v3, 500 logit checks).
First exported artifact: checkpoint `stageb/120006980` →
`rlbot_bot/stageb_bot/model/`. Step 4 (bot.py) is written but by nature
unverifiable on the pod — Windows-only checks are marked `TODO(windows)` in
bot.py and listed in `stageb_bot/README.md` "First-run checklist". Steps 7–8
remain for the user's Windows machine.

- [x] 1. Export script (`rlbot_bot/export_policy.py`)
- [x] 2. Vendor the obs stack (`rlbot_bot/stageb_bot/vendored/` — pure numpy,
      no rlgym_compat needed; duck-typed so pod parity tests run on rlgym
      states directly; added `physics_object.py` minimal PhysicsObject)
- [x] 3. policy.py (`rlbot_bot/stageb_bot/policy.py`)
- [~] 4. bot.py — implemented incl. R1 pad-timer correction, phase gating,
      frame_num tick skip; imports cleanly without rlbot; needs Windows
      verification (TODO(windows) markers)
- [x] 5. bot.toml + loadout.toml + requirements.txt
- [x] 6. Pod-side parity test (`rlbot_bot/parity_test.py`) — PASSING
- [ ] 7. Windows deployment (user, per stageb_bot/README.md)
- [ ] 8. In-game validation

1. **Export script** (`rlbot_bot/export_policy.py`, runs on pod): load
   `/workspace/cpp/data/checkpoints/stageb/<ts>/POLICY.lt` exactly as
   `Policy.from_cpp_dir` does (torch.jit param archive → Linear/ReLU
   Sequential), save `torch.save(module.state_dict(), model.pt)` +
   `meta.json` {layer_sizes, obs_size, n_actions, mean0, std0, source_ckpt}.
   Latest checkpoint as of writing: `.../stageb/90001475/`.
2. **Vendor the obs stack**: copy the five files in §4 `vendored/`, replacing
   `rlgym.*`/`rlgym_tools.*` imports with `rlgym_compat` equivalents (compat
   exposes `GameState`, `Car`, `PhysicsObject`, `common_values`). Keep the code
   byte-identical otherwise. Sources to copy from:
   - /workspace/bot/botlib/obs.py
   - /usr/local/lib/python3.12/dist-packages/rlgym_tools/rocket_league/obs_builders/relative_default_obs.py
   - /usr/local/lib/python3.12/dist-packages/rlgym_tools/rocket_league/math/relative.py
   - /usr/local/lib/python3.12/dist-packages/rlgym/rocket_league/common_values.py (constants only)
   - /usr/local/lib/python3.12/dist-packages/rlgym/rocket_league/action_parsers/lookup_table_action.py (make_lookup_table)
3. **policy.py**: rebuild MLP from meta.json layer sizes, load state_dict,
   `eval()`, `torch.set_num_threads(1)`, `torch.no_grad()`. `act(obs) -> int`:
   scalar-normalize+clip, forward, softmax; default **sampling** (matches
   training/eval behavior), `--argmax` option for deterministic play.
4. **bot.py** (the core bridge):
   - `initialize()`: build compat state via
     `GameState.create_compat_game_state(self.field_info)`; instantiate vendored
     `V2Obs(zero_padding=3)`; load policy; one warm-up forward; find our
     AgentID (`packet.players[self.index].player_id` under the default
     `agent_ids_fn` — resolve on first packet).
   - `get_output(packet)`:
     a. `state.update(packet)` every packet (keeps timers/ramps correct).
     b. Gate on `packet.match_info.match_phase` ∈ {Kickoff, Active}; otherwise
        return held/empty controls and reset prev-action + tick counter on
        phase transitions through GoalScored/Replay (mirrors episode reset).
     c. Tick-skip: advance by `frame_num` delta; if <8 ticks since last
        inference → return held `ControllerState`.
     d. Build `shared_info = {"prev_actions": {agent: last_8dim_row},
        "ball_prediction": [10 PhysicsObjects from slices[60(i+1)]]}`.
     e. `obs = v2obs.build_obs([agent], state, shared_info)[agent]`; assert
        len 210 once; `idx = policy.act(obs)`; row = lookup_table[idx];
        store as prev action; convert row → `ControllerState`; return.
   - Boost-pad timer correction from §3 R1 if rlgym-compat needs it (subclass
     or post-process `state.boost_pad_timers` before building obs).
5. **bot.toml + loadout.toml + requirements.txt** per §1/§4. Windows
   `run_command = "..\\venv\\Scripts\\python bot.py"` (venv sits next to the
   bot folder, as in python-example).
6. **Pod-side parity test** (no game needed): script that steps the real rlgym
   env (`build_rlgym_env`) with random actions, converts each rlgym `GameState`
   into a fake "packet-like" update for the vendored path where feasible — at
   minimum, assert vendored `V2Obs` + vendored table produce **bit-identical**
   obs/controls to `botlib` versions on the same rlgym states (guards the
   vendoring/import-swap step). Also unit-test policy.py vs
   `Policy.from_cpp_dir` outputs on random obs (same logits).
7. **Windows deployment** (README for the user):
   a. Install Python 3.11 or 3.12 (python.org, "add to PATH").
   b. Copy `stageb_bot/` folder; `python -m venv venv` next to it;
      `venv\Scripts\pip install -r stageb_bot\requirements.txt`
      (torch CPU wheel: `pip install torch --index-url https://download.pytorch.org/whl/cpu`).
   c. Install RLBot GUI v5 from https://rlbot.org/v5 (auto-manages RLBotServer
      + botpack; get Nexto from the botpack — v5 port exists via NectoFamily).
   d. GUI → Add → Load bot.toml → start exhibition match (works on Steam and
      Epic; offline only).
8. **In-game validation**: log to file for the first matches — obs min/max
   (should mostly be within ±5 after normalization), fraction of clipped dims,
   action histogram, inference latency; visually check kickoff behavior,
   boost pickup awareness (drives to pads it "sees" as active), no spin-outs
   (would indicate mirroring/rotation bugs), wall/aerial behavior sane.

## 6. Open risks

- **R1 — boost pad timer semantics**: v5 `BoostPadState.timer` = seconds
  *since pickup* (gamedata.fbs, verbatim), rlgym wants seconds *until
  available*; the rlgym-compat 2.3.6 source appears to assign `timer` directly.
  Verify against the actual installed rlgym-compat version and apply the §3
  conversion if needed. Impact if wrong: pad-timer dims (9–42) subtly wrong;
  bot plays but boost economy degrades.
- **R2 — reconstructed hidden car state**: `is_boosting` (rlgym:
  `boost_active_time > 0`, min 12-tick burn), handbrake ramp, `is_jumping`
  ground-grace, `air_time_since_jump` — all reconstructed by rlgym-compat from
  packet fields; small transients may differ from RocketSim truth. Accept
  (single dims, heavily standardized); note `SimExtraInfo` in rlgym-compat can
  shadow-simulate with RocketSim for exact values if play quality suggests it.
- **R3 — ball-prediction indexing off-by-one**: our provider's entry *i* is
  taken as (i+1)×0.5 s ahead (per `V2Obs` sampling comment); verify RocketSim
  `BallPredictor` convention matches on the pod (compare entry 0 to ball state
  60 ticks later in a rollout) before hard-coding `slices[60(i+1)]`.
- **R4 — rlbot 2.0 is beta**: API churn between b-releases (b53 as of
  2026-07). Pin `rlbot==2.0.0b53` and the matching GUI build; don't upgrade
  mid-project.
- **R5 — ally/enemy slot ordering** in 2v2+: rlgym uses agent-dict insertion
  order, the bridge uses packet order — can differ from training episodes, but
  training itself saw arbitrary orderings (replay mutators), so low risk.
- **R6 — match-phase edge cases**: goal replays, countdown freezes, demolition
  (our car absent/frozen). Must not crash; return neutral controls, reset
  tick-skip and prev-action state like an episode boundary.
- **R7 — performance**: not a real risk — ~2M-param MLP forward on CPU is
  ~0.1–0.5 ms, run once per 8 ticks (66 ms); per-tick work between inferences
  is state.update + held controls (<1 ms). Keep `torch.set_num_threads(1)`,
  no autograd, warm-up in `initialize()` to avoid a first-tick stall.
- **R8 — obs drift between C++ trainer and Python V2Obs**: the C++ obs builder
  was written to mirror V2Obs (mean0/std0 frozen in obs_stats.json). The eval
  harness already runs .lt checkpoints through Python V2Obs successfully
  (`Policy.from_cpp_dir` + eval matches), so parity is assumed proven; if
  in-game behavior is inexplicably bad, re-verify C++ obs vs V2Obs field by
  field first.

## 7. Reference links

- Wiki v5: https://wiki.rlbot.org/v5/ (architecture, tick rate under Botmaking)
- Python interface: https://github.com/RLBot/python-interface (PyPI `rlbot`)
- Example bot: https://github.com/RLBot/python-example (bot.py / bot.toml)
- Flatbuffers schema (authoritative field docs): https://github.com/RLBot/flatbuffers-schema (schema/gamedata.fbs)
- rlgym-compat (v5 ↔ rlgym 2.0 GameState): https://github.com/RLGym/rlgym-compat
- rlgym-ppo → RLBot v5 template (same shape as our bridge): https://github.com/Martico2432/Rlgym-v2-to-rlbot-v5
- Nexto v4 adapter (canonical patterns: tick skip, prev action, packet→state): https://github.com/Rolv-Arild/Necto/blob/master/rlbot-support/Nexto/bot.py
- Nexto v5 port (packaging reference, PyInstaller/Bob): https://github.com/VirxEC/NectoFamily
- GUI download: https://rlbot.org/v5
