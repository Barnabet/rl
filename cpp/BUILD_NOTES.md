# GigaLearnCPP — Linux build notes (RunPod A4000 pod)

Date: 2026-08-09

## Current operational addendum — 2026-08-13

The active binary is `/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-kl/BotTrain`.
It supports optional teacher-guidance flags (`--guiding-policy` and
`--guiding-strength`), but the current normal Stage-C run intentionally uses
neither. Normal checkpoints belong in `/workspace/cpp/data/checkpoints/stagec`;
teacher-guided artifacts belong in the separate `stagec-teacher` directory.
See `/workspace/bot/TEACHER_EXPERIMENT_2026-08-13.md` for the measured result and
the exact current lineage.

## What was built

- Repo: **https://github.com/ZealanL/GigaLearnCPP-Leak** (the original archived leak — this IS the community standard; the PiggyVevo guide points straight at it)
- Commit: `86e11c3881a21225a43c36b14af40f0b3c87e7dd` ("Add everything :(", 2025-08-23)
- Cloned to: `/workspace/cpp/GigaLearnCPP-Leak` (with `--recurse-submodules`, though everything is vendored, no real submodules)
- Binary: `/workspace/cpp/GigaLearnCPP-Leak/build/GigaLearnBot` + `libGigaLearnCPP.so`
- RocketSim 2.1.1 vendored at `GigaLearnCPP/RLGymCPP/RocketSim`

Fork survey (2026-08): no fork is a blessed "Linux fork". The most advanced is
`lucamignatti/pulsar2` (205 commits ahead, has macOS/Linux fixes but also heavy personal
experiments: Muon optimizer, custom rewards, GCRL — not a clean base). We built the
pristine leak and ported the same 5 small Linux fixes ourselves (below).
Fallback `https://github.com/ZealanL/RLGymPPO_CPP` confirmed alive (not archived) but was
NOT needed — GigaLearn built fine.

## Toolchain used

- cmake 3.28.3, g++ 13.3.0 (Ubuntu 24.04), CUDA toolkit 12.8 (nvcc V12.8.93)
- libtorch = the pip torch wheel's bundled libtorch: torch 2.8.0+cu128 at
  `/usr/local/lib/python3.12/dist-packages/torch` (cxx11 ABI, CUDA enabled)

## Exact commands that worked

```bash
cd /workspace/cpp/GigaLearnCPP-Leak && mkdir build && cd build
nice -n 19 cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
nice -n 19 make -j3
```

`-DCMAKE_POSITION_INDEPENDENT_CODE=ON` is REQUIRED (static libRocketSim.a / libRLGymCPP.a
get linked into shared libGigaLearnCPP.so; without it the link dies with
`relocation R_X86_64_TPOFF32 ... recompile with -fPIC`).

CUDA support is auto-detected via `TORCH_CUDA_LIBRARIES` → `-DRG_CUDA_SUPPORT` (verified in
`build/GigaLearnCPP/CMakeFiles/GigaLearnCPP.dir/flags.make`).

## Source patches applied (all MSVC-isms; 5 files)

1. `GigaLearnCPP/RLGymCPP/src/RLGymCPP/CommonValues.h:2`
   `#include "../Framework.h"` → `#include "Framework.h"` (file sits next to Framework.h;
   only MSVC's include-stack search made the old path work)
2. `GigaLearnCPP/RLGymCPP/src/RLGymCPP/EnvSet/EnvSet.h:6`
   `"../OBSBuilders/OBSBuilder.h"` → `"../ObsBuilders/ObsBuilder.h"` (case-sensitive FS)
3. `src/ExampleMain.cpp:7-8` `<RLGymCPP/OBSBuilders/...>` → `<RLGymCPP/ObsBuilders/...>`
4. `GigaLearnCPP/RLGymCPP/RocketSim/src/Sim/BoostPad/BoostPad.h:28`
   `uint32_t prevLockedCarID = NULL;` → `= 0;`
5. `GigaLearnCPP/src/public/GigaLearnCPP/Util/Timer.h`
   `high_resolution_clock::now()` → `steady_clock::now()` in `Elapsed()`/`Reset()`
   (startTime is a steady_clock time_point; on libstdc++ high_resolution_clock == system_clock)
6. `GigaLearnCPP/src/private/GigaLearnCPP/Util/Models.h` `ModelSet::ModelIterator`
   rewritten: dropped `std::iterator<..., typename Model*>` inheritance (invalid
   `typename`, GCC `-Wchanges-meaning` error) in favor of manual iterator typedefs;
   `typename Model*&` → `GGL::Model*&`.

Also smoke-test-only edits in `src/ExampleMain.cpp` (marked `// SMOKE TEST`): mesh path,
numGames 256→16, tsPerItr 50k→2k, miniBatch 1k, sendMetrics=false, tsPerSave=4k.
Revert these for real runs.

## Collision meshes

RocketSim's loader iterates `<folder>/soccar/*.cmf` (filename-agnostic, missing hoops OK).
The pip `rlgym` v2 package ships the meshes, so no RLArenaCollisionDumper/game needed:
copied `/usr/local/lib/python3.12/dist-packages/rlgym/rocket_league/sim/collision_meshes/soccar/*.cmf`
→ `/workspace/cpp/collision_meshes/soccar/` (16 meshes, all hashes accepted).
`ExampleMain` calls `RocketSim::Init("/workspace/cpp/collision_meshes")`.

## Smoke test result (PASS)

`cd /workspace/cpp/smoke_run && nice -n 19 timeout 150 .../build/GigaLearnBot`

- "Using CUDA GPU device", obs size 109 (AdvancedObs 1v1), **action amount 90** (DefaultAction
  is the standard rlgym 90-action lookup table — same as our Python env)
- 557 PPO iterations, 1,233,440 timesteps in 150 s wall (avg ~8.2k SPS incl. startup;
  steady-state report: Collection ~27.8k SPS, Overall ~19.2k SPS with the tiny
  16-game / 2k-batch config, at nice 19 alongside the live Python run)
- Checkpoints saved and pruned correctly under `smoke_run/checkpoints/<total_ts>/`

## Weights / checkpoint format (for the port)

Checkpoint dir = `checkpoints/<total_timesteps>/` containing:
- `POLICY.lt`, `CRITIC.lt`, `SHARED_HEAD.lt` — `torch::save()` of a C++ `nn::Sequential`
  (loadable from Python via `torch.jit.load`)
- `POLICY_OPTIM.lt` etc. — optimizer archives
- `RUNNING_STATS.json` — total_timesteps, return/obs standardization stats

`tools/checkpoint_converter.py` is the two-way rlgym-ppo converter, BUT it predates
GigaLearn's shared-head architecture: it expects `PPO_POLICY.pt`/`PPO_VALUE_NET.pt`
(rlgym-ppo) ↔ `PPO_POLICY.lt`/`PPO_CRITIC.lt` (old RLGymPPO_CPP names) and plain
DiscreteFF models. To import our rlgym-ppo policy you must either
(a) set `cfg.ppo.sharedHead.layerSizes = {}` (no shared head; code guards
`if (models["shared_head"])`) so policy/critic are plain MLPs, then adapt the converter's
filenames (`POLICY.lt`, `CRITIC.lt`), or (b) write a small script that torch.jit.loads the
`.lt` files and copies state dicts layer-by-layer. Optimizer state is never converted
(fresh optimizer, few iterations to recover). Model shape must match exactly
(obs dims / layer sizes / 90 actions) — the C++ side hard-errors on size mismatch.

## Gotchas

- **Python mismatch in CMake**: `find_package(PythonLibs)` grabbed system Python 3.13 dev
  libs (`libpython3.13`, headers `/usr/include/python3.13`) while `PY_EXEC_PATH` is
  `/usr/local/bin/python` (3.12). Only matters for `sendMetrics`/render (pybind11-embedded
  interpreter runs `python_scripts/metric_receiver.py`); wandb IS importable under 3.13 on
  this pod, so metrics should work, but test before a long run. Smoke test ran with
  `sendMetrics = false`.
- **KeyPressDetector spams** `tcsetattr ...: Inappropriate ioctl for device` endlessly when
  stdout/stdin is not a TTY (e.g. `nohup`/redirect). Harmless but floods logs — pipe through
  `grep -v tcsetattr` or patch `Util/KeyPressDetector.cpp` to check `isatty(0)`.
- The learner runs forever; graceful stop is the 'Q' key (needs TTY). For headless runs
  rely on `tsPerSave` checkpoints + kill, or add a timestep-limit break in the loop.
- `Learner::Learner()` auto-loads the most recent numbered checkpoint from
  `cfg.checkpointFolder` — resume works out of the box (unlike Python rlgym-ppo "latest" bug).
- Iteration batches overshoot: with 16 games it collected 4,832 ts per 2,000-ts itr
  (rounds up to a full env-set step across all games).
- `cfg.standardizeObs` exists (default false) — our Python recipe standardizes scalar obs
  manually; decide at port time which side owns that.
- Build takes ~10 min at `nice -19 make -j3` with the RL run hogging the box; libtorch-heavy
  TUs (PPOLearner.cpp, Models.cpp) are the slow ones.

## What the env port involves (next step, not done)

1. Custom ObsBuilder subclass (`RLGymCPP/ObsBuilders/`) reproducing our 210-dim obs
   (AdvancedObs here is 109-dim for 1v1 — ours differs; port `botlib` obs code exactly,
   including padding/team-order conventions).
2. Action parser: DefaultAction already IS the standard 90-action lookup table — verify
   index-for-index identical ordering vs our Python LUT (ground actions first, then aerial,
   with the same skip rules) or export our table into a custom ActionParser.
3. Rewards/terminals/state setters: port from our rlgym-ppo recipe (ZeroSumReward etc.
   already exist in RLGymCPP).
4. Weight import: rlgym-ppo checkpoint → `.lt` via adapted converter (see above), matching
   layer sizes, `sharedHead = {}`.
5. RocketSim tick/boost/demo behavior: GigaLearn vendors RocketSim 2.1.1 vs whatever
   rlgym-sim/RocketSim version Python training used — expect small sim differences.
