"""Self-play MMR ladder over Stage-B checkpoints (R4).

Each checkpoint is rated by playing its own past: opponents at index offsets
(-1, -2, -4, -8) in the checkpoint sequence (~ -10M/-20M/-40M/-80M steps),
6 games each, on a TrueSkill ladder separate from the cross-era one. The
mu-vs-timesteps curve on wandb is the training progress meter: rising = still
learning, flat across ~3 checkpoints = plateau (era-change trigger).

    python selfladder.py backfill          # rate every existing checkpoint
    python selfladder.py watch             # daemon: rate new checkpoints as they land
    python selfladder.py table
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import subprocess
import tempfile

from botlib.eval import Ladder, Policy, play_match  # noqa: F401 (play_match: backfill-era history)

# C++ evaluator: ~300x faster than Python play_match, so series can be large
# enough to mean something (12-game era: +/-29% CI on win rate).
CPP_EVAL_BIN = "/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-arch/BotTrain"

# --stage b (default) is the MLP lineage; --stage c the attention lineage.
# Separate ladder/seen/metrics files: TrueSkill ratings are only comparable
# within a lineage's own game graph.
_EVAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eval")
STAGES = {
    "b": {"ckpts": "/workspace/cpp/data/checkpoints/stageb", "prefix": "stageb",
          "ladder": "selfladder.json", "seen": ".selfladder_seen",
          "metrics": "metrics.jsonl"},
    "c": {"ckpts": "/workspace/cpp/data/checkpoints/stagec-8x", "prefix": "stagec8x",
          "ladder": "selfladder_c8.json", "seen": ".selfladder_c8_seen",
          "metrics": "metrics_c.jsonl"},
    # 8xp = obs-v3 era: needs the V3-aware eval binary (build-arch predates
    # AttnObsV3 and asserts on 508-dim checkpoints). "bin" overrides per stage.
    "c8xp": {"ckpts": "/workspace/cpp/data/checkpoints/stagec-8xp", "prefix": "stagec8xp",
             "ladder": "selfladder_c8xp.json", "seen": ".selfladder_c8xp_seen",
             "metrics": "metrics_c8xp.jsonl",
             "bin": "/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-8xp/BotTrain"},
}
STAGEB = STAGES["b"]["ckpts"]  # overwritten in main() by --stage
PREFIX = STAGES["b"]["prefix"]
LADDER_PATH = os.path.join(_EVAL_DIR, STAGES["b"]["ladder"])
SEEN_PATH = os.path.join(_EVAL_DIR, STAGES["b"]["seen"])
METRICS_PATH = os.path.join(_EVAL_DIR, STAGES["b"]["metrics"])
PAIR_OFFSETS = (1, 2, 4, 8)
GAMES = 200  # C++ eval era (was 12 Python-era: still too noisy per Louis 2026-08-10)


def checkpoints():
    return sorted((d for d in os.listdir(STAGEB) if d.isdigit()), key=int)


def log_wandb(ladder: Ladder, name: str):
    """Single-writer wandb: append to the metrics file the sidecar tails."""
    import json

    row = next((r for r in ladder.table() if r[0] == f"{PREFIX}/{name}"), None)
    if row is None:
        return
    with open(METRICS_PATH, "a") as f:
        f.write(json.dumps({"ladder_self/mu": row[1], "ladder_self/sigma": row[2],
                            "ladder_self/mu_minus_3sigma": row[1] - 3 * row[2],
                            "Cumulative Timesteps": int(name)}) + "\n")


def cpp_match(dir_a: str, dir_b: str, games: int):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out = f.name
    try:
        subprocess.run([CPP_EVAL_BIN, "--eval-match", dir_a, dir_b,
                        "--games", str(games), "--eval-out", out],
                       check=True, stdout=subprocess.DEVNULL, timeout=3600)
        with open(out) as f:
            r = json.load(f)
    finally:
        os.unlink(out)
    return r["a_wins"], r["b_wins"], r["draws"]


def rate(name: str, ladder: Ladder, use_wandb: bool = True):
    cks = checkpoints()
    i = cks.index(name)
    for off in PAIR_OFFSETS:
        if i - off < 0:
            continue
        opp_name = cks[i - off]
        aw, bw, d = cpp_match(os.path.join(STAGEB, name),
                              os.path.join(STAGEB, opp_name), GAMES)
        ladder.record(f"{PREFIX}/{name}", f"{PREFIX}/{opp_name}", aw, bw, d)
        print(f"  {name} vs {opp_name}: {aw}-{bw} ({d} draws)", flush=True)
    if use_wandb:
        log_wandb(ladder, name)


def main():
    global STAGEB, PREFIX, LADDER_PATH, SEEN_PATH, METRICS_PATH, CPP_EVAL_BIN
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["backfill", "watch", "table"])
    p.add_argument("--stage", choices=STAGES, default="b")
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args()
    s = STAGES[args.stage]
    CPP_EVAL_BIN = s.get("bin", CPP_EVAL_BIN)
    STAGEB, PREFIX = s["ckpts"], s["prefix"]
    LADDER_PATH = os.path.join(_EVAL_DIR, s["ladder"])
    SEEN_PATH = os.path.join(_EVAL_DIR, s["seen"])
    METRICS_PATH = os.path.join(_EVAL_DIR, s["metrics"])
    ladder = Ladder(LADDER_PATH)

    if args.cmd == "table":
        for name, mu, sigma, games in ladder.table():
            print(f"{name:30s} {mu:7.2f} ±{sigma:5.2f}  ({games} games)")
        return

    seen = set()
    if os.path.exists(SEEN_PATH):
        with open(SEEN_PATH) as f:
            seen = set(f.read().split())

    def mark(name):
        seen.add(name)
        with open(SEEN_PATH, "w") as f:
            f.write("\n".join(sorted(seen)))

    if args.cmd == "backfill":
        for name in checkpoints():
            if name in seen:
                continue
            print(f"=== rating {name} ===", flush=True)
            rate(name, ladder, use_wandb=not args.no_wandb)
            mark(name)
    else:  # watch
        import fcntl

        # Serialize with the KPI daemon (same lock in autoeval_stagec.sh):
        # two concurrent eval stacks starve the trainer's env threads on the
        # 15.3-vCPU quota (observed 5k -> 1k SPS overnight 2026-08-10).
        lock_path = os.path.join(_EVAL_DIR, ".eval_slot.lock")
        fails = {}
        while True:
            fresh = [c for c in checkpoints() if c not in seen]
            for name in fresh:
                # Wait for the checkpoint write to finish. arch.json is written
                # LAST in the save sequence; POLICY.lt appears early, so a dir
                # with only POLICY.lt is still mid-save (2026-08-14 incident:
                # rating a truncated checkpoint SIGABRT'd and killed this loop).
                if not os.path.exists(os.path.join(STAGEB, name, "arch.json")):
                    continue
                with open(lock_path, "w") as lock_f:
                    fcntl.flock(lock_f, fcntl.LOCK_EX)
                    print(f"=== rating {name} ===", flush=True)
                    try:
                        rate(name, ladder, use_wandb=not args.no_wandb)
                    except Exception as e:
                        fails[name] = fails.get(name, 0) + 1
                        print(f"!!! rating {name} failed ({fails[name]}/3): {e}",
                              flush=True)
                        if fails[name] >= 3:
                            print(f"!!! giving up on {name}, marking seen",
                                  flush=True)
                            mark(name)
                        continue
                mark(name)
            time.sleep(60)


if __name__ == "__main__":
    main()
