"""Ground-truth KPI vs Nexto — the only opponent not trained on our reward stack.

Every other meter we own (kpi270c vs stageb-270M, the self-ladder) compares us
against policies raised on OUR shaping, so none of them can see habits that
shaping induced (ball-chasing, double-commits). Nexto can.

200 games per read via build-arch/BotTrain --eval-match <ckpt> nexto (~30 s
quiet, up to ~4 min under trainer contention). Nexto plays argmax (beta=1, how
it actually plays); our side samples.

nextoc/* family = C++ 200-game basis. Do NOT compare against the retired
stage-b nexto/* rows: those were 8-game Python series (+/-17% CI, useless).

KEY METRIC IS avg_survival_s, NOT win rate: at a ~3% win rate the win column
has no resolution, while "seconds until we concede" is continuous and moves
long before wins do.

    python tools/nexto_kpi.py CKPT_DIR
"""
import json
import os
import subprocess
import sys
import tempfile

# Env overrides for the 8xp+ eras (V3-obs checkpoints need the V3-aware binary);
# defaults preserve 8x-era behavior.
BIN = os.environ.get("CPP_EVAL_BIN",
                     "/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-arch/BotTrain")
METRICS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "data", "eval", os.environ.get("METRICS_FILE", "metrics_c.jsonl"))
GAMES = 200


def main():
    ck = sys.argv[1].rstrip("/")
    ts = int(os.path.basename(ck))
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = f.name
    try:
        subprocess.run([BIN, "--eval-match", ck, "nexto", "--games", str(GAMES),
                        "--eval-out", out_path], check=True,
                       stdout=subprocess.DEVNULL, timeout=3600)
        with open(out_path) as f:
            r = json.load(f)
    finally:
        os.unlink(out_path)
    row = {"nextoc/wins": r["a_wins"], "nextoc/losses": r["b_wins"],
           "nextoc/draws": r["draws"],
           "nextoc/win_rate": r["a_wins"] / r["games"],
           "nextoc/avg_survival_s": r["avg_survival_s"],
           "nextoc/avg_episode_s": r["avg_episode_s"],
           "Cumulative Timesteps": ts}
    with open(METRICS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"nexto KPI {ts}: {r['a_wins']}-{r['b_wins']} ({r['draws']} draws) over "
          f"{r['games']}, survival {r['avg_survival_s']:.1f}s")


if __name__ == "__main__":
    main()
