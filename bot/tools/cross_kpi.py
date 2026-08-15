"""Cross-era KPI vs the retired stageb-270M champion — C++ evaluator edition.

200 games per read via build-arch/BotTrain --eval-match (~90 s) after the
12-game Python version proved statistically useless (Louis ruling 2026-08-10).
Metric family kpi270c/* (200-game C++ basis; old kpi270/* rows = 12-game
Python era, not comparable). Appends to metrics_c.jsonl; no ladder writes.

    python tools/cross_kpi.py CKPT_DIR [ANCHOR_DIR METRIC_PREFIX]

Default anchor/prefix keep the historical kpi270c behavior; pass e.g.
.../checkpoints/stagec/1430045976 kpi1430c to measure vs the 1x-era teacher
(added 2026-08-14: kpi270c saturates ~85% once an era reaches teacher level).
"""
import json
import os
import subprocess
import sys
import tempfile

# Env overrides exist for the 8xp+ eras (V3-obs checkpoints need the V3-aware
# binary and their own metrics lineage); defaults preserve 8x-era behavior.
BIN = os.environ.get("CPP_EVAL_BIN",
                     "/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-arch/BotTrain")
ANCHOR = "/workspace/cpp/data/checkpoints/stageb/270047026"
METRICS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "data", "eval", os.environ.get("METRICS_FILE", "metrics_c.jsonl"))
GAMES = 200


def main():
    ck = sys.argv[1].rstrip("/")
    anchor = sys.argv[2].rstrip("/") if len(sys.argv) > 2 else ANCHOR
    prefix = sys.argv[3] if len(sys.argv) > 3 else "kpi270c"
    ts = int(os.path.basename(ck))
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = f.name
    try:
        subprocess.run([BIN, "--eval-match", ck, anchor, "--games", str(GAMES),
                        "--eval-out", out_path], check=True,
                       stdout=subprocess.DEVNULL, timeout=1800)
        with open(out_path) as f:
            r = json.load(f)
    finally:
        os.unlink(out_path)
    row = {f"{prefix}/wins": r["a_wins"], f"{prefix}/losses": r["b_wins"],
           f"{prefix}/draws": r["draws"],
           f"{prefix}/win_rate": r["a_wins"] / r["games"],
           "Cumulative Timesteps": ts}
    with open(METRICS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"cross-era KPI {ts} [{prefix}] vs {os.path.basename(anchor)}: "
          f"{r['a_wins']}-{r['b_wins']} ({r['draws']} draws) over {r['games']}")


if __name__ == "__main__":
    main()
