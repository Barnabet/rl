"""Cross-era KPI vs the pre-fix 660M champion — C++ evaluator edition.

NOT WIRED IN — prepared 2026-08-12, awaiting Louis's decision to repoint.
To enable, add one line to tools/autoeval_stagec.sh next to the cross_kpi.py call
(temp+mv the script, never edit a running daemon's file in place, then restart it).

Why: the stageb-270M anchor is saturating. It read 91.0% at 1040M (182-17), and
the last six reads averaged ~85%, leaving ~15% headroom — at which point it stops
distinguishing a good checkpoint from a great one, exactly how the random-opponent
KPI died at 20-0-0 before it was repointed to 270M. The 660M champion is the last
checkpoint of the pre-fix era, so kpi660c/* also reads directly as
"post-fix era vs pre-fix era".

Keep BOTH meters running for a while after switching: kpi270c/* has 40+ reads of
history and its saturation is gradual, so overlapping the two lets the new scale
be calibrated against the old rather than starting blind.

200 games per read via build-eval/BotTrain --eval-match (~90 s). Metric family
kpi660c/* — NOT comparable to kpi270c/* (different opponent). Appends to
metrics_c.jsonl; no ladder writes.

    python tools/cross_kpi660.py CKPT_DIR
"""
import json
import os
import subprocess
import sys
import tempfile

BIN = "/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-eval/BotTrain"
ANCHOR = "/workspace/cpp/data/checkpoints/stagec/660005558"
METRICS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "data", "eval", "metrics_c.jsonl")
GAMES = 200


def main():
    ck = sys.argv[1].rstrip("/")
    ts = int(os.path.basename(ck))
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = f.name
    try:
        subprocess.run([BIN, "--eval-match", ck, ANCHOR, "--games", str(GAMES),
                        "--eval-out", out_path], check=True,
                       stdout=subprocess.DEVNULL, timeout=1800)
        with open(out_path) as f:
            r = json.load(f)
    finally:
        os.unlink(out_path)
    row = {"kpi660c/wins": r["a_wins"], "kpi660c/losses": r["b_wins"],
           "kpi660c/draws": r["draws"],
           "kpi660c/win_rate": r["a_wins"] / r["games"],
           "Cumulative Timesteps": ts}
    with open(METRICS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"cross-era KPI {ts} vs stagec/660M: "
          f"{r['a_wins']}-{r['b_wins']} ({r['draws']} draws) over {r['games']}")


if __name__ == "__main__":
    main()
