"""Tail the GigaLearn training log and mirror metrics to wandb (single writer).

The C++ learner's embedded-Python metrics sender is a crash risk (links system
Python 3.13), so this sidecar keeps wandb dashboards live without touching the
training process. It is the ONLY process that writes to wandb: eval jobs
(eval.py kpi, selfladder.py) append JSON rows to METRICS_JSONL and this tails
both sources into one run. Reads appended text only; safe to restart anytime.
"""
import argparse
import json
import os
import time

import re

import wandb

# --stage b (default) preserves the historical paths/run; --stage c is the
# attention-era lineage with its own run and metrics file.
STAGES = {
    "b": {"log": "/workspace/cpp/data/stageb.log", "run": "stageb-r8",
          "group": "stage-b", "metrics": "metrics.jsonl"},
    # r1 tombstoned (deleted ids can't re-init). r2 = shared-trunk control arm,
    # kept as history. r3 = separate-critic-trunk production run. r4 retired at
    # the 190M ent-anneal restart (rewind rewrites make overlapping runs unreadable).
    # r5 retired at the 220M ent step (0.015 -> 0.012).
    # r6 retired at the 300M ent step (0.012 -> 0.008).
    # r8 retired at the 660M reward strip (goal-only + gamma 0.99539 + ent 0.004).
    # r7 retired at the 460M optimizer fix (LR 3e-4 -> 1e-4, epochs 3 -> 2):
    # the 220M-460M plateau was a random walk from oversized updates, not a ceiling.
    # r9 retired at the 750M step-size fix (LR 1e-4 -> 7e-5, pool 8/0.25 -> 24/0.35).
    # Goal-only + gamma 0.99539 raised return variance without shrinking the step:
    # KL drifted 0.020 -> 0.027 over 660M-750M and every meter went flat. Same
    # failure mode as 400M-460M, one third the severity.
        # r10 retired at the 1230M reward-arm phase. New config: goal 30 +
    # TouchBallToGoalAccel 3.0 (Lucy-SKG), ent 0.008, KL controller 0.018,
    # pool 24/0.35. Chosen because every DENSE reward arm lifted touch_accel by
    # a similar amount (+104..+196) while the only arm without one moved +37 --
    # content looked incidental, density did not. See REWARD_SPEC_V2.md.
    # Canonical unguided continuation after the 2026-08-13 teacher experiment.
    "c": {"log": "/workspace/cpp/data/stagec-8x.log", "run": "stagec8x-r1",
          "group": "stage-c", "metrics": "metrics_c.jsonl"},
    # 8xp = obs-v3 (pad perception) era, rewards unchanged from 8x. Own run +
    # metrics file so lineages stay separable in wandb.
    "c8xp": {"log": "/workspace/cpp/data/stagec-8xp.log", "run": "stagec8xp-r1",
             "group": "stage-c", "metrics": "metrics_c8xp.jsonl"},
}
_args = argparse.ArgumentParser()
_args.add_argument("--stage", choices=STAGES, default="b")
_args.add_argument("--run-name", default=None,
                   help="override the configured wandb run name/id for a new lineage")
_args.add_argument("--from-start", action="store_true",
                   help="replay existing file contents instead of tailing from EOF "
                        "(fresh-run catch-up; only safe when the wandb run is empty)")
_args.add_argument("--log-offset", type=int, default=None,
                   help="start reading the training log at this byte offset")
_ns = _args.parse_args()
STAGE = STAGES[_ns.stage]
FROM_START = _ns.from_start
LOG_OFFSET = _ns.log_offset

LOG = STAGE["log"]
METRICS_JSONL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "eval", STAGE["metrics"])
RUN_ID = _ns.run_name or STAGE["run"]
FIELDS = {
    "Average Step Reward": "train/avg_step_reward",
    "Policy Entropy": "train/entropy_normalized",
    "Policy Update Magnitude": "train/policy_update_mag",
    "Critic Update Magnitude": "train/critic_update_mag",
    "Overall Steps/Second": "perf/overall_sps",
    "Total Timesteps": "Cumulative Timesteps",
    "Total Iterations": "train/iterations",
}
LINE_RE = re.compile(r"^\s*(?:- )?([A-Za-z /]+?):\s*([-\d.,e+]+)\s*$")
# Per-component reward lines printed by the patched C++ iteration report:
#   Reward/GoalReward: <signed mean>      RewardMag/GoalReward: <magnitude mean>
# Magnitudes are used to compute rewards_share/* but not logged themselves.
COMP_RE = re.compile(r"^\s*Reward(Mag)?/([A-Za-z0-9_]+):\s*([-\d.,e+]+)\s*$")
POOL_RE = re.compile(r"^\s*OpponentPool/([A-Za-z0-9_]+):\s*([-\d.,e+]+)\s*$")


def tail(path, offset=None):
    open(path, "a").close()
    f = open(path)
    if offset is not None:
        if offset < 0 or offset > os.path.getsize(path):
            raise ValueError(f"invalid offset {offset} for {path}")
        f.seek(offset)
    elif not FROM_START:
        f.seek(0, os.SEEK_END)
    return f


def main():
    run = wandb.init(project="rl-bot", group=STAGE["group"], name=RUN_ID,
                     id=RUN_ID, resume="allow")
    run.define_metric("*", step_metric="Cumulative Timesteps")
    log_f, jsonl_f = tail(LOG, LOG_OFFSET), tail(METRICS_JSONL)
    block, mags = {}, {}
    while True:
        progressed = False
        line = log_f.readline()
        if line:
            progressed = True
            c = COMP_RE.match(line)
            p = POOL_RE.match(line)
            if c:
                val = float(c.group(3).replace(",", ""))
                if c.group(1):
                    mags[c.group(2)] = abs(val)
                else:
                    block[f"rewards/{c.group(2)}"] = val
            elif p:
                block[f"pool/{p.group(1)}"] = float(p.group(2).replace(",", ""))
            else:
                m = LINE_RE.match(line)
                if m and m.group(1) in FIELDS:
                    block[FIELDS[m.group(1)]] = float(m.group(2).replace(",", ""))
            # "Total Iterations" is the last field of a report block.
            if "train/iterations" in block:
                if "Cumulative Timesteps" in block:
                    total = sum(mags.values()) or sum(
                        abs(v) for k, v in block.items() if k.startswith("rewards/"))
                    if total > 0:
                        source = mags or {k.split("/", 1)[1]: abs(v)
                                          for k, v in block.items()
                                          if k.startswith("rewards/")}
                        for name, v in source.items():
                            block[f"rewards_share/{name}"] = v / total
                    run.log(block)
                block, mags = {}, {}
        row_line = jsonl_f.readline()
        if row_line:
            progressed = True
            try:
                run.log(json.loads(row_line))
            except json.JSONDecodeError:
                pass  # torn write; the writer appends whole lines, next row is fine
        if not progressed:
            time.sleep(2)


if __name__ == "__main__":
    main()
