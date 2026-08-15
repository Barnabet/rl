"""Time-weighted EMA + trend on the C++ trainer log — stop eyeballing raw samples.

Iteration-to-iteration noise on entropy/income is +/-0.01 or worse, which
swamps trends of ~0.03 per 10M steps. Reading a handful of tail lines has
produced repeated wrong calls ("entropy has settled") that a smoothed curve
falsifies instantly. Use this instead.

    python tools/trend.py                      # default metrics, whole current run
    python tools/trend.py --since 660e6        # only steps >= 660M
    python tools/trend.py --metric "Policy Entropy" --tau 2e6

Reports, per metric: latest EMA, the EMA change over the window, and an OLS
slope per 10M steps with R^2 so a flat-but-noisy series is distinguishable
from a real drift.
"""
import argparse
import math
import re

LOG = "/workspace/cpp/data/stagec.log"
DEFAULT_METRICS = ["Policy Entropy", "Average Step Reward",
                   "Policy Update Magnitude", "Overall Steps/Second"]
TS_RE = re.compile(r"^Total Timesteps:\s*([\d,]+)\s*$")
KV_RE = re.compile(r"^([A-Za-z][A-Za-z /]*?):\s*([-\d.,e+]+)\s*$")


def seek_last_restart(path):
    """Byte offset just after the most recent trainer start.

    NECESSARY: the log is append-only across restarts, so a rewound run writes
    timesteps that overlap the previous run's. Filtering by --since alone mixes
    two configs into one series (observed: income "declining" 0.022 -> 0.0077
    was really old-run + new-run concatenated). Anchor on the restart banner.
    """
    off = 0
    with open(path) as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if "Loading most recent checkpoint" in line:
                off = pos
    return off


def parse(path, metrics, since, start_offset=0):
    """Yield (timesteps, {metric: value}) per report block.

    Metrics appear before "Total Timesteps" inside a block, so buffer and
    flush when the timestep line arrives.
    """
    series = {m: [] for m in metrics}
    pending = {}
    with open(path) as f:
        f.seek(start_offset)
        for line in f:
            m = TS_RE.match(line)
            if m:
                ts = int(m.group(1).replace(",", ""))
                if ts >= since:
                    for k, v in pending.items():
                        series[k].append((ts, v))
                pending = {}
                continue
            kv = KV_RE.match(line)
            if kv and kv.group(1) in metrics:
                try:
                    pending[kv.group(1)] = float(kv.group(2).replace(",", ""))
                except ValueError:
                    pass
    return series


def ema(points, tau):
    """Time-weighted EMA: alpha = 1 - exp(-dt/tau), so uneven spacing is handled."""
    out = []
    val = None
    prev_ts = None
    for ts, v in points:
        if val is None:
            val = v
        else:
            dt = max(ts - prev_ts, 0)
            a = 1.0 - math.exp(-dt / tau)
            val += a * (v - val)
        prev_ts = ts
        out.append((ts, val))
    return out


def ols(points):
    """Slope per 10M steps and R^2."""
    n = len(points)
    if n < 3:
        return float("nan"), float("nan")
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    sxx = sum((p[0] - mx) ** 2 for p in points)
    if sxx == 0:
        return float("nan"), float("nan")
    slope = sxy / sxx
    syy = sum((p[1] - my) ** 2 for p in points)
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else float("nan")
    return slope * 1e7, r2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", action="append", default=None)
    p.add_argument("--since", type=float, default=0)
    p.add_argument("--tau", type=float, default=1e6,
                   help="EMA time constant in timesteps (default 1M)")
    p.add_argument("--log", default=LOG)
    p.add_argument("--all-runs", action="store_true",
                   help="parse the whole log; default is CURRENT RUN ONLY, because "
                        "restarts rewind timesteps and mixing runs fabricates trends")
    a = p.parse_args()
    metrics = a.metric or DEFAULT_METRICS

    start = 0 if a.all_runs else seek_last_restart(a.log)
    series = parse(a.log, metrics, int(a.since), start)
    print(f"{'metric':<26}{'n':>6}{'span (M)':>12}{'EMA now':>11}"
          f"{'EMA delta':>12}{'slope/10M':>12}{'R^2':>8}")
    print("-" * 87)
    for m in metrics:
        pts = series[m]
        if len(pts) < 3:
            print(f"{m:<26}{len(pts):>6}  (too few samples)")
            continue
        e = ema(pts, a.tau)
        span = (pts[-1][0] - pts[0][0]) / 1e6
        delta = e[-1][1] - e[0][1]
        slope, r2 = ols(pts)
        print(f"{m:<26}{len(pts):>6}{span:>12.1f}{e[-1][1]:>11.4f}"
              f"{delta:>+12.4f}{slope:>+12.4f}{r2:>8.2f}")


if __name__ == "__main__":
    main()
