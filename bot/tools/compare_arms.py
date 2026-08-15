"""Compare REWARD_SPEC_V2 arms against the control, using the CONTROL'S OWN
run-to-run spread as the noise floor.

Why not the within-probe standard errors: those treat per-touch and per-step
samples as independent, but they are heavily autocorrelated within an episode.
Three repeat probes of the IDENTICAL checkpoint disagreed by 30% on saves/min,
which is far more than the within-probe SE implies. The only honest yardstick is
how much the control moves when nothing has changed.

    python tools/compare_arms.py [arm ...]
"""
import json
import math
import sys
import statistics as st

PATH = "/workspace/bot/data/eval/arm_metrics.jsonl"
METRICS = [
    "touch_accel", "touch_height", "aerial_touch_rate", "air_fraction",
    "ball_speed", "car_speed", "touch_rate",
    "shots_per_minute", "saves_per_minute", "goals_per_minute",
    "boost_mean", "boost_starved_frac", "boost_gained_per_min", "boost_spent_per_min",
]

rows = [json.loads(l) for l in open(PATH)]
beh = {}
skill = {}
for d in rows:
    arm = d.get("_arm", "?")
    if "game/touch_accel" in d:
        beh.setdefault(arm, []).append(d)
    if any(k.startswith("skill/") for k in d):
        skill.setdefault(arm, {}).update(d)

controls = [d for a, ds in beh.items() if a.startswith("0-control") for d in ds]
if len(controls) < 2:
    sys.exit("need >=2 control probes to estimate the noise floor")

ctrl_mean, ctrl_sd = {}, {}
for m in METRICS:
    vals = [d["game/" + m] for d in controls if "game/" + m in d]
    if len(vals) >= 2:
        ctrl_mean[m] = st.mean(vals)
        ctrl_sd[m] = st.stdev(vals)

print(f"control noise floor from {len(controls)} repeat probes of the same checkpoint:")
for m in METRICS:
    if m in ctrl_sd:
        n = len([1 for d in controls if "game/" + m in d])
        print(f"  {m:<22} {ctrl_mean[m]:>10.4f}  sd {ctrl_sd[m]:>9.4f}  (n={n})")

wanted = sys.argv[1:] or [a for a in beh if not a.startswith("0-control")]
for arm in wanted:
    if arm not in beh:
        continue
    d = beh[arm][-1]
    print(f"\n=== {arm} vs control ===")
    for m in METRICS:
        if m not in ctrl_sd or "game/" + m not in d:
            continue
        sd = ctrl_sd[m]
        if sd == 0:
            continue
        delta = d["game/" + m] - ctrl_mean[m]
        # SE of (single arm probe - control mean), both drawn from the same spread
        se = sd * math.sqrt(1 + 1 / len(controls))
        z = delta / se
        verdict = "REAL" if abs(z) >= 2 else ("marginal" if abs(z) >= 1.5 else "")
        if verdict:
            print(f"  {m:<22} {d['game/'+m]:>10.4f}  delta {delta:>+9.4f}  z={z:>+6.2f}  {verdict}")
    others = [m for m in METRICS if m in ctrl_sd and "game/" + m in d
              and ctrl_sd[m] > 0
              and abs((d["game/" + m] - ctrl_mean[m]) / (ctrl_sd[m] * math.sqrt(1 + 1 / len(controls)))) < 1.5]
    if others:
        print(f"  (no effect: {', '.join(others)})")
    s = skill.get(arm.split("@")[0], {})
    if s:
        vw = s.get("skill/vs_warm_win_rate")
        va = s.get("skill/vs_anchor_win_rate")
        bits = []
        if vw is not None:
            bits.append(f"vs_warm {vw:.1%} (50% = no change, +-3.5% noise)")
        if va is not None:
            bits.append(f"vs_anchor {va:.1%} (control 85%)")
        print("  skill: " + "   ".join(bits))
