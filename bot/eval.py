"""Eval CLI (STRATEGY.md R0).

    python eval.py match A_DIR B_DIR [-n 20]     # head-to-head, updates ladder
    python eval.py rate CHECKPOINT_DIR [-n 20]   # rate one checkpoint vs anchor + top ladder entries
    python eval.py table                         # show ladder

Checkpoint dirs are rlgym-ppo save folders containing PPO_POLICY.pt, e.g.
data/checkpoints/early-<ts>/5000532. Names on the ladder are <run>/<timesteps>.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from botlib.eval import Ladder, Policy, play_match, probe_game_metrics


def checkpoint_name(path: str) -> str:
    path = path.rstrip("/")
    run = os.path.basename(os.path.dirname(path))
    return f"{run}/{os.path.basename(path)}"


def load(path_or_anchor: str) -> Policy:
    if path_or_anchor == "random":
        return Policy.random_anchor()
    if path_or_anchor == "nexto":
        from botlib.nexto import NextoPolicy
        return NextoPolicy()
    if path_or_anchor.startswith("bc:"):
        return Policy.from_bc_dir(path_or_anchor[3:])
    if path_or_anchor.startswith("cpp:"):
        path = path_or_anchor[4:]
        return Policy.from_cpp_dir(path, f"stageb/{os.path.basename(path.rstrip('/'))}")
    return Policy.from_checkpoint(path_or_anchor, checkpoint_name(path_or_anchor))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("match")
    m.add_argument("a")
    m.add_argument("b")
    m.add_argument("-n", type=int, default=20)
    m.add_argument("-t", "--team-size", type=int, default=1, choices=(1, 2, 3))

    r = sub.add_parser("rate")
    r.add_argument("checkpoint")
    r.add_argument("-n", type=int, default=20)
    r.add_argument("--opponents", type=int, default=2, help="top ladder entries to face beyond the anchor")
    r.add_argument("--wandb", action="store_true", help="log the candidate's post-rating mu/sigma to wandb")
    r.add_argument("--anchors", nargs="*", default=None, metavar="CKPT_DIR",
                   help="fixed opponent checkpoints instead of the random anchor "
                        "(random gives ~90%% uninformative draws vs trained bots)")

    k = sub.add_parser("kpi", help="argmax-vs-random gate metric for Stage-B/C (C++) checkpoints")
    k.add_argument("cpp_dir")
    k.add_argument("-n", type=int, default=20)
    k.add_argument("--wandb", action="store_true")
    k.add_argument("--metrics-file", default="metrics.jsonl",
                   help="filename under data/eval/ the --wandb row is appended to "
                        "(stagec: metrics_c.jsonl so rows reach the stagec sidecar)")
    k.add_argument("--no-anchors", action="store_true",
                   help="skip the py-125M and Nexto sentinel series (stagec bootstrap)")

    sub.add_parser("table")
    args = parser.parse_args()

    ladder = Ladder()

    if args.cmd == "table":
        print(f"{'name':50s} {'mu':>7s} {'sigma':>6s} {'games':>6s}  (sorted by mu-3*sigma)")
        for name, mu, sigma, games in ladder.table():
            print(f"{name:50s} {mu:7.2f} {sigma:6.2f} {games:6d}")
        return

    if args.cmd == "match":
        a, b = load(args.a), load(args.b)
        aw, bw, d = play_match(a, b, n_episodes=args.n, verbose=True, team_size=args.team_size)
        if args.team_size == 1:  # the TrueSkill ladder is 1v1-only
            ladder.record(a.name, b.name, aw, bw, d)
        print(f"\n{a.name} vs {b.name} ({args.team_size}v{args.team_size}): {aw}-{bw} ({d} draws)")

    elif args.cmd == "rate":
        candidate = load(args.checkpoint)
        if args.anchors:
            opponents = [load(p) for p in args.anchors]
        else:
            opponents = [Policy.random_anchor()]
        for name, *_ in ladder.table()[: args.opponents]:
            if name not in (candidate.name, "random-anchor"):
                run, ts = name.rsplit("/", 1)
                path = os.path.join("data", "checkpoints", run, ts)
                if os.path.exists(path):
                    opponents.append(Policy.from_checkpoint(path, name))
        for opp in opponents:
            aw, bw, d = play_match(candidate, opp, n_episodes=args.n, verbose=True)
            ladder.record(candidate.name, opp.name, aw, bw, d)
            print(f"{candidate.name} vs {opp.name}: {aw}-{bw} ({d} draws)")
        if args.wandb:
            import wandb

            row = next((r for r in ladder.table() if r[0] == candidate.name), None)
            ts = int(candidate.name.rsplit("/", 1)[-1]) if candidate.name.rsplit("/", 1)[-1].isdigit() else None
            if row is not None and ts is not None:
                _, mu, sigma, games = row
                run = wandb.init(project="rl-bot", group="stage-a", name="ladder",
                                 id="ladder-eval", resume="allow")
                run.log({"ladder/mu": mu, "ladder/sigma": sigma,
                         "ladder/mu_minus_3sigma": mu - 3 * sigma,
                         "ladder/games": games, "Cumulative Timesteps": ts})
                run.finish()

    elif args.cmd == "kpi":
        base = os.path.basename(args.cpp_dir.rstrip("/"))
        bot = Policy.from_cpp_dir(args.cpp_dir, f"stageb/{base}", argmax=True)
        try:
            wins, losses, draws = play_match(bot, Policy.random_anchor(), n_episodes=args.n, verbose=True)
            print(f"\nKPI (argmax vs random): {wins}-{losses} ({draws} draws) of {args.n}")
        except ValueError as e:
            # obs-v4+ checkpoints: the random anchor's builder uses the legacy
            # ball-pred grid and python play refuses to mix grids. The vs-random
            # gate is redundant (kpi270c covers it); keep the game-metrics
            # probes below flowing.
            print(f"\nKPI vs-random skipped: {e}")
            wins = losses = draws = None
        sampled = Policy.from_cpp_dir(args.cpp_dir, f"stageb/{base}", argmax=False)
        game = probe_game_metrics(sampled)
        print("game metrics:", {k: round(v, 3) for k, v in game.items()})
        # Training-matched context: replay-seeded 1v1 states (random-policy
        # floors: touch ~0.001, goals ~0.6/min ambient).
        from rlgym_tools.rocket_league.state_mutators.replay_mutator import ReplayMutator

        from botlib.env import replay_file

        replay = probe_game_metrics(sampled, episode_timeout=60.0,
                                    state_mutator=ReplayMutator(replay_file(1)))
        replay = {k.replace("game/", "game_replay/").replace("rewards", "rewards_replay"): v
                  for k, v in replay.items()}
        replay["game_replay/touch_over_random"] = replay["game_replay/touch_rate"] - 0.001
        print("replay-context:", {k: round(v, 4) for k, v in replay.items() if "game_replay" in k})
        game.update(replay)
        # Cross-era ladder: rate vs the strongest Python-era bot so the shared
        # TrueSkill ladder tracks when Stage-B surpasses the old lineage.
        # py-125M is a saturated anchor (16-0 every series) — run it on the same
        # 50M sentinel cadence as Nexto instead of every checkpoint.
        if args.no_anchors:
            digits = "".join(c for c in base if c.isdigit())
            if args.wandb and digits:
                log = {"Cumulative Timesteps": int(digits)}
                if wins is not None:
                    log.update({"kpi/wins": wins, "kpi/losses_owngoals": losses,
                                "kpi/draws": draws, "kpi/win_rate": wins / args.n})
                log.update({k: v for k, v in game.items() if not k.startswith("rewards")})
                with open(os.path.join("data", "eval", args.metrics_file), "a") as f:
                    f.write(json.dumps(log) + "\n")
            return

        py_marker = os.path.join("data", "eval", ".py125m_last")
        py_last = 0
        if os.path.exists(py_marker):
            with open(py_marker) as f:
                py_last = int(f.read().strip() or 0)
        py_anchor_path = "data/checkpoints/v2-multimode-1786255723184177109/125014730"
        digits = "".join(c for c in base if c.isdigit())
        if os.path.exists(py_anchor_path) and digits and int(digits) - py_last >= 50_000_000:
            with open(py_marker, "w") as f:
                f.write(digits)
            anchor = Policy.from_checkpoint(py_anchor_path,
                                            "v2-multimode-1786255723184177109/125014730")
            aw, bw, d = play_match(sampled, anchor, n_episodes=16, verbose=True)
            ladder.record(sampled.name, anchor.name, aw, bw, d)
            print(f"ladder: {sampled.name} vs py-125M: {aw}-{bw} ({d} draws)")
            row = next((r for r in ladder.table() if r[0] == sampled.name), None)
            if row is not None:
                game["ladder/mu"] = row[1]
                game["ladder/sigma"] = row[2]
                game["ladder/wins_vs_py125M"] = aw
                game["ladder/losses_vs_py125M"] = bw
            # R4: 2v2 series vs the same anchor (multimode-trained, so it knows
            # 2v2). Not recorded on the 1v1 TrueSkill ladder.
            aw2, bw2, d2 = play_match(sampled, anchor, n_episodes=12, team_size=2, verbose=True)
            print(f"ladder 2v2: {sampled.name} vs py-125M: {aw2}-{bw2} ({d2} draws)")
            game["ladder2v2/wins_vs_py125M"] = aw2
            game["ladder2v2/losses_vs_py125M"] = bw2
            game["ladder2v2/draws_vs_py125M"] = d2
        # Ground-truth benchmark (plan §"fixed public opponents"): 8-game series
        # vs Nexto every ~50M steps. Episodes end at first goal, so progress
        # reads as survival time and timeouts held, not goal differential.
        # Deliberately NOT recorded on the TrueSkill ladder.
        digits = "".join(c for c in base if c.isdigit())
        nexto_marker = os.path.join("data", "eval", ".nexto_last")
        if digits:
            last = 0
            if os.path.exists(nexto_marker):
                with open(nexto_marker) as f:
                    last = int(f.read().strip() or 0)
            if int(digits) - last >= 50_000_000:
                from botlib.nexto import NextoPolicy

                aw, bw, d, stats = play_match(sampled, NextoPolicy(), n_episodes=8,
                                              verbose=True, collect_stats=True)
                surv = sum(stats["episode_steps"]) / len(stats["episode_steps"]) / 15.0
                print(f"nexto: {sampled.name} vs Nexto: {aw}-{bw} ({d} draws), "
                      f"avg survival {surv:.1f}s")
                game.update({"nexto/wins": aw, "nexto/losses": bw, "nexto/draws": d,
                             "nexto/avg_survival_s": surv})
                with open(nexto_marker, "w") as f:
                    f.write(digits)
        if args.wandb and digits:
            # Single-writer wandb: append to the metrics file the sidecar tails.
            # Probe reward components are dropped — training telemetry is the
            # source of truth for reward composition.
            log = {"Cumulative Timesteps": int(digits)}
            if wins is not None:
                log.update({"kpi/wins": wins, "kpi/losses_owngoals": losses,
                            "kpi/draws": draws, "kpi/win_rate": wins / args.n})
            log.update({k: v for k, v in game.items() if not k.startswith("rewards")})
            with open(os.path.join("data", "eval", args.metrics_file), "a") as f:
                f.write(json.dumps(log) + "\n")

    print("\nLadder:")
    for name, mu, sigma, games in ladder.table():
        print(f"  {name:48s} {mu:7.2f} ±{sigma:5.2f}  ({games} games)")


if __name__ == "__main__":
    main()
