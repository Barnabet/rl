"""Phase-1 training entry point (rlgym-ppo, plan §4.4 hyperparameters).

Usage:
    python train.py --phase early                 # first run
    python train.py --phase mid                   # after the bot reliably touches the ball
    python train.py --phase early --n-proc 12     # override worker count

Auto-resumes from the latest checkpoint of the same phase. Set WANDB_API_KEY
for online logging; otherwise runs wandb in offline mode (sync later with
`wandb sync`).
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def gamma_from_half_life(half_life_seconds: float, decisions_per_second: float = 15.0) -> float:
    return math.exp(math.log(0.5) / (half_life_seconds * decisions_per_second))


def find_latest_checkpoint(run_name: str):
    """rlgym-ppo's checkpoint_load_folder='latest' silently fails with absolute
    save paths (it slices the filename with a full-path index), so resolve the
    newest <run>-<timestamp>/<timesteps> folder ourselves."""
    import glob
    run_dirs = sorted(glob.glob(os.path.join(DATA_DIR, "checkpoints", f"{run_name}-*")))
    candidates = []
    for run_dir in run_dirs:
        for ts_dir in os.listdir(run_dir):
            if ts_dir.isdigit() and os.path.exists(os.path.join(run_dir, ts_dir, "PPO_POLICY.pt")):
                candidates.append((int(ts_dir), os.path.join(run_dir, ts_dir)))
    return max(candidates)[1] if candidates else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["early", "mid"], default="early")
    parser.add_argument("--run-name", default="v2-multimode", help="checkpoint/wandb run identity")
    parser.add_argument("--n-proc", type=int, default=12)
    parser.add_argument("--timestep-limit", type=int, default=2_000_000_000)
    parser.add_argument("--ts-per-iteration", type=int, default=50_000)
    parser.add_argument("--policy-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--half-life-seconds", type=float, default=5.0)
    parser.add_argument("--no-resume", action="store_true", help="start fresh instead of loading latest checkpoint")
    parser.add_argument("--bc-init", default=None, metavar="BC_DIR",
                        help="warm-start policy from BC prior dir (bc_policy.pt + obs_stats.npz)")
    args = parser.parse_args()

    # Workers inherit this and build the matching reward stack.
    os.environ["BOT_PHASE"] = args.phase
    netrc_path = os.path.expanduser("~/.netrc")
    has_netrc_key = os.path.exists(netrc_path) and "api.wandb.ai" in open(netrc_path).read()
    if "WANDB_API_KEY" not in os.environ and not has_netrc_key:
        os.environ.setdefault("WANDB_MODE", "offline")
        print("No wandb credentials found - wandb running in offline mode.")
    os.environ.setdefault("WANDB_DIR", os.path.join(DATA_DIR, "wandb"))

    from rlgym_ppo import Learner
    from botlib.env import build_env, build_reward_fn
    from botlib.metrics import BotMetricsLogger

    if not sys.stdin.isatty():
        # rlgym-ppo's KBHit (pause/quit hotkeys) requires a TTY; stub it out
        # so headless/nohup runs don't crash on termios.
        import rlgym_ppo.learner as _learner_mod

        class _HeadlessKBHit:
            def kbhit(self):
                return False

            def getch(self):
                return ""

            def set_normal_term(self):
                pass

        _learner_mod.KBHit = _HeadlessKBHit

    component_names = build_reward_fn(args.phase).component_names
    gamma = gamma_from_half_life(args.half_life_seconds)
    print(f"phase={args.phase} gamma={gamma:.5f} n_proc={args.n_proc}")

    learner = Learner(
        build_env,
        metrics_logger=BotMetricsLogger(component_names),
        n_proc=args.n_proc,
        min_inference_size=max(1, int(round(args.n_proc * 0.9))),
        timestep_limit=args.timestep_limit,
        exp_buffer_size=args.ts_per_iteration * 3,
        ts_per_iteration=args.ts_per_iteration,
        policy_layer_sizes=(1024, 1024, 1024),
        critic_layer_sizes=(2048, 2048, 1024),
        ppo_epochs=3,
        ppo_batch_size=args.ts_per_iteration,
        ppo_minibatch_size=25_000,
        ppo_ent_coef=0.01,
        gae_gamma=gamma,
        policy_lr=args.policy_lr,
        critic_lr=args.critic_lr,
        log_to_wandb=True,
        wandb_project_name="rl-bot",
        wandb_group_name="stage-a",
        wandb_run_name=f"{args.run_name}-{args.phase}",
        checkpoints_save_folder=os.path.join(DATA_DIR, "checkpoints", args.run_name),
        checkpoint_load_folder=None if args.no_resume else find_latest_checkpoint(args.run_name),
        save_every_ts=5_000_000,
        n_checkpoints_to_keep=30,
        device="auto",
    )

    resumed = not args.no_resume and find_latest_checkpoint(args.run_name) is not None
    if args.bc_init and resumed:
        print("Resuming from checkpoint - ignoring --bc-init (prior already applied at run start).")
    elif args.bc_init:
        import numpy as np
        import torch
        from rlgym_ppo.util import WelfordRunningStat

        weights = torch.load(os.path.join(args.bc_init, "bc_policy.pt"),
                             map_location=learner.device, weights_only=True)
        learner.ppo_learner.policy.load_state_dict(weights)
        stats = np.load(os.path.join(args.bc_init, "obs_stats.npz"))
        obs_size = int(stats["mean"].shape[0])
        # Flat (N,) shape so the manager's mean[0]/std[0] scalar standardization
        # behaves identically to a checkpoint-resumed run.
        ws = WelfordRunningStat(obs_size)
        ws.running_mean[:] = stats["mean"]
        ws.running_variance[:] = stats["var"]
        ws.count = int(stats["count"])
        learner.agent.obs_stats = ws
        print(f"Warm-started policy + obs stats from {args.bc_init}")

    learner.learn()


if __name__ == "__main__":
    main()
