"""wandb metrics: per-component reward means + game-state health metrics.

Reward components log two rows each: `rewards/<name>` (signed cross-agent mean;
identically zero for zero-sum components) and `rewards_mag/<name>` (mean
magnitude — the activity signal for zero-sum components like goals).
"""
from typing import List

import numpy as np
from rlgym_ppo.util import MetricsLogger

from botlib.rewards import pop_component_means, pop_shot_save_rates

GAME_METRIC_NAMES = ["ball_speed", "car_speed", "air_fraction", "touch_rate", "goal_rate",
                     "shot_rate", "save_rate"]
DECISIONS_PER_MINUTE = 15 * 60


class BotMetricsLogger(MetricsLogger):
    def __init__(self, component_names: List[str]):
        self.component_names = component_names

    def _collect_metrics(self, game_state) -> np.ndarray:
        cars = list(game_state.cars.values())
        car_speeds = [np.linalg.norm(c.physics.linear_velocity) for c in cars]
        shot_save = pop_shot_save_rates()
        game = np.array(
            [
                np.linalg.norm(game_state.ball.linear_velocity),
                float(np.mean(car_speeds)),
                float(np.mean([0.0 if c.on_ground else 1.0 for c in cars])),
                float(np.mean([1.0 if c.ball_touches > 0 else 0.0 for c in cars])),
                1.0 if game_state.goal_scored else 0.0,
                shot_save[0],
                shot_save[1],
            ],
            dtype=np.float32,
        )
        return [pop_component_means(), game]

    def _report_metrics(self, collected_metrics, wandb_run, cumulative_timesteps):
        n_comp = len(self.component_names)
        comp = np.zeros(2 * n_comp, dtype=np.float64)
        game = np.zeros(len(GAME_METRIC_NAMES), dtype=np.float64)
        n = 0
        for report in collected_metrics:
            comp += np.asarray(report[0], dtype=np.float64)
            game += np.asarray(report[1], dtype=np.float64)
            n += 1
        if n == 0:
            return
        comp /= n
        game /= n
        log = {f"rewards/{name}": comp[i] for i, name in enumerate(self.component_names)}
        log.update({f"rewards_mag/{name}": comp[n_comp + i] for i, name in enumerate(self.component_names)})
        log.update({f"game/{name}": game[i] for i, name in enumerate(GAME_METRIC_NAMES)})
        # Event rates are per-decision; convert to the more readable per-minute.
        for name in ("goal_rate", "shot_rate", "save_rate"):
            log[f"game/{name.split('_')[0]}s_per_minute"] = game[GAME_METRIC_NAMES.index(name)] * DECISIONS_PER_MINUTE
        log["Cumulative Timesteps"] = cumulative_timesteps
        wandb_run.log(log)
