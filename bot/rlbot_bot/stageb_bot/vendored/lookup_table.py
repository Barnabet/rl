"""Frozen copy of the 90-action lookup table generator from
rlgym.rocket_league.action_parsers.lookup_table_action (rlgym 2.0, copied
2026-08), plus the tick-skip constant from botlib/actions.py.

Row layout: [throttle, steer, pitch, yaw, roll, jump, boost, handbrake] —
maps 1:1 by name onto RLBot v5 ControllerState fields."""
import numpy as np

TICK_SKIP = 8  # training used RepeatAction(LookupTableAction(), repeats=8) -> act at 15 Hz


def make_lookup_table():
    actions = []
    # Ground
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    # Aerial
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:  # Only need roll for sideflip
                            continue
                        if pitch == roll == jump == 0:  # Duplicate with ground
                            continue
                        # Enable handbrake for potential wavedashes
                        handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])

    return np.array(actions)
