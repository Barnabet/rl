"""Frozen copy of the constants we need from rlgym.rocket_league.common_values
(rlgym 2.0, copied 2026-08). Do not edit — parity with training depends on it.
"""

# Time
TICKS_PER_SECOND = 120
SMALL_PAD_RECHARGE_SECONDS = 4
BIG_PAD_RECHARGE_SECONDS = 10
DEMO_RESPAWN_SECONDS = 3

# Speed limits
BALL_MAX_SPEED = 6000  # uu/s
CAR_MAX_SPEED = 2300  # uu/s
SUPERSONIC_THRESHOLD = 2200  # uu/s
CAR_MAX_ANG_VEL = 5.5  # rad/s

# Teams
BLUE_TEAM = 0
ORANGE_TEAM = 1

# Actions
NUM_ACTIONS = 8
THROTTLE, STEER, PITCH, YAW, ROLL, JUMP, BOOST, HANDBRAKE = range(8)
DOUBLEJUMP_MAX_DELAY = 1.25
FLIP_TORQUE_TIME = 0.65
JUMP_MAX_TIME = 0.2

# Boost pads — canonical rlgym ordering; obs dims 9..42 follow this order
# (reversed for orange via GameState.inverted_boost_pad_timers).
BOOST_LOCATIONS = (
    (0.0, -4240.0, 70.0),
    (-1792.0, -4184.0, 70.0),
    (1792.0, -4184.0, 70.0),
    (-3072.0, -4096.0, 73.0),
    (3072.0, -4096.0, 73.0),
    (- 940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0),
    (0.0, -2816.0, 70.0),
    (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0),
    (-1788.0, -2300.0, 70.0),
    (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0),
    (0.0, -1024.0, 70.0),
    (2048.0, -1036.0, 70.0),
    (-3584.0, 0.0, 73.0),
    (-1024.0, 0.0, 70.0),
    (1024.0, 0.0, 70.0),
    (3584.0, 0.0, 73.0),
    (-2048.0, 1036.0, 70.0),
    (0.0, 1024.0, 70.0),
    (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0),
    (1788.0, 2300.0, 70.0),
    (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0),
    (0.0, 2816.0, 70.0),
    (- 940.0, 3310.0, 70.0),
    (940.0, 3308.0, 70.0),
    (-3072.0, 4096.0, 73.0),
    (3072.0, 4096.0, 73.0),
    (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0),
    (0.0, 4240.0, 70.0),
)
