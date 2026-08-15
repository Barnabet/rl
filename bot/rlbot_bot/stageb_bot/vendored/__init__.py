"""Frozen, pure-numpy copies of the rlgym / rlgym_tools / botlib code the bot
needs at inference time, so the Windows machine needs no rlgym install.

Sources (frozen 2026-08, see RLBOT_PLAN.md section 4):
  - common_values.py        <- rlgym.rocket_league.common_values (constants only)
  - physics_object.py       <- minimal duck-type of rlgym PhysicsObject
  - relative.py             <- rlgym_tools.rocket_league.math.relative
  - relative_default_obs.py <- rlgym_tools.rocket_league.obs_builders.relative_default_obs
  - v2_obs.py               <- botlib.obs
  - lookup_table.py         <- rlgym.rocket_league.action_parsers.lookup_table_action

These modules depend ONLY on numpy. They read game state via duck typing, so
they work with rlgym GameState/Car objects (pod parity test) and rlgym-compat
objects (Windows RLBot bridge) alike.
"""
