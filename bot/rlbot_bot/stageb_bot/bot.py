"""RLBot v5 bridge for the Stage-B policy (RLBOT_PLAN.md sections 3-5).

Runs ONLY on the user's Windows machine inside an RLBot v5 match — it needs
`rlbot` and `rlgym-compat` installed (see requirements.txt / README.md).
The imports are guarded so this module still imports cleanly on the training
pod (where neither package is installed) for the parity test / linting.

Everything below marked TODO(windows) could not be verified on the Linux pod
(no game, no RLBotServer, rlbot/rlgym-compat not installable there) and must
be checked during the first Windows run — see README.md "First-run checklist".
"""
import os
import sys

import numpy as np

from policy import StageBPolicy
from vendored.common_values import (
    BIG_PAD_RECHARGE_SECONDS,
    BOOST_LOCATIONS,
    SMALL_PAD_RECHARGE_SECONDS,
)
from vendored.lookup_table import TICK_SKIP, make_lookup_table
from vendored.physics_object import PhysicsObject
from vendored.v2_obs import N_PRED_POINTS, PRED_STEP_SECONDS, V2Obs

try:  # rlbot + rlgym-compat only exist on the Windows machine
    from rlbot.flat import ControllerState, GamePacket, MatchPhase
    from rlbot.managers import Bot
    from rlgym_compat import GameState as CompatGameState

    RLBOT_AVAILABLE = True
except ImportError:  # pod / tooling: module must still import
    RLBOT_AVAILABLE = False
    Bot = object  # placeholder base so the class definition below still parses

AGENT_ID = "louis/stageb_bot"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
# Sampling matches training/eval behavior; set STAGEB_ARGMAX=1 for
# deterministic play.
ARGMAX = os.environ.get("STAGEB_ARGMAX", "0") == "1"
# R1 boost-pad-timer semantic correction (see _fix_boost_pad_timers).
FIX_PAD_TIMERS = os.environ.get("STAGEB_FIX_PAD_TIMERS", "1") == "1"
# Ball-prediction slice stride: provider entry i = (i+1)*0.5 s ahead, v5 ball
# prediction is 120 Hz -> 60 slices per 0.5 s.
PRED_SLICE_STRIDE = int(PRED_STEP_SECONDS * 120)  # = 60


class StageBBot(Bot):
    """min(game_fps,120) Hz get_output; infer every TICK_SKIP=8 physics ticks
    (15 Hz, same as training's RepeatAction) and hold controls in between."""

    def initialize(self):
        # TODO(windows): verify create_compat_game_state signature/kwargs
        # against the installed rlgym-compat 2.3.6 (plan section 2).
        self._state = CompatGameState.create_compat_game_state(self.field_info)
        self._obs_builder = V2Obs(zero_padding=3)
        self._lookup_table = make_lookup_table()
        self._policy = StageBPolicy(MODEL_DIR)
        self._policy.warm_up()

        self._agent_key = None          # our key into self._state.cars (first packet)
        self._prev_action = np.zeros(8, dtype=np.float32)
        self._held_controls = ControllerState()
        self._last_inference_frame = None  # frame_num of the last policy call
        self._was_active = False

        # R1: map BOOST_LOCATIONS order -> packet pad index + big-pad flag,
        # by nearest (x, y) match against field_info (compat uses atol=2; one
        # BOOST_LOCATIONS entry is 2 uu off the field_info value).
        self._pad_map = []
        field_pads = list(self.field_info.boost_pads)
        for loc in BOOST_LOCATIONS:
            dists = [
                (pad.location.x - loc[0]) ** 2 + (pad.location.y - loc[1]) ** 2
                for pad in field_pads
            ]
            j = int(np.argmin(dists))
            self._pad_map.append((j, bool(field_pads[j].is_full_boost)))

        self.logger.info("StageBBot ready: model=%s argmax=%s tick_skip=%d",
                         self._policy.meta.get("source_ckpt"), ARGMAX, TICK_SKIP)

    # ---- helpers -----------------------------------------------------------

    def _fix_boost_pad_timers(self, packet):
        """R1 (RLBOT_PLAN.md section 6): v5 BoostPadState.timer counts seconds
        SINCE pickup (0 while active); rlgym wants seconds UNTIL available
        (0 while active). rlgym-compat 2.3.6 appears to assign the packet
        timer directly, so recompute from the packet ourselves:
            rlgym_timer = 0 if is_active else max(cooldown - timer, 0)

        TODO(windows): verify against the installed rlgym-compat — if a newer
        version already converts, set STAGEB_FIX_PAD_TIMERS=0."""
        timers = self._state.boost_pad_timers
        for loc_idx, (pkt_idx, is_big) in enumerate(self._pad_map):
            pad = packet.boost_pads[pkt_idx]
            if pad.is_active:
                timers[loc_idx] = 0.0
            else:
                cooldown = BIG_PAD_RECHARGE_SECONDS if is_big else SMALL_PAD_RECHARGE_SECONDS
                timers[loc_idx] = max(cooldown - pad.timer, 0.0)
        # Invalidate any cached inverted view (rlgym-style GameState caches it).
        if hasattr(self._state, "_inverted_boost_pad_timers"):
            self._state._inverted_boost_pad_timers = None

    def _build_ball_prediction(self):
        """shared_info["ball_prediction"]: entry i = (i+1)*0.5 s ahead, as
        minimal PhysicsObjects (V2Obs reads position/linear_velocity and calls
        .inverted() for orange).

        TODO(windows): R3 off-by-one — verify slices[0] is the CURRENT tick in
        the live game (then slices[60*(i+1)] is exactly (i+1)*0.5 s ahead)."""
        slices = self.ball_prediction.slices
        if not slices:
            return []
        preds = []
        for i in range(2 * N_PRED_POINTS):  # 10 entries at 0.5 s spacing
            idx = min(PRED_SLICE_STRIDE * (i + 1), len(slices) - 1)
            phys = slices[idx].physics
            preds.append(PhysicsObject(
                position=np.array([phys.location.x, phys.location.y, phys.location.z],
                                  dtype=np.float32),
                linear_velocity=np.array([phys.velocity.x, phys.velocity.y, phys.velocity.z],
                                         dtype=np.float32),
                angular_velocity=np.zeros(3, dtype=np.float32),
            ))
        return preds

    def _reset_episode_state(self):
        """Mirror an rlgym episode boundary (TrackedLookupAction.reset)."""
        self._prev_action = np.zeros(8, dtype=np.float32)
        self._last_inference_frame = None
        self._held_controls = ControllerState()

    def _resolve_agent_key(self, packet):
        """Our key into the compat state's car dict.
        TODO(windows): rlgym-compat's default agent_ids_fn keys cars by
        player_id; verify and adjust the fallback chain if needed."""
        player = packet.players[self.index]
        for candidate in (getattr(player, "player_id", None), self.index):
            if candidate is not None and candidate in self._state.cars:
                return candidate
        raise KeyError(
            f"Cannot find our car in compat state: index={self.index}, "
            f"player_id={getattr(player, 'player_id', None)}, "
            f"keys={list(self._state.cars.keys())}")

    # ---- main loop ---------------------------------------------------------

    def get_output(self, packet: "GamePacket") -> "ControllerState":
        if len(packet.players) <= self.index:
            return self._held_controls

        # Keep compat reconstruction (timers, handbrake ramp, ...) fed every
        # packet, even outside active play.
        self._state.update(packet)
        if FIX_PAD_TIMERS:
            self._fix_boost_pad_timers(packet)

        # R6: only act during Kickoff/Active; treat any other phase (goal
        # replay, countdown, ended) as an episode boundary.
        phase = packet.match_info.match_phase
        active = phase in (MatchPhase.Kickoff, MatchPhase.Active)
        if not active:
            if self._was_active:
                self._reset_episode_state()
            self._was_active = False
            return ControllerState()
        self._was_active = True

        if self._agent_key is None:
            self._agent_key = self._resolve_agent_key(packet)

        # Tick skip on frame_num deltas (packets can skip frames).
        frame = packet.match_info.frame_num
        if (self._last_inference_frame is not None
                and frame - self._last_inference_frame < TICK_SKIP):
            return self._held_controls
        self._last_inference_frame = frame

        shared_info = {
            "prev_actions": {self._agent_key: self._prev_action},
            "ball_prediction": self._build_ball_prediction(),
        }
        obs = self._obs_builder.build_obs([self._agent_key], self._state,
                                          shared_info)[self._agent_key]
        if obs.shape[0] != self._policy.obs_size:
            raise ValueError(f"obs size {obs.shape[0]} != {self._policy.obs_size}")

        action_idx = self._policy.act(obs, deterministic=ARGMAX)
        row = self._lookup_table[action_idx]
        self._prev_action = np.asarray(row, dtype=np.float32)
        self._held_controls = ControllerState(
            throttle=float(row[0]),
            steer=float(row[1]),
            pitch=float(row[2]),
            yaw=float(row[3]),
            roll=float(row[4]),
            jump=bool(row[5]),
            boost=bool(row[6]),
            handbrake=bool(row[7]),
        )
        return self._held_controls


if __name__ == "__main__":
    if not RLBOT_AVAILABLE:
        sys.exit("rlbot / rlgym_compat are not installed. This entry point only "
                 "runs on the Windows machine inside an RLBot v5 match "
                 "(see README.md). On the pod, run rlbot_bot/parity_test.py instead.")
    # Must match bot.toml agent_id.
    StageBBot(AGENT_ID).run()
