#pragma once
// Stage-C obs v3: AttnObs + pad perception (2026-08-14 pad-blindness diagnosis).
// Deltas vs AttnObs:
//   - 6 big boost pads become attention entities (type PAD): fixed slot order in
//     the mirrored frame, timer in the boost slot, active flag in the onGround
//     slot, closing velocity in relVel.
//   - 5-wide type one-hot (self, ball, teammate, opponent, pad) -> ENT_F 32,
//     every post-type field shifts +1 vs AttnObs.
//   - Globals gain a nearest-4-small-pads block (relPos, timer, active) between
//     the 34 raw timers and the previous action.
// Mirroring convention unchanged (negate x,y for orange).
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <Sim/BallPredTracker/BallPredTracker.h>

namespace BotEnv {

	class AttnObsV3 : public RLGC::ObsBuilder {
	public:
		// Entity slots: [self, ball, mate0, mate1, opp0, opp1, opp2, pad0..pad5]
		static constexpr int NUM_ENTITIES = 13;
		static constexpr int NUM_BIG_PADS = 6;
		// Canonical BOOST_LOCATIONS indices of the big pads (z == 73). The list is
		// mirror-closed: 33-i maps {3,4,15,18,29,30} onto itself.
		static constexpr int BIG_PAD_IDX[NUM_BIG_PADS] = { 3, 4, 15, 18, 29, 30 };

		// Per-entity features (mirrored frame):
		//  [0]      exists flag
		//  [1..5]   type one-hot (self, ball, teammate, opponent, pad)
		//  [6..8]   pos * POS_COEF
		//  [9..11]  linVel * LIN_VEL_COEF
		//  [12..14] angVel * ANG_VEL_COEF
		//  [15..17] forward
		//  [18..20] up
		//  [21]     boost * BOOST_COEF          (pad: cooldown * PAD_TIMER_COEF)
		//  [22]     onGround                    (pad: isActive)
		//  [23]     hasJump (= !hasJumped)
		//  [24]     hasFlip
		//  [25]     isDemoed
		//  [26..28] (pos - selfPos) * POS_COEF
		//  [29..31] (vel - selfVel) * LIN_VEL_COEF   (pad: -selfVel, closing vel)
		// Ball entity: car-only fields zero. Pad entity: vel/angVel/forward/up zero.
		static constexpr int ENT_F = 32;

		static constexpr int NUM_PADS = 34;
		static constexpr int NUM_NEAR_SMALL = 4;
		static constexpr int NEAR_SMALL_F = 5; // relPos(3) + timer(1) + active(1)
		static constexpr int NUM_PREV_ACTIONS = 8;
		static constexpr int NUM_PRED_SAMPLES = 5;
		static constexpr int PRED_SAMPLE_TICKS[NUM_PRED_SAMPLES] = { 0, 60, 180, 300, 540 };
		static constexpr int NUM_PRED_TICKS = 541;

		// Globals tail: 34 timers, nearest-small block, prev action, ball pred
		static constexpr int NUM_GLOBALS =
			NUM_PADS + NUM_NEAR_SMALL * NEAR_SMALL_F + NUM_PREV_ACTIONS + NUM_PRED_SAMPLES * 6;
		static constexpr int OBS_SIZE = NUM_ENTITIES * ENT_F + NUM_GLOBALS;
		static_assert(NUM_GLOBALS == 92);
		static_assert(OBS_SIZE == 508);

		static constexpr float
			POS_COEF = 1 / 2300.f,
			LIN_VEL_COEF = 1 / 2300.f,
			ANG_VEL_COEF = 1 / (float)M_PI,
			PAD_TIMER_COEF = 1 / 10.f,
			BOOST_COEF = 1 / 100.f;

		RocketSim::BallPredTracker* predTracker = NULL;
		uint64_t lastPredTickCount = UINT64_MAX;

		AttnObsV3() {}
		virtual ~AttnObsV3() { delete predTracker; }

		virtual void Reset(const RLGC::GameState& initialState) override;
		virtual RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override;
	};
}
