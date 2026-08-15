#pragma once
// Stage-C entity-attention obs builder (see /workspace/cpp/ATTENTION_PLAN.md section 1).
// Entity-major flat layout, fixed 3v3 max padding (works 1v1/2v2/3v3), NO frozen
// scalar standardization (fresh era = physical coefs only). The AttentionModel
// views the flat vector as [NUM_ENTITIES, ENT_F] + globals tail.
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <Sim/BallPredTracker/BallPredTracker.h>

namespace BotEnv {

	class AttnObs : public RLGC::ObsBuilder {
	public:
		// Entity slots: [self, ball, teammate0, teammate1, opp0, opp1, opp2]
		// (absent slots zero-padded, exists = 0)
		static constexpr int NUM_ENTITIES = 7;

		// Per-entity features (all in the acting player's team-mirrored frame,
		// same mirroring convention as V2Obs: negate x,y for orange):
		//  [0]      exists flag
		//  [1..4]   type one-hot (self, ball, teammate, opponent)
		//  [5..7]   pos * POS_COEF
		//  [8..10]  linVel * LIN_VEL_COEF
		//  [11..13] angVel * ANG_VEL_COEF
		//  [14..16] forward
		//  [17..19] up
		//  [20]     boost * BOOST_COEF
		//  [21]     onGround
		//  [22]     hasJump (= !hasJumped)
		//  [23]     hasFlip
		//  [24]     isDemoed
		//  [25..27] (pos - selfPos) * POS_COEF     (relative to self, mirrored frame)
		//  [28..30] (vel - selfVel) * LIN_VEL_COEF
		// Ball entity: car-only fields ([14..24]) are zero.
		static constexpr int ENT_F = 31;

		// Globals tail: pad timers + previous action + ball prediction samples
		// (same content as V2Obs's globals, same coefs/mirroring)
		static constexpr int NUM_PADS = 34;
		static constexpr int NUM_PREV_ACTIONS = 8;
		// Python's BallPredictionProvider quirk carried over from V2Obs:
		// samples are t = 0, 0.5, 1.5, 2.5, 4.5 s ahead (ticks below)
		static constexpr int NUM_PRED_SAMPLES = 5;
		static constexpr int PRED_SAMPLE_TICKS[NUM_PRED_SAMPLES] = { 0, 60, 180, 300, 540 };
		static constexpr int NUM_PRED_TICKS = 541; // Max sampled tick + 1

		static constexpr int NUM_GLOBALS = NUM_PADS + NUM_PREV_ACTIONS + NUM_PRED_SAMPLES * 6;
		static constexpr int OBS_SIZE = NUM_ENTITIES * ENT_F + NUM_GLOBALS;
		static_assert(OBS_SIZE == NUM_ENTITIES * ENT_F + NUM_GLOBALS);
		static_assert(OBS_SIZE == 289);

		static constexpr float
			POS_COEF = 1 / 2300.f,
			LIN_VEL_COEF = 1 / 2300.f,
			ANG_VEL_COEF = 1 / (float)M_PI,
			PAD_TIMER_COEF = 1 / 10.f,
			BOOST_COEF = 1 / 100.f;

		RocketSim::BallPredTracker* predTracker = NULL; // Owns its own car-less scratch arena
		uint64_t lastPredTickCount = UINT64_MAX;

		AttnObs() {}
		virtual ~AttnObs() { delete predTracker; }

		virtual void Reset(const RLGC::GameState& initialState) override;
		virtual RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override;
	};
}
