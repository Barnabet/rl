#pragma once
// Stage-C obs v4: AttnObsV3 + the 2026-08-14 audit fixes (bundled era, Louis).
// Deltas vs AttnObsV3 (entity block unchanged, 416 dims):
//   - Ball-pred samples re-timed: ticks {30,90,150,240,420} = 0.25/0.75/1.25/
//     2.0/3.5 s. Fixes the v1/v3 off-by-one (sample 0 duplicated the ball
//     entity; landing window 0.7-2 s had one sample).
//   - Pred samples FREEZE at the goal plane: once |pred y| crosses the score
//     threshold the remaining samples repeat the crossing state (the real
//     episode ends there; the old obs showed impossible in-net bounces).
//   - +12 appended globals:
//       bounce5 : [hasBounce, timeToBounce/4.5s, landX*POS, landY*POS,
//                  postBounceSpeed*VEL] - first floor contact in the pred
//       scored1 : pred crosses the goal plane within the horizon
//       geom5   : [sideWallDist, ownBackWallDist(signed), oppBackWallDist(signed),
//                  ceilDist, inCavity] for SELF, mirrored frame, *POS_COEF
//       wheel1  : wheelsWithContact count / 4 (goal-seam "tripping": 2-wheel
//                 contact used to read as airborne+flip with no disambiguator)
// Mirroring convention unchanged (negate x,y for orange).
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <Sim/BallPredTracker/BallPredTracker.h>

namespace BotEnv {

	class AttnObsV4 : public RLGC::ObsBuilder {
	public:
		// Entity slots: [self, ball, mate0, mate1, opp0, opp1, opp2, pad0..pad5]
		static constexpr int NUM_ENTITIES = 13;
		static constexpr int NUM_BIG_PADS = 6;
		static constexpr int BIG_PAD_IDX[NUM_BIG_PADS] = { 3, 4, 15, 18, 29, 30 };
		static constexpr int ENT_F = 32; // layout identical to AttnObsV3

		static constexpr int NUM_PADS = 34;
		static constexpr int NUM_NEAR_SMALL = 4;
		static constexpr int NEAR_SMALL_F = 5;
		static constexpr int NUM_PREV_ACTIONS = 8;
		static constexpr int NUM_PRED_SAMPLES = 5;
		static constexpr int PRED_SAMPLE_TICKS[NUM_PRED_SAMPLES] = { 30, 90, 150, 240, 420 };
		static constexpr int NUM_PRED_TICKS = 541;
		// Scans stop at tick 539: the Python parity provider yields 540 states
		// (step_ticks=1), and a bounce/score in the final 8 ms is worthless.
		static constexpr int PRED_SCAN_END = 539;

		static constexpr int NUM_BOUNCE_F = 5;
		static constexpr int NUM_SCORED_F = 1;
		static constexpr int NUM_GEOM_F = 5;
		static constexpr int NUM_WHEEL_F = 1;
		// Dims emitted by AppendBallPredGlobals (shared with the distill
		// pred-regen tool -- keep in sync):
		static constexpr int PRED_GLOBALS_F =
			NUM_PRED_SAMPLES * 6 + NUM_BOUNCE_F + NUM_SCORED_F;

		// Globals tail: 34 timers, nearest-small, prev action,
		// [pred30 bounce5 scored1], geom5, wheel1
		static constexpr int NUM_GLOBALS =
			NUM_PADS + NUM_NEAR_SMALL * NEAR_SMALL_F + NUM_PREV_ACTIONS +
			PRED_GLOBALS_F + NUM_GEOM_F + NUM_WHEEL_F;
		static constexpr int OBS_SIZE = NUM_ENTITIES * ENT_F + NUM_GLOBALS;
		static_assert(NUM_GLOBALS == 104);
		static_assert(OBS_SIZE == 520);

		static constexpr float
			POS_COEF = 1 / 2300.f,
			LIN_VEL_COEF = 1 / 2300.f,
			ANG_VEL_COEF = 1 / (float)M_PI,
			PAD_TIMER_COEF = 1 / 10.f,
			BOOST_COEF = 1 / 100.f,
			BOUNCE_TIME_COEF = 1 / 4.5f;

		// Arena::IsBallScored(): |y| > goalBaseThresholdY + ballRadius
		// (RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y = 5124.25, radius 91.25)
		static constexpr float GOAL_SCORE_Y = 5124.25f + 91.25f;
		// Ball rest z is 93.15; below this at t=0 counts as "grounded now"
		static constexpr float GROUNDED_Z = 120.f;
		// Floor-bounce detection: vz sign flip below this height
		static constexpr float BOUNCE_MAX_Z = 150.f;

		// Emits the 36 pred-derived globals [pred30, bounce5, scored1] from a
		// 541-state pred buffer. Shared verbatim by BuildObs and the
		// `ParityTest --pred-dump` distill-regen tool (which simulates already-
		// mirrored ball states and passes inverted=false).
		static void AppendBallPredGlobals(RLGC::FList& obs,
			const std::vector<RocketSim::BallState>& predData, bool inverted);

		RocketSim::BallPredTracker* predTracker = NULL;
		uint64_t lastPredTickCount = UINT64_MAX;

		AttnObsV4() {}
		virtual ~AttnObsV4() { delete predTracker; }

		virtual void Reset(const RLGC::GameState& initialState) override;
		virtual RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override;
	};
}
