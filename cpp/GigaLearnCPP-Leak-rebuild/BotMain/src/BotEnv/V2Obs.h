#pragma once
// Port of /workspace/bot/botlib/obs.py (V2Obs = RelativeDefaultObs + prev action + ball pred)
// See /workspace/cpp/PORT_PLAN.md section 2.
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <Sim/BallPredTracker/BallPredTracker.h>

namespace BotEnv {

	class V2Obs : public RLGC::ObsBuilder {
	public:
		static constexpr int ZERO_PADDING = 3; // Per team
		static constexpr int OBS_SIZE = 210;

		// NOTE: Python's BallPredictionProvider list has prediction[0] == CURRENT ball state
		// (verified empirically against pip RocketSim), so PRED_SAMPLE_IDXS (0,1,3,5,9) with
		// 0.5s spacing are really t = 0, 0.5, 1.5, 2.5, 4.5 seconds ahead.
		// (The comment in botlib/obs.py claiming 0.5/1/2/3/5s is wrong.)
		static constexpr int NUM_PRED_SAMPLES = 5;
		static constexpr int PRED_SAMPLE_TICKS[NUM_PRED_SAMPLES] = { 0, 60, 180, 300, 540 };
		static constexpr int NUM_PRED_TICKS = 541; // Max sampled tick + 1

		static constexpr float
			POS_COEF = 1 / 2300.f,
			LIN_VEL_COEF = 1 / 2300.f,
			ANG_VEL_COEF = 1 / (float)M_PI,
			PAD_TIMER_COEF = 1 / 10.f,
			BOOST_COEF = 1 / 100.f;

		// Frozen rlgym-ppo scalar standardization: obs = clip((obs - mean0) / std0, -5, 5)
		// applied to the WHOLE vector (rlgym-ppo quirk: feature 0's stats for every dim).
		// Pass NAN to disable (raw obs).
		float obsMean0, obsStd0;

		RocketSim::BallPredTracker* predTracker = NULL; // Owns its own car-less scratch arena
		uint64_t lastPredTickCount = UINT64_MAX;

		V2Obs(float obsMean0 = NAN, float obsStd0 = NAN) : obsMean0(obsMean0), obsStd0(obsStd0) {}
		virtual ~V2Obs() { delete predTracker; }

		virtual void Reset(const RLGC::GameState& initialState) override;
		virtual RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override;
	};
}
