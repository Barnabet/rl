#pragma once
// Environment assembly matching botlib/env.py phase "mid" (see PORT_PLAN.md sections 3, 6).
#include <RLGymCPP/EnvSet/EnvSet.h>

namespace BotEnv {

	// Stage-B reward weights, annealable via /workspace/cpp/data/reward_weights.json
	// (flat keys matching the telemetry names). Defaults = bootstrap-phase values.
	struct RewardWeights {
		float goalReward = 30.0f;
		float advancedTouch = 2.5f;
		float velocityBallToGoal = 0.5f;
		float speedTowardBall = 0.05f;
		float faceBall = 0.01f;
		float inAir = 0.0075f;
		float boostChange = 0.05f;
		// PAD_PERCEPTION era: linear gain-only pickup reward (BoostPickupReward).
		// Default 0 = inert; activating it should come with zeroing BoostChange.
		float boostPickup = 0.0f;
		float boostHold = 0.0f;
		float concedeScale = -0.8f;
		float teamSpirit = 0.6f;

		// REWARD_SPEC_V2 additions (2026-08-12) -- all default to the pre-existing
		// behaviour so an unchanged JSON file trains exactly as before.
		//
		// Seer eq 3.1 goal speed bonus: R = 1 + goalSpeedBonus * (v_ball/v_max)^2.
		// 0 = plain goal reward (old behaviour).
		float goalSpeedBonus = 0.0f;
		// rlgym-tools AerialDistanceReward. 0 = off.
		float aerialDistance = 0.0f;
		// Flat (unscaled) part of AdvancedTouchReward. Was hardcoded 0.5 until
		// 2026-08-12; that flat term is the touch-FARMING mechanism, while the
		// acceleration term is the anti-farm half. Defaulting it to 0 makes
		// AdvancedTouch an accel-only "hit it hard" signal.
		float advancedTouchFlat = 0.0f;
		// Lucy-SKG Touch Ball-to-Goal Acceleration. 0 = off.
		float touchBallToGoalAccel = 0.0f;
	};

	struct BotEnvConfig {
		int numGames = 0; // Must be set before EnvCreateFunc is used

		// Stage-C: use the entity-attention obs builder (AttnObs, no standardization)
		// instead of V2Obs. Default false = Stage-B behavior unchanged.
		bool useAttnObs = false;

		// Stage-C obs v3 (pad perception era): AttnObsV3 instead of AttnObs.
		// Only meaningful when useAttnObs is also set.
		bool useAttnObsV3 = false;

		// Stage-C obs v4 (2026-08-14 audit fixes: pred re-timing, bounce/scored
		// features, arena geometry, wheel contact). Wins over useAttnObsV3.
		bool useAttnObsV4 = false;

		// Frozen rlgym-ppo scalar obs standardization (from data/obs_stats.json)
		float obsMean0 = NAN, obsStd0 = NAN;

		std::filesystem::path replayDir = "/workspace/cpp/data/replay_states";

		// REWARD_SPEC_V2: fraction of episodes started from AirPracticeState
		// (ball airborne, cars on the ground with boost). Taken out of the
		// RandomState share, so 0 reproduces the previous 0.70/0.15/0.15 mix
		// exactly. See AirPracticeState.h.
		float airPracticeFraction = 0.0f;

		RewardWeights rewardWeights = {};

		// MECHANISM-DEBUG: replace the reward stack with BanditDebugReward only
		bool banditTest = false;
		// MECHANISM-DEBUG: replace the reward stack with StateBanditDebugReward only
		bool stateBanditTest = false;
		// MECHANISM-DEBUG: action-index bandits (coordinator spec)
		bool indexBanditHalf = false;   // +1 if idx < 45 else -1
		bool indexBanditSingle = false; // +1 if idx == 17 else -1
	};

	// Global config read by EnvCreateFunc (EnvCreateFn only receives an index)
	extern BotEnvConfig g_EnvConfig;

	// Loads {"mean0": .., "std0": ..} written by tools/export_weights.py
	void LoadObsStats(const std::filesystem::path& jsonPath, float& outMean0, float& outStd0);

	// Loads reward weights from the JSON file; missing file/keys fall back to the
	// RewardWeights defaults with a printed warning. Also prints the effective
	// weights, one parseable line each: "RewardWeight/<Name>: <value>"
	RewardWeights LoadRewardWeights(const std::filesystem::path& jsonPath);

	// Stage-B reward stack: mid-phase components, weights from g_EnvConfig.rewardWeights
	std::vector<RLGC::WeightedReward> MakeStageBRewards();

	// Short stable component name for telemetry lines and reward_weights.json keys
	// (resolves wrappers to their child): GoalReward, AdvancedTouch, VelocityBallToGoal,
	// SpeedTowardBall, InAir, BoostChange
	std::string TelemetryName(RLGC::Reward* reward);

	// Arena mode mix across arenas: 1v1 0.500 / 2v2 0.355 / 3v3 0.145;
	// within each arena: ~70% replay / 15% kickoff / 15% random.
	RLGC::EnvCreateResult EnvCreateFunc(int index);

	// Team size for a given arena index (also used by the parity/smoke tooling)
	int PlayersPerTeamForIndex(int index, int numGames);
}
