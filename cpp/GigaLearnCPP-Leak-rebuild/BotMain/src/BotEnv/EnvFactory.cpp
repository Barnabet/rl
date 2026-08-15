#include "EnvFactory.h"

#include "V2Obs.h"
#include "AttnObs.h"
#include "AttnObsV3.h"
#include "AttnObsV4.h"
#include "BotRewards.h"
#include "TimeoutCondition.h"
#include "UnmaskedDefaultAction.h"
#include "ReplayStateSetter.h"
#include "AirPracticeState.h"

#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/Rewards/ZeroSumReward.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>
#include <RLGymCPP/StateSetters/CombinedState.h>

#include <nlohmann/json.hpp>
#include <fstream>
#include <iomanip>

using namespace RLGC;

namespace BotEnv {

	BotEnvConfig g_EnvConfig = {};

	void LoadObsStats(const std::filesystem::path& jsonPath, float& outMean0, float& outStd0) {
		std::ifstream fIn = std::ifstream(jsonPath);
		if (!fIn.good())
			RG_ERR_CLOSE("BotEnv::LoadObsStats(): Can't open " << jsonPath <<
				" (run /workspace/bot/tools/export_weights.py first)");
		nlohmann::json j = nlohmann::json::parse(fIn);
		outMean0 = (float)(double)j["mean0"];
		outStd0 = (float)(double)j["std0"];
		RG_ASSERT(outStd0 > 0);
	}

	RewardWeights LoadRewardWeights(const std::filesystem::path& jsonPath) {
		RewardWeights w = {}; // Hardcoded fallback defaults

		std::ifstream fIn = std::ifstream(jsonPath);
		if (!fIn.good()) {
			RG_LOG("WARNING: reward weights file " << jsonPath << " not found, using hardcoded defaults");
		} else {
			nlohmann::json j = nlohmann::json::parse(fIn);
			auto get = [&](const char* key, float& out) {
				if (j.contains(key)) {
					out = (float)(double)j[key];
				} else {
					RG_LOG("WARNING: reward weights file missing key \"" << key << "\", using default " << out);
				}
			};
			get("GoalReward", w.goalReward);
			get("AdvancedTouch", w.advancedTouch);
			get("VelocityBallToGoal", w.velocityBallToGoal);
			get("SpeedTowardBall", w.speedTowardBall);
			get("FaceBall", w.faceBall);
			get("InAir", w.inAir);
			get("BoostChange", w.boostChange);
			get("concedeScale", w.concedeScale);
			get("teamSpirit", w.teamSpirit);
			// REWARD_SPEC_V2 keys. Absent -> default (= old behaviour), and the
			// missing-key warning is expected and harmless for pre-v2 weight files.
			get("GoalSpeedBonus", w.goalSpeedBonus);
			get("AerialDistance", w.aerialDistance);
			get("AdvancedTouchFlat", w.advancedTouchFlat);
			get("TouchBallToGoalAccel", w.touchBallToGoalAccel);
			// PAD_PERCEPTION key. Absent -> 0 (inert), so pre-v4 files are unchanged.
			get("BoostPickup", w.boostPickup);
			// Learning-capability probe key (2026-08-14). Absent -> 0 (inert).
			get("BoostHold", w.boostHold);
		}

		// Log effective weights, parseable one-per-line
		std::stringstream ss;
		ss << std::fixed << std::setprecision(6);
		ss << "RewardWeight/GoalReward: " << w.goalReward << "\n";
		ss << "RewardWeight/AdvancedTouch: " << w.advancedTouch << "\n";
		ss << "RewardWeight/VelocityBallToGoal: " << w.velocityBallToGoal << "\n";
		ss << "RewardWeight/SpeedTowardBall: " << w.speedTowardBall << "\n";
		ss << "RewardWeight/FaceBall: " << w.faceBall << "\n";
		ss << "RewardWeight/InAir: " << w.inAir << "\n";
		ss << "RewardWeight/BoostChange: " << w.boostChange << "\n";
		ss << "RewardWeight/concedeScale: " << w.concedeScale << "\n";
		ss << "RewardWeight/teamSpirit: " << w.teamSpirit << "\n";
		// REWARD_SPEC_V2 keys. NOTE: this log block is a hand-maintained list, not a
		// dump of the struct -- a weight added to RewardWeights but not added here is
		// silently unauditable in the log. (Same trap as Learner.cpp's DIAG_KEYS.)
		ss << "RewardWeight/GoalSpeedBonus: " << w.goalSpeedBonus << "\n";
		ss << "RewardWeight/AerialDistance: " << w.aerialDistance << "\n";
		ss << "RewardWeight/AdvancedTouchFlat: " << w.advancedTouchFlat << "\n";
		ss << "RewardWeight/TouchBallToGoalAccel: " << w.touchBallToGoalAccel << "\n";
		ss << "RewardWeight/BoostPickup: " << w.boostPickup << "\n";
		ss << "RewardWeight/BoostHold: " << w.boostHold;
		RG_LOG(ss.str());

		return w;
	}

	std::vector<WeightedReward> MakeStageBRewards() {
		// Stage-B goal-dominant economics (2026-08-09): the mid stack was touch-dominated
		// ~50:1 over goals for the bot's whole life -> policy couldn't score deliberately.
		// Same components as botlib/env.py build_reward_fn("mid"); weights come from
		// /workspace/cpp/data/reward_weights.json (annealable without rebuild).
		if (g_EnvConfig.banditTest)
			return { { new BanditDebugReward(), 1.0f } };
		if (g_EnvConfig.stateBanditTest)
			return { { new StateBanditDebugReward(), 1.0f } };
		if (g_EnvConfig.indexBanditHalf)
			return { { new IndexBanditDebugReward(false), 1.0f } };
		if (g_EnvConfig.indexBanditSingle)
			return { { new IndexBanditDebugReward(true), 1.0f } };

		const RewardWeights& w = g_EnvConfig.rewardWeights;
		return {
			// AdvancedTouch: flat term now comes from the weights file and defaults to
			// 0 (was hardcoded 0.5). Flat touch = the farming mechanism; the accel term
			// is the "hit it hard" signal. See REWARD_SPEC_V2.md.
			{ new AdvancedTouchReward(w.advancedTouchFlat, 1.0f),                      w.advancedTouch },
			{ new AerialDistanceReward(1.0f, 1.0f, 1.0f),                              w.aerialDistance },
			{ new TouchBallToGoalAccelReward(),                                        w.touchBallToGoalAccel },
			{ new SpeedTowardBallReward(false),                                       w.speedTowardBall },
			// RLGC::FaceBallReward == botlib FaceBallReward: dot(car forward, unit to ball)
			{ new FaceBallReward(),                                                   w.faceBall },
			{ new AirReward(),                                                        w.inAir },
			{ new VelocityBallToGoalRewardV2(),                                       w.velocityBallToGoal },
			{ new BoostChangeReward(1.0f, 0.35f),                                     w.boostChange },
			{ new BoostPickupReward(),                                                w.boostPickup },
			{ new BoostHoldReward(),                                                  w.boostHold },
			// GoalSpeedReward with speedBonus=0 is numerically identical to GoalReward,
			// so this swap is a no-op unless the weights file sets GoalSpeedBonus.
			{ new ZeroSumReward(new GoalSpeedReward(w.concedeScale, w.goalSpeedBonus),
			                    w.teamSpirit, 0.0f),                                  w.goalReward },
		};
	}

	std::string TelemetryName(RLGC::Reward* reward) {
		// Resolve wrappers (ZeroSumReward etc.) to their child
		if (auto* wrapper = dynamic_cast<RewardWrapper*>(reward))
			return TelemetryName(wrapper->child);

		if (dynamic_cast<GoalReward*>(reward))               return "GoalReward";
		// REWARD_SPEC_V2 components. Without these they fall through to GetName(),
		// which returns a MANGLED typeid string (Reward/N6BotEnv15GoalSpeedRewardE)
		// because GetName() trims on "::" or " " and a mangled name has neither.
		// GoalSpeedReward reports as "GoalReward" deliberately: it is the same
		// signal plus a speed bonus, so historical Reward/GoalReward stays comparable.
		if (dynamic_cast<GoalSpeedReward*>(reward))          return "GoalReward";
		if (dynamic_cast<AerialDistanceReward*>(reward))     return "AerialDistance";
		if (dynamic_cast<TouchBallToGoalAccelReward*>(reward)) return "TouchBallToGoalAccel";
		if (dynamic_cast<AdvancedTouchReward*>(reward))      return "AdvancedTouch";
		if (dynamic_cast<VelocityBallToGoalRewardV2*>(reward)) return "VelocityBallToGoal";
		if (dynamic_cast<SpeedTowardBallReward*>(reward))    return "SpeedTowardBall";
		if (dynamic_cast<FaceBallReward*>(reward))           return "FaceBall";
		if (dynamic_cast<AirReward*>(reward))                return "InAir";
		if (dynamic_cast<BoostChangeReward*>(reward))        return "BoostChange";
		if (dynamic_cast<BoostPickupReward*>(reward))        return "BoostPickup";
		if (dynamic_cast<BoostHoldReward*>(reward))          return "BoostHold";
		return reward->GetName(); // Fallback (mangled on GCC, but never wrong)
	}

	int PlayersPerTeamForIndex(int index, int numGames) {
		// Low-discrepancy (golden ratio) interleave: overall proportions stay
		// 0.500 / 0.355 / 0.145, but any contiguous index range gets a mode mix —
		// needed because the skill tracker builds its own small EnvSet from
		// indices [0, skillTracker.numArenas) with this same function.
		double f = fmod(index * 0.6180339887498949, 1.0);
		if (f < 0.500)
			return 1;
		else if (f < 0.855)
			return 2;
		else
			return 3;
	}

	EnvCreateResult EnvCreateFunc(int index) {
		RG_ASSERT(g_EnvConfig.numGames > 0);
		int playersPerTeam = PlayersPerTeamForIndex(index, g_EnvConfig.numGames);

		auto arena = Arena::Create(GameMode::SOCCAR);
		for (int i = 0; i < playersPerTeam; i++)
			arena->AddCar(Team::BLUE);
		for (int i = 0; i < playersPerTeam; i++)
			arena->AddCar(Team::ORANGE);

		std::string sizeName = std::to_string(playersPerTeam) + "v" + std::to_string(playersPerTeam);
		auto binPath = g_EnvConfig.replayDir / ("replay_frames_" + sizeName + ".bin");
		auto metaPath = g_EnvConfig.replayDir / ("replay_frames_" + sizeName + ".json");

		EnvCreateResult result = {};
		result.arena = arena;
		if (g_EnvConfig.useAttnObs)
			result.obsBuilder = g_EnvConfig.useAttnObsV4
				? (RLGC::ObsBuilder*)new AttnObsV4()
				: g_EnvConfig.useAttnObsV3
					? (RLGC::ObsBuilder*)new AttnObsV3()
					: (RLGC::ObsBuilder*)new AttnObs();
		else
			result.obsBuilder = new V2Obs(g_EnvConfig.obsMean0, g_EnvConfig.obsStd0);
		result.actionParser = new UnmaskedDefaultAction();
		// REWARD_SPEC_V2: AirPractice comes out of the RandomState share, so
		// airPracticeFraction = 0 reproduces the previous 0.70/0.15/0.15 exactly.
		const float airFrac = RS_CLAMP(g_EnvConfig.airPracticeFraction, 0.f, 0.15f);
		result.stateSetter = new CombinedState({
			{ new ReplayStateSetter(binPath, metaPath), 0.70f },
			{ new KickoffState(),                       0.15f },
			{ new AirPracticeState(),                   airFrac },
			{ new RandomState(true, true, false),       0.15f - airFrac },
		});
		result.terminalConditions = {
			new GoalScoreCondition(),          // Termination
			// Bootstrap phase: 60 s (was 300 s). GigaLearn trains on COMPLETED episodes
			// only; incomplete trajectories persist across iterations with stale behavior
			// logprobs, so a 300 s timeout let episodes span ~40 policy updates. 60 s caps
			// staleness at ~1-2 iterations. Raise again once most episodes goal-terminate.
			new TimeoutCondition(60.f),        // Truncation
			new NoTouchCondition(30.f),        // Truncation
		};
		result.rewards = MakeStageBRewards();

		return result;
	}
}
