#pragma once
#include <RLGymCPP/BasicTypes/Lists.h>
#include "PPO/PPOLearnerConfig.h"
#include "SkillTrackerConfig.h"

#include <functional>

namespace GGL {
	enum class LearnerDeviceType {
		AUTO,
		CPU,
		GPU_CUDA
	};

	// https://github.com/AechPro/rlgym-ppo/blob/main/rlgym_ppo/learner.py
	struct LearnerConfig {
		int numGames = 300;

		int tickSkip = 8;
		int actionDelay = 7;

		bool renderMode = false;
		// If renderMode, this is the scaling of time for the game
		// 1.0 = Run the game at real time
		// 2.0 = Run the game twice as fast as real time
		float renderTimeScale = 1.0f; 

		PPOLearnerConfig ppo = {};

		// Checkpoints are saved here as timestep-numbered subfolders
		//	e.g. a checkpoint at 20,000 steps will save to a subfolder called "20000"
		// Set empty to disable saving
		std::filesystem::path checkpointFolder = "checkpoints"; 

		// Save every timestep
		// Set to zero to just use timestepsPerIteration
		int64_t tsPerSave = 1'000'000;

		// BotEnv patch (Stage-C): called after each checkpoint save with the checkpoint
		// folder (right after the models are written). Used to drop extra metadata files
		// (e.g. arch.json) next to POLICY.lt. Default empty = no-op (Stage B unchanged).
		std::function<void(const std::filesystem::path&)> onCheckpointSaved = {};

		// BotEnv patch (--init-weights): warm-start ONLY the network weights from a
		// checkpoint-format dir (SHARED_HEAD.lt/POLICY.lt/CRITIC_TRUNK.lt/CRITIC.lt,
		// e.g. a Python-side distillation export; torch.jit.save archives with
		// matching parameter names load fine — same mechanism as the guiding-policy
		// teacher). No *_OPTIM.lt / RUNNING_STATS.json are read: optimizers start
		// fresh and totals start at 0. Only applies when checkpointFolder has NO
		// numbered checkpoint (a resumable checkpoint always wins, with a warning).
		std::filesystem::path initWeightsFolder = {};

		int64_t randomSeed = -1; // Set to -1 to use the current time
		int checkpointsToKeep = 8; // Checkpoint storage limit before old checkpoints are deleted, set to -1 to disable
		LearnerDeviceType deviceType = LearnerDeviceType::AUTO; // Auto will use your CUDA GPU if available

		// Standardize the obs values (doesn't seem to help much from my testing)
		bool standardizeObs = false;
		float minObsSTD = 1 / 10.f;
		float maxObsMeanRange = 3;
		int maxObsSamples = 100;

		// Standardize the returns to help the critic (don't disable this unless you know what you're doing)
		bool standardizeReturns = true;
		int maxReturnSamples = 150;

		// Will automatically add the rewards to metrics
		bool addRewardsToMetrics = true;
		int maxRewardSamples = 50; // Maximum reward samples per step for reward metrics
		int rewardSampleRandInterval = 8; // Randomized interval range between sampling rewards (per step)

		// Send metrics to the python metrics receiver
		// The receiver can then log them to wandb or whatever
		bool sendMetrics = true;
		std::string metricsProjectName = "gigalearncpp"; // Project name for the python metrics receiver
		std::string metricsGroupName = "unnamed-runs"; // Group name for the python metrics receiver
		std::string metricsRunName = "gigalearncpp-run"; // Run name for the python metrics receiver

		bool savePolicyVersions = false;
		int64_t tsPerVersion = 25'000'000;
		int maxOldVersions = 32;

		bool trainAgainstOldVersions = false;
		float trainAgainstOldChance = 0.15f; // Chance (from 0 - 1) that an iteration will train against an old version

		// BotEnv patch: per-arena frozen-opponent pool (opponent-pool self-play).
		// A fixed ~fraction of arenas assign one team (alternating ORANGE/BLUE by
		// pool-arena parity) to a frozen past policy, resampled each iteration
		// uniformly from the newest poolSize checkpoint dirs in checkpointsDir.
		// Frozen players' experience never enters training. When fraction > 0 this
		// supersedes trainAgainstOldVersions (the two would conflict).
		struct {
			float fraction = 0; // Fraction of arenas that play vs the pool; 0 = disabled
			int poolSize = 8; // Sample uniformly over the newest N past checkpoints
			std::filesystem::path checkpointsDir = {}; // Dir with <timesteps>/POLICY.lt; empty = checkpointFolder
			int rescanInterval = 100; // Re-list the checkpoint dir every N iterations
			// Each iteration, pool arenas sample from a random subset of at most this many
			// distinct pool versions. Each distinct version costs one extra (small) GPU
			// forward per env step, so this caps frozen inference overhead; diversity
			// across iterations is unaffected (the subset is redrawn every iteration).
			int maxVersionsPerIter = 3;
		} opponentPool = {};

		SkillTrackerConfig skillTracker = {};
	};
}