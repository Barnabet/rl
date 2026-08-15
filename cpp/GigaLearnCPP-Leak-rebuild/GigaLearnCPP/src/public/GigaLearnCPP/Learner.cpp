#include "Learner.h"

#include <GigaLearnCPP/PPO/PPOLearner.h>
#include <GigaLearnCPP/PPO/ExperienceBuffer.h>

#include <torch/cuda.h>
#include <nlohmann/json.hpp>
#include <pybind11/embed.h>

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDACachingAllocator.h>
#endif
#include <private/GigaLearnCPP/PPO/ExperienceBuffer.h>
#include <private/GigaLearnCPP/PPO/GAE.h>
#include <private/GigaLearnCPP/PolicyVersionManager.h>
#include <private/GigaLearnCPP/OpponentPool.h>

#include "Util/KeyPressDetector.h"
#include <private/GigaLearnCPP/Util/WelfordStat.h>
#include "Util/AvgTracker.h"

using namespace RLGC;

GGL::Learner::Learner(EnvCreateFn envCreateFn, LearnerConfig config, StepCallbackFn stepCallback) :
	envCreateFn(envCreateFn), config(config), stepCallback(stepCallback)
{
	pybind11::initialize_interpreter();

#ifndef NDEBUG
	RG_LOG("===========================");
	RG_LOG("WARNING: GigaLearn runs extremely slowly in debug, and there are often bizzare issues with debug-mode torch.");
	RG_LOG("It is recommended that you compile in release mode without optimization for debugging.");
	RG_SLEEP(1000);
#endif

	if (config.tsPerSave == 0)
		config.tsPerSave = config.ppo.tsPerItr;

	RG_LOG("Learner::Learner():");

	if (config.randomSeed == -1)
		config.randomSeed = RS_CUR_MS();

	RG_LOG("\tCheckpoint Save/Load Dir: " << config.checkpointFolder);

	torch::manual_seed(config.randomSeed);

	at::Device device = at::Device(at::kCPU);
	if (
		config.deviceType == LearnerDeviceType::GPU_CUDA || 
		(config.deviceType == LearnerDeviceType::AUTO && torch::cuda::is_available())
		) {
		RG_LOG("\tUsing CUDA GPU device...");

		// Test out moving a tensor to GPU and back to make sure the device is working
		torch::Tensor t;
		bool deviceTestFailed = false;
		try {
			t = torch::tensor(0);
			t = t.to(at::Device(at::kCUDA));
			t = t.cpu();
		} catch (...) {
			deviceTestFailed = true;
		}

		if (!torch::cuda::is_available() || deviceTestFailed)
			RG_ERR_CLOSE(
				"Learner::Learner(): Can't use CUDA GPU because " <<
				(torch::cuda::is_available() ? "libtorch cannot access the GPU" : "CUDA is not available to libtorch") << ".\n" <<
				"Make sure your libtorch comes with CUDA support, and that CUDA is installed properly."
			)
		device = at::Device(at::kCUDA);
	} else {
		RG_LOG("\tUsing CPU device...");
		device = at::Device(at::kCPU);
	}

	if (RocketSim::GetStage() != RocketSimStage::INITIALIZED) {
		RG_LOG("\tInitializing RocketSim...");
		RocketSim::Init("collision_meshes", true);
	}

	{
		RG_LOG("\tCreating envs...");
		EnvSetConfig envSetConfig = {};
		envSetConfig.envCreateFn = envCreateFn;
		envSetConfig.numArenas = config.renderMode ? 1 : config.numGames;
		envSetConfig.tickSkip = config.tickSkip;
		envSetConfig.actionDelay = config.actionDelay;
		envSetConfig.saveRewards = config.addRewardsToMetrics;
		envSet = new RLGC::EnvSet(envSetConfig);
		obsSize = envSet->state.obs.size[1];
		numActions = envSet->actionParsers[0]->GetActionAmount();
	}

	{
		if (config.standardizeReturns) {
			this->returnStat = new WelfordStat();
		} else {
			this->returnStat = NULL;
		}

		if (config.standardizeObs) {
			this->obsStat = new BatchedWelfordStat(obsSize);
		} else {
			this->obsStat = NULL;
		}
	}

	try {
		RG_LOG("\tMaking PPO learner...");
		ppo = new PPOLearner(obsSize, numActions, config.ppo, device);
	} catch (std::exception& e) {
		RG_ERR_CLOSE("Failed to create PPO learner: " << e.what());
	}

	if (config.renderMode) {
		renderSender = new RenderSender(config.renderTimeScale);
	} else {
		renderSender = NULL;
	}

	if (config.skillTracker.enabled || config.trainAgainstOldVersions)
		config.savePolicyVersions = true;

	if (config.savePolicyVersions && !config.renderMode) {
		if (config.checkpointFolder.empty())
			RG_ERR_CLOSE("Cannot save/load old policy versions with no checkpoint save folder");
		versionMgr = new PolicyVersionManager(
			config.checkpointFolder / "policy_versions", config.maxOldVersions, config.tsPerVersion,
			config.skillTracker, envSet->config
		);
	} else {
		versionMgr = NULL;
	}

	if (!config.checkpointFolder.empty())
		Load();

	if (config.savePolicyVersions && !config.renderMode) {
		if (config.checkpointFolder.empty())
			RG_ERR_CLOSE("Cannot save/load old policy versions with no checkpoint save folder");
		auto models = ppo->GetPolicyModels();
		versionMgr->LoadVersions(models, totalTimesteps);
	}

	// BotEnv patch: per-arena frozen-opponent pool (loads frozen past policies from
	// numbered checkpoint dirs; see LearnerConfig::opponentPool)
	if (config.opponentPool.fraction > 0 && !config.renderMode) {
		RG_ASSERT(config.opponentPool.fraction <= 1 && config.opponentPool.poolSize > 0 && config.opponentPool.rescanInterval > 0);
		auto poolDir = config.opponentPool.checkpointsDir.empty() ? config.checkpointFolder : config.opponentPool.checkpointsDir;
		if (poolDir.empty())
			RG_ERR_CLOSE("Cannot use the opponent pool with no checkpoint folder");
		if (config.trainAgainstOldVersions)
			RG_ERR_CLOSE("opponentPool.fraction > 0 and trainAgainstOldVersions are mutually exclusive (both would fight over team assignment)");
		oppPool = new OpponentPool(poolDir, config.opponentPool.poolSize);
		oppPool->Rescan(ppo->GetPolicyModels(), totalTimesteps);
		RG_LOG("OpponentPool: fraction=" << config.opponentPool.fraction << ", poolSize=" << config.opponentPool.poolSize <<
			", dir=" << poolDir << ", rescanInterval=" << config.opponentPool.rescanInterval <<
			", loaded=" << oppPool->entries.size());
	} else {
		oppPool = NULL;
	}

	if (config.sendMetrics && !config.renderMode) {
		if (!runID.empty())
			RG_LOG("\tRun ID: " << runID);
		metricSender = new MetricSender(config.metricsProjectName, config.metricsGroupName, config.metricsRunName, runID);
	} else {
		metricSender = NULL;
	}

	RG_LOG(RG_DIVIDER);
}

void GGL::Learner::SaveStats(std::filesystem::path path) {
	using namespace nlohmann;

	constexpr const char* ERROR_PREFIX = "Learner::SaveStats(): ";

	std::ofstream fOut(path);
	if (!fOut.good())
		RG_ERR_CLOSE(ERROR_PREFIX << "Can't open file at " << path);

	json j = {};
	j["total_timesteps"] = totalTimesteps;
	j["total_iterations"] = totalIterations;

	if (config.sendMetrics)
		j["run_id"] = metricSender->curRunID;

	if (returnStat)
		j["return_stat"] = returnStat->ToJSON();
	if (obsStat)
		j["obs_stat"] = obsStat->ToJSON();

	if (versionMgr)
		versionMgr->AddRunningStatsToJSON(j);

	std::string jStr = j.dump(4);
	fOut << jStr;
}

void GGL::Learner::LoadStats(std::filesystem::path path) {
	// TODO: Repetitive code, merge repeated code into one function called from both SaveStats() and LoadStats()

	using namespace nlohmann;
	constexpr const char* ERROR_PREFIX = "Learner::LoadStats(): ";

	std::ifstream fIn(path);
	if (!fIn.good())
		RG_ERR_CLOSE(ERROR_PREFIX << "Can't open file at " << path);

	json j = json::parse(fIn);
	totalTimesteps = j["total_timesteps"];
	totalIterations = j["total_iterations"];

	if (j.contains("run_id"))
		runID = j["run_id"];

	if (returnStat)
		returnStat->ReadFromJSON(j["return_stat"]);
	if (obsStat)
		obsStat->ReadFromJSON(j["obs_stat"]);

	if (versionMgr)
		versionMgr->LoadRunningStatsFromJSON(j);
}

// Different than RLGym-PPO to show that they are not compatible
constexpr const char* STATS_FILE_NAME = "RUNNING_STATS.json";

void GGL::Learner::Save() {
	if (config.checkpointFolder.empty())
		RG_ERR_CLOSE("Learner::Save(): Cannot save because config.checkpointSaveFolder is not set");

	std::filesystem::path saveFolder = config.checkpointFolder / std::to_string(totalTimesteps);
	std::filesystem::create_directories(saveFolder);

	RG_LOG("Saving to folder " << saveFolder << "...");
	SaveStats(saveFolder / STATS_FILE_NAME);
	ppo->SaveTo(saveFolder);

	// BotEnv patch (Stage-C): drop extra metadata (e.g. arch.json) next to POLICY.lt
	if (config.onCheckpointSaved)
		config.onCheckpointSaved(saveFolder);

	// Remove old checkpoints
	if (config.checkpointsToKeep != -1) {
		std::set<int64_t> allSavedTimesteps = Utils::FindNumberedDirs(config.checkpointFolder);
		while (allSavedTimesteps.size() > config.checkpointsToKeep) {
			int64_t lowestCheckpointTS = INT64_MAX;
			for (int64_t savedTimesteps : allSavedTimesteps)
				lowestCheckpointTS = RS_MIN(lowestCheckpointTS, savedTimesteps);

			std::filesystem::path removePath = config.checkpointFolder / std::to_string(lowestCheckpointTS);
			try {
				std::filesystem::remove_all(removePath);
			} catch (std::exception& e) {
				RG_ERR_CLOSE("Failed to remove old checkpoint from " << removePath << ", exception: " << e.what());
			}
			allSavedTimesteps.erase(lowestCheckpointTS);
		}
	}

	if (versionMgr)
		versionMgr->SaveVersions();

	RG_LOG(" > Done.");
}

void GGL::Learner::Load() {
	if (config.checkpointFolder.empty())
		RG_ERR_CLOSE("Learner::Load(): Cannot load because config.checkpointLoadFolder is not set");

	RG_LOG("Loading most recent checkpoint in " << config.checkpointFolder << "...");

	int64_t highest = -1;
	std::set<int64_t> allSavedTimesteps = Utils::FindNumberedDirs(config.checkpointFolder);
	for (int64_t timesteps : allSavedTimesteps)
		highest = RS_MAX(timesteps, highest);

	if (highest != -1) {
		std::filesystem::path loadFolder = config.checkpointFolder / std::to_string(highest);
		if (!config.initWeightsFolder.empty())
			RG_LOG("WARNING: --init-weights " << config.initWeightsFolder
				<< " IGNORED: resumable checkpoint " << loadFolder << " takes precedence");
		RG_LOG(" > Loading checkpoint " << loadFolder << "...");
		LoadStats(loadFolder / STATS_FILE_NAME);
		ppo->LoadFrom(loadFolder);
		RG_LOG(" > Done.");
	} else if (!config.initWeightsFolder.empty()) {
		// BotEnv patch: weights-only warm start (fresh optimizers, totals at 0)
		RG_LOG(" > No checkpoints found; initializing WEIGHTS ONLY from "
			<< config.initWeightsFolder << " (fresh optimizers, timestep 0)...");
		ppo->InitWeightsFrom(config.initWeightsFolder);
		RG_LOG(" > Done.");
	} else {
		RG_LOG(" > No checkpoints found, starting new model.")
	}
}

void GGL::Learner::StartQuitKeyThread(bool& quitPressed, std::thread& outThread) {
	quitPressed = false;

	RG_LOG("Press 'Q' to save and quit!");
	outThread = std::thread(
		[&] {
			while (true) {
				char c = toupper(KeyPressDetector::GetPressedChar());
				if (c == 'Q') {
					RG_LOG("Save queued, will save and exit next iteration.");
					quitPressed = true;
				}
			}
		}
	);

	outThread.detach();
}
void GGL::Learner::StartTransferLearn(const TransferLearnConfig& tlConfig) {

	RG_LOG("Starting transfer learning...");

	// TODO: Lots of manual obs builder stuff going on which is quite volatile
	//	Although I can't really think another way to do this

	std::vector<ObsBuilder*> oldObsBuilders = {};
	for (int i = 0; i < envSet->arenas.size(); i++)
		oldObsBuilders.push_back(tlConfig.makeOldObsFn());

	// Reset all obs builders initially
	for (int i = 0; i < envSet->arenas.size(); i++)
		oldObsBuilders[i]->Reset(envSet->state.gameStates[0]);

	std::vector<ActionParser*> oldActionParsers = {};
	for (int i = 0; i < envSet->arenas.size(); i++)
		oldActionParsers.push_back(tlConfig.makeOldActFn());

	int oldNumActions = oldActionParsers[0]->GetActionAmount();

	if (oldNumActions != numActions) {
		if (!tlConfig.mapActsFn) {
			RG_ERR_CLOSE(
				"StartTransferLearn: Old and new action parsers have a different number of actions, but tlConfig.mapActsFn is NULL.\n" <<
				"You must implement this function to translate the action indices."
			);
		};
	}

	// Determine old obs size
	int oldObsSize;
	{
		GameState testState = envSet->state.gameStates[0];
		oldObsSize = oldObsBuilders[0]->BuildObs(testState.players[0], testState).size();
	}

	ModelSet oldModels = {};
	{
		RG_NO_GRAD;
		PPOLearner::MakeModels(false, oldObsSize, oldNumActions, tlConfig.oldSharedHeadConfig, tlConfig.oldPolicyConfig, {}, ppo->device, oldModels);

		oldModels.Load(tlConfig.oldModelsPath, false, false);
	}

	try {
		bool saveQueued;
		std::thread keyPressThread;
		StartQuitKeyThread(saveQueued, keyPressThread);

		while (true) {
			Report report = {};

			// Collect obs
			std::vector<float> allNewObs = {};
			std::vector<float> allOldObs = {};
			std::vector<uint8_t> allNewActionMasks = {};
			std::vector<uint8_t> allOldActionMasks = {};
			std::vector<int> allActionMaps = {};
			int stepsCollected;
			{
				RG_NO_GRAD;
				for (stepsCollected = 0; stepsCollected < tlConfig.batchSize; stepsCollected += envSet->state.numPlayers) {
					
					auto terminals = envSet->state.terminals; // Backup
					envSet->Reset();
					for (int i = 0; i < envSet->arenas.size(); i++) // Manually reset old obs builders
						if (terminals[i])
							oldObsBuilders[i]->Reset(envSet->state.gameStates[i]);

					torch::Tensor tActions, tLogProbs;
					torch::Tensor tStates = DIMLIST2_TO_TENSOR<float>(envSet->state.obs);
					torch::Tensor tActionMasks = DIMLIST2_TO_TENSOR<uint8_t>(envSet->state.actionMasks);

					envSet->StepFirstHalf(true);

					allNewObs += envSet->state.obs.data;
					allNewActionMasks += envSet->state.actionMasks.data;

					// Run all old obs and old action parser on each player
					// TODO: Could be multithreaded
					for (int arenaIdx = 0; arenaIdx < envSet->arenas.size(); arenaIdx++) {
						auto& gs = envSet->state.gameStates[arenaIdx];
						for (auto& player : gs.players) {
							allOldObs += oldObsBuilders[arenaIdx]->BuildObs(player, gs);
							allOldActionMasks += oldActionParsers[arenaIdx]->GetActionMask(player, gs);

							if (tlConfig.mapActsFn) {
								auto curMap = tlConfig.mapActsFn(player, gs);
								if (curMap.size() != numActions)
									RG_ERR_CLOSE("StartTransferLearn: Your action map must have the same size as the new action parser's actions");
								allActionMaps += curMap;
							}
						}
					}

					ppo->InferActions(
						tStates.to(ppo->device, true), tActionMasks.to(ppo->device, true), 
						&tActions, &tLogProbs
					);

					auto curActions = TENSOR_TO_VEC<int>(tActions);

					envSet->Sync();
					envSet->StepSecondHalf(curActions, false);

					if (stepCallback)
						stepCallback(this, envSet->state.gameStates, report);
				}
			}

			uint64_t prevTimesteps = totalTimesteps;
			totalTimesteps += stepsCollected;
			report["Total Timesteps"] = totalTimesteps;
			report["Collected Timesteps"] = stepsCollected;
			totalIterations++;
			report["Total Iterations"] = totalIterations;

			// Make tensors
			torch::Tensor tNewObs = torch::tensor(allNewObs).reshape({ -1, obsSize }).to(ppo->device);
			torch::Tensor tOldObs = torch::tensor(allOldObs).reshape({ -1, oldObsSize }).to(ppo->device);
			torch::Tensor tNewActionMasks = torch::tensor(allNewActionMasks).reshape({ -1, numActions }).to(ppo->device);
			torch::Tensor tOldActionMasks = torch::tensor(allOldActionMasks).reshape({ -1, oldNumActions }).to(ppo->device);

			torch::Tensor tActionMaps = {};
			if (!allActionMaps.empty())
				tActionMaps = torch::tensor(allActionMaps).reshape({ -1, numActions }).to(ppo->device);

			// Transfer learn
			ppo->TransferLearn(oldModels, tNewObs, tOldObs, tNewActionMasks, tOldActionMasks, tActionMaps, report, tlConfig);

			if (versionMgr)
				versionMgr->OnIteration(ppo, report, totalTimesteps, prevTimesteps);

			if (saveQueued) {
				if (!config.checkpointFolder.empty())
					Save();
				exit(0);
			}

			if (!config.checkpointFolder.empty()) {
				if (totalTimesteps / config.tsPerSave > prevTimesteps / config.tsPerSave) {
					// Auto-save
					Save();
				}
			}

			report.Finish();

			if (metricSender)
				metricSender->Send(report);

			report.Display(
				{
					"Transfer Learn Accuracy",
					"Transfer Learn Loss",
					"",
					"Policy Entropy",
					"Old Policy Entropy",
					"Policy Update Magnitude",
					"",
					"Collected Timesteps",
					"Total Timesteps",
					"Total Iterations"
				}
			);
		}

	} catch (std::exception& e) {
		RG_ERR_CLOSE("Exception thrown during transfer learn loop: " << e.what());
	}
}

void GGL::Learner::Start() {

	bool render = config.renderMode;

	RG_LOG("Learner::Start():");
	RG_LOG("\tObs size: " << obsSize);
	RG_LOG("\tAction amount: " << numActions);

	if (render)
		RG_LOG("\t(Render mode enabled)");

	try {
		bool saveQueued;
		std::thread keyPressThread;
		StartQuitKeyThread(saveQueued, keyPressThread);

		ExperienceBuffer experience = ExperienceBuffer(config.randomSeed, torch::kCPU);

		int numPlayers = envSet->state.numPlayers;

		struct Trajectory {
			FList states, nextStates, rewards, logProbs;
			std::vector<uint8_t> actionMasks;
			std::vector<int8_t> terminals;
			std::vector<int32_t> actions;

			void Clear() {
				*this = Trajectory();
			}

			void Append(const Trajectory& other) {
				states += other.states;
				nextStates += other.nextStates;
				rewards += other.rewards;
				logProbs += other.logProbs;
				actionMasks += other.actionMasks;
				terminals += other.terminals;
				actions += other.actions;
			}

			size_t Length() const {
				return actions.size();
			}
		};

		auto trajectories = std::vector<Trajectory>(numPlayers, Trajectory{});
		int maxEpisodeLength = (int)(config.ppo.maxEpisodeDuration * (120.f / config.tickSkip));

		while (true) {
			Report report = {};

			bool isFirstIteration = (totalTimesteps == 0);

			// BotEnv patch: generalized frozen-opponent groups. Each group is a frozen
			// ModelSet controlling a set of flat player indices for this whole iteration.
			// Frozen players are excluded from newPlayerIndices, so their experience is
			// NEVER collected into trajectories (and thus never trains). Two sources:
			//  1. Per-arena opponent pool (config.opponentPool) — a FIXED set of arenas
			//     (deterministic by arena index, so frozen seats never accumulate partial
			//     trajectories across iterations) plays vs per-arena-sampled frozen
			//     checkpoints, resampled each iteration.
			//  2. The leak's original trainAgainstOldVersions — one random past version
			//     plays one whole team in all arenas for ~trainAgainstOldChance of
			//     iterations. Mutually exclusive with the pool (constructor enforces).
			struct FrozenGroup {
				ModelSet* models;
				std::vector<int> playerIndices = {};
				torch::Tensor tPlayerIndices;
			};
			std::vector<FrozenGroup> frozenGroups = {};
			std::vector<int> newPlayerIndices = {};
			torch::Tensor tNewPlayerIndices;

			for (int i = 0; i < numPlayers; i++)
				newPlayerIndices.push_back(i);

			if (oppPool && !render) {
				// Rescan ONLY here, at the iteration boundary, on this (the only) thread:
				// group ModelSet pointers built below stay valid for the whole iteration,
				// and every step's final .cpu() sync guarantees no in-flight kernel still
				// references weights when a later rescan frees them.
				if (totalIterations % config.opponentPool.rescanInterval == 0)
					oppPool->Rescan(ppo->GetPolicyModels(), totalTimesteps);

				int numPoolArenas = 0;
				if (!oppPool->entries.empty()) {
					newPlayerIndices.clear();
					double opponentAgeSum = 0;

					// Active subset for this iteration: at most maxVersionsPerIter distinct
					// versions (each distinct version = one extra GPU forward per env step).
					// Redrawn every iteration, so the full pool is still covered over time.
					int numEntries = (int)oppPool->entries.size();
					int numActive = RS_CLAMP(config.opponentPool.maxVersionsPerIter, 1, numEntries);
					std::vector<int> activeEntryIdxs = {};
					for (int i = 0; i < numEntries; i++)
						activeEntryIdxs.push_back(i);
					for (int i = 0; i < numActive; i++)
						std::swap(activeEntryIdxs[i], activeEntryIdxs[RocketSim::Math::RandInt(i, numEntries)]);
					activeEntryIdxs.resize(numActive);

					int numArenas = (int)envSet->arenas.size();
					for (int arenaIdx = 0; arenaIdx < numArenas; arenaIdx++) {
						auto& state = envSet->state.gameStates[arenaIdx];
						int startIdx = envSet->state.arenaPlayerStartIdx[arenaIdx];

						// Deterministic, evenly-spread arena assignment (exactly
						// floor(numArenas*fraction) +- 1 arenas, stable across iterations)
						double f = config.opponentPool.fraction;
						bool isPoolArena = (int64_t)((arenaIdx + 1) * f) > (int64_t)(arenaIdx * f);
						if (!isPoolArena) {
							for (int j = 0; j < (int)state.players.size(); j++)
								newPlayerIndices.push_back(startIdx + j);
							continue;
						}

						// Alternate the frozen team by pool-arena parity for symmetry
						Team frozenTeam = (numPoolArenas % 2 == 0) ? Team::ORANGE : Team::BLUE;
						numPoolArenas++;

						// Sample this arena's frozen opponent (uniform over the active subset)
						int entryIdx = activeEntryIdxs[RocketSim::Math::RandInt(0, numActive)];
						auto& entry = oppPool->entries[entryIdx];
						opponentAgeSum += (double)(int64_t)(totalTimesteps - entry.timesteps);

						int groupIdx = -1;
						for (int g = 0; g < (int)frozenGroups.size(); g++)
							if (frozenGroups[g].models == &entry.models)
								groupIdx = g;
						if (groupIdx == -1) {
							frozenGroups.push_back({ &entry.models });
							groupIdx = (int)frozenGroups.size() - 1;
						}

						for (int j = 0; j < (int)state.players.size(); j++) {
							if (state.players[j].team == frozenTeam) {
								frozenGroups[groupIdx].playerIndices.push_back(startIdx + j);
							} else {
								newPlayerIndices.push_back(startIdx + j);
							}
						}
					}

					report["OpponentPool/AvgOpponentAge"] = opponentAgeSum / RS_MAX(numPoolArenas, 1);
				}
				report["OpponentPool/Fraction"] = numPoolArenas / (double)envSet->arenas.size();
			} else if (config.trainAgainstOldVersions) {
				RG_ASSERT(config.trainAgainstOldChance >= 0 && config.trainAgainstOldChance <= 1);
				bool shouldTrainAgainstOld =
					(RocketSim::Math::RandFloat() < config.trainAgainstOldChance)
					&& !versionMgr->versions.empty()
					&& !render;

				if (shouldTrainAgainstOld) {
					// Set up training against old versions

					int oldVersionIdx = RocketSim::Math::RandInt(0, versionMgr->versions.size());
					GGL::PolicyVersion* oldVersion = &versionMgr->versions[oldVersionIdx];

					Team oldVersionTeam = Team(RocketSim::Math::RandInt(0, 2));

					newPlayerIndices.clear();
					frozenGroups.push_back({ &oldVersion->models });
					auto& oldGroup = frozenGroups.back();
					int i = 0;
					for (auto& state : envSet->state.gameStates) {
						for (auto& player : state.players) {
							if (player.team == oldVersionTeam) {
								oldGroup.playerIndices.push_back(i);
							} else {
								newPlayerIndices.push_back(i);
							}
							i++;
						}
					}
				}
			}

			if (!frozenGroups.empty()) {
				// Index tensors live on the inference device: all per-step gather/scatter
				// in the frozen path is GPU-side, with a single H2D upload and a single
				// D2H sync per step (per-group transfers were a ~20x inference slowdown)
				tNewPlayerIndices = torch::tensor(newPlayerIndices).to(torch::kLong).to(ppo->device);
				for (auto& group : frozenGroups)
					group.tPlayerIndices = torch::tensor(group.playerIndices).to(torch::kLong).to(ppo->device);
			}

			int numRealPlayers = (int)newPlayerIndices.size();

			int stepsCollected = 0;
			{ // Generate experience

				// Only contains complete episodes
				auto combinedTraj = Trajectory();

				Timer collectionTimer = {};
				{ // Collect timesteps
					RG_NO_GRAD;

					float inferTime = 0;
					float envStepTime = 0;

					for (int step = 0; combinedTraj.Length() < config.ppo.tsPerItr || render; step++, stepsCollected += numRealPlayers) {
						Timer stepTimer = {};
						envSet->Reset();
						envStepTime += stepTimer.Elapsed();

						for (float f : envSet->state.obs.data)
							if (isnan(f) || isinf(f))
								RG_ERR_CLOSE("Obs builder produced a NaN/inf value");

						if (!render && obsStat) {
							// TODO: This samples from old versions too
							int numSamples = RS_MAX(envSet->state.numPlayers, config.maxObsSamples);
							for (int i = 0; i < numSamples; i++) {
								int idx = Math::RandInt(0, envSet->state.numPlayers);
								obsStat->IncrementRow(&envSet->state.obs.At(idx, 0));
							}

							std::vector<double> mean = obsStat->GetMean();
							std::vector<double> std = obsStat->GetSTD();
							for (double& f : mean)
								f = RS_CLAMP(f, -config.maxObsMeanRange, config.maxObsMeanRange);
							for (double& f : std)
								f = RS_MAX(f, config.minObsSTD);
							for (int i = 0; i < envSet->state.numPlayers; i++) {
								for (int j = 0; j < obsSize; j++) {
									float& obsVal = envSet->state.obs.At(i, j);
									obsVal = (obsVal - mean[j]) / std[j];
								}
							}
						}

						torch::Tensor tActions, tLogProbs;
						torch::Tensor tStates = DIMLIST2_TO_TENSOR<float>(envSet->state.obs);
						torch::Tensor tActionMasks = DIMLIST2_TO_TENSOR<uint8_t>(envSet->state.actionMasks);

						if (!render) {
							for (int newPlayerIdx : newPlayerIndices) {
								trajectories[newPlayerIdx].states += envSet->state.obs.GetRow(newPlayerIdx);
								trajectories[newPlayerIdx].actionMasks += envSet->state.actionMasks.GetRow(newPlayerIdx);
							}
						}

						envSet->StepFirstHalf(true);

						Timer inferTimer = {};

						if (!frozenGroups.empty()) {
							// One H2D upload for everyone (same as the mirror path); all
							// gathers/scatters below are GPU-side; the only D2H sync is the
							// single tdAllActions.cpu() at the end. (Naive per-group
							// CPU-gather + upload + .cpu() was a ~20x inference slowdown.)
							torch::Tensor tdStates = tStates.to(ppo->device, true);
							torch::Tensor tdActionMasks = tActionMasks.to(ppo->device, true);

							torch::Tensor tNewActions;
							ppo->InferActions(
								tdStates.index_select(0, tNewPlayerIndices),
								tdActionMasks.index_select(0, tNewPlayerIndices),
								&tNewActions, &tLogProbs);

							// Sentinel fill (-1): every row MUST be overwritten by exactly one
							// of the index_copy_ calls below; the post-sync check catches any
							// unwritten row before it can reach the env as a garbage action.
							torch::Tensor tdAllActions = torch::full({ numPlayers }, -1, tNewActions.options());
							tdAllActions.index_copy_(0, tNewPlayerIndices, tNewActions);

							// Frozen policies: sampled actions, no logprobs, no gradients
							// (RG_NO_GRAD scope), batched per distinct frozen model
							for (auto& group : frozenGroups) {
								torch::Tensor tGroupActions;
								ppo->InferActions(
									tdStates.index_select(0, group.tPlayerIndices),
									tdActionMasks.index_select(0, group.tPlayerIndices),
									&tGroupActions, NULL, group.models);
								tdAllActions.index_copy_(0, group.tPlayerIndices, tGroupActions);
							}

							tActions = tdAllActions.cpu();

							// BotEnv patch: assert-all-written (cheap: tActions is already on
							// CPU, no extra GPU sync). A -1 here means the live/frozen player
							// partition failed to cover some player index.
							if (tActions.min().item<int64_t>() < 0)
								RG_ERR_CLOSE("Frozen-opponent action routing left unwritten player rows (sentinel -1 present)");
						} else {
							torch::Tensor tdStates = tStates.to(ppo->device, true);
							torch::Tensor tdActionMasks = tActionMasks.to(ppo->device, true);
							ppo->InferActions(tdStates, tdActionMasks, &tActions, &tLogProbs);
							tActions = tActions.cpu();
						}
						inferTime += inferTimer.Elapsed();

						auto curActions = TENSOR_TO_VEC<int>(tActions);
						FList newLogProbs;
						if (tLogProbs.defined() && !render)
							newLogProbs = TENSOR_TO_VEC<float>(tLogProbs);	

						stepTimer.Reset();
						envSet->Sync(); // Make sure the first half is done
						envSet->StepSecondHalf(curActions, false);
						envStepTime += stepTimer.Elapsed();

						if (stepCallback)
							stepCallback(this, envSet->state.gameStates, report);

						if (render) {
							renderSender->Send(envSet->state.gameStates[0]);
							continue;
						}

						// Calc average rewards
						if (config.addRewardsToMetrics && (Math::RandInt(0, config.rewardSampleRandInterval) == 0)) {
							int numSamples = RS_MIN(envSet->arenas.size(), config.maxRewardSamples);
							std::unordered_map<std::string, AvgTracker> avgRewards = {};
							for (int i = 0; i < numSamples; i++) {
								int arenaIdx = Math::RandInt(0, envSet->arenas.size());
								auto& prevRewards = envSet->state.lastRewards[i];

								for (int j = 0; j < envSet->rewards[arenaIdx].size(); j++) {
									std::string rewardName = envSet->rewards[arenaIdx][j].reward->GetName();
									avgRewards[rewardName] += prevRewards[j];
								}
							}

							for (auto& pair : avgRewards)
								report.AddAvg("Rewards/" + pair.first, pair.second.Get());
						}

						// Now that we've inferred and stepped the env, we can add that stuff to the trajectories
						int i = 0;
						for (int newPlayerIdx : newPlayerIndices) {
							trajectories[newPlayerIdx].actions.push_back(curActions[newPlayerIdx]);
							trajectories[newPlayerIdx].rewards += envSet->state.rewards[newPlayerIdx];
							trajectories[newPlayerIdx].logProbs += newLogProbs[i];
							i++;
						}

						auto curTerminals = std::vector<uint8_t>(numPlayers, 0);
						for (int idx = 0; idx < envSet->arenas.size(); idx++) {
							uint8_t terminalType = envSet->state.terminals[idx];
							if (!terminalType)
								continue;

							auto playerStartIdx = envSet->state.arenaPlayerStartIdx[idx];
							int playersInArena = envSet->state.gameStates[idx].players.size();
							for (int i = 0; i < playersInArena; i++)
								curTerminals[playerStartIdx + i] = terminalType;
						}

						for (int newPlayerIdx : newPlayerIndices) {
							int8_t terminalType = curTerminals[newPlayerIdx];
							auto& traj = trajectories[newPlayerIdx];

							if (!terminalType && traj.Length() >= maxEpisodeLength) {
								// Episode is too long, truncate it here
								// This won't actually reset the env, but rather will just add it to experience buffer as truncated
								terminalType = RLGC::TerminalType::TRUNCATED;
							}

							traj.terminals.push_back(terminalType);
							if (terminalType) {

								if (terminalType == RLGC::TerminalType::TRUNCATED) {
									// Truncation requires an additional next state for the critic
									traj.nextStates += envSet->state.obs.GetRow(newPlayerIdx);
								}

								combinedTraj.Append(traj);
								traj.Clear();
							}
						}
					}

					report["Inference Time"] = inferTime;
					report["Env Step Time"] = envStepTime;
				}
				float collectionTime = collectionTimer.Elapsed();

				Timer consumptionTimer = {};
				{ // Process timesteps
					RG_NO_GRAD;

					// Make and transpose tensors
					torch::Tensor tStates = torch::tensor(combinedTraj.states).reshape({ -1, obsSize });
					torch::Tensor tActionMasks = torch::tensor(combinedTraj.actionMasks).reshape({ -1, numActions });
					torch::Tensor tActions = torch::tensor(combinedTraj.actions);
					torch::Tensor tLogProbs = torch::tensor(combinedTraj.logProbs);

					// Numerics audit 2026-08-14: rollout logprobs were computed by the
					// fp16 inference cache; replace them with the training-dtype
					// forward's values so epoch-0 PPO ratios are exactly 1 (see
					// PPOLearner::RecomputeLogProbs). New samples only — buffered
					// iterations keep their own collection-time recompute.
					if (ppo->config.useHalfPrecision || ppo->config.bf16Learn)
						tLogProbs = ppo->RecomputeLogProbs(tStates, tActions, tActionMasks);
					torch::Tensor tRewards = torch::tensor(combinedTraj.rewards);
					torch::Tensor tTerminals = torch::tensor(combinedTraj.terminals);

					// States we truncated at (there could be none)
					torch::Tensor tNextTruncStates;
					if (!combinedTraj.nextStates.empty())
						tNextTruncStates = torch::tensor(combinedTraj.nextStates).reshape({ -1, obsSize });

					report["Average Step Reward"] = tRewards.mean().item<float>();
					report["Collected Timesteps"] = stepsCollected;
					
					torch::Tensor tValPreds;
					torch::Tensor tTruncValPreds;

					if (ppo->device.is_cpu()) {
						// Predict values all at once
						tValPreds = ppo->InferCritic(tStates.to(ppo->device, true, true)).cpu();
						if (tNextTruncStates.defined())
							tTruncValPreds = ppo->InferCritic(tNextTruncStates.to(ppo->device, true, true)).cpu();
					} else {
						// Predict values using minibatching
						tValPreds = torch::zeros({ (int64_t)combinedTraj.Length() });
						for (int i = 0; i < combinedTraj.Length(); i += ppo->config.miniBatchSize) {
							int start = i;
							int end = RS_MIN(i + ppo->config.miniBatchSize, combinedTraj.Length());
							torch::Tensor tStatesPart = tStates.slice(0, start, end);

							auto valPredsPart = ppo->InferCritic(tStatesPart.to(ppo->device, true, true)).cpu();
							RG_ASSERT(valPredsPart.size(0) == (end - start));
							tValPreds.slice(0, start, end).copy_(valPredsPart, true);
						}

						if (tNextTruncStates.defined()) {
							// This really just should never happen
							// If this is ever actually a real problem in a legitimate use case, ping Zealan in the dead of night
							RG_ASSERT(tNextTruncStates.size(0) <= ppo->config.miniBatchSize);

							tTruncValPreds = ppo->InferCritic(tNextTruncStates.to(ppo->device, true, true)).cpu();
						}
					}

					report["Episode Length"] = 1.f / (tTerminals == 1).to(torch::kFloat32).mean().item<float>();

					Timer gaeTimer = {};
					// Run GAE
					torch::Tensor tAdvantages, tTargetVals, tReturns;
					float rewClipPortion;
					GAE::Compute(
						tRewards, tTerminals, tValPreds, tTruncValPreds,
						tAdvantages, tTargetVals, tReturns, rewClipPortion,
						config.ppo.gaeGamma, config.ppo.gaeLambda, returnStat ? returnStat->GetSTD() : 1, config.ppo.rewardClipRange
					);
					report["GAE Time"] = gaeTimer.Elapsed();
					report["Clipped Reward Portion"] = rewClipPortion;

					if (returnStat) {
						report["GAE/Returns STD"] = returnStat->GetSTD();

						int numToIncrement = RS_MIN(config.maxReturnSamples, tReturns.size(0));
						if (numToIncrement > 0) {
							auto selectedReturns = tReturns.index_select(0, torch::randint(tReturns.size(0), { (int64_t)numToIncrement }));
							returnStat->Increment(TENSOR_TO_VEC<float>(selectedReturns));
						}
					}
					report["GAE/Avg Return"] = tReturns.abs().mean().item<float>();
					report["GAE/Avg Advantage"] = tAdvantages.abs().mean().item<float>();
					report["GAE/Avg Val Target"] = tTargetVals.abs().mean().item<float>();

					// BotEnv patch: NaN tripwire (free — reuses the means computed above).
					// A NaN here would otherwise silently zero the losses (AvgTracker
					// skips NaN), poison the experience buffer for 3 iterations, and
					// NaN the weights via backward. Fail-stop instead: a restart
					// auto-resumes from the last checkpoint with clean weights.
					{
						float chkAdv = (float)report["GAE/Avg Advantage"];
						float chkVt = (float)report["GAE/Avg Val Target"];
						float chkRet = (float)report["GAE/Avg Return"];
						if (!std::isfinite(chkAdv) || !std::isfinite(chkVt) || !std::isfinite(chkRet))
							RG_ERR_CLOSE(
								"NaN/inf in GAE outputs (advantage=" << chkAdv << ", valTarget=" << chkVt <<
								", return=" << chkRet << ") — refusing to train on poisoned batch. " <<
								"Restart resumes from the last checkpoint with clean weights.");
					}

					// Set experience buffer
					if (config.ppo.expBufferSize > 0) {
						// BotEnv patch: rlgym-ppo experience reuse - append + FIFO-evict.
						// Retained samples keep their collection-time logprobs/advantages
						// (aging up to (bufferSize/tsPerItr - 1) iterations, handled by the
						// PPO ratio/clip exactly as in rlgym-ppo).
						ExperienceTensors newData = {};
						newData.actions = tActions;
						newData.logProbs = tLogProbs;
						newData.actionMasks = tActionMasks;
						newData.states = tStates;
						newData.advantages = tAdvantages;
						newData.targetValues = tTargetVals;
						experience.Append(newData, config.ppo.expBufferSize);
						report["Experience Buffer Size"] = experience.data.states.size(0);
					} else {
						experience.data.actions = tActions;
						experience.data.logProbs = tLogProbs;
						experience.data.actionMasks = tActionMasks;
						experience.data.states = tStates;
						experience.data.advantages = tAdvantages;
						experience.data.targetValues = tTargetVals;
					}
				}

				// Free CUDA cache
#ifdef RG_CUDA_SUPPORT
				if (ppo->device.is_cuda())
					c10::cuda::CUDACachingAllocator::emptyCache();
#endif

				// Learn
				Timer learnTimer = {};
				ppo->Learn(experience, report, isFirstIteration);
				report["PPO Learn Time"] = learnTimer.Elapsed();

				// Set metrics
				float consumptionTime = consumptionTimer.Elapsed();
				report["Collection Time"] = collectionTime;
				report["Consumption Time"] = consumptionTime;
				report["Collection Steps/Second"] = stepsCollected / collectionTime;
				report["Consumption Steps/Second"] = stepsCollected / consumptionTime;
				report["Overall Steps/Second"] = stepsCollected / (collectionTime + consumptionTime);

				uint64_t prevTimesteps = totalTimesteps;
				totalTimesteps += stepsCollected;
				report["Total Timesteps"] = totalTimesteps;
				totalIterations++;
				report["Total Iterations"] = totalIterations;

				if (versionMgr)
					versionMgr->OnIteration(ppo, report, totalTimesteps, prevTimesteps);

				if (saveQueued) {
					if (!config.checkpointFolder.empty())
						Save();
					exit(0);
				}

				if (!config.checkpointFolder.empty()) {
					if (totalTimesteps / config.tsPerSave > prevTimesteps / config.tsPerSave) {
						// Auto-save
						Save();
					}
				}

				report.Finish();

				if (metricSender)
					metricSender->Send(report);

				report.Display(
					{
						"Average Step Reward",
						"Policy Entropy",
						"KL Div Loss",
						"First Accuracy",
						"",
						"Policy Update Magnitude",
						"Critic Update Magnitude",
						"Shared Head Update Magnitude",
						"",
						"Collection Steps/Second",
						"Consumption Steps/Second",
						"Overall Steps/Second",
						"",
						"Collection Time",
						"-Inference Time",
						"-Env Step Time",
						"Consumption Time",
						"-GAE Time",
						"-PPO Learn Time"
						"",
						"Collected Timesteps",
						"Total Timesteps",
						"Total Iterations"
					}
				);

				// BotEnv patch: print per-component reward telemetry accumulated by the
				// step callback, in a stable parseable format (one line per key):
				//   Reward/<Name>: <signed weighted mean>
				//   RewardMag/<Name>: <weighted magnitude mean>
				{
					std::vector<std::pair<std::string, double>> rewardRows = {};
					for (auto& pair : report.data)
						if (pair.first.rfind("Reward/", 0) == 0 || pair.first.rfind("RewardMag/", 0) == 0)
							rewardRows.push_back(pair);

					if (!rewardRows.empty()) {
						std::sort(rewardRows.begin(), rewardRows.end());
						std::stringstream rewardStream;
						rewardStream << std::fixed << std::setprecision(6);
						for (auto& row : rewardRows)
							rewardStream << row.first << ": " << row.second << std::endl;
						std::cout << rewardStream.str();
					}

					// BotEnv patch: opponent-pool telemetry, parseable one-liners for the
					// wandb sidecar: "OpponentPool/Fraction: x" (share of arenas whose one
					// team was frozen this iteration) and "OpponentPool/AvgOpponentAge: y"
					// (mean timesteps-behind of the sampled frozen opponents).
					if (report.Has("OpponentPool/Fraction")) {
						std::stringstream poolStream;
						poolStream << std::fixed << std::setprecision(6)
							<< "OpponentPool/Fraction: " << report["OpponentPool/Fraction"] << std::endl;
						if (report.Has("OpponentPool/AvgOpponentAge"))
							poolStream << std::fixed << std::setprecision(0)
								<< "OpponentPool/AvgOpponentAge: " << report["OpponentPool/AvgOpponentAge"] << std::endl;
						std::cout << poolStream.str();
					}

					// BotEnv patch: PPO-mechanics diagnostics (computed but not in the
					// default display list). Parseable: "Diag/<Key>: <value>"
					constexpr const char* DIAG_KEYS[] = {
						"Average Step Reward", "Policy Entropy",
						"GAE/Avg Advantage", "GAE/Avg Val Target", "GAE/Avg Return", "GAE/Returns STD",
						"Clipped Reward Portion", "Mean KL Divergence", "SB3 Clip Fraction",
						"Mean PPO Ratio", "Policy Loss", "Critic Loss",
						"Policy Update Magnitude", "Critic Update Magnitude", "Episode Length",
						// KL-targeted LR controller (PPOLearnerConfig::klTarget). NOTE: this
						// list is an ALLOWLIST — a report key not named here is computed and
						// silently dropped from the log. Add new diagnostics in both places.
						"Adaptive LR", "Adaptive LR Target KL",
					};
					{
						std::stringstream diagStream;
						diagStream << std::scientific << std::setprecision(6);
						for (const char* key : DIAG_KEYS)
							if (report.Has(key))
								diagStream << "Diag/" << key << ": " << report[key] << std::endl;
						std::cout << diagStream.str();
					}
				}
			}
		}

	} catch (std::exception& e) {
		RG_ERR_CLOSE("Exception thrown during main learner loop: " << e.what());
	}
}

GGL::Learner::~Learner() {
	delete ppo;
	delete versionMgr;
	delete oppPool;
	delete metricSender;
	delete renderSender;
	pybind11::finalize_interpreter();
}