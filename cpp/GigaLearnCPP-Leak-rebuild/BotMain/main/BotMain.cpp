// Training entry point for the ported botlib env (see /workspace/cpp/PORT_PLAN.md).
// Stage-B config (2026-08-09): FRESH weights, goal-dominant reward economics,
// 10 s reward half-life, past-self opponent pool + ELO skill tracker.
// Auto-resumes the newest checkpoint in --checkpoints (empty dir = fresh model).
#include <GigaLearnCPP/Learner.h>

#include <BotEnv/EnvFactory.h>
#include <BotEnv/AttnObs.h>
#include <BotEnv/AttnObsV3.h>
#include <BotEnv/AttnObsV4.h>

#include <nlohmann/json.hpp>
#include <cstring>
#include <fstream>

using namespace GGL;
using namespace RLGC;

// Opponent-pool knobs, loaded from JSON (same style as reward_weights.json:
// missing file/keys -> defaults + WARNING; tune without rebuild, applies on restart).
struct OpponentPoolKnobs {
	float poolFraction = 0.25f;  // Fraction of arenas whose one team is a frozen past policy
	int poolSize = 8;            // Uniform sample over the newest N past checkpoints
	std::string checkpointsDir = ""; // Empty = the learner's own checkpoint folder
	int rescanIterations = 100;  // Re-list the checkpoint dir every N iterations
	int maxVersionsPerIter = 3;  // Cap on distinct frozen versions per iteration (1 extra GPU forward/step each)
};

static OpponentPoolKnobs LoadOpponentPoolKnobs(const std::filesystem::path& jsonPath) {
	OpponentPoolKnobs k = {}; // Hardcoded fallback defaults

	std::ifstream fIn = std::ifstream(jsonPath);
	if (!fIn.good()) {
		RG_LOG("WARNING: opponent pool config " << jsonPath << " not found, using hardcoded defaults");
	} else {
		nlohmann::json j = nlohmann::json::parse(fIn);
		auto warnMissing = [&](const char* key) {
			RG_LOG("WARNING: opponent pool config missing key \"" << key << "\", using default");
		};
		if (j.contains("pool_fraction")) k.poolFraction = (float)(double)j["pool_fraction"]; else warnMissing("pool_fraction");
		if (j.contains("pool_size")) k.poolSize = (int)j["pool_size"]; else warnMissing("pool_size");
		if (j.contains("checkpoints_dir")) k.checkpointsDir = (std::string)j["checkpoints_dir"]; else warnMissing("checkpoints_dir");
		if (j.contains("rescan_iterations")) k.rescanIterations = (int)j["rescan_iterations"]; else warnMissing("rescan_iterations");
		if (j.contains("max_versions_per_iter")) k.maxVersionsPerIter = (int)j["max_versions_per_iter"]; else warnMissing("max_versions_per_iter");
	}

	RG_LOG("OpponentPoolConfig: pool_fraction=" << k.poolFraction << ", pool_size=" << k.poolSize <<
		", checkpoints_dir=" << (k.checkpointsDir.empty() ? "<learner checkpoint folder>" : k.checkpointsDir) <<
		", rescan_iterations=" << k.rescanIterations << ", max_versions_per_iter=" << k.maxVersionsPerIter);
	return k;
}

static void StepCallback(Learner* learner, const std::vector<GameState>& states, Report& report) {
	// Per-component reward telemetry (python LoggedCombinedReward semantics):
	// per step and arena, weight x mean-over-agents of the component's value
	// (signed and |.|), averaged over the iteration. All our reward components are
	// pure functions of the state (incl. prev chains), so re-evaluating them here
	// is exact and side-effect-free. Printed per-iteration by the Learner.cpp
	// telemetry patch as "Reward/<Name>: x" / "RewardMag/<Name>: x".
	for (int arenaIdx = 0; arenaIdx < (int)states.size(); arenaIdx++) {
		const GameState& gs = states[arenaIdx];
		if (gs.players.empty())
			continue;
		bool isFinal = learner->envSet->state.terminals[arenaIdx] != 0;
		for (auto& weighted : learner->envSet->rewards[arenaIdx]) {
			FList vals = weighted.reward->GetAllRewards(gs, isFinal);
			double sum = 0, absSum = 0;
			for (float v : vals) {
				sum += v;
				absSum += fabs(v);
			}
			std::string name = BotEnv::TelemetryName(weighted.reward);
			report.AddAvg("Reward/" + name, weighted.weight * sum / vals.size());
			report.AddAvg("RewardMag/" + name, weighted.weight * absSum / vals.size());
		}
	}

	bool doExpensiveMetrics = (rand() % 4) == 0;
	if (!doExpensiveMetrics)
		return;

	for (auto& state : states) {
		for (auto& player : state.players) {
			report.AddAvg("Player/In Air Ratio", !player.isOnGround);
			report.AddAvg("Player/Ball Touch Ratio", player.ballTouchedStep);
			report.AddAvg("Player/Speed", player.vel.Length());
			report.AddAvg("Player/Boost", player.boost);
		}
		if (state.goalScored)
			report.AddAvg("Game/Goal Speed", state.ball.vel.Length());
	}
}

// EvalMatch.cpp: headless checkpoint-vs-checkpoint match mode (CPU-only, no learner)
int RunEvalMatch(int argc, char* argv[]);

int main(int argc, char* argv[]) {
	if (argc >= 2 && !strcmp(argv[1], "--eval-match"))
		return RunEvalMatch(argc, argv);

	// Defaults (overridable via CLI, mainly for smoke tests)
	int numGames = 144;
	int64_t tsPerItr = 50'000;
	int64_t miniBatchSize = 25'000;
	bool bf16Learn = false;
	int epochs = 3;
	int64_t tsPerSave = 10'000'000;
	bool sendMetrics = false;
	std::string checkpointFolder = "/workspace/cpp/data/checkpoints/stageb";
	std::string obsStatsPath = "/workspace/cpp/data/obs_stats.json";
	std::string replayDir = "/workspace/cpp/data/replay_states";
	float airPracticeFraction = 0.0f; // --air-practice
	std::string rewardWeightsPath = "/workspace/cpp/data/reward_weights.json";
	std::string opponentPoolPath = "/workspace/cpp/data/opponent_pool.json";
	float entScaleOverride = NAN; // --ent: override entropy scale (mechanism debugging)
	float lrOverride = NAN; // --lr: override policy AND critic learning rate
	// --kl-target: enable the KL-targeted LR controller (0/absent = fixed LR).
	// --lr then only sets the STARTING point; the controller owns it afterwards.
	float klTargetOverride = NAN;
	float gammaOverride = NAN; // --gamma: GAE discount (sparse rewards need a longer horizon)
	std::string guidingPolicyPath; // --guiding-policy: frozen human-replay teacher
	float guidingStrengthOverride = NAN; // --guiding-strength: L1 probability loss scale
	int expBufferMult = 3; // --exp-buffer-mult: expBufferSize = mult * tsPerItr (sample staleness)
	// --stage: "b" (default, flat MLP + V2Obs + stageb dirs, byte-identical behavior)
	//	or "c" (opt-in Stage-C: AttnObs + entity-attention shared head + stagec dirs)
	std::string stage = "b";
	// --obs-v3: Stage-C only. AttnObsV3 (508-dim, big pads as attention entities
	// + nearest-4-small-pads globals) instead of AttnObs (289-dim). New-era flag:
	// checkpoints are NOT obs-compatible across this switch (distill required).
	bool obsV3 = false;
	// --obs-v4: Stage-C only. AttnObsV4 (520-dim): v3 + re-timed ball-pred
	// samples, goal-plane freeze, bounce/scored features, arena geometry,
	// wheel-contact count (2026-08-14 audit bundle). New-era flag like --obs-v3:
	// NOT obs-compatible across the switch (distill required).
	bool obsV4 = false;
	// Stage-C attention architecture knobs (arch-configurable, 2026-08-13).
	// Defaults MUST equal the production Stage-C arch (embed 256 / 2 layers /
	// 4 heads / ff 4x, policy head 256x256, critic head 512x512) so a resumed
	// production run constructs bit-identical models. Flow into: shared_head
	// AttentionModel, critic_trunk (separateCriticTrunk clone of the config),
	// policy/critic MLP heads, MakeEmptyClone/MakeClone round-trips (opponent
	// pool + policy versions clone from the live template, so they inherit
	// these automatically), and the arch.json checkpoint marker below.
	int attnEmbed = 256;      // --embed
	int attnLayers = 2;       // --attn-layers
	int attnHeads = 4;        // --attn-heads
	int attnFFMult = 4;       // --ff-mult
	int policyHeadWidth = 256; // --policy-head (head = W x W)
	int criticHeadWidth = 512; // --critic-head (head = W x W)
	// --init-weights: warm-start ONLY the net weights (no optims/stats) from a
	// checkpoint-format dir, e.g. a Python distillation export. Ignored when the
	// checkpoint folder already has a resumable checkpoint.
	std::string initWeightsDir;
	bool checkpointsSetByUser = false, opponentPoolSetByUser = false;

	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--games")) numGames = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--ts-per-itr")) tsPerItr = atoll(argv[++i]);
		else if (!strcmp(argv[i], "--minibatch")) miniBatchSize = atoll(argv[++i]);
		else if (!strcmp(argv[i], "--bf16")) bf16Learn = true;
		else if (!strcmp(argv[i], "--epochs")) epochs = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--ts-per-save")) tsPerSave = atoll(argv[++i]);
		else if (!strcmp(argv[i], "--send-metrics")) sendMetrics = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--checkpoints")) { checkpointFolder = argv[++i]; checkpointsSetByUser = true; }
		else if (!strcmp(argv[i], "--obs-stats")) obsStatsPath = argv[++i];
		else if (!strcmp(argv[i], "--replay-dir")) replayDir = argv[++i];
		// REWARD_SPEC_V2: fraction of episodes started airborne (arm B1/C1).
		else if (!strcmp(argv[i], "--air-practice")) airPracticeFraction = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--reward-weights")) rewardWeightsPath = argv[++i];
		else if (!strcmp(argv[i], "--opponent-pool")) { opponentPoolPath = argv[++i]; opponentPoolSetByUser = true; }
		else if (!strcmp(argv[i], "--stage")) stage = argv[++i];
		else if (!strcmp(argv[i], "--obs-v3")) obsV3 = true;
		else if (!strcmp(argv[i], "--obs-v4")) obsV4 = true;
		else if (!strcmp(argv[i], "--embed")) attnEmbed = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--attn-layers")) attnLayers = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--attn-heads")) attnHeads = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--ff-mult")) attnFFMult = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--policy-head")) policyHeadWidth = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--critic-head")) criticHeadWidth = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--init-weights")) initWeightsDir = argv[++i];
		else if (!strcmp(argv[i], "--ent")) entScaleOverride = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--lr")) lrOverride = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--kl-target")) klTargetOverride = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--gamma")) gammaOverride = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--guiding-policy")) guidingPolicyPath = argv[++i];
		else if (!strcmp(argv[i], "--guiding-strength")) guidingStrengthOverride = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--exp-buffer-mult")) expBufferMult = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--bandit")) BotEnv::g_EnvConfig.banditTest = true;
		else if (!strcmp(argv[i], "--state-bandit")) BotEnv::g_EnvConfig.stateBanditTest = true;
		else if (!strcmp(argv[i], "--bandit-index")) BotEnv::g_EnvConfig.indexBanditHalf = true;
		else if (!strcmp(argv[i], "--bandit-single")) BotEnv::g_EnvConfig.indexBanditSingle = true;
	}

	bool stageC = (stage == "c" || stage == "C");
	if (!stageC && stage != "b" && stage != "B")
		RG_ERR_CLOSE("Unknown --stage \"" << stage << "\" (expected b or c)");

	if (obsV3 && !stageC)
		RG_ERR_CLOSE("--obs-v3 requires --stage c");
	if (obsV4 && !stageC)
		RG_ERR_CLOSE("--obs-v4 requires --stage c");
	if (obsV3 && obsV4)
		RG_ERR_CLOSE("--obs-v3 and --obs-v4 are mutually exclusive");

	if (stageC) {
		if (obsV4) {
			RG_LOG("=== STAGE C: entity-attention architecture (AttnObsV4 " << BotEnv::AttnObsV4::OBS_SIZE << "-dim, audit-fix bundle) ===");
		} else if (obsV3) {
			RG_LOG("=== STAGE C: entity-attention architecture (AttnObsV3 " << BotEnv::AttnObsV3::OBS_SIZE << "-dim, pad perception) ===");
		} else {
			RG_LOG("=== STAGE C: entity-attention architecture (AttnObs " << BotEnv::AttnObs::OBS_SIZE << "-dim) ===");
		}
		if (!checkpointsSetByUser)
			checkpointFolder = "/workspace/cpp/data/checkpoints/stagec";
		if (!opponentPoolSetByUser)
			opponentPoolPath = "/workspace/cpp/data/opponent_pool_stagec.json";
	}

	RocketSim::Init("/workspace/cpp/collision_meshes");

	BotEnv::g_EnvConfig.numGames = numGames;
	BotEnv::g_EnvConfig.replayDir = replayDir;
	BotEnv::g_EnvConfig.airPracticeFraction = airPracticeFraction;
	if (airPracticeFraction > 0)
		RG_LOG("OVERRIDE: airPracticeFraction = " << airPracticeFraction
			<< " (state mix: replay 0.70, kickoff 0.15, airPractice " << airPracticeFraction
			<< ", random " << (0.15f - airPracticeFraction) << ")");
	BotEnv::g_EnvConfig.rewardWeights = BotEnv::LoadRewardWeights(rewardWeightsPath);
	BotEnv::g_EnvConfig.useAttnObs = stageC;
	BotEnv::g_EnvConfig.useAttnObsV3 = obsV3;
	BotEnv::g_EnvConfig.useAttnObsV4 = obsV4;
	if (!stageC) {
		// Stage-B only: frozen rlgym-ppo scalar standardization baked into V2Obs
		// (Stage-C AttnObs is a fresh era with physical coefs only)
		BotEnv::LoadObsStats(obsStatsPath, BotEnv::g_EnvConfig.obsMean0, BotEnv::g_EnvConfig.obsStd0);
		RG_LOG("Frozen obs standardization: mean0=" << BotEnv::g_EnvConfig.obsMean0 <<
			" std0=" << BotEnv::g_EnvConfig.obsStd0);
	}

	LearnerConfig cfg = {};
	cfg.deviceType = LearnerDeviceType::GPU_CUDA;

	cfg.tickSkip = 8;
	cfg.actionDelay = 0; // Python RepeatAction applies the new action for all 8 ticks

	cfg.numGames = numGames;
	cfg.randomSeed = -1;

	cfg.ppo.tsPerItr = tsPerItr;
	cfg.ppo.batchSize = tsPerItr;
	cfg.ppo.miniBatchSize = miniBatchSize;
	cfg.ppo.bf16Learn = bf16Learn;
	cfg.ppo.epochs = epochs;
	// rlgym-ppo parity: exp_buffer_size = 3 x ts_per_iteration (each sample trains
	// epochs x 3 times over its lifetime, stale ratios handled by PPO clip)
	cfg.ppo.expBufferSize = expBufferMult * tsPerItr;
	if (expBufferMult != 3)
		RG_LOG("OVERRIDE: expBufferSize = " << expBufferMult << " x tsPerItr = " << cfg.ppo.expBufferSize);

	// Proven Python bootstrap gamma: 0.5^(1 / (5.0s * 15Hz)) = 0.99080
	// (the 10s-half-life 0.99539 was an unproven deviation, reverted 2026-08-09)
	cfg.ppo.gaeGamma = 0.990802f;
	cfg.ppo.gaeLambda = 0.95f;
	if (!isnan(gammaOverride)) {
		cfg.ppo.gaeGamma = gammaOverride;
		RG_LOG("OVERRIDE: gaeGamma = " << gammaOverride);
	}

	// Python ppo_ent_coef = 0.01 with raw-nats entropy; GigaLearn normalizes entropy by
	// log(numActions), so scale by ln(90) to keep the same effective loss term.
	cfg.ppo.entropyScale = 0.01f * logf(90.f); // = 0.045
	if (!isnan(entScaleOverride)) {
		cfg.ppo.entropyScale = entScaleOverride;
		RG_LOG("OVERRIDE: entropyScale = " << entScaleOverride);
	}
	cfg.ppo.maskEntropy = false; // Moot with unmasked actions

	cfg.ppo.policyLR = 3e-4f;
	cfg.ppo.criticLR = 3e-4f;
	if (!isnan(lrOverride)) {
		cfg.ppo.policyLR = lrOverride;
		cfg.ppo.criticLR = lrOverride;
		RG_LOG("OVERRIDE: policyLR = criticLR = " << lrOverride);
	}
	if (!isnan(klTargetOverride)) {
		cfg.ppo.klTarget = klTargetOverride;
		RG_LOG("OVERRIDE: klTarget = " << klTargetOverride
			<< " (adaptive LR ON; --lr is now only the starting point, rate "
			<< cfg.ppo.klAdaptRate << "/iter, deadband " << cfg.ppo.klAdaptDeadband
			<< "x, clamp [" << cfg.ppo.lrMin << ", " << cfg.ppo.lrMax << "])");
	}
	if (!guidingPolicyPath.empty()) {
		cfg.ppo.useGuidingPolicy = true;
		cfg.ppo.guidingPolicyPath = guidingPolicyPath;
		if (!isnan(guidingStrengthOverride))
			cfg.ppo.guidingStrength = guidingStrengthOverride;
		RG_LOG("OVERRIDE: guiding policy = " << cfg.ppo.guidingPolicyPath
			<< " strength = " << cfg.ppo.guidingStrength);
	} else if (!isnan(guidingStrengthOverride)) {
		RG_ERR_CLOSE("--guiding-strength requires --guiding-policy");
	}

	cfg.ppo.sharedHead.layerSizes = {}; // No shared head (rlgym-ppo has none)
	cfg.ppo.policy.layerSizes = { 1024, 1024, 1024 };
	cfg.ppo.critic.layerSizes = { 2048, 2048, 1024 };
	cfg.ppo.policy.addLayerNorm = false; // rlgym-ppo DiscreteFF has no layernorm
	cfg.ppo.critic.addLayerNorm = false;
	cfg.ppo.policy.activationType = ModelActivationType::RELU;
	cfg.ppo.critic.activationType = ModelActivationType::RELU;
	cfg.ppo.policy.optimType = ModelOptimType::ADAM;
	cfg.ppo.critic.optimType = ModelOptimType::ADAM;

	if (stageC) {
		// Entity-attention shared head (one trunk shared by policy AND critic),
		// small MLP heads over the pooled [embedDim + numGlobals] embedding.
		cfg.ppo.useAttention = true;
		// Separate critic trunk: with a shared trunk, value-fitting captured the
		// trunk representation at bootstrap (entropy stuck ~0.996 @4M, flat touch
		// income while critic loss halved) — critic now gets its own trunk.
		cfg.ppo.separateCriticTrunk = true;
		// Half (fp16, RG_HALFPERC_TYPE) inference for collection/eval forwards
		// (training passes force fp32 via the GradMode guard in
		// Model/AttentionModel::Forward); together with TF32 (enabled globally in
		// InitTorchGlobalSettings) this addresses the GPU-bound collection SPS
		// drop of the attention trunk. Verified vs fp32 on ckpt 80027256:
		// max |prob diff| 0.0021, argmax agreement 99.6%, 0 NaNs, ~3.1x faster.
		cfg.ppo.useHalfPrecision = true;
		cfg.ppo.attention.embedDim = attnEmbed;
		cfg.ppo.attention.numHeads = attnHeads;
		cfg.ppo.attention.numLayers = attnLayers;
		cfg.ppo.attention.ffMult = attnFFMult;
		cfg.ppo.attention.numEntities = obsV4 ? BotEnv::AttnObsV4::NUM_ENTITIES
			: obsV3 ? BotEnv::AttnObsV3::NUM_ENTITIES : BotEnv::AttnObs::NUM_ENTITIES;
		cfg.ppo.attention.entFeats = obsV4 ? BotEnv::AttnObsV4::ENT_F
			: obsV3 ? BotEnv::AttnObsV3::ENT_F : BotEnv::AttnObs::ENT_F;
		cfg.ppo.attention.numGlobals = obsV4 ? BotEnv::AttnObsV4::NUM_GLOBALS
			: obsV3 ? BotEnv::AttnObsV3::NUM_GLOBALS : BotEnv::AttnObs::NUM_GLOBALS;
		if (!cfg.ppo.attention.IsValid())
			RG_ERR_CLOSE("Invalid attention arch: embed " << attnEmbed << " / layers " << attnLayers
				<< " / heads " << attnHeads << " / ffMult " << attnFFMult
				<< " (embed must be divisible by heads, all > 0)");
		cfg.ppo.policy.layerSizes = { policyHeadWidth, policyHeadWidth };
		cfg.ppo.critic.layerSizes = { criticHeadWidth, criticHeadWidth };
		RG_LOG("Stage-C arch: embed " << attnEmbed << " / " << attnLayers << " layers / "
			<< attnHeads << " heads / ff " << attnFFMult << "x, policy head "
			<< policyHeadWidth << "x" << policyHeadWidth << ", critic head "
			<< criticHeadWidth << "x" << criticHeadWidth << " (separate critic trunk)");

		// Arch marker for the Python eval loader (Policy.from_cpp_dir):
		// written into every checkpoint dir right after POLICY.lt
		const AttentionConfig attn = cfg.ppo.attention;
		const std::vector<int> policyHeadSizes = cfg.ppo.policy.layerSizes;
		const std::vector<int> criticHeadSizes = cfg.ppo.critic.layerSizes;
		const int archObsSize = obsV4 ? BotEnv::AttnObsV4::OBS_SIZE
			: obsV3 ? BotEnv::AttnObsV3::OBS_SIZE : BotEnv::AttnObs::OBS_SIZE;
		cfg.onCheckpointSaved = [attn, policyHeadSizes, criticHeadSizes, archObsSize](const std::filesystem::path& saveFolder) {
			nlohmann::json j = {
				{ "arch", "attn" },
				{ "embedDim", attn.embedDim },
				{ "numHeads", attn.numHeads },
				{ "numLayers", attn.numLayers },
				{ "ffMult", attn.ffMult },
				{ "numEntities", attn.numEntities },
				{ "entFeats", attn.entFeats },
				{ "numGlobals", attn.numGlobals },
				{ "obsSize", archObsSize },
				// Head sizes (arch-configurable, 2026-08-13). Older checkpoints
				// lack these keys -> loaders fall back to {256,256}/{512,512}.
				{ "policyHead", policyHeadSizes },
				{ "criticHead", criticHeadSizes },
				// Provenance only (critic-side; the Python policy loader ignores it)
				{ "separateCriticTrunk", true },
				// Provenance only (inference dtype; checkpoint weights stay fp32)
				{ "useHalfPrecision", true },
			};
			std::ofstream fOut(saveFolder / "arch.json");
			if (!fOut.good()) {
				RG_LOG("WARNING: failed to write " << (saveFolder / "arch.json"));
				return;
			}
			fOut << j.dump(4);
		};
	}

	// Longest truncation is TimeoutCondition(60) in the bootstrap phase (see EnvFactory.cpp);
	// keep learner-side truncation safely above it
	cfg.ppo.maxEpisodeDuration = 70;

	cfg.standardizeObs = false; // Frozen scalar standardization lives inside V2Obs
	cfg.standardizeReturns = true;

	cfg.checkpointFolder = checkpointFolder;
	if (!initWeightsDir.empty()) {
		cfg.initWeightsFolder = initWeightsDir;
		RG_LOG("OVERRIDE: init weights (nets only, fresh optims/stats) from " << initWeightsDir);
	}
	cfg.tsPerSave = tsPerSave;
	cfg.checkpointsToKeep = -1; // Keep everything (network volume, eval harness watches the dir)

	// Past-self opponent pool: snapshot the policy every tsPerVersion steps (up to
	// maxOldVersions kept, saved under <checkpoints>/policy_versions/<ts>/); each
	// iteration has a trainAgainstOldChance chance of putting one UNIFORMLY-random
	// past version on one team in all arenas (only current-policy experience is
	// trained on). NOTE: selection is uniform, not ELO-gated — the leak's ELO
	// (skillTracker below) is measurement-only telemetry.
	cfg.savePolicyVersions = true;
	cfg.tsPerVersion = 10'000'000;
	cfg.maxOldVersions = 32;
	cfg.trainAgainstOldVersions = true;
	cfg.trainAgainstOldChance = 0.15f;

	// Per-arena frozen-opponent pool (opponent_pool.json; supersedes the coarser
	// trainAgainstOldVersions mechanism above when active): a fixed ~pool_fraction of
	// arenas play one team with a frozen policy sampled per-arena each iteration from
	// the newest pool_size checkpoints in checkpoints_dir. Frozen agents' experience
	// never enters the training buffer; frozen actions are sampled, not argmax.
	// Telemetry per iteration: "OpponentPool/Fraction", "OpponentPool/AvgOpponentAge".
	{
		OpponentPoolKnobs poolKnobs = LoadOpponentPoolKnobs(opponentPoolPath);
		cfg.opponentPool.fraction = poolKnobs.poolFraction;
		cfg.opponentPool.poolSize = poolKnobs.poolSize;
		cfg.opponentPool.checkpointsDir = poolKnobs.checkpointsDir;
		cfg.opponentPool.rescanInterval = poolKnobs.rescanIterations;
		cfg.opponentPool.maxVersionsPerIter = poolKnobs.maxVersionsPerIter;
		if (cfg.opponentPool.fraction > 0) {
			cfg.trainAgainstOldVersions = false; // Mutually exclusive with the pool
			RG_LOG("OpponentPool active -> trainAgainstOldVersions disabled (superseded)");
		}
	}

	// ELO skill tracker: every updateInterval iterations, plays current policy vs a
	// random past version on a separate small EnvSet (fuzzed kickoffs, goal-only
	// terminals) and maintains per-mode ELO ratings (logged as "Rating/<mode>").
	cfg.skillTracker.enabled = true;
	cfg.skillTracker.numArenas = 12;      // <= ~15.3 vCPU cgroup quota
	cfg.skillTracker.updateInterval = 16;
	cfg.skillTracker.simTime = 45;
	cfg.skillTracker.ratingInc = 5;

	cfg.sendMetrics = sendMetrics;
	cfg.metricsProjectName = "rl-bot";
	cfg.metricsGroupName = "stage-a";
	cfg.metricsRunName = stageC ? "stagec-r1" : "v2-multimode-mid-cpp";

	Learner* learner = new Learner(BotEnv::EnvCreateFunc, cfg, StepCallback);
	learner->Start();

	return EXIT_SUCCESS;
}
