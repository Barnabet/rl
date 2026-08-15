// Fast headless EVAL MATCH mode: plays two frozen checkpoints against each other
// for N 1v1 games and reports W-L-D.
//
//   BotTrain --eval-match <ckptDirA> <ckptDirB> --games N [--eval-out out.json]
//            [--arenas M] [--timeout SECS]
//
// Either side may be the literal string "nexto" instead of a checkpoint dir: that
// loads the TorchScript Nexto model (CC BY-NC-SA, non-commercial) with the ported
// NextoObs builder and plays it argmax-greedy (beta=1, the RLBot default). Nexto
// mode is 1v1 only.
//
// Game rules match the Python evaluator (botlib/eval.py play_match):
//   - kickoff reset every episode, sides alternate each episode (game 0: A=blue)
//   - GoalScoreCondition terminates (goal decides the episode winner)
//   - 90 s TimeoutCondition truncation  -> draw
//   - 30 s NoTouchCondition truncation  -> draw
//   - tick skip 8 (15 Hz decisions), actions SAMPLED from the softmax
//
// Mixed architectures: each checkpoint dir is loaded per its own era —
// attention (arch.json with {"arch":"attn"}: AttnObs 289-dim + SHARED_HEAD.lt +
// 256x256 policy head) or stage-B MLP (no arch.json: V2Obs 210-dim with frozen
// scalar standardization from obs_stats.json + 1024^3 POLICY.lt). Each policy
// gets its OWN obs builder per arena (obs builders carry per-arena BallPredTracker
// state), and inference is batched per policy across all arenas in lockstep.
//
// Everything runs fp32 on CPU (the GPU belongs to the trainer).
#include <BotEnv/V2Obs.h>
#include <BotEnv/AttnObs.h>
#include <BotEnv/AttnObsV3.h>
#include <BotEnv/AttnObsV4.h>
#include <BotEnv/NextoObs.h>
#include <BotEnv/TimeoutCondition.h>
#include <BotEnv/UnmaskedDefaultAction.h>

#include <RLGymCPP/BasicTypes/Quat.h>
#include <RLGymCPP/TerminalConditions/GoalScoreCondition.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

#include <GigaLearnCPP/Util/InferUnit.h>
#include <GigaLearnCPP/PPO/PPOLearner.h>
#include <private/GigaLearnCPP/Util/Models.h>

#include <nlohmann/json.hpp>
#include <torch/script.h>
#include <torch/torch.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <random>

using namespace RLGC;
using json = nlohmann::json;

namespace {

	// The literal side name that selects the Nexto opponent
	constexpr const char* NEXTO_NAME = "nexto";
	constexpr const char* NEXTO_DEFAULT_MODEL = "/workspace/bot/botlib/nexto/nexto-model.pt";
	constexpr const char* NEXTO_DEFAULT_ACTION_MAP = "/workspace/cpp/data/nexto_action_map.json";

	// A frozen checkpoint + how to build its obs
	struct EvalPolicy {
		std::string dir;
		bool isAttn = false;
		bool isNexto = false;
		int obsSize = 0;
		float mean0 = NAN, std0 = NAN; // V2Obs frozen scalar standardization (MLP era)
		GGL::InferUnit* iu = NULL;     // CPU ModelSet (policy [+ attention shared head])

		// Nexto only: TorchScript module + Nexto action index -> our lookup index
		torch::jit::Module* nexto = NULL;
		std::vector<int> nextoActionMap;

		ObsBuilder* MakeObsBuilder() const {
			if (isNexto)
				return new BotEnv::NextoObs();
			if (isAttn) {
				// Obs version keyed off arch.json's obsSize (each side builds its
				// own obs, so mixed-era matches work)
				if (obsSize == BotEnv::AttnObsV4::OBS_SIZE)
					return new BotEnv::AttnObsV4();
				if (obsSize == BotEnv::AttnObsV3::OBS_SIZE)
					return new BotEnv::AttnObsV3();
				return new BotEnv::AttnObs();
			}
			return new BotEnv::V2Obs(mean0, std0);
		}
	};

	// Replicates Python Policy.from_cpp_dir's obs_stats lookup: <ckpt>/../../obs_stats.json,
	// falling back to the canonical /workspace/cpp/data/obs_stats.json
	void LoadMlpObsStats(const std::filesystem::path& ckptDir, float& outMean0, float& outStd0) {
		std::filesystem::path canonical = ckptDir.lexically_normal();
		if (!canonical.has_filename()) // Strip trailing slash
			canonical = canonical.parent_path();
		std::filesystem::path statsPath = canonical.parent_path().parent_path() / "obs_stats.json";
		if (!std::filesystem::exists(statsPath))
			statsPath = "/workspace/cpp/data/obs_stats.json";
		std::ifstream fIn(statsPath);
		if (!fIn.good())
			RG_ERR_CLOSE("EvalMatch: can't open obs stats " << statsPath);
		json j = json::parse(fIn);
		outMean0 = (float)(double)j["mean0"];
		outStd0 = (float)(double)j["std0"];
		RG_ASSERT(outStd0 > 0);
		RG_LOG("EvalMatch: " << ckptDir << " (MLP era) obs stats from " << statsPath <<
			": mean0=" << outMean0 << " std0=" << outStd0);
	}

	// Loads Nexto: the upstream TorchScript actor plus the Nexto-index -> our-lookup-index
	// table dumped by tools/dump_nexto_action_map.py (identity today, but kept as data so
	// a future divergence in either action table is caught instead of silently mis-mapped).
	EvalPolicy LoadNextoPolicy(const std::string& modelPath, const std::string& actionMapPath) {
		EvalPolicy p = {};
		p.dir = NEXTO_NAME;
		p.isNexto = true;
		p.obsSize = BotEnv::NextoObs::OBS_SIZE;

		if (!std::filesystem::exists(modelPath))
			RG_ERR_CLOSE("EvalMatch: no Nexto model at " << modelPath << " (--nexto-model to override)");
		p.nexto = new torch::jit::Module(torch::jit::load(modelPath, torch::kCPU));
		p.nexto->eval();

		std::ifstream fIn(actionMapPath);
		if (!fIn.good())
			RG_ERR_CLOSE("EvalMatch: can't open Nexto action map " << actionMapPath <<
				" (regenerate with /workspace/bot/tools/dump_nexto_action_map.py)");
		json j = json::parse(fIn);
		p.nextoActionMap = j["map"].get<std::vector<int>>();
		if (p.nextoActionMap.size() != 90)
			RG_ERR_CLOSE("EvalMatch: Nexto action map has " << p.nextoActionMap.size() << " entries, expected 90");
		for (int idx : p.nextoActionMap)
			if (idx < 0 || idx >= 90)
				RG_ERR_CLOSE("EvalMatch: Nexto action map entry out of range: " << idx);

		RG_LOG("EvalMatch: nexto loaded (TorchScript " << modelPath << ", argmax/beta=1, obs " << p.obsSize << ")");
		return p;
	}

	EvalPolicy LoadEvalPolicy(const std::string& ckptDir) {
		EvalPolicy p = {};
		p.dir = ckptDir;

		if (!std::filesystem::exists(std::filesystem::path(ckptDir) / "POLICY.lt"))
			RG_ERR_CLOSE("EvalMatch: no POLICY.lt in " << ckptDir);

		auto archPath = std::filesystem::path(ckptDir) / "arch.json";
		bool haveArch = std::filesystem::exists(archPath);
		json arch;
		if (haveArch) {
			std::ifstream fIn(archPath);
			RG_ASSERT(fIn.good());
			arch = json::parse(fIn);
			if (arch["arch"] != "attn")
				RG_ERR_CLOSE("EvalMatch: unknown arch marker \"" << arch["arch"] << "\" in " << archPath);
		}

		if (haveArch) {
			// Attention era (Stage-C): AttnObs + attention shared head + 256x256 policy head
			p.isAttn = true;
			GGL::AttentionConfig attnCfg = {};
			attnCfg.embedDim = arch["embedDim"];
			attnCfg.numHeads = arch["numHeads"];
			attnCfg.numLayers = arch["numLayers"];
			attnCfg.ffMult = arch["ffMult"];
			attnCfg.numEntities = arch["numEntities"];
			attnCfg.entFeats = arch["entFeats"];
			attnCfg.numGlobals = arch["numGlobals"];
			p.obsSize = arch["obsSize"];
			RG_ASSERT(p.obsSize == BotEnv::AttnObs::OBS_SIZE || p.obsSize == BotEnv::AttnObsV3::OBS_SIZE
				|| p.obsSize == BotEnv::AttnObsV4::OBS_SIZE);

			GGL::PartialModelConfig policyConfig = {};
			// Head sizes from arch.json when present (arch-configurable era);
			// older checkpoints lack the key -> production default 256x256
			if (arch.contains("policyHead"))
				policyConfig.layerSizes = arch["policyHead"].get<std::vector<int>>();
			else
				policyConfig.layerSizes = { 256, 256 };
			policyConfig.addLayerNorm = false;

			p.iu = new GGL::InferUnit(
				p.MakeObsBuilder(), p.obsSize, new BotEnv::UnmaskedDefaultAction(),
				GGL::PartialModelConfig{}, policyConfig, ckptDir, /*useGPU*/ false,
				/*useAttention*/ true, attnCfg);
			RG_LOG("EvalMatch: " << ckptDir << " loaded as ATTENTION era (obs " << p.obsSize << ")");
		} else {
			// Stage-B MLP era: V2Obs (frozen scalar standardization) + 1024^3 policy
			p.isAttn = false;
			p.obsSize = BotEnv::V2Obs::OBS_SIZE;
			LoadMlpObsStats(ckptDir, p.mean0, p.std0);

			GGL::PartialModelConfig policyConfig = {};
			policyConfig.layerSizes = { 1024, 1024, 1024 }; // BotMain Stage-B config
			policyConfig.addLayerNorm = false;

			p.iu = new GGL::InferUnit(
				p.MakeObsBuilder(), p.obsSize, new BotEnv::UnmaskedDefaultAction(),
				GGL::PartialModelConfig{}, policyConfig, ckptDir, /*useGPU*/ false);
			RG_LOG("EvalMatch: " << ckptDir << " loaded as MLP era (obs " << p.obsSize << ")");
		}

		return p;
	}

	// One 1v1 arena playing one episode at a time (mirrors EnvSet's step order,
	// minus rewards/event trackers, with per-policy obs routing)
	struct EvalArena {
		Arena* arena = NULL;
		GameState gs = {}, prevGs = {};
		bool havePrev = false;

		// One obs builder per POLICY (not per team: sides swap between episodes)
		ObsBuilder* obsA = NULL;
		ObsBuilder* obsB = NULL;

		GoalScoreCondition goalCond = {};
		BotEnv::TimeoutCondition timeoutCond;
		NoTouchCondition noTouchCond;

		KickoffState kickoff = {};

		bool active = false;
		bool blueIsA = true;
		int gameIdx = -1;
		int steps = 0; // 15 Hz decisions this episode -> survival time

		EvalArena(float timeoutSecs) : timeoutCond(timeoutSecs), noTouchCond(30.f) {}

		bool PolicyIsA(const Player& player) const {
			return (player.team == Team::BLUE) == blueIsA;
		}

		void StartEpisode(int newGameIdx) {
			gameIdx = newGameIdx;
			blueIsA = (newGameIdx % 2 == 0); // Alternate sides to cancel side bias
			active = true;
			steps = 0;

			kickoff.ResetArena(arena);
			gs = GameState(arena);
			havePrev = false;

			obsA->Reset(gs);
			obsB->Reset(gs);
			goalCond.Reset(gs);
			timeoutCond.Reset(gs);
			noTouchCond.Reset(gs);
		}
	};

	// Batched sampled inference for one policy: obs [n, obsSize] -> action indices [n]
	// --argmax makes OUR policies greedy. Default is sampling, which matches how
	// training collects. But Nexto always plays argmax (beta=1, its RLBot default),
	// so a sampled-vs-Nexto series handicaps us with off-actions at contact frames —
	// every Nexto number before 2026-08-12 was measured that way and understates us.
	bool g_argmaxOurs = false;

	std::vector<int> InferSampledActions(EvalPolicy& policy, const std::vector<float>& allObs) {
		int n = (int)(allObs.size() / policy.obsSize);
		RG_ASSERT((int64_t)n * policy.obsSize == (int64_t)allObs.size());
		if (n == 0)
			return {};

		RG_NO_GRAD;
		auto tObs = torch::tensor(allObs).reshape({ n, (int64_t)policy.obsSize });
		auto tMasks = torch::ones({ n, (int64_t)policy.iu->actionParser->GetActionAmount() }, torch::kBool);
		torch::Tensor tActions, tLogProbs;
		GGL::PPOLearner::InferActionsFromModels(
			*policy.iu->models, tObs, tMasks,
			/*deterministic*/ g_argmaxOurs, /*temperature*/ 1, /*halfPrec*/ false,
			&tActions, &tLogProbs);
		return GGL::TENSOR_TO_VEC<int>(tActions);
	}

	// Batched Nexto inference. allObs is the flat [q | kv | m] layout NextoObs emits;
	// it is split back into the (q, kv, m) tuple the TorchScript actor expects.
	// beta = 1 (RLBot default) => argmax, NOT sampling. Returns OUR lookup indices.
	// If outNextoIdx is non-null it also receives the raw pre-map Nexto indices.
	std::vector<int> InferNextoActions(EvalPolicy& policy, const std::vector<float>& allObs,
		std::vector<int>* outNextoIdx = NULL) {
		using NO = BotEnv::NextoObs;
		int n = (int)(allObs.size() / NO::OBS_SIZE);
		RG_ASSERT((int64_t)n * NO::OBS_SIZE == (int64_t)allObs.size());
		if (n == 0)
			return {};

		RG_NO_GRAD;
		auto flat = torch::tensor(allObs).reshape({ n, (int64_t)NO::OBS_SIZE });
		auto q = flat.slice(1, NO::Q_OFF, NO::KV_OFF).reshape({ n, 1, (int64_t)NO::Q_F }).contiguous();
		auto kv = flat.slice(1, NO::KV_OFF, NO::M_OFF)
			.reshape({ n, (int64_t)NO::NUM_ENTITIES, (int64_t)NO::KV_F }).contiguous();
		auto m = flat.slice(1, NO::M_OFF, NO::OBS_SIZE).contiguous();

		std::vector<torch::jit::IValue> inputs;
		inputs.push_back(c10::ivalue::Tuple::create({ q, kv, m }));
		auto outTuple = policy.nexto->forward(inputs).toTuple();
		auto logits = outTuple->elements()[0].toTensor().reshape({ n, 90 });

		auto rawIdx = GGL::TENSOR_TO_VEC<int>(logits.argmax(-1).to(torch::kInt32));
		RG_ASSERT((int)rawIdx.size() == n);
		if (outNextoIdx)
			*outNextoIdx = rawIdx;

		std::vector<int> mapped(n);
		for (int i = 0; i < n; i++)
			mapped[i] = policy.nextoActionMap[rawIdx[i]];
		return mapped;
	}

	// --- Cross-language obs parity support ---------------------------------------
	// Dumps the raw arena state (exactly the fields adapter.py::_encode_v2_state reads)
	// alongside the C++-built (q, kv, m) and the chosen action, so
	// tools/nexto_parity.py can rebuild the same obs with the Python builder and diff.
	json DumpNextoParityCase(const Player& self, const GameState& state,
		const std::vector<float>& obs, size_t obsOff, int nextoIdx, int mappedIdx) {
		using NO = BotEnv::NextoObs;
		json c;
		json players = json::array();
		int selfIdx = -1;
		for (int i = 0; i < (int)state.players.size(); i++) {
			const Player& p = state.players[i];
			if (p.carId == self.carId)
				selfIdx = i;
			Quat quat = Quat::FromRotMat(p.rotMat);
			int wheels = p.wheelsWithContact[0] + p.wheelsWithContact[1] + p.wheelsWithContact[2] + p.wheelsWithContact[3];
			json jp;
			jp["team"] = (int)p.team;
			jp["pos"] = { p.pos.x, p.pos.y, p.pos.z };
			jp["quat"] = { quat.w, quat.x, quat.y, quat.z };
			jp["vel"] = { p.vel.x, p.vel.y, p.vel.z };
			jp["ang_vel"] = { p.angVel.x, p.angVel.y, p.angVel.z };
			jp["boost"] = p.boost; // 0-100 (rlgym 2.0 scale)
			jp["is_demoed"] = (int)p.isDemoed;
			jp["on_ground"] = (int)(wheels >= 3);
			jp["has_flip"] = (int)(!p.hasDoubleJumped && !p.hasFlipped &&
				p.airTimeSinceJump < RLConst::DOUBLEJUMP_MAX_DELAY);
			jp["prev_action"] = std::vector<float>(p.prevAction.begin(), p.prevAction.end());
			players.push_back(jp);
		}
		c["players"] = players;
		c["self_index"] = selfIdx;
		c["ball"] = {
			{ "pos", { state.ball.pos.x, state.ball.pos.y, state.ball.pos.z } },
			{ "vel", { state.ball.vel.x, state.ball.vel.y, state.ball.vel.z } },
			{ "ang_vel", { state.ball.angVel.x, state.ball.angVel.y, state.ball.angVel.z } },
		};
		c["pad_timers"] = state.boostPadTimers;
		const float* o = obs.data() + obsOff;
		c["q"] = std::vector<float>(o + NO::Q_OFF, o + NO::KV_OFF);
		c["kv"] = std::vector<float>(o + NO::KV_OFF, o + NO::M_OFF);
		c["m"] = std::vector<float>(o + NO::M_OFF, o + NO::OBS_SIZE);
		c["nexto_action_index"] = nextoIdx;
		c["mapped_action_index"] = mappedIdx;
		return c;
	}

} // namespace

int RunEvalMatch(int argc, char* argv[]) {
	std::string dirA, dirB, evalOutPath;
	std::string nextoModelPath = NEXTO_DEFAULT_MODEL, nextoActionMapPath = NEXTO_DEFAULT_ACTION_MAP;
	std::string nextoParityOut; // Optional obs/action parity dump (see tools/nexto_parity.py)
	int nextoParityCount = 20, nextoParityStride = 137;
	int numGames = 24;
	int numArenas = 12;
	float timeoutSecs = 90.f;

	// argv[1] == "--eval-match"; the two checkpoint dirs follow ("nexto" for the Nexto bot)
	int positional = 0;
	for (int i = 2; i < argc; i++) {
		if (!strcmp(argv[i], "--games")) numGames = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--eval-out")) evalOutPath = argv[++i];
		else if (!strcmp(argv[i], "--arenas")) numArenas = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--timeout")) timeoutSecs = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--argmax")) g_argmaxOurs = true;
		else if (!strcmp(argv[i], "--nexto-model")) nextoModelPath = argv[++i];
		else if (!strcmp(argv[i], "--nexto-action-map")) nextoActionMapPath = argv[++i];
		else if (!strcmp(argv[i], "--nexto-parity-out")) nextoParityOut = argv[++i];
		else if (!strcmp(argv[i], "--nexto-parity-count")) nextoParityCount = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--nexto-parity-stride")) nextoParityStride = atoi(argv[++i]);
		else if (positional == 0) { dirA = argv[i]; positional++; }
		else if (positional == 1) { dirB = argv[i]; positional++; }
		else RG_ERR_CLOSE("EvalMatch: unexpected argument \"" << argv[i] << "\"");
	}
	if (dirA.empty() || dirB.empty()) {
		printf("Usage: BotTrain --eval-match <ckptDirA|nexto> <ckptDirB|nexto> --games N [--eval-out out.json] [--arenas M] [--timeout SECS]\n");
		return 1;
	}
	if (!nextoParityOut.empty() && dirA != NEXTO_NAME && dirB != NEXTO_NAME)
		RG_ERR_CLOSE("EvalMatch: --nexto-parity-out requires one side to be \"" << NEXTO_NAME << "\"");
	RG_ASSERT(numGames > 0);
	numArenas = std::min(numArenas, numGames);
	RG_ASSERT(numArenas > 0);

	// CPU-only, 2 threads (the GPU and remaining cores belong to the trainer)
	torch::set_num_threads(2);

	// Vary runs (torch's default CPU seed is fixed; sampling drives all variety)
	torch::manual_seed(std::random_device()());

	RocketSim::Init("/workspace/cpp/collision_meshes");

	EvalPolicy policyA = (dirA == NEXTO_NAME)
		? LoadNextoPolicy(nextoModelPath, nextoActionMapPath) : LoadEvalPolicy(dirA);
	EvalPolicy policyB = (dirB == NEXTO_NAME)
		? LoadNextoPolicy(nextoModelPath, nextoActionMapPath) : LoadEvalPolicy(dirB);

	// NextoObs fixes n_entities at 1v1 (2 players + ball + 34 pads) so the obs can be
	// stacked into one batch across arenas. Every arena built below is 1v1; NextoObs
	// asserts on the player count per step if that ever stops being true.

	// Build 1v1 arenas, each with its own per-policy obs builders
	std::vector<EvalArena*> arenas;
	int nextGame = 0;
	for (int i = 0; i < numArenas; i++) {
		auto* ea = new EvalArena(timeoutSecs);
		ea->arena = Arena::Create(GameMode::SOCCAR);
		ea->arena->AddCar(Team::BLUE);
		ea->arena->AddCar(Team::ORANGE);
		ea->obsA = policyA.MakeObsBuilder();
		ea->obsB = policyB.MakeObsBuilder();
		ea->StartEpisode(nextGame++);
		arenas.push_back(ea);
	}

	BotEnv::UnmaskedDefaultAction actionParser = {};

	int aWins = 0, bWins = 0, draws = 0;
	long long totalSteps = 0, aLossSteps = 0;
	int aLossCount = 0;
	int gamesDone = 0;
	auto tStart = std::chrono::steady_clock::now();

	json parityCases = json::array();
	int64_t paritySeen = 0;

	while (true) {
		// 1) Build obs, routed per player to that player's policy's obs builder
		std::vector<float> obsBatchA, obsBatchB;
		// (arenaIdx, playerIdx) refs in batch order, per policy
		std::vector<std::pair<int, int>> refsA, refsB;
		bool anyActive = false;
		for (int ai = 0; ai < (int)arenas.size(); ai++) {
			EvalArena& ea = *arenas[ai];
			if (!ea.active)
				continue;
			anyActive = true;
			for (int pi = 0; pi < (int)ea.gs.players.size(); pi++) {
				const Player& player = ea.gs.players[pi];
				bool isA = ea.PolicyIsA(player);
				ObsBuilder* builder = isA ? ea.obsA : ea.obsB;
				FList obs = builder->BuildObs(player, ea.gs);
				RG_ASSERT((int)obs.size() == (isA ? policyA : policyB).obsSize);
				if (isA) {
					obsBatchA += obs;
					refsA.push_back({ ai, pi });
				} else {
					obsBatchB += obs;
					refsB.push_back({ ai, pi });
				}
			}
		}
		if (!anyActive)
			break;

		// 2) Batched inference per policy (our policies sample; Nexto is argmax)
		std::vector<int> rawNextoA, rawNextoB;
		std::vector<int> actionsA = policyA.isNexto
			? InferNextoActions(policyA, obsBatchA, &rawNextoA) : InferSampledActions(policyA, obsBatchA);
		std::vector<int> actionsB = policyB.isNexto
			? InferNextoActions(policyB, obsBatchB, &rawNextoB) : InferSampledActions(policyB, obsBatchB);

		// 2b) Optional parity sampling: stride through the Nexto-controlled players so
		// the dumped cases come from many different arenas / game times / both sides
		if (!nextoParityOut.empty() && (int)parityCases.size() < nextoParityCount) {
			const auto& refs = policyA.isNexto ? refsA : refsB;
			const auto& obsBatch = policyA.isNexto ? obsBatchA : obsBatchB;
			const auto& raws = policyA.isNexto ? rawNextoA : rawNextoB;
			const auto& acts = policyA.isNexto ? actionsA : actionsB;
			for (int k = 0; k < (int)refs.size() && (int)parityCases.size() < nextoParityCount; k++) {
				if ((paritySeen++ % nextoParityStride) != 0)
					continue;
				const EvalArena& ea = *arenas[refs[k].first];
				parityCases.push_back(DumpNextoParityCase(
					ea.gs.players[refs[k].second], ea.gs, obsBatch,
					(size_t)k * BotEnv::NextoObs::OBS_SIZE, raws[k], acts[k]));
			}
		}

		// 3) Scatter action indices back to (arena, player)
		std::vector<std::vector<int>> arenaActionIdx(arenas.size());
		for (int ai = 0; ai < (int)arenas.size(); ai++)
			if (arenas[ai]->active)
				arenaActionIdx[ai].resize(arenas[ai]->gs.players.size(), -1);
		for (int k = 0; k < (int)refsA.size(); k++)
			arenaActionIdx[refsA[k].first][refsA[k].second] = actionsA[k];
		for (int k = 0; k < (int)refsB.size(); k++)
			arenaActionIdx[refsB[k].first][refsB[k].second] = actionsB[k];

		// 4) Step each arena (EnvSet order: copy prev, ResetBeforeStep, step, update)
		for (int ai = 0; ai < (int)arenas.size(); ai++) {
			EvalArena& ea = *arenas[ai];
			if (!ea.active)
				continue;

			auto actions = std::vector<Action>(ea.gs.players.size());
			auto carItr = ea.arena->_cars.begin();
			for (int pi = 0; pi < (int)ea.gs.players.size(); pi++, carItr++) {
				RG_ASSERT(arenaActionIdx[ai][pi] >= 0);
				Action action = actionParser.ParseAction(arenaActionIdx[ai][pi], ea.gs.players[pi], ea.gs);
				(*carItr)->controls = (CarControls)action;
				actions[pi] = action;
			}

			ea.prevGs = ea.gs;
			ea.gs.ResetBeforeStep();
			ea.arena->Step(8); // Tick skip 8 = 15 Hz decisions, action applied all 8 ticks

			ea.gs.UpdateFromArena(ea.arena, actions, ea.havePrev ? &ea.prevGs : NULL);
			ea.havePrev = true;
			ea.steps++;

			// All conditions are evaluated every step (they accumulate internally);
			// goal (normal terminal) takes priority over truncations
			bool goal = ea.goalCond.IsTerminal(ea.gs);
			bool timeout = ea.timeoutCond.IsTerminal(ea.gs);
			bool noTouch = ea.noTouchCond.IsTerminal(ea.gs);
			if (!goal && !timeout && !noTouch)
				continue;

			if (goal) {
				// Ball in +y half = orange net = blue scored (RS_TEAM_FROM_Y semantics,
				// same as PolicyVersionManager's skill matches)
				bool winnerIsBlue = ea.gs.ball.pos.y > 0;
				if (winnerIsBlue == ea.blueIsA)
					aWins++;
				else {
					bWins++;
					// Time A survived before conceding — the metric with real
					// resolution when A's win rate is near zero (e.g. vs Nexto).
					aLossSteps += ea.steps;
					aLossCount++;
				}
			} else {
				draws++;
			}
			totalSteps += ea.steps;
			gamesDone++;

			if (gamesDone % 8 == 0 || gamesDone == numGames) {
				double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
				RG_LOG("EvalMatch: " << gamesDone << "/" << numGames << " games (A=" << aWins <<
					" B=" << bWins << " D=" << draws << ", " << elapsed << " s)");
			}

			if (nextGame < numGames)
				ea.StartEpisode(nextGame++);
			else
				ea.active = false;
		}
	}

	double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
	RG_LOG("EvalMatch: finished " << numGames << " games in " << elapsed << " s");

	if (!nextoParityOut.empty()) {
		std::ofstream fOut(nextoParityOut);
		if (!fOut.good())
			RG_ERR_CLOSE("EvalMatch: can't write " << nextoParityOut);
		fOut << json{ { "cases", parityCases } }.dump();
		RG_LOG("EvalMatch: wrote " << parityCases.size() << " Nexto parity cases to " << nextoParityOut);
	}

	if (!evalOutPath.empty()) {
		json out = {
			{ "a_wins", aWins },
			{ "b_wins", bWins },
			{ "draws", draws },
			{ "games", numGames },
			{ "a", dirA },
			{ "b", dirB },
			// 15 Hz decisions -> seconds. avg_survival_s is over A's LOSSES only:
			// when A almost never wins, "how long until it concedes" is the only
			// metric with usable resolution.
			{ "avg_episode_s", numGames ? (double)totalSteps / numGames / 15.0 : 0.0 },
			{ "avg_survival_s", aLossCount ? (double)aLossSteps / aLossCount / 15.0 : 0.0 },
			{ "a_losses_timed", aLossCount },
		};
		std::ofstream fOut(evalOutPath);
		if (!fOut.good())
			RG_ERR_CLOSE("EvalMatch: can't write " << evalOutPath);
		fOut << out.dump(4);
		RG_LOG("EvalMatch: wrote " << evalOutPath);
	}

	// The one-line result contract (parsed by callers)
	printf("EVALMATCH A=%d B=%d D=%d\n", aWins, bWins, draws);
	fflush(stdout);

	return 0;
}
