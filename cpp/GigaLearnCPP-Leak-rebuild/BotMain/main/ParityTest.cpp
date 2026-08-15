// Cross-language parity test for V2Obs + exported policy.
// Usage: ParityTest <cases.json> <output.json> [modelsFolder]
//
// Reads test cases dumped by /workspace/bot/tools/parity_dump.py: each case is a
// raw replay frame + per-agent prev actions; loads the state into a RocketSim
// arena, builds the 210-dim V2Obs (raw + standardized), and (optionally) runs the
// exported policy (both via torch::jit::load and via GigaLearn's InferUnit path).
//
// Stage-C attention mode:
//   ParityTest --attn <cases.json> <output.json> <stagecCheckpointDir>
// Builds the 289-dim AttnObs for every agent of every case frame and runs the
// attention shared head + policy head (loaded via GigaLearn's own InferUnit /
// ModelSet::Load path) on it; emits obs + softmax probs + deterministic action.
// Compared against the Python loader by /workspace/bot/tools/attn_parity.py.
#include <BotEnv/V2Obs.h>
#include <BotEnv/AttnObs.h>
#include <BotEnv/AttnObsV3.h>
#include <BotEnv/AttnObsV4.h>
#include <BotEnv/ReplayFrames.h>
#include <BotEnv/UnmaskedDefaultAction.h>

#include <GigaLearnCPP/Util/InferUnit.h>
#include <GigaLearnCPP/PPO/PPOLearner.h>
#include <private/GigaLearnCPP/Util/Models.h>

#include <nlohmann/json.hpp>
#include <torch/script.h>
#include <torch/torch.h>

#include <chrono>
#include <cstring>
#include <fstream>

using namespace RLGC;
using json = nlohmann::json;

// Rebuild the arena/state for one dumped case and fill prev actions.
// Returns the arena (caller deletes); outputs the game state.
static Arena* BuildCaseState(const json& c, GameState& outState) {
	int playersPerTeam = c["players_per_team"];
	int n = playersPerTeam * 2;

	std::vector<float> frame = c["frame"].get<std::vector<float>>();
	BotEnv::FrameLayout layout(n);
	RG_ASSERT(frame.size() == layout.Width());

	Arena* arena = Arena::Create(GameMode::SOCCAR);
	for (int i = 0; i < playersPerTeam; i++)
		arena->AddCar(Team::BLUE);
	for (int i = 0; i < playersPerTeam; i++)
		arena->AddCar(Team::ORANGE);

	BotEnv::ApplyReplayFrame(arena, frame.data(), playersPerTeam);
	outState = GameState(arena);

	// Frame car index for (team, rankWithinTeam), in file order
	int frameIdxFor[2][3] = {};
	{
		int counts[2] = { 0, 0 };
		for (int i = 0; i < n; i++) {
			int team = (int)frame[layout.Car(i) + 1 + BotEnv::CarOffsets::TEAM_NUM];
			frameIdxFor[team][counts[team]++] = i;
		}
	}

	auto teamRankOf = [&](const Player& player) {
		int rank = 0;
		for (auto& other : outState.players)
			if (other.team == player.team && other.carId < player.carId)
				rank++;
		return rank;
	};
	for (auto& player : outState.players) {
		int fileIdx = frameIdxFor[(int)player.team][teamRankOf(player)];
		const float* act = frame.data() + layout.ActionsStart() + fileIdx * 8;
		for (int j = 0; j < 8; j++)
			player.prevAction[j] = act[j];
	}

	return arena;
}

static int TeamRankOf(const GameState& gs, const Player& player) {
	int rank = 0;
	for (auto& other : gs.players)
		if (other.team == player.team && other.carId < player.carId)
			rank++;
	return rank;
}

// Stage-C attention parity mode
static int RunAttnParity(const char* casesPath, const char* outPath, const char* modelsFolder) {
	RocketSim::Init("/workspace/cpp/collision_meshes");

	std::ifstream fIn(casesPath);
	RG_ASSERT(fIn.good());
	json cases = json::parse(fIn);

	// Trunk config from the checkpoint's arch marker
	std::ifstream archIn(std::filesystem::path(modelsFolder) / "arch.json");
	RG_ASSERT(archIn.good());
	json arch = json::parse(archIn);
	RG_ASSERT(arch["arch"] == "attn");

	GGL::AttentionConfig attnCfg = {};
	attnCfg.embedDim = arch["embedDim"];
	attnCfg.numHeads = arch["numHeads"];
	attnCfg.numLayers = arch["numLayers"];
	attnCfg.ffMult = arch["ffMult"];
	attnCfg.numEntities = arch["numEntities"];
	attnCfg.entFeats = arch["entFeats"];
	attnCfg.numGlobals = arch["numGlobals"];
	int obsSize = arch["obsSize"];
	// Obs version keyed off arch.json's obsSize, same rule as EvalMatch
	bool isV3 = (obsSize == BotEnv::AttnObsV3::OBS_SIZE);
	bool isV4 = (obsSize == BotEnv::AttnObsV4::OBS_SIZE);
	RG_ASSERT(isV3 || isV4 || obsSize == BotEnv::AttnObs::OBS_SIZE);
	auto makeObsBuilder = [&]() -> ObsBuilder* {
		if (isV4) return new BotEnv::AttnObsV4();
		if (isV3) return new BotEnv::AttnObsV3();
		return new BotEnv::AttnObs();
	};

	// Policy head sizes: from arch.json when present (arch-configurable era),
	// else BotMain's Stage-C production default 256x256
	GGL::PartialModelConfig policyConfig = {};
	if (arch.contains("policyHead"))
		policyConfig.layerSizes = arch["policyHead"].get<std::vector<int>>();
	else
		policyConfig.layerSizes = { 256, 256 };
	policyConfig.addLayerNorm = false;

	ObsBuilder* inferObs = makeObsBuilder();
	auto* inferUnit = new GGL::InferUnit(
		inferObs, obsSize, new BotEnv::UnmaskedDefaultAction(),
		GGL::PartialModelConfig{}, policyConfig, modelsFolder, false,
		true, attnCfg);

	json output = json::array();

	for (auto& c : cases["cases"]) {
		GameState gs = {};
		Arena* arena = BuildCaseState(c, gs);

		ObsBuilder* obsBuilder = makeObsBuilder();
		obsBuilder->Reset(gs);

		json caseOut = json::array();
		for (auto& player : gs.players) {
			FList obs = obsBuilder->BuildObs(player, gs);
			RG_ASSERT(obs.size() == obsSize);

			json agentOut = {};
			agentOut["team"] = (int)player.team;
			agentOut["rank"] = TeamRankOf(gs, player);
			agentOut["car_id"] = player.carId;
			agentOut["obs"] = obs;

			{
				torch::NoGradGuard noGrad;
				auto tObs = torch::tensor(obs).reshape({ 1, (int64_t)obs.size() });
				auto tMask = torch::ones({ 1, (int64_t)inferUnit->actionParser->GetActionAmount() }, torch::kBool);
				auto probs = GGL::PPOLearner::InferPolicyProbsFromModels(
					*inferUnit->models, tObs, tMask, 1, false).flatten();
				agentOut["probs"] = std::vector<float>(
					probs.data_ptr<float>(), probs.data_ptr<float>() + probs.numel());
			}

			// GigaLearn load-path check: deterministic action via InferUnit
			inferObs->Reset(gs);
			Action action = inferUnit->InferAction(player, gs, true);
			auto* parser = (BotEnv::UnmaskedDefaultAction*)inferUnit->actionParser;
			int actionIdx = -1;
			for (int a = 0; a < parser->actions.size(); a++) {
				bool same = true;
				for (int j = 0; j < 8; j++)
					same &= (parser->actions[a][j] == action[j]);
				if (same) { actionIdx = a; break; }
			}
			agentOut["infer_unit_action"] = actionIdx;

			caseOut.push_back(agentOut);
		}

		output.push_back(caseOut);
		delete obsBuilder;
		delete arena;
	}

	std::ofstream fOut(outPath);
	fOut << output.dump();
	RG_LOG("Wrote " << output.size() << " attention cases to " << outPath);

	return 0;
}

// Model-free obs dump: lets the obs parity gate run before any checkpoint of
// that obs version exists (the distill target needs the obs verified first).
//   ParityTest --obs-v3 <cases.json> <output.json>
//   ParityTest --obs-v4 <cases.json> <output.json>
static int RunObsDump(const char* casesPath, const char* outPath, bool v4) {
	RocketSim::Init("/workspace/cpp/collision_meshes");

	std::ifstream fIn(casesPath);
	RG_ASSERT(fIn.good());
	json cases = json::parse(fIn);

	const size_t obsSize = v4 ? BotEnv::AttnObsV4::OBS_SIZE : BotEnv::AttnObsV3::OBS_SIZE;

	json output = json::array();
	for (auto& c : cases["cases"]) {
		GameState gs = {};
		Arena* arena = BuildCaseState(c, gs);

		ObsBuilder* obsBuilder = v4 ? (ObsBuilder*)new BotEnv::AttnObsV4()
		                            : (ObsBuilder*)new BotEnv::AttnObsV3();
		obsBuilder->Reset(gs);

		json caseOut = json::array();
		for (auto& player : gs.players) {
			FList obs = obsBuilder->BuildObs(player, gs);
			RG_ASSERT(obs.size() == obsSize);
			json agentOut = {};
			agentOut["team"] = (int)player.team;
			agentOut["rank"] = TeamRankOf(gs, player);
			agentOut["car_id"] = player.carId;
			agentOut["obs"] = obs;
			caseOut.push_back(agentOut);
		}
		output.push_back(caseOut);
		delete obsBuilder;
		delete arena;
	}

	std::ofstream fOut(outPath);
	fOut << output.dump();
	RG_LOG("Wrote " << output.size() << " AttnObsV" << (v4 ? 4 : 3) << " obs cases to " << outPath);
	return 0;
}

// Distill pred-regen for the v1->v4 transform: re-simulates ball prediction
// for dumped BC ball states and emits AttnObsV4's 36 pred-derived globals
// [pred30, bounce5, scored1] via the SAME AppendBallPredGlobals code the
// training env runs.
//   ParityTest --pred-dump <in.bin> <out.bin>
// in.bin:  int64 N, then N x 9 f32 rows [pos xyz, vel xyz, angVel xyz] in UU,
//          ALREADY in the blue/mirrored frame (arena is y-symmetric, so
//          simulating the mirrored state == mirroring the simulated state).
// out.bin: N x 36 f32 rows, inverted=false.
static int RunPredDump(const char* inPath, const char* outPath) {
	RocketSim::Init("/workspace/cpp/collision_meshes");

	FILE* fIn = fopen(inPath, "rb");
	RG_ASSERT(fIn);
	int64_t n = 0;
	RG_ASSERT(fread(&n, sizeof(n), 1, fIn) == 1);
	RG_ASSERT(n >= 0);

	Arena* arena = Arena::Create(GameMode::SOCCAR);
	auto* tracker = new RocketSim::BallPredTracker(arena, BotEnv::AttnObsV4::NUM_PRED_TICKS);

	FILE* fOut = fopen(outPath, "wb");
	RG_ASSERT(fOut);

	float row[9];
	for (int64_t i = 0; i < n; i++) {
		RG_ASSERT(fread(row, sizeof(float), 9, fIn) == 9);
		BallState bs = {};
		bs.pos = Vec(row[0], row[1], row[2]);
		bs.vel = Vec(row[3], row[4], row[5]);
		bs.angVel = Vec(row[6], row[7], row[8]);
		tracker->ForceUpdateAllPred(bs);

		FList out = {};
		out.reserve(BotEnv::AttnObsV4::PRED_GLOBALS_F);
		BotEnv::AttnObsV4::AppendBallPredGlobals(out, tracker->predData, false);
		RG_ASSERT(out.size() == BotEnv::AttnObsV4::PRED_GLOBALS_F);
		fwrite(out.data(), sizeof(float), out.size(), fOut);

		if (i > 0 && (i % 250000) == 0)
			RG_LOG("pred-dump " << i << " / " << n);
	}
	fclose(fIn);
	fclose(fOut);
	delete tracker;
	delete arena;
	RG_LOG("Wrote " << n << " x " << BotEnv::AttnObsV4::PRED_GLOBALS_F
		<< " pred globals to " << outPath);
	return 0;
}

// Half-precision (RG_HALFPERC_TYPE = fp16) parity + speed check for the
// Stage-C attention path.
//   ParityTest --halfprec <stagecCheckpointDir> [batch=512] [iters=1000]
// Loads the checkpoint's shared_head + policy on CUDA, runs a seeded random
// batch of AttnObs-shaped obs (exists flags forced to valid 0/1 with the self
// token always present) through fp32 and half inference, reports max prob
// diff / argmax agreement / NaN count, then times batched prob inference in
// fp32-no-TF32, fp32-TF32 and half.
static int RunHalfPrecCheck(const char* modelsFolder, int batch, int iters) {
	RG_ASSERT(torch::cuda::is_available());
	RocketSim::Init("/workspace/cpp/collision_meshes");

	std::ifstream archIn(std::filesystem::path(modelsFolder) / "arch.json");
	RG_ASSERT(archIn.good());
	json arch = json::parse(archIn);
	RG_ASSERT(arch["arch"] == "attn");

	GGL::AttentionConfig attnCfg = {};
	attnCfg.embedDim = arch["embedDim"];
	attnCfg.numHeads = arch["numHeads"];
	attnCfg.numLayers = arch["numLayers"];
	attnCfg.ffMult = arch["ffMult"];
	attnCfg.numEntities = arch["numEntities"];
	attnCfg.entFeats = arch["entFeats"];
	attnCfg.numGlobals = arch["numGlobals"];
	int obsSize = arch["obsSize"];

	GGL::PartialModelConfig policyConfig = {};
	if (arch.contains("policyHead"))
		policyConfig.layerSizes = arch["policyHead"].get<std::vector<int>>();
	else
		policyConfig.layerSizes = { 256, 256 };
	policyConfig.addLayerNorm = false;

	auto* inferUnit = new GGL::InferUnit(
		new BotEnv::AttnObs(), obsSize, new BotEnv::UnmaskedDefaultAction(),
		GGL::PartialModelConfig{}, policyConfig, modelsFolder, true,
		true, attnCfg);
	int numActions = inferUnit->actionParser->GetActionAmount();

	// Seeded random obs; entity feature 0 is the exists flag the key-padding
	// mask is built from, so force it to {0,1} (self token always exists)
	torch::manual_seed(0x5C);
	auto obs = torch::randn({ batch, (int64_t)obsSize });
	for (int e = 0; e < attnCfg.numEntities; e++) {
		auto flag = (e == 0)
			? torch::ones({ batch })
			: torch::rand({ batch }).lt(0.75f).to(torch::kFloat);
		obs.index_put_({ torch::indexing::Slice(), e * attnCfg.entFeats }, flag);
	}
	obs = obs.to(torch::kCUDA);
	auto actionMasks = torch::ones({ batch, (int64_t)numActions }, torch::kBool).to(torch::kCUDA);

	RG_NO_GRAD;

	// Parity: pure-fp32 reference (TF32 off) vs half
	at::globalContext().setAllowTF32CuBLAS(false);
	at::globalContext().setAllowTF32CuDNN(false);
	auto probs32 = GGL::PPOLearner::InferPolicyProbsFromModels(*inferUnit->models, obs, actionMasks, 1, false);
	auto probs16 = GGL::PPOLearner::InferPolicyProbsFromModels(*inferUnit->models, obs, actionMasks, 1, true);

	int64_t nanCount = probs16.isnan().sum().item<int64_t>();
	float maxDiff = (probs32 - probs16).abs().max().item<float>();
	auto agree = probs32.argmax(1).eq(probs16.argmax(1)).to(torch::kFloat).mean().item<float>();
	RG_LOG("Half-precision parity (batch=" << batch << ", " << numActions << " actions):");
	RG_LOG("\tNaNs in half probs:   " << nanCount);
	RG_LOG("\tMax |prob diff|:      " << maxDiff);
	RG_LOG("\tArgmax agreement:     " << (agree * 100) << "%");
	bool pass = (nanCount == 0) && (maxDiff < 0.01f) && (agree > 0.99f);
	RG_LOG("\t=> " << (pass ? "PASS" : "FAIL"));

	// Benchmark: time `iters` batched prob inferences
	auto bench = [&](bool tf32, bool halfPrec) {
		at::globalContext().setAllowTF32CuBLAS(tf32);
		at::globalContext().setAllowTF32CuDNN(tf32);
		for (int i = 0; i < 50; i++) // Warmup (also builds/refreshes the half cache)
			GGL::PPOLearner::InferPolicyProbsFromModels(*inferUnit->models, obs, actionMasks, 1, halfPrec);
		torch::cuda::synchronize();
		auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < iters; i++)
			GGL::PPOLearner::InferPolicyProbsFromModels(*inferUnit->models, obs, actionMasks, 1, halfPrec);
		torch::cuda::synchronize();
		double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		return sec;
	};

	struct { const char* name; bool tf32, halfPrec; } cfgs[] = {
		{ "fp32 (TF32 off)", false, false },
		{ "fp32 (TF32 on) ", true,  false },
		{ "half (fp16)    ", true,  true  },
	};
	RG_LOG("Benchmark: " << iters << " forwards, batch " << batch << " (shared_head + policy + softmax):");
	for (auto& c : cfgs) {
		double sec = bench(c.tf32, c.halfPrec);
		RG_LOG("\t" << c.name << ": " <<
			(iters / sec) << " fwd/s (" << ((double)iters * batch / sec) << " obs/s, total " << sec << " s)");
	}

	// Leave TF32 on (matches InitTorchGlobalSettings)
	at::globalContext().setAllowTF32CuBLAS(true);
	at::globalContext().setAllowTF32CuDNN(true);
	return pass ? 0 : 1;
}

int main(int argc, char* argv[]) {
	if (argc >= 2 && !strcmp(argv[1], "--halfprec")) {
		if (argc < 3) {
			printf("Usage: ParityTest --halfprec <stagecCheckpointDir> [batch=512] [iters=1000]\n");
			return 1;
		}
		int batch = (argc > 3) ? atoi(argv[3]) : 512;
		int iters = (argc > 4) ? atoi(argv[4]) : 1000;
		return RunHalfPrecCheck(argv[2], batch, iters);
	}

	if (argc >= 2 && (!strcmp(argv[1], "--obs-v3") || !strcmp(argv[1], "--obs-v4"))) {
		if (argc < 4) {
			printf("Usage: ParityTest --obs-v3|--obs-v4 <cases.json> <output.json>\n");
			return 1;
		}
		return RunObsDump(argv[2], argv[3], !strcmp(argv[1], "--obs-v4"));
	}

	if (argc >= 2 && !strcmp(argv[1], "--pred-dump")) {
		if (argc < 4) {
			printf("Usage: ParityTest --pred-dump <in.bin> <out.bin>\n");
			return 1;
		}
		return RunPredDump(argv[2], argv[3]);
	}

	if (argc >= 2 && !strcmp(argv[1], "--attn")) {
		if (argc < 5) {
			printf("Usage: ParityTest --attn <cases.json> <output.json> <stagecCheckpointDir>\n");
			return 1;
		}
		return RunAttnParity(argv[2], argv[3], argv[4]);
	}

	if (argc < 3) {
		printf("Usage: ParityTest <cases.json> <output.json> [modelsFolder]\n");
		printf("       ParityTest --attn <cases.json> <output.json> <stagecCheckpointDir>\n");
		return 1;
	}

	RocketSim::Init("/workspace/cpp/collision_meshes");

	std::ifstream fIn(argv[1]);
	RG_ASSERT(fIn.good());
	json cases = json::parse(fIn);

	float mean0 = cases["mean0"], std0 = cases["std0"];

	bool haveModels = (argc > 3);
	torch::jit::script::Module policyJit;
	GGL::InferUnit* inferUnit = NULL;
	BotEnv::V2Obs* inferObs = NULL;
	if (haveModels) {
		policyJit = torch::jit::load(std::string(argv[3]) + "/POLICY.lt");
		policyJit.eval();

		GGL::PartialModelConfig policyConfig = {};
		policyConfig.layerSizes = { 1024, 1024, 1024 };
		policyConfig.addLayerNorm = false;
		inferObs = new BotEnv::V2Obs(mean0, std0);
		inferUnit = new GGL::InferUnit(
			inferObs, BotEnv::V2Obs::OBS_SIZE, new BotEnv::UnmaskedDefaultAction(),
			GGL::PartialModelConfig{}, policyConfig, argv[3], false);
	}

	json output = json::array();

	for (auto& c : cases["cases"]) {
		int playersPerTeam = c["players_per_team"];
		int n = playersPerTeam * 2;

		std::vector<float> frame = c["frame"].get<std::vector<float>>();
		BotEnv::FrameLayout layout(n);
		RG_ASSERT(frame.size() == layout.Width());

		Arena* arena = Arena::Create(GameMode::SOCCAR);
		for (int i = 0; i < playersPerTeam; i++)
			arena->AddCar(Team::BLUE);
		for (int i = 0; i < playersPerTeam; i++)
			arena->AddCar(Team::ORANGE);

		BotEnv::ApplyReplayFrame(arena, frame.data(), playersPerTeam);
		GameState gs = GameState(arena);

		// Frame car index for (team, rankWithinTeam), in file order
		int frameIdxFor[2][3] = {};
		{
			int counts[2] = { 0, 0 };
			for (int i = 0; i < n; i++) {
				int team = (int)frame[layout.Car(i) + 1 + BotEnv::CarOffsets::TEAM_NUM];
				frameIdxFor[team][counts[team]++] = i;
			}
		}

		// Set prev actions from the frame's action block, matched by (team, rank)
		auto teamRankOf = [&](const Player& player) {
			int rank = 0;
			for (auto& other : gs.players)
				if (other.team == player.team && other.carId < player.carId)
					rank++;
			return rank;
		};
		for (auto& player : gs.players) {
			int fileIdx = frameIdxFor[(int)player.team][teamRankOf(player)];
			const float* act = frame.data() + layout.ActionsStart() + fileIdx * 8;
			for (int j = 0; j < 8; j++)
				player.prevAction[j] = act[j];
		}

		BotEnv::V2Obs obsRawBuilder = BotEnv::V2Obs(NAN, NAN);
		BotEnv::V2Obs obsStdBuilder = BotEnv::V2Obs(mean0, std0);
		obsRawBuilder.Reset(gs);
		obsStdBuilder.Reset(gs);

		json caseOut = json::array();
		for (auto& player : gs.players) {
			FList obsRaw = obsRawBuilder.BuildObs(player, gs);
			FList obsStd = obsStdBuilder.BuildObs(player, gs);

			json agentOut = {};
			agentOut["team"] = (int)player.team;
			agentOut["rank"] = teamRankOf(player);
			agentOut["car_id"] = player.carId;
			agentOut["obs_raw"] = obsRaw;
			agentOut["obs_std"] = obsStd;

			if (haveModels) {
				torch::NoGradGuard noGrad;
				auto tObs = torch::tensor(obsStd).reshape({ 1, (int64_t)obsStd.size() });
				auto logits = policyJit.forward({ tObs }).toTensor();
				auto probs = torch::softmax(logits, -1).flatten();
				agentOut["probs"] = std::vector<float>(
					probs.data_ptr<float>(), probs.data_ptr<float>() + probs.numel());

				// GigaLearn load-path check: deterministic action via InferUnit
				inferObs->Reset(gs);
				Action action = inferUnit->InferAction(player, gs, true);
				// Recover the action index by table lookup
				auto* parser = (BotEnv::UnmaskedDefaultAction*)inferUnit->actionParser;
				int actionIdx = -1;
				for (int a = 0; a < parser->actions.size(); a++) {
					bool same = true;
					for (int j = 0; j < 8; j++)
						same &= (parser->actions[a][j] == action[j]);
					if (same) { actionIdx = a; break; }
				}
				agentOut["infer_unit_action"] = actionIdx;
			}

			caseOut.push_back(agentOut);
		}

		output.push_back(caseOut);
		delete arena;
	}

	std::ofstream fOut(argv[2]);
	fOut << output.dump();
	RG_LOG("Wrote " << output.size() << " cases to " << argv[2]);

	return 0;
}
