#include "PPOLearner.h"

#include <private/GigaLearnCPP/Util/AttentionModel.h>

#include <torch/nn/utils/convert_parameters.h>
#include <torch/nn/utils/clip_grad.h>
#include <torch/csrc/api/include/torch/serialize.h>
#include <public/GigaLearnCPP/Util/AvgTracker.h>

#include <cstring>

using namespace torch;

GGL::PPOLearner::PPOLearner(int obsSize, int numActions, PPOLearnerConfig _config, Device _device) : config(_config), device(_device) {

	InitTorchGlobalSettings(); // TF32 etc. (idempotent)

	if (config.miniBatchSize == 0)
		config.miniBatchSize = config.batchSize;

	if (config.batchSize % config.miniBatchSize != 0)
		RG_ERR_CLOSE("PPOLearner: config.batchSize (" << config.batchSize << ") must be a multiple of config.miniBatchSize (" << config.miniBatchSize << ")");

	MakeModels(true, obsSize, numActions, config.sharedHead, config.policy, config.critic, device, models,
		config.useAttention, config.attention, config.separateCriticTrunk);

	SetLearningRates(config.policyLR, config.criticLR);

	// BotEnv patch: read back the ACTUAL param-group learning rates (the optimizers
	// are constructed with lr=0 in Models.cpp:33 and rely on SetOptimizerLR)
	for (auto model : this->models) {
		for (auto& group : model->optim->param_groups()) {
			double lr = NAN;
			if (auto* adam = dynamic_cast<torch::optim::AdamOptions*>(&group.options()))
				lr = adam->lr();
			RG_LOG("OptimCheck/" << model->modelName << ": paramGroup lr=" << lr <<
				" numParams=" << group.params().size());
		}
	}

	// Print param counts
	RG_LOG("Model parameter counts:");
	uint64_t total = 0;
	for (auto model : this->models) {
		uint64_t count = model->GetParamCount();
		RG_LOG("\t\"" << model->modelName << "\": " << Utils::NumToStr(count));
		total += count;
	}
	RG_LOG("\t[Total]: " << Utils::NumToStr(total));

	if (config.useGuidingPolicy) {
		RG_LOG("Guiding policy enabled, loading from " << config.guidingPolicyPath << "...");
		MakeModels(false, obsSize, numActions, config.sharedHead, config.policy, config.critic, device, guidingPolicyModels,
			config.useAttention, config.attention);
		guidingPolicyModels.Load(config.guidingPolicyPath, false, false);
	}
}

void GGL::PPOLearner::MakeModels(
	bool makeCritic,
	int obsSize, int numActions,
	PartialModelConfig sharedHeadConfig, PartialModelConfig policyConfig, PartialModelConfig criticConfig,
	torch::Device device,
	ModelSet& outModels,
	bool useAttention, AttentionConfig attentionConfig,
	bool separateCriticTrunk) {

	ModelConfig fullPolicyConfig = policyConfig;
	fullPolicyConfig.numInputs = obsSize;
	fullPolicyConfig.numOutputs = numActions;

	ModelConfig fullCriticConfig = criticConfig;
	fullCriticConfig.numInputs = obsSize;
	fullCriticConfig.numOutputs = 1;

	if (useAttention) {
		// Stage-C: entity-attention shared head; MLP heads over [embedDim + numGlobals].
		AttentionModel* attnModel = new AttentionModel("shared_head", attentionConfig, obsSize, device);

		fullPolicyConfig.numInputs = attnModel->config.numOutputs;
		fullCriticConfig.numInputs = attnModel->config.numOutputs;

		outModels.Add(attnModel);

		// Optional second trunk owned by the critic path only (saved as
		// CRITIC_TRUNK.lt; excluded from GetPolicyModels, so versions/pool/Python
		// export are untouched). Prevents value-fitting from capturing the policy's
		// trunk representation at bootstrap.
		if (makeCritic && separateCriticTrunk)
			outModels.Add(new AttentionModel("critic_trunk", attentionConfig, obsSize, device));
	} else if (sharedHeadConfig.IsValid()) {

		ModelConfig fullSharedHeadConfig = sharedHeadConfig;
		fullSharedHeadConfig.numInputs = obsSize;
		fullSharedHeadConfig.numOutputs = 0;

		RG_ASSERT(!sharedHeadConfig.addOutputLayer);

		fullPolicyConfig.numInputs = fullSharedHeadConfig.layerSizes.back();
		fullCriticConfig.numInputs = fullSharedHeadConfig.layerSizes.back();

		outModels.Add(new Model("shared_head", fullSharedHeadConfig, device));
	}

	// Numerics audit 2026-08-14: the heads consume raw obs globals (attention
	// path concatenates them after the trunk latent) — keep them in true fp32
	// under bf16 autocast so positions/timers don't round before the first Linear.
	Model* policyModel = new Model("policy", fullPolicyConfig, device);
	policyModel->forceFp32UnderAutocast = true;
	outModels.Add(policyModel);

	if (makeCritic) {
		Model* criticModel = new Model("critic", fullCriticConfig, device);
		criticModel->forceFp32UnderAutocast = true;
		outModels.Add(criticModel);
	}
}

torch::Tensor GGL::PPOLearner::InferPolicyProbsFromModels(
	ModelSet& models,
	torch::Tensor obs, torch::Tensor actionMasks,
	float temperature, bool halfPrec) {

	actionMasks = actionMasks.to(torch::kBool);

	constexpr float ACTION_MIN_PROB = 1e-11f;
	constexpr float ACTION_DISABLED_LOGIT = -1e10f;

	if (models["shared_head"])
		obs = models["shared_head"]->Forward(obs, halfPrec);

	auto logits = models["policy"]->Forward(obs, halfPrec) / temperature;

	auto result = torch::softmax(logits + ACTION_DISABLED_LOGIT * actionMasks.logical_not(), -1);
	return result.view({ -1, models["policy"]->config.numOutputs }).clamp(ACTION_MIN_PROB, 1);
}

void GGL::PPOLearner::InferActionsFromModels(
	ModelSet& models,
	torch::Tensor obs, torch::Tensor actionMasks, 
	bool deterministic, float temperature, bool halfPrec,
	torch::Tensor* outActions, torch::Tensor* outLogProbs) {

	auto probs = InferPolicyProbsFromModels(models, obs, actionMasks, temperature, halfPrec);

	if (deterministic) {
		auto action = probs.argmax(1);
		if (outActions)
			*outActions = action.flatten();
	} else {
		auto action = torch::multinomial(probs, 1, true);
		auto logProb = torch::log(probs).gather(-1, action);
		if (outActions)
			*outActions = action.flatten();

		if (outLogProbs)
			*outLogProbs = logProb.flatten();
	}
}

void GGL::PPOLearner::InferActions(torch::Tensor obs, torch::Tensor actionMasks, torch::Tensor* outActions, torch::Tensor* outLogProbs, ModelSet* models) {
	InferActionsFromModels(models ? *models : this->models, obs, actionMasks, config.deterministic, config.policyTemperature, config.useHalfPrecision, outActions, outLogProbs);
}

torch::Tensor GGL::PPOLearner::InferCritic(torch::Tensor obs) {

	// Separate critic trunk (if present) supersedes the shared head on the
	// critic path; policy inference never touches critic_trunk
	Model* trunk = models["critic_trunk"];
	if (!trunk)
		trunk = models["shared_head"];

	// Numerics audit 2026-08-14: never the fp16 inference cache here. Every
	// external caller is the GAE/value-target pass, where fp16 value ulp is
	// 4-5x a fine-shaping reward step and lands directly in the advantages.
	// fp32 (TF32 matmuls) at consumption time is cheap; action inference in
	// rollout keeps its fp16 cache.
	if (trunk)
		obs = trunk->Forward(obs, false);

	return models["critic"]->Forward(obs, false).flatten();
}

torch::Tensor GGL::PPOLearner::RecomputeLogProbs(torch::Tensor states, torch::Tensor actions, torch::Tensor actionMasks) {
	RG_NO_GRAD;

	// Numerics audit 2026-08-14: rollout logprobs come from the fp16 inference
	// cache, but Learn() forwards run through fp32 master weights (bf16
	// autocast when --bf16). The dtype mismatch puts a permanent noise floor
	// under the PPO ratio that randomly flips gradient signs on
	// small-advantage samples. Rerunning the collected states through the
	// exact training-forward configuration makes epoch-0 ratios exactly 1;
	// buffered samples from older iterations keep their (recomputed-at-their-
	// collection-time) behavior-policy logprobs, so importance sampling for
	// experience reuse is untouched.
	int64_t n = states.size(0);
	auto out = torch::zeros({ n });
	int64_t step = (config.miniBatchSize > 0 && !device.is_cpu()) ? config.miniBatchSize : n;
	for (int64_t start = 0; start < n; start += step) {
		int64_t stop = RS_MIN(start + step, n);
		auto obs = states.slice(0, start, stop).to(device, true, true);
		auto masks = actionMasks.slice(0, start, stop).to(device, true, true);
		auto acts = actions.slice(0, start, stop).to(device, true, true);

		if (config.bf16Learn)
			RG_AUTOCAST_ON();
		auto probs = InferPolicyProbsFromModels(models, obs, masks, config.policyTemperature, false);
		auto logProbs = probs.log().gather(-1, acts.unsqueeze(-1)).flatten();
		if (config.bf16Learn)
			RG_AUTOCAST_OFF();

		out.slice(0, start, stop).copy_(logProbs.to(torch::kFloat).cpu(), true);
	}
	return out;
}

torch::Tensor ComputeEntropy(torch::Tensor probs, torch::Tensor actionMasks, bool maskEntropy) {
	// Compute log probs and entropy
	auto entropy = -(probs.log() * probs).sum(-1);

	if (maskEntropy) {
		// Account for action masking in entropy
		// We will effectively narrow the entropy to the scope of the valid actions
		// This way states with more masked actions don't just have inherently lower entropy
		entropy /= actionMasks.to(torch::kFloat32).sum(-1).log();
	} else {
		entropy /= logf(actionMasks.size(-1));
	}

	return entropy.mean();
}

void GGL::PPOLearner::Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
	auto mseLoss = torch::nn::MSELoss();

	MutAvgTracker
		avgEntropy,
		avgDivergence,
		avgPolicyLoss,
		avgRelEntropyLoss,
		avgCriticLoss,
		avgGuidingLoss,
		avgRatio,
		avgClip;

	// Save parameters first
	auto policyBefore = models["policy"]->CopyParams();
	auto criticBefore = models["critic"]->CopyParams();

	bool trainPolicy = config.policyLR != 0;
	bool trainCritic = config.criticLR != 0;
	bool trainSharedHead = models["shared_head"] && (trainPolicy || trainCritic);

	// GPU-side accumulators for per-minibatch diagnostics. The old code called
	// .item<float>() ~6x per minibatch (~96 pipeline stalls per iteration at
	// mb 6250); these accumulate on-device and sync ONCE after the epoch loop.
	// Math-identical: only when the scalars are read changes.
	torch::Tensor accEntropy, accRatio, accPolicyLoss, accRelEnt, accDivergence, accClip, accCriticLoss;
	int64_t accCountP = 0, accCountC = 0;
	auto fnAcc = [](torch::Tensor& acc, torch::Tensor v) {
		v = v.detach();
		acc = acc.defined() ? acc + v : v;
	};

	for (int epoch = 0; epoch < config.epochs; epoch++) {

		// Get randomly-ordered timesteps for PPO
		auto batches = experience.GetAllBatchesShuffled(config.batchSize, config.overbatching);

		for (auto& batch : batches) {
			auto batchActs = batch.actions;
			auto batchOldProbs = batch.logProbs;
			auto batchObs = batch.states;
			auto batchActionMasks = batch.actionMasks;
			auto batchTargetValues = batch.targetValues;
			auto batchAdvantages = batch.advantages;

			// BotEnv BUGFIX: iterate the ACTUAL batch length. With overbatching the last
			// batch is larger than config.batchSize, and the old loop (to config.batchSize)
			// silently dropped the tail samples from every update.
			int64_t curBatchLength = batchObs.size(0);

			auto fnRunMinibatch = [&](int64_t start, int64_t stop) {

				float batchSizeRatio = (stop - start) / (float)curBatchLength;

				// Send everything to the device and enforce correct shapes
				auto acts = batchActs.slice(0, start, stop).to(device, true, true);
				auto obs = batchObs.slice(0, start, stop).to(device, true, true);
				auto actionMasks = batchActionMasks.slice(0, start, stop).to(device, true, true);
				
				auto advantages = batchAdvantages.slice(0, start, stop).to(device, true, true);
				auto oldProbs = batchOldProbs.slice(0, start, stop).to(device, true, true);
				auto targetValues = batchTargetValues.slice(0, start, stop).to(device, true, true);

				// bf16 autocast covers forward + loss only; backward runs after
				// RG_AUTOCAST_OFF below (standard AMP pattern, no scaler for bf16)
				if (config.bf16Learn)
					RG_AUTOCAST_ON();

				torch::Tensor probs, logProbs, entropy, ratio, clipped, policyLoss, ppoLoss;
				if (trainPolicy) {

					// Get policy log probs and entropy
					{
						probs = InferPolicyProbsFromModels(models, obs, actionMasks, config.policyTemperature, false);
						logProbs = probs.log().gather(-1, acts.unsqueeze(-1));
						entropy = ComputeEntropy(probs, actionMasks, config.maskEntropy);
						fnAcc(accEntropy, entropy);
					}

					logProbs = logProbs.view_as(oldProbs);

					// Compute PPO loss
					ratio = exp(logProbs - oldProbs);
					fnAcc(accRatio, ratio.mean());
					clipped = clamp(
						ratio, 1 - config.clipRange, 1 + config.clipRange
					);

					// Compute policy loss
					policyLoss = -min(
						ratio * advantages, clipped * advantages
					).mean();
					fnAcc(accPolicyLoss, policyLoss);
					fnAcc(accRelEnt, entropy.detach() * config.entropyScale / policyLoss.detach());
					accCountP++;

					ppoLoss = (policyLoss - entropy * config.entropyScale) * batchSizeRatio;

					if (config.useGuidingPolicy) {
						torch::Tensor guidingProbs;
						{
							RG_NO_GRAD;
							guidingProbs = InferPolicyProbsFromModels(guidingPolicyModels, obs, actionMasks, config.policyTemperature, config.useHalfPrecision);
						}

						auto guidingLoss = (guidingProbs - probs).abs().mean();
						avgGuidingLoss.Add(guidingLoss.detach().cpu().item<float>());
						// Numerics audit 2026-08-14: scale by batchSizeRatio like every
						// other loss term, or gradient accumulation over minibatches
						// sums (not averages) it -> ~batch/minibatch x too strong.
						guidingLoss = guidingLoss * config.guidingStrength * batchSizeRatio;
						ppoLoss = ppoLoss + guidingLoss;
					}
				}

				torch::Tensor criticLoss;
				if (trainCritic) {
					auto vals = InferCritic(obs);

					// Compute value loss
					vals = vals.view_as(targetValues);
					criticLoss = mseLoss(vals, targetValues) * batchSizeRatio;
					fnAcc(accCriticLoss, criticLoss);
					accCountC++;
				}

				if (trainPolicy) {
					// Compute KL divergence & clip fraction using SB3 method for reporting;
					{
						RG_NO_GRAD;

						auto logRatio = logProbs - oldProbs;
						auto klTensor = (exp(logRatio) - 1) - logRatio;
						fnAcc(accDivergence, klTensor.mean());

						fnAcc(accClip, mean((abs(ratio - 1) > config.clipRange).to(kFloat)));
					}
				}

				if (config.bf16Learn)
					RG_AUTOCAST_OFF();

				if (trainPolicy && trainCritic) {
					auto combinedLoss = ppoLoss + criticLoss;
					combinedLoss.backward();
				} else {
					if (trainPolicy)
						ppoLoss.backward();
					if (trainCritic)
						criticLoss.backward();
				}
			};

			
			if (device.is_cpu()) {
				// Just run one minibatch
				fnRunMinibatch(0, curBatchLength);
			} else {
				for (int64_t mbs = 0; mbs < curBatchLength; mbs += config.miniBatchSize) {
					int64_t start = mbs;
					int64_t stop = RS_MIN(start + config.miniBatchSize, curBatchLength);
					fnRunMinibatch(start, stop);
				}
			}

			if (trainPolicy)
				nn::utils::clip_grad_norm_(models["policy"]->parameters(), 0.5f);
			if (trainCritic)
				nn::utils::clip_grad_norm_(models["critic"]->parameters(), 0.5f);

			if (trainSharedHead)
				nn::utils::clip_grad_norm_(models["shared_head"]->parameters(), 0.5f);

			// Separate critic trunk gets its own full clip budget (its gradients
			// come only from the critic loss)
			if (trainCritic && models["critic_trunk"])
				nn::utils::clip_grad_norm_(models["critic_trunk"]->parameters(), 0.5f);

			models.StepOptims();
		}
	}

	// Single GPU sync for all per-minibatch diagnostics accumulated above.
	// Add(sum, count) preserves the exact same averages as per-minibatch Add().
	if (accCountP > 0) {
		auto stats = torch::stack({ accEntropy, accRatio, accPolicyLoss, accRelEnt, accDivergence, accClip })
			.to(torch::kFloat).cpu();
		auto s = stats.accessor<float, 1>();
		avgEntropy.Add(s[0], accCountP);
		avgRatio.Add(s[1], accCountP);
		avgPolicyLoss.Add(s[2], accCountP);
		avgRelEntropyLoss.Add(s[3], accCountP);
		avgDivergence.Add(s[4], accCountP);
		avgClip.Add(s[5], accCountP);
	}
	if (accCountC > 0)
		avgCriticLoss.Add(accCriticLoss.to(torch::kFloat).cpu().item<float>(), accCountC);

	// Compute magnitude of updates made to the policy and value estimator
	auto policyAfter = models["policy"]->CopyParams();
	auto criticAfter = models["critic"]->CopyParams();

	float policyUpdateMagnitude = (policyBefore - policyAfter).norm().item<float>();
	float criticUpdateMagnitude = (criticBefore - criticAfter).norm().item<float>();

	// Assemble and return report
	report["Policy Entropy"] = avgEntropy.Get();
	report["Mean KL Divergence"] = avgDivergence.Get();
	report["Mean PPO Ratio"] = avgRatio.Get(); // BotEnv patch: was computed but never reported
	if (!isFirstIteration) {
		// These metrics give bad data on the first iteration, which will mess up graph scaling
		// So we'll just skip them for the first iteration
		report["Policy Loss"] = avgPolicyLoss.Get();
		report["Policy Relative Entropy Loss"] = avgRelEntropyLoss.Get();
		report["Critic Loss"] = avgCriticLoss.Get();

		if (config.useGuidingPolicy)
			report["Guiding Loss"] = avgGuidingLoss.Get();

		report["SB3 Clip Fraction"] = avgClip.Get();
		report["Policy Update Magnitude"] = policyUpdateMagnitude;
		report["Critic Update Magnitude"] = criticUpdateMagnitude;
	}

	// BotEnv patch: KL-targeted LR controller (see PPOLearnerConfig::klTarget).
	// Skipped on the first iteration because KL is meaningless there (the report
	// block above skips its own metrics for the same reason).
	if (config.klTarget > 0 && !isFirstIteration) {
		float kl = avgDivergence.Get();
		float scale = 1;
		if (kl > config.klTarget * config.klAdaptDeadband)
			scale = 1 - config.klAdaptRate; // Overshooting the trust region -> smaller steps
		else if (kl < config.klTarget / config.klAdaptDeadband)
			scale = 1 + config.klAdaptRate; // Leaving progress on the table -> larger steps

		if (scale != 1) {
			// Preserve the policy:critic LR ratio the run was configured with, so this
			// stays a pure step-size controller and does not silently retune the critic
			// relative to the policy.
			float lrRatio = (config.policyLR > 0) ? (config.criticLR / config.policyLR) : 1;
			float newPolicyLR = RS_CLAMP(config.policyLR * scale, config.lrMin, config.lrMax);
			SetLearningRates(newPolicyLR, newPolicyLR * lrRatio, false);
		}
		report["Adaptive LR"] = config.policyLR;
		report["Adaptive LR Target KL"] = config.klTarget;
	}
}

void GGL::PPOLearner::TransferLearn(
	ModelSet& oldModels,
	torch::Tensor newObs, torch::Tensor oldObs,
	torch::Tensor newActionMasks, torch::Tensor oldActionMasks,
	torch::Tensor actionMaps,
	Report& report,
	const TransferLearnConfig& tlConfig
) {

	torch::Tensor oldProbs;
	{ // No grad for old model inference
		RG_NO_GRAD;
		oldProbs = InferPolicyProbsFromModels(oldModels, oldObs, oldActionMasks, config.policyTemperature, config.useHalfPrecision);
		report["Old Policy Entropy"] = ComputeEntropy(oldProbs, oldActionMasks, config.maskEntropy).detach().cpu().item<float>();

		if (actionMaps.defined())
			oldProbs = oldProbs.gather(1, actionMaps);
	}

	for (auto& model : GetPolicyModels())
		model->SetOptimLR(tlConfig.lr);

	auto policyBefore = models["policy"]->CopyParams();
	
	for (int i = 0; i < tlConfig.epochs; i++) {
		torch::Tensor newProbs = InferPolicyProbsFromModels(models, newObs, newActionMasks, config.policyTemperature, false);

		// Non-summative KL div	loss
		torch::Tensor transferLearnLoss;
		if (tlConfig.useKLDiv) {
			transferLearnLoss = (oldProbs * torch::log(oldProbs / newProbs)).abs();
		} else {
			transferLearnLoss = (oldProbs - newProbs).abs();
		}
		transferLearnLoss = transferLearnLoss.pow(tlConfig.lossExponent);
		transferLearnLoss = transferLearnLoss.mean();
		transferLearnLoss *= tlConfig.lossScale;

		if (i == 0) {
			RG_NO_GRAD;
			torch::Tensor matchingActionsMask = (newProbs.detach().argmax(-1) == oldProbs.detach().argmax(-1));
			report["Transfer Learn Accuracy"] = matchingActionsMask.to(torch::kFloat).mean().cpu().item<float>();
			report["Transfer Learn Loss"] = transferLearnLoss.detach().cpu().item<float>();

			report["Policy Entropy"] = ComputeEntropy(newProbs, newActionMasks, config.maskEntropy).detach().cpu().item<float>();
		}

		transferLearnLoss.backward();

		models.StepOptims();
	}

	auto policyAfter = models["policy"]->CopyParams();
	report["Policy Update Magnitude"] = (policyBefore - policyAfter).norm().item<float>();
}

void GGL::PPOLearner::SaveTo(std::filesystem::path folderPath) {
	models.Save(folderPath);
}

void GGL::PPOLearner::LoadFrom(std::filesystem::path folderPath)  {
	if (!std::filesystem::is_directory(folderPath))
		RG_ERR_CLOSE("PPOLearner:LoadFrom(): Path " << folderPath << " is not a valid directory");

	models.Load(folderPath, true, true);

	SetLearningRates(config.policyLR, config.criticLR);
}

void GGL::PPOLearner::InitWeightsFrom(std::filesystem::path folderPath) {
	if (!std::filesystem::is_directory(folderPath))
		RG_ERR_CLOSE("PPOLearner:InitWeightsFrom(): Path " << folderPath << " is not a valid directory");

	// allowNotExist=false: a partial warm start (e.g. missing CRITIC_TRUNK.lt) is
	// almost certainly a mistake — fail loudly instead of silently random-initing
	models.Load(folderPath, false, /*loadOptims=*/false);

	SetLearningRates(config.policyLR, config.criticLR);
}

void GGL::PPOLearner::SetLearningRates(float policyLR, float criticLR, bool log) {
	config.policyLR = policyLR;
	config.criticLR = criticLR;

	models["policy"]->SetOptimLR(policyLR);
	models["critic"]->SetOptimLR(criticLR);

	if (models["shared_head"])
		models["shared_head"]->SetOptimLR(RS_MIN(policyLR, criticLR));

	if (models["critic_trunk"])
		models["critic_trunk"]->SetOptimLR(criticLR);

	if (log)
		RG_LOG("PPOLearner: " << RS_STR(std::scientific << "Set learning rate to [" << policyLR << ", " << criticLR << "]"));
}

GGL::ModelSet GGL::PPOLearner::GetPolicyModels() {
	ModelSet result = {};
	for (Model* model : models) {
		// strcmp (not pointer compare): critic-side models must never leak into
		// policy versions, the opponent pool, or the skill tracker
		if (!strcmp(model->modelName, "critic") || !strcmp(model->modelName, "critic_trunk"))
			continue;

		result.Add(model);
	}
	return result;
}