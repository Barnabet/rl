#pragma once
#include "ExperienceBuffer.h";
#include <GigaLearnCPP/Util/Report.h>
#include <GigaLearnCPP/Util/Timer.h>
#include <GigaLearnCPP/PPO/PPOLearnerConfig.h>
#include <GigaLearnCPP/PPO/TransferLearnConfig.h>

#include "../Util/Models.h"

#include <torch/optim/adam.h>
#include <torch/nn/modules/loss.h>
#include <torch/nn/modules/container/sequential.h>

#include "ExperienceBuffer.h"

namespace GGL {

	// https://github.com/AechPro/rlgym-ppo/blob/main/rlgym_ppo/ppo/ppo_learner.py
	class PPOLearner {
	public:
		ModelSet models = {};
		ModelSet guidingPolicyModels = {};

		PPOLearnerConfig config;
		torch::Device device;

		PPOLearner(
			int obsSize, int numActions,
			PPOLearnerConfig config, torch::Device device
		);

		static void MakeModels(
			bool makeCritic,
			int obsSize, int numActions,
			PartialModelConfig sharedHeadConfig, PartialModelConfig policyConfig, PartialModelConfig criticConfig,
			torch::Device device,
			ModelSet& outModels,
			// Stage-C: when useAttention, the shared head is an AttentionModel built from
			// attentionConfig (sharedHeadConfig is ignored). When additionally
			// separateCriticTrunk && makeCritic, a second AttentionModel "critic_trunk"
			// is built and the critic path uses it instead of shared_head.
			bool useAttention = false, AttentionConfig attentionConfig = {},
			bool separateCriticTrunk = false
		);
		
		// If models is null, this->models will be used
		void InferActions(torch::Tensor obs, torch::Tensor actionMasks, torch::Tensor* outActions, torch::Tensor* outLogProbs, ModelSet* models = NULL);
		torch::Tensor InferCritic(torch::Tensor obs);

		// Numerics audit 2026-08-14: rerun collected states through the exact
		// training-forward configuration (fp32 weights, bf16 autocast if
		// bf16Learn) so stored logprobs match Learn()'s dtype path and epoch-0
		// PPO ratios are exactly 1. Called at collection time on the NEW
		// samples only (buffered samples keep their behavior-policy logprobs).
		torch::Tensor RecomputeLogProbs(torch::Tensor states, torch::Tensor actions, torch::Tensor actionMasks);

		// Perhaps they should be somewhere else? Should probably make an inference interface...
		static torch::Tensor InferPolicyProbsFromModels(
			ModelSet& models, 
			torch::Tensor obs, torch::Tensor actionMasks, 
			float temperature,
			bool halfPrec
		);
		static void InferActionsFromModels(
			ModelSet& models, 
			torch::Tensor obs, torch::Tensor actionMasks, 
			bool deterministic, float temperature, bool halfPrec,
			torch::Tensor* outActions, torch::Tensor* outLogProbs
		);

		void Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration);

		void TransferLearn(
			ModelSet& oldModels, 
			torch::Tensor newObs, torch::Tensor oldObs, 
			torch::Tensor newActionMasks, torch::Tensor oldActionMasks, 
			torch::Tensor actionMaps,
			Report& report, 
			const TransferLearnConfig& transferLearnConfig
		);

		void SaveTo(std::filesystem::path folderPath);
		void LoadFrom(std::filesystem::path folderPath);
		// BotEnv patch (--init-weights): load ONLY network weights (no optimizers)
		// from a checkpoint-format dir; strict — every model in the set must exist
		// there (SHARED_HEAD/POLICY/CRITIC_TRUNK/CRITIC for Stage-C w/ separate
		// critic trunk). Size-mismatch guard applies as usual.
		void InitWeightsFrom(std::filesystem::path folderPath);
		// log=false suppresses the per-call RG_LOG; the KL controller calls this every
		// iteration and would otherwise flood stagec.log (and break trend.py parsing).
		void SetLearningRates(float policyLR, float criticLR, bool log = true);

		ModelSet GetPolicyModels();
	};
}