#pragma once
#include <RLGymCPP/BasicTypes/Lists.h>

#include "../Util/ModelConfig.h"

namespace GGL {

	// https://github.com/AechPro/rlgym-ppo/blob/main/rlgym_ppo/ppo/ppo_learner.py
	struct PPOLearnerConfig {

		int64_t tsPerItr = 50'000;
		int64_t batchSize = 50'000;
		int64_t miniBatchSize = 0; // Set to 0 to just use batchSize

		// Run learn-phase forward/loss in bf16 autocast (Ampere+ tensor cores).
		// Weights/optimizer stay fp32; backward runs outside autocast. ~1.9x on
		// learn compute (A4000 bench 2026-08-14). Off = bit-identical to before.
		bool bf16Learn = false;

		// BotEnv patch: rlgym-ppo experience reuse. 0 = replace the buffer every
		// iteration (original GigaLearn behavior). >0 = retain up to this many steps
		// FIFO; every iteration trains epochs x full-buffer, so with 3x tsPerItr each
		// sample gets ~3*epochs gradient passes over its 3-iteration lifetime.
		int64_t expBufferSize = 0;

		// On the last batch of the iteration, 
		//	if the amount of remaining experience exceeds the batch size, 
		//	all remaining experience is used as a larger batch.
		// This prevents experience loss due to batch size rounding.
		// This will only happen if the amount of remaining experience is < batchSize*2.
		bool overbatching = true;

		double maxEpisodeDuration = 120; // In seconds

		// Actions with the highest probability are always chosen, instead of being more likely
		// This will make your bot play better (usually), but is horrible for learning
		// Trying to run a PPO learn iteration with deterministic mode will throw an exception
		bool deterministic = false;

		// Use half-precision models for inference
		// This is much faster on GPU, not so much for CPU
		bool useHalfPrecision = false;

		PartialModelConfig policy, critic, sharedHead;

		// Stage-C entity-attention shared head (opt-in). When true, the shared head is
		// an AttentionModel built from `attention` (sharedHead.layerSizes is ignored)
		// and policy/critic are MLP heads over the [embedDim + numGlobals] embedding.
		bool useAttention = false;
		AttentionConfig attention = {};

		// When useAttention: give the critic its OWN attention trunk ("critic_trunk",
		// same AttentionConfig) instead of sharing shared_head with the policy.
		// Motivation: with a shared trunk, value-fitting captures the trunk
		// representation (and half the trunk's clip_grad_norm budget), starving
		// policy learning at bootstrap. The policy path (shared_head + policy) is
		// completely unaffected: versions/pool/Python export never see critic_trunk.
		bool separateCriticTrunk = false;

		int epochs = 2;
		float policyLR = 3e-4f; // Policy learning rate
		float criticLR = 3e-4f; // Critic learning rate

		// BotEnv patch: KL-TARGETED LR CONTROLLER.
		// PPO's real step size is measured in POLICY space (KL), not parameter space
		// (LR). The conversion between them is not constant: KL ~ (lr^2/2)*g'Fg, and
		// the Fisher information F of a categorical distribution grows like 1/p, so as
		// the policy sharpens the SAME parameter step produces a LARGER distribution
		// change. A fixed LR therefore drifts out of its useful band over a long run,
		// with nothing having changed. Measured on this project twice:
		//   - LR left at its 3e-4 bootstrap value for 460M steps -> KL 0.064, clip 0.41,
		//     and a 120M-step plateau that was a random walk, not a skill ceiling.
		//   - 660M-750M: KL drifted 0.020 -> 0.027 (entropy 0.53 -> 0.47) and all three
		//     progress meters went flat while the policy kept churning.
		// Both were fixed by hand by cutting LR. This closes the loop instead.
		// Set klTarget > 0 to enable; 0 keeps the exact legacy fixed-LR behaviour.
		// Target 0.018 is this project's OWN empirically-good band (the 460M-660M era
		// ran 0.018-0.020 and delivered the largest sustained climb on record), not the
		// textbook 0.01-0.02 midpoint.
		float klTarget = 0;             // 0 = disabled
		float klAdaptRate = 0.01f;      // Multiplicative LR nudge per iteration
		float klAdaptDeadband = 1.15f;  // Idle while klTarget/db < KL < klTarget*db
		float lrMin = 1e-5f;            // Controller floor
		float lrMax = 3e-4f;            // Controller ceiling

		float entropyScale = 0.018f; // The scale of the normalized entropy loss
		// Whether to ignore invalid actions in the entropy calculation.
		// True means that entropy will be determined only from available actions.
		// False means that entropy for unavailable actions will be zero, 
		//	meaning the entropy of the state is limited to the fraction of available actions in that state.
		bool maskEntropy = false; 

		float clipRange = 0.2f;
		
		// Temperature of the policy's softmax distribution
		float policyTemperature = 1;

		float gaeLambda = 0.95f;
		float gaeGamma = 0.99f;
		float rewardClipRange = 10; // Clip range for normalized rewards, set 0 to disable

		bool useGuidingPolicy = false;
		std::filesystem::path guidingPolicyPath = "guiding_policy/"; // Path of the guiding policy model(s)
		float guidingStrength = 0.03f;

		PPOLearnerConfig() {
			policy = {};
			policy.layerSizes = { 256, 256, 256 };
			critic = {};
			critic.layerSizes = { 256, 256, 256 };
			sharedHead = {};
			sharedHead.layerSizes = { 256 };
			sharedHead.addOutputLayer = false;
		}
	};
}