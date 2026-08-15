#pragma once

#include "../Framework.h"

namespace GGL {
	enum class ModelOptimType {
		ADAM,
		ADAMW,
		ADAGRAD,
		RMSPROP,
		MAGSGD
	};

	enum class ModelActivationType {
		RELU,
		LEAKY_RELU,
		SIGMOID,
		TANH
	};

	// Doesn't include inputs or outputs
	struct PartialModelConfig {
		std::vector<int> layerSizes = {};
		ModelActivationType activationType = ModelActivationType::RELU;
		ModelOptimType optimType = ModelOptimType::ADAM;
		bool addLayerNorm = true;
		bool addOutputLayer = true;

		bool IsValid() const {
			return !layerSizes.empty();
		}
	};

	// Config for the Stage-C entity-attention shared head (see AttentionModel).
	// The obs is viewed as [numEntities, entFeats] entity slots + a numGlobals tail;
	// output embedding size is embedDim + numGlobals. POD-simple on purpose.
	struct AttentionConfig {
		int embedDim = 256;
		int numHeads = 4;
		int numLayers = 2;
		int ffMult = 4; // FF hidden size = embedDim * ffMult

		// Obs layout (must match the obs builder; no defaults on purpose)
		int numEntities = -1;
		int entFeats = -1;
		int numGlobals = -1;

		ModelOptimType optimType = ModelOptimType::ADAM;

		int NumOutputs() const {
			return embedDim + numGlobals;
		}

		bool IsValid() const {
			return
				embedDim > 0 && numHeads > 0 && (embedDim % numHeads == 0) &&
				numLayers > 0 && ffMult > 0 &&
				numEntities > 0 && entFeats > 0 && numGlobals >= 0;
		}
	};

	struct ModelConfig : PartialModelConfig {
		int numInputs = -1;
		int numOutputs = -1;

		bool IsValid() const {
			return PartialModelConfig::IsValid() && numInputs > 0 && (numOutputs > 0 || !addOutputLayer);
		}

		ModelConfig(const PartialModelConfig& partialConfig) : PartialModelConfig(partialConfig) {}
	};
}