#pragma once
// Stage-C entity-attention shared head (EARL/Necto-style), an alternative to the
// flat-MLP shared head (see /workspace/cpp/ATTENTION_PLAN.md).
//
// The flat obs vector is viewed as [numEntities, entFeats] entity slots followed
// by a numGlobals tail. Entities are encoded with a Linear layer, run through
// numLayers pre-LN transformer blocks (MultiheadAttention + FF, residuals) with a
// key-padding mask built from each entity's exists flag (feature 0), then the
// SELF token (index 0) is taken as the pooled embedding and concatenated with the
// globals tail: output is [B, embedDim + numGlobals].
//
// Checkpoint format: SHARED_HEAD.lt is torch::save() of the inner AttentionNet
// module, so Python can torch.jit.load it and read named_parameters with names
// "encoder.*", "blocks.<i>.{ln1,attn,ff1,ff2,ln2}.*", "ln_final.*"
// (see Policy.from_cpp_dir in /workspace/bot/botlib/eval.py).
#include "Models.h"

#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/container/modulelist.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/normalization.h>

namespace GGL {

	// One pre-LN transformer encoder block: x += attn(ln1(x)); x += ff(ln2(x))
	struct AttentionBlockImpl : torch::nn::Module {
		torch::nn::LayerNorm ln1 = nullptr, ln2 = nullptr;
		torch::nn::MultiheadAttention attn = nullptr;
		torch::nn::Linear ff1 = nullptr, ff2 = nullptr;

		AttentionBlockImpl(int embedDim, int numHeads, int ffMult);

		// x: [numEntities, B, embedDim], keyPadMask: [B, numEntities] bool (true = ignore)
		torch::Tensor forward(torch::Tensor x, torch::Tensor keyPadMask);

		// Manual equivalent of attn->forward(h, h, h, keyPadMask, false) using the
		// module's own weights. Needed because libtorch's C++ MultiheadAttention
		// wraps its key_padding_mask masked_fill in AT_DISPATCH_FLOATING_TYPES
		// (fp32/fp64 only), so the half-precision halfPrec path throws inside it.
		torch::Tensor MaskedSelfAttention(torch::Tensor h, torch::Tensor keyPadMask);
	};
	TORCH_MODULE(AttentionBlock);

	// The full net: entity encoder + blocks + final LN + self-token pooling + globals concat
	struct AttentionNetImpl : torch::nn::Module {
		AttentionConfig config;
		torch::nn::Linear encoder = nullptr;
		torch::nn::ModuleList blocks = nullptr;
		std::vector<AttentionBlock> blockList = {}; // Typed handles into `blocks`
		torch::nn::LayerNorm lnFinal = nullptr;

		AttentionNetImpl(const AttentionConfig& config);

		// input: [B, numEntities*entFeats + numGlobals] -> [B, embedDim + numGlobals]
		torch::Tensor forward(torch::Tensor input);
	};
	TORCH_MODULE(AttentionNet);

	class AttentionModel : public Model {
	public:
		AttentionConfig attnConfig;
		AttentionNet net = nullptr;

		// Cached RG_HALFPERC_TYPE (fp16) copy of `net` for halfPrec inference.
		// NOT registered as a submodule (mirrors Model::seqHalf) so it stays out of
		// parameters()/optim and the checkpoint size guard. Lazily (re)built in
		// Forward whenever the inherited _seqHalfOutdated flag is set (StepOptim
		// flips it after every optimizer step; Load sets it too).
		AttentionNet netHalf = nullptr;

		AttentionModel(
			const char* modelName,
			AttentionConfig attnConfig,
			int numInputs,
			torch::Device device
		);

		// halfPrec runs the whole trunk (encoder, blocks, ln_final) through a cached
		// RG_HALFPERC_TYPE copy and returns fp32; forced off while grad is enabled (training)
		virtual torch::Tensor Forward(torch::Tensor input, bool halfPrec) override;

		virtual void Save(std::filesystem::path folder, bool saveOptim = true) override;
		virtual void Load(std::filesystem::path folder, bool allowNotExist, bool loadOptim = true) override;

		virtual Model* MakeEmptyClone() override {
			return new AttentionModel(modelName, attnConfig, config.numInputs, device);
		}
	};
}
