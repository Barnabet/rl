#include "AttentionModel.h"

#include <torch/csrc/api/include/torch/serialize.h>

#include <ATen/autocast_mode.h>

#include <cmath>
#include <limits>

GGL::AttentionBlockImpl::AttentionBlockImpl(int embedDim, int numHeads, int ffMult) {
	ln1 = register_module("ln1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({ (int64_t)embedDim })));
	attn = register_module("attn", torch::nn::MultiheadAttention(torch::nn::MultiheadAttentionOptions(embedDim, numHeads)));
	ln2 = register_module("ln2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({ (int64_t)embedDim })));
	ff1 = register_module("ff1", torch::nn::Linear(embedDim, embedDim * ffMult));
	ff2 = register_module("ff2", torch::nn::Linear(embedDim * ffMult, embedDim));
}

// Step-for-step mirror of torch::nn::functional::detail::multi_head_attention_forward
// for our exact configuration (self-attention with q==k==v, batch_first=false,
// dropout=0, no bias_k/bias_v, no add_zero_attn, need_weights=false), but without
// the AT_DISPATCH_FLOATING_TYPES wrapper that rejects half precision.
// h: [T, B, E], keyPadMask: [B, T] bool (true = ignore). Every query row keeps at
// least one unmasked key (the self token is forced attendable upstream), so the
// softmax never sees an all -inf row and cannot NaN, in half precision included.
torch::Tensor GGL::AttentionBlockImpl::MaskedSelfAttention(torch::Tensor h, torch::Tensor keyPadMask) {
	const int64_t T = h.size(0), B = h.size(1), E = h.size(2);
	const int64_t numHeads = attn->options.num_heads();
	const int64_t headDim = E / numHeads;
	const double scaling = 1 / std::sqrt((double)headDim);

	auto chunks = torch::linear(h, attn->in_proj_weight, attn->in_proj_bias).chunk(3, -1);
	auto q = chunks[0] * scaling;
	auto k = chunks[1];
	auto v = chunks[2];

	q = q.contiguous().view({ T, B * numHeads, headDim }).transpose(0, 1);
	k = k.contiguous().view({ T, B * numHeads, headDim }).transpose(0, 1);
	v = v.contiguous().view({ T, B * numHeads, headDim }).transpose(0, 1);

	auto weights = torch::bmm(q, k.transpose(1, 2)) // [B*H, T, T]
		.view({ B, numHeads, T, T })
		.masked_fill(keyPadMask.unsqueeze(1).unsqueeze(2), -std::numeric_limits<float>::infinity())
		.view({ B * numHeads, T, T });
	weights = torch::softmax(weights, -1);

	auto out = torch::bmm(weights, v) // [B*H, T, headDim]
		.transpose(0, 1).contiguous().view({ T, B, E });
	return torch::linear(out, attn->out_proj->weight, attn->out_proj->bias);
}

torch::Tensor GGL::AttentionBlockImpl::forward(torch::Tensor x, torch::Tensor keyPadMask) {
	auto h = ln1->forward(x);
	// fp32 keeps using libtorch's MultiheadAttention (unchanged production path);
	// any other dtype (the halfPrec copy) uses the manual equivalent, since
	// libtorch's C++ MHA only supports fp32/fp64 with a key_padding_mask.
	// Same limitation applies under bf16 autocast (--bf16 learn): h is still
	// fp32 out of LayerNorm, but the C++ MHA internally casts its matmuls and
	// then dies on masked_fill of bf16 attn weights -> use the manual path.
	auto attnOut = (h.scalar_type() == torch::kFloat && !at::autocast::is_enabled())
		? std::get<0>(attn->forward(h, h, h, keyPadMask, false))
		: MaskedSelfAttention(h, keyPadMask);
	x = x + attnOut;
	auto h2 = ln2->forward(x);
	x = x + ff2->forward(torch::relu(ff1->forward(h2)));
	return x;
}

GGL::AttentionNetImpl::AttentionNetImpl(const AttentionConfig& config) : config(config) {
	encoder = register_module("encoder", torch::nn::Linear(config.entFeats, config.embedDim));
	blocks = register_module("blocks", torch::nn::ModuleList());
	for (int i = 0; i < config.numLayers; i++) {
		auto block = AttentionBlock(config.embedDim, config.numHeads, config.ffMult);
		blocks->push_back(block);
		blockList.push_back(block);
	}
	lnFinal = register_module("ln_final", torch::nn::LayerNorm(torch::nn::LayerNormOptions({ (int64_t)config.embedDim })));
}

torch::Tensor GGL::AttentionNetImpl::forward(torch::Tensor input) {
	int64_t numEntityFeats = (int64_t)config.numEntities * config.entFeats;
	RG_ASSERT(input.dim() == 2 && input.size(1) == numEntityFeats + config.numGlobals);

	auto entities = input.narrow(1, 0, numEntityFeats)
		.reshape({ input.size(0), (int64_t)config.numEntities, (int64_t)config.entFeats });
	auto globals = input.narrow(1, numEntityFeats, config.numGlobals);

	// Key-padding mask from the exists flag (entity feature 0); true = ignore.
	// The self token is forced attendable so an all-zero input (e.g. OpponentPool's
	// load-time validation forward) can never hit the all-masked NaN-softmax case.
	auto mask = entities.select(2, 0) < 0.5f;
	mask.narrow(1, 0, 1).fill_(false);

	// Numerics audit 2026-08-14: entity features enter the net through this
	// Linear; under bf16 autocast they'd round to ~9-18uu of position before any
	// computation. Force the encoder to true fp32 — the attention blocks after it
	// operate on the (already-embedded) latent and keep the bf16 speedup.
	torch::Tensor x;
	if (at::autocast::is_enabled()) {
		at::autocast::set_enabled(false);
		x = encoder->forward(entities.to(torch::kFloat)).transpose(0, 1);
		at::autocast::set_enabled(true);
		// Cast the embeddings down to the autocast dtype: leaving x fp32 makes
		// every residual add in the blocks promote to fp32, silently running the
		// whole trunk's residual stream (fwd+bwd) in fp32 — measured ~40% SPS
		// loss on the A4000. Raw obs still enter through a true-fp32 Linear.
		x = x.to(at::autocast::get_autocast_gpu_dtype());
	} else {
		x = encoder->forward(entities).transpose(0, 1); // [NE, B, d] (libtorch MHA is seq-first)
	}
	for (auto& block : blockList)
		x = block->forward(x, mask);
	x = lnFinal->forward(x);

	auto selfTok = x.select(0, 0); // Self-token pooling -> [B, d]
	return torch::cat({ selfTok, globals }, 1);
}

/////////////////////////////////////////////////////////////////////

GGL::AttentionModel::AttentionModel(
	const char* modelName,
	AttentionConfig attnConfig,
	int numInputs,
	torch::Device device) : Model(), attnConfig(attnConfig) {

	this->modelName = modelName;
	this->device = device;

	if (!attnConfig.IsValid())
		RG_ERR_CLOSE("Failed to create attention model \"" << modelName << "\" with invalid attention config");

	if (attnConfig.numEntities * attnConfig.entFeats + attnConfig.numGlobals != numInputs)
		RG_ERR_CLOSE(
			"Attention model \"" << modelName << "\": obs size mismatch, " <<
			"numEntities*entFeats + numGlobals = " << (attnConfig.numEntities * attnConfig.entFeats + attnConfig.numGlobals) <<
			" but numInputs = " << numInputs
		);

	// Fill the base config so generic call sites keep working
	// (e.g. head sizing via numOutputs, OpponentPool's validation via numInputs)
	this->config.numInputs = numInputs;
	this->config.numOutputs = attnConfig.NumOutputs();
	this->config.addOutputLayer = false;
	this->config.optimType = attnConfig.optimType;

	net = AttentionNet(attnConfig);
	register_module("net", net);
	net->to(device);
	optim = MakeOptimizer(attnConfig.optimType, this->parameters(), 0);
}

torch::Tensor GGL::AttentionModel::Forward(torch::Tensor input, bool halfPrec) {

	// Same policy as Model::Forward: training always runs fp32
	if (torch::GradMode::is_enabled())
		halfPrec = false;

	if (halfPrec) {

		// (Re)build the cached RG_HALFPERC_TYPE copy when the fp32 weights have changed.
		// Reuses the inherited _seqHalfOutdated flag: Model::StepOptim() sets it
		// after every optimizer step, AttentionModel::Load() sets it after loading.
		if (_seqHalfOutdated) {
			_seqHalfOutdated = false;

			if (netHalf.is_empty()) {
				// AttentionNetImpl isn't Cloneable, so build a fresh net of the same
				// config (identical parameter ordering) and copy params below.
				// Covers ALL submodules: encoder, every block (ln1/attn/ff1/ff2/ln2),
				// and ln_final.
				netHalf = AttentionNet(attnConfig);
				netHalf->to(device);
				netHalf->to(RG_HALFPERC_TYPE, true);
			}

			auto fromParams = net->parameters();
			auto toParams = netHalf->parameters();
			RG_ASSERT(fromParams.size() == toParams.size());
			for (size_t i = 0; i < fromParams.size(); i++) {
				auto halfParam = fromParams[i].to(RG_HALFPERC_TYPE, true);
				toParams[i].copy_(halfParam, true);
			}
		}

		// Half precision is safe through the attention masking: the key-padding mask
		// is built from the exists flag (0/1 is exact in fp16), the self token is
		// forced attendable so no softmax row is fully -inf-masked, and softmax over
		// 7 tokens is well within fp16 range.
		auto halfInput = input.to(RG_HALFPERC_TYPE);
		auto halfOutput = netHalf->forward(halfInput);
		return halfOutput.to(torch::kFloat);
	} else {
		return net->forward(input);
	}
}

// Sizes of all parameters (for the load-time arch-mismatch guard)
static std::vector<uint64_t> GetNetParamSizes(GGL::AttentionNet& net) {
	std::vector<uint64_t> result = {};
	for (auto& param : net->parameters())
		result.push_back(param.numel());
	return result;
}

void GGL::AttentionModel::Save(std::filesystem::path folder, bool saveOptim) {
	std::filesystem::path path = GetSavePath(folder);
	auto streamOut = std::ofstream(path, std::ios::binary);
	torch::save(net, streamOut);

	if (saveOptim) {
		torch::serialize::OutputArchive optimArchive;
		optim->save(optimArchive);
		optimArchive.save_to(GetOptimSavePath(folder).string());
	}
}

void GGL::AttentionModel::Load(std::filesystem::path folder, bool allowNotExist, bool loadOptim) {
	std::filesystem::path path = GetSavePath(folder);

	if (!std::filesystem::exists(path)) {
		if (allowNotExist) {
			RG_LOG("Warning: Model \"" << modelName << "\" does not exist in " << folder << " and will be reset");
			return;
		} else {
			RG_ERR_CLOSE("Model \"" << modelName << "\" does not exist in " << folder);
		}
	}

	auto streamIn = std::ifstream(path, std::ios::binary);
	streamIn >> std::noskipws;

	if (!streamIn.good())
		RG_ERR_CLOSE("Failed to load from " << path << ", file does not exist or can't be accessed");

	auto sizesBefore = GetNetParamSizes(net);

	try {
		torch::load(net, streamIn, device);
	} catch (std::exception& e) {
		RG_ERR_CLOSE(
			"Failed to load model \"" << modelName << ", checkpoint may be corrupt or of different model arch.\n" <<
			"Exception: " << e.what()
		);
	}

	// Keep the same size-mismatch guard behavior as the base Model
	auto sizesAfter = GetNetParamSizes(net);
	if (!std::equal(sizesBefore.begin(), sizesBefore.end(), sizesAfter.begin(), sizesAfter.end())) {
		std::stringstream stream;
		stream << "Saved model has different size than current model, cannot load model from " << path << ":\n";

		for (int i = 0; i < 2; i++) {
			stream << " > " << (i ? "Saved model:   [ " : "Current model: [ ");
			for (uint64_t size : (i ? sizesAfter : sizesBefore))
				stream << size << ' ';

			stream << " ]";
			if (i == 0)
				stream << ",\n";
		}

		RG_ERR_CLOSE(stream.str());
	}

	// Weights changed on disk-load; the cached half copy (if any) is now stale
	_seqHalfOutdated = true;

	/////////////////////////////

	if (loadOptim) {
		std::filesystem::path optimPath = GetOptimSavePath(folder);

		if (std::filesystem::exists(optimPath)) {
			std::ifstream testStream = std::ifstream(optimPath, std::istream::ate | std::ios::binary);
			if (testStream.tellg() > 0) {
				torch::serialize::InputArchive optimArchive;
				optimArchive.load_from(optimPath.string(), device);
				optim->load(optimArchive);
			} else {
				RG_LOG("WARNING: Saved optimizer at " << optimPath << " is empty, optimizer will be reset");
			}
		} else {
			RG_LOG("WARNING: No optimizer found at " << optimPath << ", optimizer will be reset");
		}
	}
}
