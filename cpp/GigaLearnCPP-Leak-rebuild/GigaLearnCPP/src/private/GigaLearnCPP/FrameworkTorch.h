#pragma once
#include <GigaLearnCPP/Framework.h>
#include <RLGymCPP/BasicTypes/Lists.h>

// Include torch
#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>
#include <torch/utils.h>

#define RG_NO_GRAD torch::NoGradGuard _noGradGuard

#define RG_AUTOCAST_ON() { \
at::autocast::set_enabled(true); \
at::autocast::set_autocast_gpu_dtype(torch::kBFloat16); \
at::autocast::set_autocast_cpu_dtype(torch::kFloat); \
}

#define RG_AUTOCAST_OFF() { \
at::autocast::clear_cache(); \
at::autocast::set_enabled(false); \
}

// fp16, not bf16: the halfPrec inference cache (Model::seqHalf / AttentionModel::netHalf)
// only needs range up to the LN-bounded activations of these nets, and fp16's 10-bit
// mantissa (vs bf16's 8) is what gets the attention trunk through the <0.01 prob-parity
// gate (bf16 measured max|dProb|=0.0148 / 97.5% argmax agreement end-to-end; fp16 passes).
// Tensor-core throughput is identical on Ampere.
#define RG_HALFPERC_TYPE torch::ScalarType::Half

namespace GGL {
	// One-time global torch context setup. Called from every entry path into the
	// library (PPOLearner and InferUnit construction) so the trainer AND all eval
	// tools get it without their own wiring.
	// TF32 gives ~fp32-accurate matmuls at tensor-core speed on Ampere+ (A4000);
	// it only affects fp32 GEMMs/convs, bf16 paths are unaffected.
	inline void InitTorchGlobalSettings() {
		static const bool _once = []() {
			at::globalContext().setAllowTF32CuBLAS(true);
			at::globalContext().setAllowTF32CuDNN(true);
			return true;
		}();
		(void)_once;
	}

	template <typename T>
	inline torch::Tensor DIMLIST2_TO_TENSOR(const RLGC::DimList2<T>& list) {
		return torch::tensor(list.data).reshape({ (int64_t)list.size[0], (int64_t)list.size[1] });
	}

	template <typename T>
	inline std::vector<T> TENSOR_TO_VEC(torch::Tensor tensor) {
		assert(tensor.dim() == 1);
		tensor = tensor.contiguous().cpu().detach().to(torch::CppTypeToScalarType<T>());
		T* data = tensor.data_ptr<T>();
		return std::vector<T>(data, data + tensor.size(0));
	}
}