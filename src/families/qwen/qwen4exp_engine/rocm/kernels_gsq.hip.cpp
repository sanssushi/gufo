#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp kernels: the GSQ-RCO MoE combine and BF16 weight narrowing.

namespace gufo::models::qwen4exp::rocm {

bool KQuantWmmaType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ3_S:
      return true;
    default:
      return false;
  }
}

std::size_t RoutedF16BlockElems(WeightType type) {
  switch (type) {
    case WeightType::kQ4_K:
    case WeightType::kQ5_K:
    case WeightType::kQ6_K:
    case WeightType::kIQ2_XXS:
    case WeightType::kIQ2_XS:
    case WeightType::kIQ2_S:
    case WeightType::kIQ3_XXS:
    case WeightType::kIQ3_S:
    case WeightType::kIQ4_XS:
      return 256;
    case WeightType::kQ5_0:
    case WeightType::kQ5_1:
    case WeightType::kQ8_0:
    case WeightType::kQ2_0:
    case WeightType::kIQ4_NL:
      return 64;
    default:
      return 0;
  }
}

bool RoutedF16Type(core::GgmlType type, std::size_t k) {
  const std::size_t block_elems =
      RoutedF16BlockElems(static_cast<WeightType>(type));
  return block_elems != 0 && k != 0 && k % block_elems == 0;
}

bool HcCombineMoeF32(float* res, const float* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     std::uint32_t gate_stride, std::uint32_t used,
                     const float* inject, std::uint32_t inject_parts,
                     const float* gamma, __half* xn, void* xn_q8,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     const float* prior_out, const float* prior_w,
                     float* inject_out, const float* inject_w,
                     std::uint16_t* res16, bool res16_in,
                     const hip::SteeringTerm& steer, std::size_t xn_pad,
                     std::size_t expert_stride) {
  return HcCombineMoeLaunch(
      res, expert_out, weights, shared_out, gate, gate_stride, used, inject,
      inject_parts, gamma, xn, xn_q8, n_tokens, hidden, streams, eps, stream,
      prior_out, prior_w, inject_out, inject_w, WeightType::kF32, 0, res16,
      res16_in, steer, xn_pad, expert_stride);
}

void NarrowBf16Weights(const void* x, void* out, std::size_t count,
                       hipStream_t stream) {
  hipLaunchKernelGGL((NarrowKernel<__half, hip_bfloat16>), dim3(Blocks(count)),
                     dim3(kThreads), 0, stream,
                     static_cast<const hip_bfloat16*>(x),
                     static_cast<__half*>(out), count);
}

}  // namespace gufo::models::qwen4exp::rocm
