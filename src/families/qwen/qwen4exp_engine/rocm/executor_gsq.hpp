#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXECUTOR_GSQ_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXECUTOR_GSQ_HPP_

// GSQ-RCO dispatch predicates and tuning helpers shared by the executor units.
// Private to the executor; included from executor_internal.hpp.

#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"

namespace gufo::models::qwen4exp::rocm::executor_detail {

using core::GgmlType;

/// Whether the fused gate/up SwiGLU vector path covers this routed format.
inline bool GatedMoeType(GgmlType type) {
  return qwen4exp_mmq_moe_gated_type(static_cast<int>(type)) != 0;
}

/// Whether a quantized kernel can run on the side stream.
inline bool SideStreamQuantized(const DeviceTensor& t) {
  return t.format_state == nullptr && t.type != GgmlType::kF32 &&
         t.type != GgmlType::kF16 && t.type != GgmlType::kBF16;
}

inline bool SharedExpertOnSideStream(const DeviceLayer& l) {
  return SideStreamQuantized(l.shexp_gate) && SideStreamQuantized(l.shexp_up) &&
         SideStreamQuantized(l.shexp_down);
}

/// Whether a dense projection reads the decode Q8_1 activation rows.
inline bool Q8DenseType(GgmlType type) {
  return type != GgmlType::kF32 && type != GgmlType::kBF16 &&
         type != GgmlType::kF16 &&
         qwen4exp_mmq_moe_gated_type(static_cast<int>(type)) != 0;
}

/// Whether the shared-expert gate/up pair takes the fused gated decode launch.
inline bool GatedPairDecodeType(GgmlType type, std::uint32_t rows) {
  if (!Q8DenseType(type)) {
    return false;
  }
  switch (type) {
    case GgmlType::kQ6_K:
      return rows <= 3;
    case GgmlType::kQ2_0:
      return rows <= 5;
    case GgmlType::kIQ4_NL:
      return rows <= 6;
    default:
      return true;
  }
}

/// Extra halves after each wide Q6_K attention-output row.
inline constexpr std::uint32_t kAttentionOutPad = 32;

/// The encoding of a mixer's inject weights; F32 also covers absent.
inline WeightType InjectType(const DeviceMixer& m) {
  return m.inject.type == GgmlType::kBF16 ? WeightType::kBF16
                                          : WeightType::kF32;
}

inline bool MixerNormUsesQ8(const DeviceMixer& m) {
  return m.down.type == GgmlType::kQ8_0;
}

inline bool MixerNormUsesQ8_1(const DeviceMixer& m) {
  return Q8DenseType(m.down.type);
}

inline bool MixerNormPadded(const DeviceMixer& m, std::uint32_t rows,
                            const Config& c) {
  return rows >= 1024 && c.hc_count == 4 && c.hc_low_rank == 320 &&
         c.HcDim() == 10240 && m.down.type == GgmlType::kBF16 &&
         m.down.rows == 320 && m.down.cols == 10240;
}

inline bool AttentionUsesMixedQ8(const DeviceLayer& l) {
  return l.ssm_in.type == GgmlType::kQ8_0 ||
         l.ssm_qkv.type == GgmlType::kQ8_0 ||
         l.ssm_gate.type == GgmlType::kQ8_0 ||
         l.attn_qkv.type == GgmlType::kQ8_0 ||
         l.attn_q.type == GgmlType::kQ8_0 || l.attn_k.type == GgmlType::kQ8_0 ||
         l.attn_v.type == GgmlType::kQ8_0;
}

inline bool MoeUsesMixedQ8(const DeviceLayer& l) {
  return l.router.type == GgmlType::kQ8_0 ||
         l.shexp_gate.type == GgmlType::kQ8_0 ||
         l.shexp_up.type == GgmlType::kQ8_0;
}

inline bool QuantF16Rows(GgmlType type) {
  return KQuantWmmaType(type);
}

inline bool HalfRows(GgmlType type) {
  return type == GgmlType::kF16 || type == GgmlType::kBF16;
}

inline bool AttentionUsesMixedHalf(const DeviceLayer& l) {
  if (l.linear) {
    if (!HalfRows(l.ssm_alpha_beta.type)) {
      return false;
    }
    if (!l.ssm_in.empty()) {
      return QuantF16Rows(l.ssm_in.type);
    }
    return QuantF16Rows(l.ssm_qkv.type) && QuantF16Rows(l.ssm_gate.type);
  }
  if (!l.attn_qkv.empty()) {
    if (!QuantF16Rows(l.attn_qkv.type)) {
      return false;
    }
  } else if (!QuantF16Rows(l.attn_q.type) || !QuantF16Rows(l.attn_k.type) ||
             !QuantF16Rows(l.attn_v.type)) {
    return false;
  }
  return (l.indexer_k.empty() || HalfRows(l.indexer_k.type)) &&
         (l.indexer_q.empty() || HalfRows(l.indexer_q.type));
}

inline bool MoeUsesMixedHalf(const DeviceLayer& l) {
  return HalfRows(l.router.type) && QuantF16Rows(l.shexp_gate.type) &&
         QuantF16Rows(l.shexp_up.type);
}

}  // namespace gufo::models::qwen4exp::rocm::executor_detail

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXECUTOR_GSQ_HPP_
