#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_GSQ_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_GSQ_HPP_

// GSQ-RCO / UD-IQ4_XS weight geometry and role allowlists for the qwen4exp
// binder. Kept in a dedicated extension-owned header so a standalone port can
// carry the format and role rules without taking the host binder.

#include <array>
#include <cstdint>
#include <span>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::models::qwen4exp {

struct WeightFormat {
  std::uint32_t block;
  std::uint32_t bytes;
};

/// Storage geometry of the formats this runtime decodes. Unknown types get a
/// zero block, which every validation below rejects.
[[nodiscard]] inline WeightFormat WeightFormatOf(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kF32:
      return {1, 4};
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
      return {1, 2};
    case core::GgmlType::kQ8_0:
      return {32, 34};
    case core::GgmlType::kQ5_0:
      return {32, 22};
    case core::GgmlType::kQ5_1:
      return {32, 24};
    case core::GgmlType::kIQ4_NL:
      return {32, 18};
    case core::GgmlType::kQ2_0:
      return {64, 18};
    case core::GgmlType::kQ4_K:
      return {256, 144};
    case core::GgmlType::kQ5_K:
      return {256, 176};
    case core::GgmlType::kQ6_K:
      return {256, 210};
    case core::GgmlType::kIQ2_XXS:
      return {256, 66};
    case core::GgmlType::kIQ2_XS:
      return {256, 74};
    case core::GgmlType::kIQ2_S:
      return {256, 82};
    case core::GgmlType::kIQ3_XXS:
      return {256, 98};
    case core::GgmlType::kIQ3_S:
      return {256, 110};
    case core::GgmlType::kIQ4_XS:
      return {256, 136};
    default:
      return {0, 0};
  }
}

inline constexpr std::array<core::GgmlType, 6> kMixerTypes{
    core::GgmlType::kQ8_0, core::GgmlType::kQ5_K, core::GgmlType::kQ6_K,
    core::GgmlType::kBF16, core::GgmlType::kF16,  core::GgmlType::kF32};
inline constexpr std::array<core::GgmlType, 4> kMixerInjectTypes{
    core::GgmlType::kF32, core::GgmlType::kQ8_0, core::GgmlType::kQ5_K,
    core::GgmlType::kBF16};
inline constexpr std::array<core::GgmlType, 9> kDenseTypes{
    core::GgmlType::kQ8_0, core::GgmlType::kQ6_K,   core::GgmlType::kQ5_K,
    core::GgmlType::kQ4_K, core::GgmlType::kIQ4_XS, core::GgmlType::kIQ3_S,
    core::GgmlType::kBF16, core::GgmlType::kF16,    core::GgmlType::kF32};
inline constexpr std::array<core::GgmlType, 11> kSharedExpertTypes{
    core::GgmlType::kQ8_0,   core::GgmlType::kQ6_K,   core::GgmlType::kQ5_K,
    core::GgmlType::kQ4_K,   core::GgmlType::kIQ4_XS, core::GgmlType::kIQ3_S,
    core::GgmlType::kIQ4_NL, core::GgmlType::kQ2_0,   core::GgmlType::kBF16,
    core::GgmlType::kF16,    core::GgmlType::kF32};
inline constexpr std::array<core::GgmlType, 14> kExpertTypes{
    core::GgmlType::kQ4_K,   core::GgmlType::kQ5_K,  core::GgmlType::kQ6_K,
    core::GgmlType::kQ5_1,   core::GgmlType::kQ8_0,  core::GgmlType::kBF16,
    core::GgmlType::kIQ4_NL, core::GgmlType::kQ2_0,  core::GgmlType::kIQ2_XXS,
    core::GgmlType::kIQ2_XS, core::GgmlType::kIQ2_S, core::GgmlType::kIQ3_XXS,
    core::GgmlType::kIQ3_S,  core::GgmlType::kIQ4_XS};
inline constexpr std::array<core::GgmlType, 15> kDownExpertTypes{
    core::GgmlType::kQ4_K,    core::GgmlType::kQ5_K,   core::GgmlType::kQ6_K,
    core::GgmlType::kQ5_0,    core::GgmlType::kQ5_1,   core::GgmlType::kQ8_0,
    core::GgmlType::kBF16,    core::GgmlType::kIQ4_NL, core::GgmlType::kQ2_0,
    core::GgmlType::kIQ2_XXS, core::GgmlType::kIQ2_XS, core::GgmlType::kIQ2_S,
    core::GgmlType::kIQ3_XXS, core::GgmlType::kIQ3_S,  core::GgmlType::kIQ4_XS};
inline constexpr std::array<core::GgmlType, 8> kEmbeddingTypes{
    core::GgmlType::kQ8_0,   core::GgmlType::kIQ4_NL, core::GgmlType::kIQ3_S,
    core::GgmlType::kIQ4_XS, core::GgmlType::kQ6_K,   core::GgmlType::kBF16,
    core::GgmlType::kF16,    core::GgmlType::kF32};
inline constexpr std::array<core::GgmlType, 6> kOutputTypes{
    core::GgmlType::kQ8_0, core::GgmlType::kQ6_K, core::GgmlType::kQ5_K,
    core::GgmlType::kBF16, core::GgmlType::kF16,  core::GgmlType::kF32};
inline constexpr std::array<core::GgmlType, 4> kPleTableTypes{
    core::GgmlType::kIQ4_NL, core::GgmlType::kQ8_0, core::GgmlType::kBF16,
    core::GgmlType::kQ5_0};
inline constexpr std::array<core::GgmlType, 3> kGateTypes{
    core::GgmlType::kF32, core::GgmlType::kBF16, core::GgmlType::kQ8_0};
inline constexpr std::array<core::GgmlType, 2> kRouterTypes{
    core::GgmlType::kF32, core::GgmlType::kBF16};

inline std::span<const core::GgmlType> MixerTypes() noexcept {
  return kMixerTypes;
}
inline std::span<const core::GgmlType> MixerInjectTypes() noexcept {
  return kMixerInjectTypes;
}
inline std::span<const core::GgmlType> DenseTypes() noexcept {
  return kDenseTypes;
}
inline std::span<const core::GgmlType> SharedExpertTypes() noexcept {
  return kSharedExpertTypes;
}
inline std::span<const core::GgmlType> ExpertTypes() noexcept {
  return kExpertTypes;
}
inline std::span<const core::GgmlType> DownExpertTypes() noexcept {
  return kDownExpertTypes;
}
inline std::span<const core::GgmlType> EmbeddingTypes() noexcept {
  return kEmbeddingTypes;
}
inline std::span<const core::GgmlType> OutputTypes() noexcept {
  return kOutputTypes;
}
inline std::span<const core::GgmlType> PleTableTypes() noexcept {
  return kPleTableTypes;
}
inline std::span<const core::GgmlType> GateTypes() noexcept {
  return kGateTypes;
}
inline std::span<const core::GgmlType> RouterTypes() noexcept {
  return kRouterTypes;
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_WEIGHTS_GSQ_HPP_
