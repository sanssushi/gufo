#include "src/runtime/quant/ggml_gemm_gsq.hpp"

#include "src/runtime/quant/ggml_dequant.hpp"

namespace gufo::quant {

bool GsqIsQuantized(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ2_0:
    case core::GgmlType::kIQ2_XXS:
    case core::GgmlType::kIQ2_XS:
    case core::GgmlType::kIQ2_S:
    case core::GgmlType::kIQ3_XXS:
    case core::GgmlType::kIQ3_S:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
      return true;
    default:
      return false;
  }
}

bool GsqDequantize(core::GgmlType type, const void* src, float* dst,
                   std::size_t k) noexcept {
  switch (type) {
    case core::GgmlType::kIQ4_NL:
      DequantizeIQ4_NL(src, dst, k);
      return true;
    case core::GgmlType::kIQ4_XS:
      DequantizeIQ4_XS(src, dst, k);
      return true;
    case core::GgmlType::kIQ3_S:
      DequantizeIQ3_S(src, dst, k);
      return true;
    case core::GgmlType::kQ2_0:
      DequantizeQ2_0(src, dst, k);
      return true;
    case core::GgmlType::kIQ2_XXS:
      DequantizeIQ2_XXS(src, dst, k);
      return true;
    case core::GgmlType::kIQ2_XS:
      DequantizeIQ2_XS(src, dst, k);
      return true;
    case core::GgmlType::kIQ2_S:
      DequantizeIQ2_S(src, dst, k);
      return true;
    case core::GgmlType::kIQ3_XXS:
      DequantizeIQ3_XXS(src, dst, k);
      return true;
    default:
      return false;
  }
}

bool GsqDot(core::GgmlType type, const void* row, std::span<const float> x,
            std::size_t k, float* out) noexcept {
  switch (type) {
    case core::GgmlType::kIQ4_NL:
      *out = DotProductIQ4_NL(row, x, k);
      return true;
    case core::GgmlType::kIQ4_XS:
      *out = DotProductIQ4_XS(row, x, k);
      return true;
    case core::GgmlType::kIQ3_S:
      *out = DotProductIQ3_S(row, x, k);
      return true;
    case core::GgmlType::kQ2_0:
      *out = DotProductQ2_0(row, x, k);
      return true;
    case core::GgmlType::kIQ2_XXS:
      *out = DotProductIQ2_XXS(row, x, k);
      return true;
    case core::GgmlType::kIQ2_XS:
      *out = DotProductIQ2_XS(row, x, k);
      return true;
    case core::GgmlType::kIQ2_S:
      *out = DotProductIQ2_S(row, x, k);
      return true;
    case core::GgmlType::kIQ3_XXS:
      *out = DotProductIQ3_XXS(row, x, k);
      return true;
    default:
      return false;
  }
}

}  // namespace gufo::quant
