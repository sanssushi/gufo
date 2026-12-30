#ifndef GUFO_CORE_QUANT_GGML_GEMM_GSQ_HPP_
#define GUFO_CORE_QUANT_GGML_GEMM_GSQ_HPP_

#include <cstddef>
#include <span>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {

/// GSQ-RCO format predicates and dispatch helpers, separated from the shared
/// ggml_gemm.cpp switches.
[[nodiscard]] bool GsqIsQuantized(core::GgmlType type) noexcept;
[[nodiscard]] bool GsqDequantize(core::GgmlType type, const void* src,
                                 float* dst, std::size_t k) noexcept;
[[nodiscard]] bool GsqDot(core::GgmlType type, const void* row,
                          std::span<const float> x, std::size_t k,
                          float* out) noexcept;

}  // namespace gufo::quant

#endif  // GUFO_CORE_QUANT_GGML_GEMM_GSQ_HPP_
