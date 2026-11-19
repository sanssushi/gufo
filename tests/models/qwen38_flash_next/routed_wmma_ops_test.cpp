#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_ggml_stubs.h"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/runtime/quant/ggml_gemm.hpp"

namespace q = gufo::models::qwen38_flash_next::rocm;
namespace {

constexpr auto kQ5_0 = q::WeightType::kQ5_0;
static_assert(static_cast<std::uint32_t>(kQ5_0) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kQ5_0));
static_assert(static_cast<std::uint32_t>(kQ5_0) ==
              static_cast<std::uint32_t>(GGML_TYPE_Q5_0));

// WeightType, core::GgmlType and the adapter's ggml_type share GGUF ids and
// are bridged here by raw cast; every WeightType value is pinned against both
// so the mirror cannot drift silently.
static_assert(static_cast<std::uint32_t>(q::WeightType::kF32) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kF32));
static_assert(static_cast<std::uint32_t>(q::WeightType::kF32) ==
              static_cast<std::uint32_t>(GGML_TYPE_F32));
static_assert(static_cast<std::uint32_t>(q::WeightType::kF16) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kF16));
static_assert(static_cast<std::uint32_t>(q::WeightType::kF16) ==
              static_cast<std::uint32_t>(GGML_TYPE_F16));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ5_1) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kQ5_1));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ5_1) ==
              static_cast<std::uint32_t>(GGML_TYPE_Q5_1));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ8_0) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kQ8_0));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ8_0) ==
              static_cast<std::uint32_t>(GGML_TYPE_Q8_0));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ4_K) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kQ4_K));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ4_K) ==
              static_cast<std::uint32_t>(GGML_TYPE_Q4_K));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ5_K) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kQ5_K));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ5_K) ==
              static_cast<std::uint32_t>(GGML_TYPE_Q5_K));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ6_K) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kQ6_K));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ6_K) ==
              static_cast<std::uint32_t>(GGML_TYPE_Q6_K));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ2_XXS) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kIQ2_XXS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ2_XXS) ==
              static_cast<std::uint32_t>(GGML_TYPE_IQ2_XXS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ2_XS) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kIQ2_XS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ2_XS) ==
              static_cast<std::uint32_t>(GGML_TYPE_IQ2_XS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ3_XXS) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kIQ3_XXS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ3_XXS) ==
              static_cast<std::uint32_t>(GGML_TYPE_IQ3_XXS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ4_NL) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kIQ4_NL));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ4_NL) ==
              static_cast<std::uint32_t>(GGML_TYPE_IQ4_NL));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ3_S) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kIQ3_S));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ3_S) ==
              static_cast<std::uint32_t>(GGML_TYPE_IQ3_S));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ2_S) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kIQ2_S));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ2_S) ==
              static_cast<std::uint32_t>(GGML_TYPE_IQ2_S));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ4_XS) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kIQ4_XS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kIQ4_XS) ==
              static_cast<std::uint32_t>(GGML_TYPE_IQ4_XS));
static_assert(static_cast<std::uint32_t>(q::WeightType::kBF16) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kBF16));
static_assert(static_cast<std::uint32_t>(q::WeightType::kBF16) ==
              static_cast<std::uint32_t>(GGML_TYPE_BF16));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ2_0) ==
              static_cast<std::uint32_t>(gufo::core::GgmlType::kQ2_0));
static_assert(static_cast<std::uint32_t>(q::WeightType::kQ2_0) ==
              static_cast<std::uint32_t>(GGML_TYPE_Q2_0));

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

template<typename T>
T* Upload(const std::vector<T>& host, std::size_t extra_bytes = 0) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + extra_bytes + 4096),
           "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  // MMQ tiles over-read past short rows into this slack; production zeroes
  // the same tail (device_model.cpp kTailMargin) so garbage scales cannot
  // poison the accumulator.
  CheckHip(hipMemset(reinterpret_cast<std::uint8_t*>(device) +
                         host.size() * sizeof(T),
                     0, extra_bytes + 4096),
           "upload tail");
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

/// Packed expert weights plus their dequantized values [e][m][k].
struct Experts {
  std::vector<std::uint8_t> packed;
  std::vector<float> values;
};

/// Random Q4_K blocks with the real 6-bit scale/min packing.
Experts MakeQ4K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 144);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 144;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half dmin = __float2half(Uniform(&seed, 0.01F) + 0.015F);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    std::uint8_t sc[8];
    std::uint8_t mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
      mn[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
    }
    std::uint8_t* scales = blk + 4;
    for (int i = 0; i < 4; ++i) {
      scales[i] = static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
      scales[i + 4] =
          static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
      scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                ((mn[i + 4] & 0xF) << 4));
    }
    std::uint8_t* qs = blk + 16;
    for (int i = 0; i < 128; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(dmin);
    for (int j = 0; j < 256; ++j) {
      const int sb32 = j / 32;
      const int base = (sb32 / 2) * 32 + (j % 32);
      const int shift = 4 * (sb32 & 1);
      const int code = (qs[base] >> shift) & 0xF;
      w.values[b * 256 + j] =
          df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
          mf * static_cast<float>(mn[sb32]);
    }
  }
  return w;
}

/// Random Q5_K blocks: the Q4_K header, 32 high-bit bytes, 128 nibble bytes.
Experts MakeQ5K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 176);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 176;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half dmin = __float2half(Uniform(&seed, 0.01F) + 0.015F);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    std::uint8_t sc[8];
    std::uint8_t mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
      mn[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
    }
    std::uint8_t* scales = blk + 4;
    for (int i = 0; i < 4; ++i) {
      scales[i] = static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
      scales[i + 4] =
          static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
      scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                ((mn[i + 4] & 0xF) << 4));
    }
    std::uint8_t* qh = blk + 16;
    for (int i = 0; i < 32; ++i) {
      qh[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    std::uint8_t* qs = blk + 48;
    for (int i = 0; i < 128; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(dmin);
    for (int j = 0; j < 256; ++j) {
      const int sb32 = j / 32;
      const int base = (sb32 / 2) * 32 + (j % 32);
      const int shift = 4 * (sb32 & 1);
      const int code =
          ((qs[base] >> shift) & 0xF) | (((qh[j % 32] >> sb32) & 1) << 4);
      w.values[b * 256 + j] =
          df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
          mf * static_cast<float>(mn[sb32]);
    }
  }
  return w;
}

/// Random Q5_0 blocks, decoded independently with both signs of scale.
Experts MakeQ5_0(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 22);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* blk = w.packed.data() + b * 22;
    const __half d = __float2half(Uniform(&seed, 0.03F));
    std::memcpy(blk, &d, 2);
    const std::uint32_t qh = NextRandom(&seed);
    std::memcpy(blk + 2, &qh, 4);
    for (int j = 0; j < 16; ++j)
      blk[6 + j] = static_cast<std::uint8_t>(NextRandom(&seed));
    for (int j = 0; j < 32; ++j) {
      const int low = (blk[6 + j % 16] >> (j < 16 ? 0 : 4)) & 15;
      const int code = low | (static_cast<int>((qh >> j) & 1U) << 4);
      w.values[b * 32 + j] = __half2float(d) * static_cast<float>(code - 16);
    }
  }
  return w;
}

/// Random Q5_1 blocks: d, m, 32 high bits, 16 packed low nibbles.
Experts MakeQ5_1(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 24;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half mn = __float2half(Uniform(&seed, 0.5F));
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &mn, 2);
    const std::uint32_t qh = NextRandom(&seed);
    std::memcpy(blk + 4, &qh, 4);
    std::uint8_t* qs = blk + 8;
    for (int i = 0; i < 16; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(mn);
    for (int j = 0; j < 32; ++j) {
      const int low = j < 16 ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
      const int code = low | (static_cast<int>((qh >> j) & 1U) << 4);
      w.values[b * 32 + j] = df * static_cast<float>(code) + mf;
    }
  }
  return w;
}

/// Q5_1 blocks quantized from Gaussian weights as llama.cpp's
/// quantize_row_q5_1 does (m = block minimum, d = (max - min) / 31), so the
/// dequantized values centre on zero like a model's weights.
Experts MakeQuantizedQ5_1(std::size_t e, std::size_t m, std::size_t k,
                          std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  constexpr float kTwoPi = 6.28318530717958647692F;
  for (std::size_t b = 0; b < blocks; ++b) {
    float x[32];
    for (float& v : x) {
      const float u1 =
          (static_cast<float>(NextRandom(&seed) >> 8) + 1.0F) / 16777217.0F;
      const float u2 = static_cast<float>(NextRandom(&seed) >> 8) / 16777216.0F;
      v = 0.02F * std::sqrt(-2.0F * std::log(u1)) * std::cos(kTwoPi * u2);
    }
    const float lo = *std::min_element(x, x + 32);
    const float hi = *std::max_element(x, x + 32);
    const float scale = (hi - lo) / 31.0F;
    const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
    std::uint8_t* blk = w.packed.data() + b * 24;
    const __half d = __float2half(scale);
    const __half mn = __float2half(lo);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &mn, 2);
    std::uint32_t qh = 0;
    std::uint8_t* qs = blk + 8;
    int codes[32];
    for (int j = 0; j < 32; ++j) {
      codes[j] = std::min(31, static_cast<int>((x[j] - lo) * inverse + 0.5F));
      qh |= static_cast<std::uint32_t>(codes[j] >> 4) << j;
    }
    for (int j = 0; j < 16; ++j) {
      qs[j] = static_cast<std::uint8_t>((codes[j] & 0xF) |
                                        ((codes[j + 16] & 0xF) << 4));
    }
    std::memcpy(blk + 4, &qh, 4);
    const float df = __half2float(d);
    const float mf = __half2float(mn);
    for (int j = 0; j < 32; ++j) {
      w.values[b * 32 + j] = df * static_cast<float>(codes[j]) + mf;
    }
  }
  return w;
}

/// Random Q8_0 blocks: d and 32 signed codes.
Experts MakeQ8_0(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 34);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 34;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    std::memcpy(blk, &d, 2);
    const float df = __half2float(d);
    for (int j = 0; j < 32; ++j) {
      const auto q = static_cast<std::int8_t>(NextRandom(&seed) & 0xFF);
      blk[2 + j] = static_cast<std::uint8_t>(q);
      w.values[b * 32 + j] = df * static_cast<float>(q);
    }
  }
  return w;
}

std::size_t QuantBlockElements(q::WeightType type) {
  return type == q::WeightType::kQ2_0                      ? 64
         : type == q::WeightType::kIQ4_NL || type == kQ5_0 ? 32
                                                           : 256;
}

std::size_t QuantBlockBytes(q::WeightType type) {
  switch (type) {
    case kQ5_0:
      return 22;
    case q::WeightType::kQ2_0:
    case q::WeightType::kIQ4_NL:
      return 18;
    case q::WeightType::kIQ2_XXS:
      return 66;
    case q::WeightType::kIQ2_XS:
      return 74;
    case q::WeightType::kIQ2_S:
      return 82;
    case q::WeightType::kIQ3_XXS:
      return 98;
    case q::WeightType::kIQ3_S:
      return 110;
    case q::WeightType::kIQ4_XS:
      return 136;
    case q::WeightType::kQ6_K:
      return 210;
    default:
      return 0;
  }
}

/// Super-block scale offset within a packed block (Q6_K keeps it at the end).
std::size_t QuantScaleOffset(q::WeightType type) {
  return type == q::WeightType::kQ6_K ? QuantBlockBytes(type) - 2 : 0;
}

/// Random GSQ-RCO blocks with a small per-block scale; the values come from
/// the CPU dequantization oracle, independently of the GPU kernels.
Experts MakeQuant(q::WeightType type, std::size_t e, std::size_t m,
                  std::size_t k, std::uint32_t seed) {
  const std::size_t elements = QuantBlockElements(type);
  const std::size_t bytes = QuantBlockBytes(type);
  const std::size_t blocks = e * m * (k / elements);
  Experts w;
  w.packed.resize(blocks * bytes);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * bytes;
    for (std::size_t i = 0; i < bytes; ++i)
      blk[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    std::memcpy(blk + QuantScaleOffset(type), &d, 2);
  }
  const auto ggml =
      static_cast<gufo::core::GgmlType>(static_cast<std::uint32_t>(type));
  for (std::size_t r = 0; r < e * m; ++r) {
    gufo::quant::Dequantize(ggml, w.packed.data() + r * (k / elements) * bytes,
                            w.values.data() + r * k, k);
  }
  return w;
}

Experts MakeExperts(q::WeightType type, std::size_t e, std::size_t m,
                    std::size_t k, std::uint32_t seed) {
  switch (type) {
    case kQ5_0:
      return MakeQ5_0(e, m, k, seed);
    case q::WeightType::kQ4_K:
      return MakeQ4K(e, m, k, seed);
    case q::WeightType::kQ5_K:
      return MakeQ5K(e, m, k, seed);
    case q::WeightType::kQ5_1:
      return MakeQ5_1(e, m, k, seed);
    case q::WeightType::kQ8_0:
      return MakeQ8_0(e, m, k, seed);
    default:
      return MakeQuant(type, e, m, k, seed);
  }
}

const char* TypeName(q::WeightType type) {
  switch (type) {
    case kQ5_0:
      return "Q5_0";
    case q::WeightType::kQ4_K:
      return "Q4_K";
    case q::WeightType::kQ5_K:
      return "Q5_K";
    case q::WeightType::kQ5_1:
      return "Q5_1";
    case q::WeightType::kQ6_K:
      return "Q6_K";
    case q::WeightType::kQ8_0:
      return "Q8_0";
    case q::WeightType::kQ2_0:
      return "Q2_0";
    case q::WeightType::kIQ2_XXS:
      return "IQ2_XXS";
    case q::WeightType::kIQ2_XS:
      return "IQ2_XS";
    case q::WeightType::kIQ2_S:
      return "IQ2_S";
    case q::WeightType::kIQ3_XXS:
      return "IQ3_XXS";
    case q::WeightType::kIQ3_S:
      return "IQ3_S";
    case q::WeightType::kIQ4_NL:
      return "IQ4_NL";
    case q::WeightType::kIQ4_XS:
      return "IQ4_XS";
    default:
      return "?";
  }
}

struct Result {
  double vs_mmq;
  double vs_ref;
  double mmq_vs_ref;
  double scale;
  double mmq_sq_error = 0.0;
  double ref_sq = 0.0;
};

/// Runs the MMQ tier and the F16 route over the same routing and reports
/// the worst absolute errors of the F16 route against the tier and against
/// an F64 reference over the dequantized weights (the tier's own F64 gap is
/// its activation quantization).
Result Run(q::WeightType type, std::size_t n_tokens, std::size_t used,
           std::size_t experts, std::size_t m, std::size_t k,
           std::uint32_t seed, std::uint32_t tile_rows = 48,
           float input_scale = 2.0F) {
  const Experts w = MakeExperts(type, experts, m, k, seed);
  const std::size_t slots = n_tokens * used;
  // Skewed top-k without replacement: the low experts see most rows.
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(n_tokens * k);
  for (float& v : x) {
    v = Uniform(&state, input_scale);
  }
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids) {
    ++counts[e];
  }
  std::uint32_t max_bucket = 0;
  for (std::uint32_t c : counts) {
    max_bucket = std::max(max_bucket, (c + 15u) / 16u * 16u);
  }

  std::uint8_t* d_w = Upload(w.packed);
  float* d_x = Upload(x);
  std::int32_t* d_ids = Upload(ids);
  std::uint32_t* d_counts = Upload(counts);
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::vector<std::int32_t> zeros(compact + experts + 1, 0);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(zeros);
  std::int32_t* d_rows_slot = Upload(zeros);
  std::vector<float> zero_out(slots * m, 0.0F);
  float* d_mmq = Upload(zero_out);

  const int rc = qfn_mmq_moe_raw(
      static_cast<int>(type), d_w, d_x, d_ids, d_mmq, static_cast<int>(m),
      static_cast<int>(k), static_cast<int>(n_tokens),
      static_cast<int>(experts), static_cast<int>(used), nullptr);
  if (rc != 0) {
    throw std::runtime_error("MMQ routed GEMM failed");
  }
  // The F16 route over the same assignments: F16 activation rows and the
  // host-built tile map. `used == 1` (the down projection's view) gathers
  // slot rows; the gate/up view gathers tokens.
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  const auto bounds = Download(d_bounds, experts + 1);
  const auto token_rows = Download(d_rows_token, compact);
  const auto slot_rows = Download(d_rows_slot, compact);
  std::vector<bool> seen(slots, false);
  for (std::size_t e = 0; e < experts; ++e) {
    for (auto row = bounds[e]; row < bounds[e + 1]; ++row) {
      const auto slot = slot_rows[row];
      if (static_cast<std::uint32_t>(row - bounds[e]) >= counts[e]) {
        if (slot != -1 || token_rows[row] != -1)
          throw std::runtime_error(
              "routed padding retained a stale assignment");
      } else {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots || seen[slot] ||
            ids[slot] != static_cast<std::int32_t>(e) ||
            token_rows[row] != slot / static_cast<std::int32_t>(used))
          throw std::runtime_error("routed compaction lost an assignment");
        seen[slot] = true;
      }
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end())
    throw std::runtime_error("routed compaction omitted a slot");
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_half[i] = __float2half(x[i]);
  }
  // The 128-row tile is the wide down projection (F16 output only): the F32
  // output comes from 48-row tiles, so the F16 check below compares the two
  // tile heights bit for bit.
  const std::uint32_t f32_rows = tile_rows == 128 ? 48 : tile_rows;
  const auto tile_map = [&](std::uint32_t rows) {
    std::vector<std::int32_t> map;
    for (std::size_t e = 0; e < experts; ++e) {
      const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
      for (std::uint32_t j = 0; j < (padded + rows - 1) / rows; ++j)
        map.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
    return map;
  };
  const std::vector<std::int32_t> tiles = tile_map(f32_rows);
  const std::vector<std::int32_t> half_tiles = tile_map(tile_rows);
  __half* d_x_half = nullptr;
  CheckHip(hipMalloc(&d_x_half, x_half.size() * sizeof(__half)),
           "exact F16 input allocation");
  CheckHip(hipMemcpy(d_x_half, x_half.data(), x_half.size() * sizeof(__half),
                     hipMemcpyHostToDevice),
           "F16 input upload");
  std::int32_t* d_tiles = Upload(tiles);
  std::int32_t* d_half_tiles = Upload(half_tiles);
  float* d_f16 = Upload(zero_out);
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), f32_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, d_f16,
                        nullptr, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM rejected the shape");
  }
  // The F16-output route (the up and down projections' rows) must match
  // the F32 output to F16 rounding.
  constexpr std::size_t kHalfGuard = 16;
  const __half half_guard = __float2half(123.0F);
  __half* d_f16_half =
      Upload(std::vector<__half>(slots * m + kHalfGuard, half_guard));
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_half_tiles,
                        static_cast<std::uint32_t>(half_tiles.size()),
                        tile_rows, d_bounds, d_rows_token, d_rows_slot, nullptr,
                        nullptr, d_f16_half, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM (F16 out) rejected the shape");
  }
  CheckHip(hipDeviceSynchronize(), "routed GEMMs");
  const auto mmq = Download(d_mmq, slots * m);
  const auto f16 = Download(d_f16, slots * m);
  const auto f16_half = Download(d_f16_half, slots * m);
  for (std::size_t i = 0; i < slots * m; ++i) {
    const __half expected = __float2half(f16[i]);
    if (std::memcmp(&expected, &f16_half[i], sizeof(__half)) != 0) {
      throw std::runtime_error("routed F16 output changed rounding");
    }
  }
  const auto half_tail = Download(d_f16_half + slots * m, kHalfGuard);
  for (__half value : half_tail) {
    if (std::memcmp(&value, &half_guard, sizeof(__half)) != 0)
      throw std::runtime_error("routed F16 output overwrote its guard");
  }

  // Prefill pairs gate/up for buckets the separate 16- and 48-row tiles take,
  // on every format but the down-only Q5_1/Q8_0.
  if ((tile_rows == 16 || tile_rows == 48) && type != q::WeightType::kQ5_1 &&
      type != q::WeightType::kQ8_0 && type != kQ5_0) {
    // Different gate/up weights, with the up scale small enough that these
    // deliberately large synthetic weights do not overflow the F16 output:
    // the paired SwiGLU writes silu(gate) * up in F16, so the up rows carry
    // the gate rows over a divisor that keeps that product at half the F16
    // range (the gate magnitude depends on the synthesized format).
    auto up = w.packed;
    const std::size_t stride = type == q::WeightType::kQ4_K ? 144
                               : type == q::WeightType::kQ5_K
                                   ? 176
                                   : QuantBlockBytes(type);
    // Q4_K/Q5_K scale every weight with two affine halves (d and the
    // minimum term); the GSQ formats scale with their super-block d alone.
    std::vector<std::size_t> scale_offsets;
    if (type == q::WeightType::kQ4_K || type == q::WeightType::kQ5_K) {
      scale_offsets = {0U, 2U};
    } else {
      scale_offsets = {QuantScaleOffset(type)};
    }
    float gate_max = 1.0F;
    for (float v : Download(d_f16, slots * m)) {
      gate_max = std::max(gate_max, std::abs(v));
    }
    const float divisor = std::max(1024.0F, gate_max * gate_max / 32768.0F);
    for (std::size_t b = 0; b < up.size(); b += stride) {
      for (std::size_t offset : scale_offsets) {
        __half scale;
        std::memcpy(&scale, up.data() + b + offset, sizeof(scale));
        scale = __float2half(__half2float(scale) / divisor);
        std::memcpy(up.data() + b + offset, &scale, sizeof(scale));
      }
    }
    auto* d_up = Upload(up);
    __half* d_pair = nullptr;
    CheckHip(hipMalloc(&d_pair, (slots * m + kHalfGuard) * sizeof(__half)),
             "paired output allocation");
    const std::vector<__half> pair_initial(slots * m + kHalfGuard, half_guard);
    CheckHip(
        hipMemcpy(d_pair, pair_initial.data(),
                  pair_initial.size() * sizeof(__half), hipMemcpyHostToDevice),
        "paired output upload");
    if (!q::RoutedF16Gemm(d_up, type, d_x_half, d_tiles,
                          static_cast<std::uint32_t>(tiles.size()), tile_rows,
                          d_bounds, d_rows_token, d_rows_slot, d_f16, nullptr,
                          d_f16_half, m, k, nullptr)) {
      throw std::runtime_error("separate routed SwiGLU launch failed");
    }
    const auto separate = Download(d_f16_half, slots * m);
    {
      constexpr std::uint32_t pair_rows = 128;
      std::vector<std::int32_t> gate_tiles;
      for (std::size_t e = 0; e < experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + pair_rows - 1) / pair_rows;
             ++j) {
          gate_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
        }
      }
      auto* d_gate_tiles = Upload(gate_tiles);
      auto launch_pair = [&] {
        if (!q::RoutedGatedF16Gemm(
                d_w, d_up, type, d_x_half, d_gate_tiles,
                static_cast<std::uint32_t>(gate_tiles.size()), pair_rows,
                d_bounds, d_rows_token, d_rows_slot, d_pair, m, k, nullptr)) {
          throw std::runtime_error("paired routed SwiGLU launch failed");
        }
      };
      // The paired launch must write the whole output itself; stale results
      // can hide an incomplete launch grid.
      CheckHip(hipMemcpy(d_pair, pair_initial.data(),
                         pair_initial.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "paired output reset");
      launch_pair();
      const auto paired = Download(d_pair, slots * m);
      for (std::size_t i = 0; i < paired.size(); ++i) {
        const float a = __half2float(separate[i]);
        const float b = __half2float(paired[i]);
        // The independent epilogue permits either sign of zero; every
        // numerical value must match, including subnormal F16 values.
        if (!std::isfinite(a) || !std::isfinite(b) || a != b) {
          throw std::runtime_error(
              "paired routed SwiGLU differs at " + std::to_string(i) + ": " +
              std::to_string(a) + " vs " + std::to_string(b));
        }
      }
      const auto guard = Download(d_pair + slots * m, kHalfGuard);
      if (std::memcmp(guard.data(), pair_initial.data() + slots * m,
                      kHalfGuard * sizeof(__half)) != 0)
        throw std::runtime_error("paired output overwrote its guard");
      launch_pair();
      const auto replay = Download(d_pair, slots * m);
      if (std::memcmp(paired.data(), replay.data(),
                      paired.size() * sizeof(__half)) != 0) {
        throw std::runtime_error("paired routed SwiGLU replay changed bits");
      }
      CheckHip(hipFree(d_gate_tiles), "paired tile map free");
    }
    CheckHip(hipFree(d_up), "paired up free");
    CheckHip(hipFree(d_pair), "paired output free");
  }

  Result r{0.0, 0.0, 0.0, 0.0};
  for (std::size_t s = 0; s < slots; ++s) {
    const std::size_t t = s / used;
    const std::int32_t e = ids[s];
    for (std::size_t row = 0; row < m; ++row) {
      double ref = 0.0;
      const float* wr = w.values.data() + (e * m + row) * k;
      const float* xr = x.data() + t * k;
      for (std::size_t i = 0; i < k; ++i) {
        ref += static_cast<double>(wr[i]) * xr[i];
      }
      const float f = f16[s * m + row];
      if (!std::isfinite(f)) {
        throw std::runtime_error("routed F16 output is not finite");
      }
      const float v = mmq[s * m + row];
      r.vs_mmq = std::max(r.vs_mmq, std::abs(static_cast<double>(v - f)));
      r.vs_ref = std::max(r.vs_ref, std::abs(ref - f));
      r.mmq_vs_ref = std::max(r.mmq_vs_ref, std::abs(ref - v));
      r.scale = std::max(r.scale, std::abs(ref));
      r.mmq_sq_error += (ref - v) * (ref - v);
      r.ref_sq += ref * ref;
    }
  }
  std::cout << TypeName(type) << " routed n=" << n_tokens << " used=" << used
            << " E=" << experts << " m=" << m << " k=" << k
            << ": worst |F16 - MMQ| " << r.vs_mmq << ", worst |F16 - F64| "
            << r.vs_ref << ", worst |MMQ - F64| " << r.mmq_vs_ref
            << ", MMQ NMSE " << r.mmq_sq_error / r.ref_sq << " (scale "
            << r.scale << ", widest bucket " << max_bucket << ")\n";
  for (void* p :
       {static_cast<void*>(d_w), static_cast<void*>(d_x),
        static_cast<void*>(d_ids), static_cast<void*>(d_counts),
        static_cast<void*>(d_bounds), static_cast<void*>(d_cursors),
        static_cast<void*>(d_rows_token), static_cast<void*>(d_rows_slot),
        static_cast<void*>(d_mmq), static_cast<void*>(d_x_half),
        static_cast<void*>(d_tiles), static_cast<void*>(d_half_tiles),
        static_cast<void*>(d_f16), static_cast<void*>(d_f16_half)}) {
    (void)hipFree(p);
  }
  return r;
}

bool Ok(const Result& r) {
  // The tier quantizes the activations to 8 bits per 32-wide block, the F16
  // route rounds them (and the dequantized weights) to F16, so the two
  // agree to the tier's quantization; the F16 route sits well inside it.
  return r.vs_mmq < 1e-2 * r.scale && r.vs_ref < 2e-3 * r.scale &&
         r.mmq_vs_ref < 1e-2 * r.scale;
}

/// The activations as quantize_q8_1 hands them to the dot products: each
/// 32-wide block becomes its F16 scale times the rounded codes.
std::vector<float> Q8_1Activations(const std::vector<float>& x) {
  std::vector<float> out(x.size());
  for (std::size_t b = 0; b < x.size(); b += 32) {
    float amax = 0.0F;
    for (std::size_t i = b; i < b + 32; ++i)
      amax = std::max(amax, std::abs(x[i]));
    const float d = amax / 127.0F;
    const float dh = __half2float(__float2half(d));
    for (std::size_t i = b; i < b + 32; ++i)
      out[i] = amax == 0.0F ? 0.0F : dh * std::round(x[i] / d);
  }
  return out;
}

/// Reports the vector tier (decode and verify widths) against F64 dots over
/// the dequantized weights, for the gate/up (640 x 2560) and down
/// (2560 x 640) shapes: with the exact activations (the tier's error is its
/// activation quantization, so this reports rather than gates) and with the
/// q8_1 activations it consumes (ggml's q8_1 contract; only F16 scale and sum
/// rounding remain). "Q5_1 quantized" blocks centre like a model's weights.
void ReportVectorAccuracy() {
  constexpr int experts = 8;
  struct Case {
    q::WeightType type;
    bool quantized;
  };
  for (const bool down : {false, true}) {
    const int rows = down ? 2560 : 640;
    const int cols = down ? 640 : 2560;
    const int used = down ? 1 : 2;
    const std::vector<Case> cases =
        down ? std::vector<Case>{{q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}}
             : std::vector<Case>{{q::WeightType::kQ4_K, false},
                                 {q::WeightType::kQ5_K, false},
                                 {q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}};
    for (const auto [type, quantized] : cases) {
      for (const int n : {1, 4, 8}) {
        const std::uint32_t seed =
            0x7EC70000U + 256U * static_cast<int>(type) + (down ? 64U : 0U) + n;
        const Experts w =
            quantized ? MakeQuantizedQ5_1(experts, rows, cols, seed)
            : type == q::WeightType::kQ4_K ? MakeQ4K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_K ? MakeQ5K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_1
                ? MakeQ5_1(experts, rows, cols, seed)
                : MakeQ8_0(experts, rows, cols, seed);
        std::uint32_t state = seed ^ 0xA5A5A5A5U;
        std::vector<float> x(static_cast<std::size_t>(n) * cols);
        for (float& v : x)
          v = Uniform(&state, 2.0F);
        std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * used);
        for (std::size_t i = 0; i < ids.size(); ++i)
          ids[i] = static_cast<std::int32_t>((3 * i + 1) % experts);
        auto* dw = Upload(w.packed);
        auto* dx = Upload(x);
        auto* di = Upload(ids);
        auto* dout = Upload(std::vector<float>(ids.size() * rows, 0.0F));
        if (qfn_mmq_moe_vec(static_cast<int>(type), dw, dx, di, dout, rows,
                            cols, n, experts, used, nullptr))
          throw std::runtime_error("vector accuracy launch failed");
        const auto out = Download(dout, ids.size() * rows);
        const auto xq = Q8_1Activations(x);
        double worst = 0.0, error = 0.0, norm = 0.0;
        double worst_q = 0.0, error_q = 0.0;
        for (std::size_t s = 0; s < ids.size(); ++s) {
          const float* xr = x.data() + (s / used) * cols;
          const float* xqr = xq.data() + (s / used) * cols;
          for (int row = 0; row < rows; ++row) {
            const float* wr =
                w.values.data() +
                (static_cast<std::size_t>(ids[s]) * rows + row) * cols;
            double ref = 0.0, ref_q = 0.0;
            for (int i = 0; i < cols; ++i) {
              ref += static_cast<double>(wr[i]) * xr[i];
              ref_q += static_cast<double>(wr[i]) * xqr[i];
            }
            const double e = ref - out[s * rows + row];
            const double eq = ref_q - out[s * rows + row];
            worst = std::max(worst, std::abs(e));
            worst_q = std::max(worst_q, std::abs(eq));
            error += e * e;
            error_q += eq * eq;
            norm += ref * ref;
          }
        }
        std::cout << TypeName(type) << (quantized ? " quantized" : "")
                  << " vector n=" << n << " m=" << rows << " k=" << cols
                  << ": worst |vector - F64| " << worst << ", NMSE "
                  << error / norm << "; against the q8_1 activations: worst "
                  << worst_q << ", NMSE " << error_q / norm << '\n';
        for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                        static_cast<void*>(di), static_cast<void*>(dout)})
          (void)hipFree(p);
      }
    }
  }
}

/// Both quantized tiers approximate the F64 reference through the same
/// activation quantization, so each may sit a full quantization step from
/// it and two apart from each other.
bool OkQuantized(const Result& r) {
  return r.vs_ref < 1e-2 * r.scale && r.mmq_vs_ref < 1e-2 * r.scale &&
         r.vs_mmq < 2e-2 * r.scale;
}

/// MMQ tier and routed vector path for a GSQ-RCO format over the same
/// routing, against an F64 reference over the CPU-dequantized weights.
Result RunLowBit(q::WeightType type, std::size_t n_tokens, std::size_t used,
                 std::size_t experts, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  const Experts w = MakeExperts(type, experts, m, k, seed);
  const std::size_t slots = n_tokens * used;
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(n_tokens * k);
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  std::uint8_t* d_w = Upload(w.packed);
  float* d_x = Upload(x);
  std::int32_t* d_ids = Upload(ids);
  const std::vector<float> zeros(slots * m, 0.0F);
  float* d_mmq = Upload(zeros);
  float* d_vec = Upload(zeros);
  if (qfn_mmq_moe_raw(static_cast<int>(type), d_w, d_x, d_ids, d_mmq,
                      static_cast<int>(m), static_cast<int>(k),
                      static_cast<int>(n_tokens), static_cast<int>(experts),
                      static_cast<int>(used), nullptr) != 0)
    throw std::runtime_error("MMQ routed GEMM failed");
  if (qfn_mmq_moe_vec(static_cast<int>(type), d_w, d_x, d_ids, d_vec,
                      static_cast<int>(m), static_cast<int>(k),
                      static_cast<int>(n_tokens), static_cast<int>(experts),
                      static_cast<int>(used), nullptr) != 0)
    throw std::runtime_error("routed vector GEMM failed");
  CheckHip(hipDeviceSynchronize(), "low-bit routed GEMMs");
  const auto mmq = Download(d_mmq, slots * m);
  const auto vec = Download(d_vec, slots * m);
  Result r{0.0, 0.0, 0.0, 0.0};
  for (std::size_t s = 0; s < slots; ++s) {
    const std::size_t t = s / used;
    const std::int32_t e = ids[s];
    for (std::size_t row = 0; row < m; ++row) {
      double ref = 0.0;
      const float* wr = w.values.data() + (e * m + row) * k;
      const float* xr = x.data() + t * k;
      for (std::size_t i = 0; i < k; ++i) {
        ref += static_cast<double>(wr[i]) * xr[i];
      }
      const float v = mmq[s * m + row];
      const float u = vec[s * m + row];
      if (!std::isfinite(v) || !std::isfinite(u)) {
        throw std::runtime_error("low-bit routed output is not finite");
      }
      r.vs_mmq = std::max(r.vs_mmq, std::abs(static_cast<double>(u - v)));
      r.vs_ref = std::max(r.vs_ref, std::abs(ref - static_cast<double>(u)));
      r.mmq_vs_ref =
          std::max(r.mmq_vs_ref, std::abs(ref - static_cast<double>(v)));
      r.scale = std::max(r.scale, std::abs(ref));
    }
  }
  std::cout << TypeName(type) << " low-bit routed n=" << n_tokens
            << " used=" << used << " E=" << experts << " m=" << m << " k=" << k
            << ": worst |MMVQ - MMQ| " << r.vs_mmq << ", worst |MMVQ - F64| "
            << r.vs_ref << ", worst |MMQ - F64| " << r.mmq_vs_ref << " (scale "
            << r.scale << ")\n";
  for (void* p : {static_cast<void*>(d_w), static_cast<void*>(d_x),
                  static_cast<void*>(d_ids), static_cast<void*>(d_mmq),
                  static_cast<void*>(d_vec)}) {
    (void)hipFree(p);
  }
  return r;
}

void CheckVectorGrouping(bool down = false) {
  constexpr int experts = 8;
  const int cols = down ? 640 : 2560;
  const int tokens = down ? 640 : 64;
  const int used = down ? 1 : 3;
  constexpr std::size_t guard = 16;
  constexpr float poison = -1234567.0F;
  const std::vector<q::WeightType> formats =
      down ? std::vector{q::WeightType::kQ5_1, q::WeightType::kQ8_0,
                         q::WeightType::kQ2_0, q::WeightType::kIQ4_NL}
           : std::vector{q::WeightType::kQ4_K,    q::WeightType::kQ5_K,
                         q::WeightType::kQ6_K,    q::WeightType::kQ5_1,
                         q::WeightType::kQ8_0,    q::WeightType::kQ2_0,
                         q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
                         q::WeightType::kIQ2_S,   q::WeightType::kIQ3_XXS,
                         q::WeightType::kIQ3_S,   q::WeightType::kIQ4_NL,
                         q::WeightType::kIQ4_XS};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  // Mix ordinary and small activations: saturated SwiGLU alone misses
  // rounding changes that appear in real predictor inputs.
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = Uniform(&seed, !down && (i / cols) % 2 ? 1.0F / 128.0F : 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] =
          j == 1 || (down && t % 11 == 1) ? -1 : (t + j) % experts;
  if (!down) {
    // Exercise both repeated experts across tokens and duplicate slots
    // within one token; each output must retain its original slot.
    ids[2] = ids[0];
    ids[6 * used + 2] = ids[6 * used];
  }
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  for (int rows : {down ? 2560 : 64, down ? 2561 : 65}) {
    std::vector<Experts> weights, paired_weights;
    for (std::size_t f = 0; f < formats.size(); ++f) {
      weights.push_back(MakeExperts(formats[f], experts, rows, cols,
                                    11 + static_cast<std::uint32_t>(13 * f)));
      paired_weights.push_back(
          MakeExperts(formats[f], experts, rows, cols,
                      71 + static_cast<std::uint32_t>(2 * f)));
    }
    const std::size_t count = tokens * used * rows;
    const std::vector<float> dirty(count + 2 * guard, poison);
    auto* scalar = Upload(dirty);
    auto* batch = Upload(dirty);
    auto* paired_scalar = Upload(dirty);
    auto* paired_batch = Upload(dirty);
    const auto check_output = [&](const float* device, int n) {
      const auto output = Download(device, dirty.size());
      for (std::size_t i = 0; i < output.size(); ++i) {
        if (i < guard || i >= guard + n * used * rows) {
          if (output[i] != poison)
            throw std::runtime_error("routed vector output guard changed");
          continue;
        }
        const std::size_t slot = (i - guard) / rows;
        const bool zero =
            ids[slot] < 0 || (ids[slot] == 0 && (i - guard) % rows == 0);
        if (!std::isfinite(output[i]) || output[i] == poison ||
            (zero && output[i] != 0.0F))
          throw std::runtime_error("routed vector did not write a valid row");
      }
      return output;
    };
    for (std::size_t f = 0; f < weights.size(); ++f) {
      // Poison block 0's F16 scale. A nonfinite projection must still
      // produce zero, just as an inactive expert does.
      const __half infinite_scale = __float2half(INFINITY);
      const std::size_t scale = QuantScaleOffset(formats[f]);
      std::memcpy(weights[f].packed.data() + scale, &infinite_scale,
                  sizeof(infinite_scale));
      std::memcpy(paired_weights[f].packed.data() + scale, &infinite_scale,
                  sizeof(infinite_scale));
      auto* wb = Upload(paired_weights[f].packed);
      auto* w = Upload(weights[f].packed);
      CheckHip(hipMemcpy(scalar, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison scalar output");
      for (int t = 0; t < tokens; ++t)
        if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), w, dx + t * cols,
                            di + t * used, scalar + guard + t * used * rows,
                            rows, cols, 1, experts, used, nullptr))
          throw std::runtime_error("scalar routed vector launch failed");
      const auto reference = check_output(scalar, tokens);
      CheckHip(hipMemcpy(paired_scalar, dirty.data(),
                         dirty.size() * sizeof(float), hipMemcpyHostToDevice),
               "poison paired reference");
      if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), wb, dx, di,
                          paired_scalar + guard, rows, cols, tokens, experts,
                          used, nullptr))
        throw std::runtime_error("paired reference projection failed");
      const auto reference_b = check_output(paired_scalar, tokens);
      const auto widths =
          down ? std::vector{2,  3,  4,  7,  8,   10,  20,  21,  30,  40,
                             70, 79, 80, 81, 159, 160, 200, 201, 319, 640}
               : std::vector{2, 3, 4, 7, 8, 9, 16, 31, 32, 33, 64};
      for (int n : widths) {
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison batched output");
        if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), w, dx, di,
                            batch + guard, rows, cols, n, experts, used,
                            nullptr))
          throw std::runtime_error("batched routed vector launch failed");
        const auto output = check_output(batch, n);
        if (std::memcmp(reference.data() + guard, output.data() + guard,
                        n * used * rows * sizeof(float)) != 0)
          throw std::runtime_error("routed vector grouping changed format " +
                                   std::to_string(f) + " width " +
                                   std::to_string(n));
      }
      for (int n : {1, 4, 7}) {
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison paired gate");
        CheckHip(hipMemcpy(paired_batch, dirty.data(),
                           dirty.size() * sizeof(float), hipMemcpyHostToDevice),
                 "poison paired up");
        if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), w, dx, di,
                            batch + guard, rows, cols, n, experts, used,
                            nullptr, wb, paired_batch + guard))
          throw std::runtime_error("paired vector projection failed");
        const auto gate = check_output(batch, n);
        const auto up = check_output(paired_batch, n);
        const std::size_t bytes = n * used * rows * sizeof(float);
        if (std::memcmp(reference.data() + guard, gate.data() + guard, bytes) ||
            std::memcmp(reference_b.data() + guard, up.data() + guard, bytes))
          throw std::runtime_error(
              "paired vector differs from separate projections");
      }
      if (formats[f] != q::WeightType::kQ5_1) {
        // Compare the fused vector path with the original GPU SwiGLU too:
        // inactive experts, nonfinite scales and a ragged last row must
        // retain their exact values and output guards.
        q::Swiglu(scalar + guard, paired_scalar + guard, count, nullptr);
        const auto gated_reference = Download(scalar, dirty.size());
        const auto gated_widths =
            !down && qfn_mmq_moe_gated_batch_type(
                         static_cast<int>(formats[f])) != 0
                ? std::vector{1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 31, 32, 33, 64}
                : std::vector{1, 2, 3, 4, 5, 6, 7, 8};
        for (int n : gated_widths) {
          CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                             hipMemcpyHostToDevice),
                   "poison gated output");
          if (qfn_mmq_moe_gated_vec(static_cast<int>(formats[f]), w, wb, dx, di,
                                    batch + guard, rows, cols, n, experts, used,
                                    nullptr))
            throw std::runtime_error("gated vector launch failed");
          const auto gated = check_output(batch, n);
          if (std::memcmp(gated_reference.data() + guard, gated.data() + guard,
                          n * used * rows * sizeof(float)) != 0) {
            for (int i = 0; i < n * used * rows; ++i) {
              if (std::memcmp(&gated_reference[guard + i], &gated[guard + i],
                              sizeof(float)) != 0) {
                std::cerr << "first changed slot/row=" << i
                          << " expected=" << std::hexfloat
                          << gated_reference[guard + i]
                          << " actual=" << gated[guard + i] << std::defaultfloat
                          << '\n';
                break;
              }
            }
            throw std::runtime_error(
                "gated vector changed SwiGLU output for format " +
                std::to_string(f) + " width " + std::to_string(n) +
                (down ? " down rows" : " gate rows"));
          }
        }
        if (!down) {
          // A producer's decode Q8_1 rows reach the same gated kernel and
          // must keep every bit of the F32 entry's quantized activation.
          std::uint8_t* dq = nullptr;
          CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(tokens, cols)),
                   "prequantized gated rows");
          if (qfn_mmq_quantize_q8_1(dx, dq, tokens, cols, nullptr))
            throw std::runtime_error(
                "prequantized gated input quantization failed");
          for (int n : gated_widths) {
            CheckHip(
                hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                          hipMemcpyHostToDevice),
                "poison prequantized gated output");
            if (qfn_mmq_moe_gated_vec_preq(static_cast<int>(formats[f]), w, wb,
                                           dq, di, batch + guard, rows, cols, n,
                                           experts, used, nullptr))
              throw std::runtime_error("prequantized gated launch failed");
            const auto gated = check_output(batch, n);
            if (std::memcmp(gated_reference.data() + guard,
                            gated.data() + guard,
                            n * used * rows * sizeof(float)) != 0)
              throw std::runtime_error(
                  "prequantized gated vector differs for format " +
                  std::to_string(f) + " width " + std::to_string(n));
          }
          CheckHip(hipFree(dq), "prequantized gated rows free");
        }
      }
      CheckHip(hipFree(wb), "paired weight free");
      CheckHip(hipFree(w), "grouping weight free");
    }
    CheckHip(hipFree(scalar), "scalar output free");
    CheckHip(hipFree(batch), "batch output free");
    CheckHip(hipFree(paired_scalar), "paired reference free");
    CheckHip(hipFree(paired_batch), "paired output free");
  }
  CheckHip(hipFree(dx), "grouping input free");
  CheckHip(hipFree(di), "grouping IDs free");
}

/// A routed call with one expert and one slot per token keeps its per-token
/// ids: inactive slots write zero and every routed format, including Q5_1,
/// takes that dispatch. Only the dense entry has the all-rows-share-one-expert
/// contract.
void CheckSingleExpertRouted() {
  constexpr int rows = 2;
  constexpr int cols = 2560;
  constexpr int tokens = 64;
  constexpr int used = 1;
  constexpr std::size_t guard = 8;
  constexpr float poison = -1234567.0F;
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 0x51E1E7U;
  for (float& v : x)
    v = Uniform(&seed, 2.0F);
  auto* dx = Upload(x);
  std::vector<std::int32_t> ids(tokens, 0);
  for (int t = 3; t < tokens; t += 9)
    ids[t] = -1;
  auto* di = Upload(ids);
  const std::vector<float> dirty(std::size_t{tokens} * used * rows + guard,
                                 poison);
  auto* out = Upload(dirty);
  const std::vector<q::WeightType> formats = {
      q::WeightType::kQ4_K, q::WeightType::kQ5_1, q::WeightType::kQ2_0,
      q::WeightType::kIQ4_XS};
  for (std::size_t f = 0; f < formats.size(); ++f) {
    const Experts w =
        MakeExperts(formats[f], 1, rows, cols, 0x9E1100U + 17U * f);
    auto* d_w = Upload(w.packed);
    std::vector<float> scalar(dirty.size(), poison);
    for (int t = 0; t < tokens; ++t) {
      CheckHip(hipMemcpy(out, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison single-expert reference");
      if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), d_w, dx + t * cols,
                          di + t, out + guard, rows, cols, 1, 1, used,
                          nullptr) != 0)
        throw std::runtime_error("single-expert scalar routed call failed");
      CheckHip(hipMemcpy(scalar.data() + t * used * rows, out + guard,
                         used * rows * sizeof(float), hipMemcpyDeviceToHost),
               "single-expert scalar output");
    }
    for (int n : {9, 64}) {
      CheckHip(hipMemcpy(out, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison single-expert batch");
      if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), d_w, dx, di,
                          out + guard, rows, cols, n, 1, used, nullptr) != 0)
        throw std::runtime_error("single-expert routed batch failed");
      const auto batch = Download(out, dirty.size());
      if (std::memcmp(scalar.data(), batch.data() + guard,
                      std::size_t{n} * used * rows * sizeof(float)) != 0)
        throw std::runtime_error("single-expert routed rows differ at width " +
                                 std::to_string(n));
      for (std::size_t i = 0; i < batch.size(); ++i)
        if ((i < guard || i >= guard + std::size_t{n} * used * rows) &&
            batch[i] != poison)
          throw std::runtime_error("single-expert routed guard changed");
    }
    CheckHip(hipFree(d_w), "single-expert weight free");
  }
  std::cout << "single-expert routed: per-token ids and Q5_1 exact at 9/64 "
               "rows\n";
  for (void* p : {static_cast<void*>(dx), static_cast<void*>(di),
                  static_cast<void*>(out)})
    CheckHip(hipFree(p), "single-expert scratch free");
}

/// Wide verification groups equal experts across the complete batch: one
/// decoded weight fragment serves every token of its group. A disjoint route
/// leaves one token per group, the single-token route, and a shared route
/// puts eight tokens in a group that straddles the eight-row chunk boundary.
/// Both must keep the separate projections plus SwiGLU byte for byte, as must
/// an eight-row chunked pass over the same rows.
void CheckWideGatedBatch() {
  constexpr int cols = 2560;
  constexpr int rows = 65;
  constexpr int experts = 64;
  constexpr int used = 1;
  constexpr int tokens = 64;
  constexpr std::size_t guard = 16;
  constexpr float poison = -1234567.0F;
  const std::vector<q::WeightType> formats = {
      q::WeightType::kQ4_K,  q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
      q::WeightType::kIQ2_S, q::WeightType::kIQ3_XXS, q::WeightType::kIQ3_S,
      q::WeightType::kIQ4_XS};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 0x9A5U;
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = Uniform(&seed, (i / cols) % 2 ? 1.0F / 128.0F : 2.0F);
  auto* dx = Upload(x);
  const std::size_t count = std::size_t{tokens} * used * rows;
  const std::vector<float> dirty(count + 2 * guard, poison);
  auto* batch = Upload(dirty);
  auto* chunks = Upload(dirty);
  auto* gate_ref = Upload(dirty);
  auto* up_ref = Upload(dirty);
  const auto check_output = [&](const float* device, int n) {
    const auto output = Download(device, dirty.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
      if (i < guard || i >= guard + std::size_t{n} * used * rows) {
        if (output[i] != poison)
          throw std::runtime_error("wide gated output guard changed");
        continue;
      }
      if (!std::isfinite(output[i]) || output[i] == poison)
        throw std::runtime_error("wide gated output row is not finite");
    }
    return output;
  };
  for (std::size_t f = 0; f < formats.size(); ++f) {
    auto gate = MakeExperts(formats[f], experts, rows, cols, 41 + 2 * f);
    auto up = MakeExperts(formats[f], experts, rows, cols, 71 + 2 * f);
    // One nonfinite scale per projection: each must clamp before SwiGLU, as
    // the separate projections do.
    const __half infinite_scale = __float2half(INFINITY);
    const std::size_t scale = QuantScaleOffset(formats[f]);
    std::memcpy(gate.packed.data() + scale, &infinite_scale,
                sizeof(infinite_scale));
    std::memcpy(up.packed.data() + scale + QuantBlockBytes(formats[f]),
                &infinite_scale, sizeof(infinite_scale));
    auto* wg = Upload(gate.packed);
    auto* wu = Upload(up.packed);
    for (int shared : {0, 1}) {
      std::vector<std::int32_t> route(tokens);
      for (int t = 0; t < tokens; ++t)
        route[t] = shared ? t % 6 : t;
      auto* dr = Upload(route);
      CheckHip(hipMemcpy(gate_ref, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison wide gate reference");
      CheckHip(hipMemcpy(up_ref, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison wide up reference");
      if (qfn_mmq_moe_vec(static_cast<int>(formats[f]), wg, dx, dr,
                          gate_ref + guard, rows, cols, tokens, experts, used,
                          nullptr) != 0 ||
          qfn_mmq_moe_vec(static_cast<int>(formats[f]), wu, dx, dr,
                          up_ref + guard, rows, cols, tokens, experts, used,
                          nullptr) != 0)
        throw std::runtime_error("wide gated reference projection failed");
      q::Swiglu(gate_ref + guard, up_ref + guard,
                static_cast<std::size_t>(tokens) * used * rows, nullptr);
      const auto reference = check_output(gate_ref, tokens);
      for (int n : {9, 17, 33, 64}) {
        CheckHip(hipMemcpy(chunks, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison eight-row gated chunks");
        for (int t = 0; t < n; t += 8) {
          const int chunk = std::min(8, n - t);
          if (qfn_mmq_moe_gated_vec(
                  static_cast<int>(formats[f]), wg, wu, dx + t * cols,
                  dr + t * used, chunks + guard + std::size_t{t} * used * rows,
                  rows, cols, chunk, experts, used, nullptr) != 0)
            throw std::runtime_error("eight-row gated chunk failed");
        }
        const auto chunked = check_output(chunks, n);
        if (std::memcmp(reference.data() + guard, chunked.data() + guard,
                        std::size_t{n} * used * rows * sizeof(float)) != 0)
          throw std::runtime_error(
              "eight-row gated chunks differ from the separate projections");
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison wide gated output");
        if (qfn_mmq_moe_gated_vec(static_cast<int>(formats[f]), wg, wu, dx, dr,
                                  batch + guard, rows, cols, n, experts, used,
                                  nullptr) != 0)
          throw std::runtime_error("wide gated batch failed");
        const auto wide = check_output(batch, n);
        if (std::memcmp(reference.data() + guard, wide.data() + guard,
                        std::size_t{n} * used * rows * sizeof(float)) != 0)
          throw std::runtime_error("wide gated batch changed " +
                                   std::string(TypeName(formats[f])) +
                                   (shared != 0 ? " shared" : " disjoint") +
                                   " routing at width " + std::to_string(n));
      }
      CheckHip(hipFree(dr), "wide gated IDs free");
    }
    CheckHip(hipFree(wu), "wide up weight free");
    CheckHip(hipFree(wg), "wide gate weight free");
  }
  std::cout << "wide gated batch: disjoint and shared groups straddling the "
               "eight-row boundary exact at 9/17/33/64 rows\n";
  for (void* p : {static_cast<void*>(dx), static_cast<void*>(batch),
                  static_cast<void*>(chunks), static_cast<void*>(gate_ref),
                  static_cast<void*>(up_ref)})
    CheckHip(hipFree(p), "wide gated scratch free");
}

/// The decode shared-expert pair runs one gated vector launch with a single
/// expert and a stable zero id. It must reproduce the dense prequantized
/// gate/up pair followed by SwiGLU byte for byte, including each
/// projection's nonfinite handling and the output guards, for every format
/// that takes the fused route.
void CheckDenseGatedExact() {
  constexpr int rows = 640;
  constexpr int cols = 2560;
  constexpr int tokens = 8;
  constexpr std::size_t guard = 16;
  constexpr float poison = -1234567.0F;
  const std::vector<q::WeightType> formats = {
      q::WeightType::kQ4_K,   q::WeightType::kQ5_K,    q::WeightType::kQ6_K,
      q::WeightType::kQ2_0,   q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
      q::WeightType::kIQ2_S,  q::WeightType::kIQ3_XXS, q::WeightType::kIQ3_S,
      q::WeightType::kIQ4_NL, q::WeightType::kIQ4_XS};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 0x737301U;
  // Mix ordinary and small activations: saturated SwiGLU alone misses
  // rounding changes that appear in real predictor inputs.
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = Uniform(&seed, (i / cols) % 2 ? 1.0F / 128.0F : 2.0F);
  auto* dx = Upload(x);
  void* dq = nullptr;
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(tokens, cols)),
           "dense gated rows");
  if (qfn_mmq_quantize_q8_1(dx, dq, tokens, cols, nullptr) != 0)
    throw std::runtime_error("dense gated quantization failed");
  const std::vector<std::int32_t> zero_ids(tokens, 0);
  auto* di = Upload(zero_ids);
  const std::size_t count = std::size_t{tokens} * rows;
  const std::vector<float> dirty(count + guard, poison);
  auto* ref_gate = Upload(dirty);
  auto* ref_up = Upload(dirty);
  auto* fused = Upload(dirty);

  for (std::size_t f = 0; f < formats.size(); ++f) {
    for (int poisoned = 0; poisoned < 2; ++poisoned) {
      auto gate =
          MakeExperts(formats[f], 1, rows, cols, 0x737300U + 2 * f + poisoned);
      auto up =
          MakeExperts(formats[f], 1, rows, cols, 0x747400U + 2 * f + poisoned);
      if (poisoned != 0) {
        // One nonfinite scale per projection: each must clamp before
        // SwiGLU exactly as the separate dense projections do.
        const __half infinite_scale = __float2half(INFINITY);
        const std::size_t gate_scale = QuantScaleOffset(formats[f]);
        const std::size_t up_scale = gate_scale + QuantBlockBytes(formats[f]);
        std::memcpy(gate.packed.data() + gate_scale, &infinite_scale,
                    sizeof(infinite_scale));
        std::memcpy(up.packed.data() + up_scale, &infinite_scale,
                    sizeof(infinite_scale));
      }
      auto* d_gate = Upload(gate.packed);
      auto* d_up = Upload(up.packed);
      for (int n = 1; n <= tokens; ++n) {
        const std::size_t bytes =
            static_cast<std::size_t>(n) * rows * sizeof(float);
        CheckHip(hipMemcpy(ref_gate, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison dense gate");
        CheckHip(hipMemcpy(ref_up, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison dense up");
        CheckHip(hipMemcpy(fused, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison fused pair");
        if (qfn_mmq_dense_vec_preq(static_cast<int>(formats[f]), d_gate, dq,
                                   ref_gate, rows, n, cols, nullptr) != 0 ||
            qfn_mmq_dense_vec_preq(static_cast<int>(formats[f]), d_up, dq,
                                   ref_up, rows, n, cols, nullptr) != 0)
          throw std::runtime_error("dense prequantized pair failed");
        q::Swiglu(ref_gate, ref_up, static_cast<std::size_t>(n) * rows,
                  nullptr);
        const auto expected = Download(ref_gate, count + guard);
        if (qfn_mmq_moe_gated_vec_preq(static_cast<int>(formats[f]), d_gate,
                                       d_up, dq, di, fused, rows, cols, n, 1, 1,
                                       nullptr) != 0)
          throw std::runtime_error("fused shared-expert pair failed");
        const auto actual = Download(fused, count + guard);
        if (std::memcmp(expected.data(), actual.data(), bytes) != 0)
          throw std::runtime_error(
              "fused shared-expert pair differs from the dense pair for " +
              std::string(TypeName(formats[f])) + " width " +
              std::to_string(n));
        for (std::size_t i = static_cast<std::size_t>(n) * rows;
             i < count + guard; ++i) {
          if (actual[i] != poison)
            throw std::runtime_error(
                "fused shared-expert pair overwrote its guard");
        }
      }
      CheckHip(hipFree(d_gate), "dense pair gate free");
      CheckHip(hipFree(d_up), "dense pair up free");
    }
  }
  std::cout << "fused shared-expert pair: exact against the dense "
               "prequantized pair at 1..8 rows, every format\n";
  for (void* p : {static_cast<void*>(dx), dq, static_cast<void*>(di),
                  static_cast<void*>(ref_gate), static_cast<void*>(ref_up),
                  static_cast<void*>(fused)})
    CheckHip(hipFree(p), "dense pair free");
}

void CheckPairedMmq(q::WeightType type) {
  constexpr int experts = 8, rows = 64, cols = 512, tokens = 65, used = 3;
  const auto a = MakeExperts(type, experts, rows, cols, 11);
  const auto b = MakeExperts(type, experts, rows, cols, 23);
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] = (t + j) % experts;
  auto* wa = Upload(a.packed);
  auto* wb = Upload(b.packed);
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  const std::vector<float> zeros(tokens * used * rows);
  auto* ra = Upload(zeros);
  auto* rb = Upload(zeros);
  auto* pa = Upload(zeros);
  auto* pb = Upload(zeros);
  const int type_id = static_cast<int>(type);
  if (qfn_mmq_moe_raw(type_id, wa, dx, di, ra, rows, cols, tokens, experts,
                      used, nullptr) ||
      qfn_mmq_moe_raw(type_id, wb, dx, di, rb, rows, cols, tokens, experts,
                      used, nullptr) ||
      qfn_mmq_moe_pair_unique(type_id, wa, wb, dx, di, pa, pb, rows, cols,
                              tokens, experts, used, nullptr)) {
    throw std::runtime_error("paired MMQ launch failed");
  }
  const bool equal = Download(ra, zeros.size()) == Download(pa, zeros.size()) &&
                     Download(rb, zeros.size()) == Download(pb, zeros.size());
  for (void* ptr :
       {static_cast<void*>(wa), static_cast<void*>(wb), static_cast<void*>(dx),
        static_cast<void*>(di), static_cast<void*>(ra), static_cast<void*>(rb),
        static_cast<void*>(pa), static_cast<void*>(pb)})
    CheckHip(hipFree(ptr), "paired MMQ free");
  if (!equal)
    throw std::runtime_error(std::string("paired MMQ differs from separate ") +
                             TypeName(type) + " projections");
}

/// The pair's SwiGLU formed in the down projection's activation quantize
/// must reproduce SwigluKernel plus the plain entry bit for bit.
void CheckSiluDownMmq(q::WeightType type) {
  constexpr int experts = 4, rows = 256, cols = 256, tokens = 17, used = 3;
  constexpr int down = 32;
  const auto w = MakeExperts(type, experts, down, rows, 29);
  std::vector<float> gate(tokens * used * rows), up(tokens * used * rows);
  std::uint32_t seed = 91;
  for (auto& v : gate)
    v = Uniform(&seed, 2.0F);
  for (auto& v : up)
    v = Uniform(&seed, 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] = (t + 2 * j) % experts;
  auto* dw = Upload(w.packed);
  auto* dg = Upload(gate);
  auto* du = Upload(up);
  auto* di = Upload(ids);
  auto* sg = Upload(gate);
  const std::vector<float> zeros(tokens * used * down);
  auto* ref = Upload(zeros);
  auto* fus = Upload(zeros);
  q::Swiglu(sg, du, gate.size(), nullptr);
  if (qfn_mmq_moe_raw(static_cast<int>(type), dw, sg, di, ref, down, rows,
                      tokens, experts, used, nullptr) ||
      qfn_mmq_moe_raw_silu(static_cast<int>(type), dw, dg, du, di, fus, down,
                           rows, tokens, experts, used, nullptr)) {
    throw std::runtime_error("silu down MMQ launch failed");
  }
  const bool equal = Download(ref, zeros.size()) == Download(fus, zeros.size());
  for (void* ptr :
       {static_cast<void*>(dw), static_cast<void*>(dg), static_cast<void*>(du),
        static_cast<void*>(di), static_cast<void*>(sg), static_cast<void*>(ref),
        static_cast<void*>(fus)})
    CheckHip(hipFree(ptr), "silu down free");
  if (!equal)
    throw std::runtime_error(
        std::string("quantize-formed SwiGLU differs for ") + TypeName(type) +
        " down rows");
}

/// Routed rows must not depend on the MMQ tile width: production fits that
/// width to the expert bucket distribution (RoutedHints), which changes with
/// the chunk width, so bulk and chunked prefill can pick different widths
/// (session_test CheckPrefillChunks requires identical logits).
void CheckMoeWidthExact(q::WeightType type, std::size_t n_tokens,
                        std::size_t used, std::size_t experts, std::size_t m,
                        std::size_t k, std::uint32_t seed) {
  constexpr int kFirst = 16, kLast = 80, kStep = 16;
  const Experts w = MakeExperts(type, experts, m, k, seed);
  const std::size_t slots = n_tokens * used;
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    for (std::size_t u = 0; u < used; ++u) {
      ids[t * used + u] =
          static_cast<std::int32_t>(NextRandom(&state) % experts);
    }
  }
  std::vector<float> x(n_tokens * k);
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  std::uint32_t max_rows = 1;
  {
    std::vector<std::uint32_t> counts(experts, 0);
    for (std::int32_t e : ids) {
      max_rows = std::max(max_rows, ++counts[static_cast<std::size_t>(e)]);
    }
  }
  std::uint8_t* d_w = Upload(w.packed);
  float* d_x = Upload(x);
  std::int32_t* d_ids = Upload(ids);
  const std::vector<float> zeros(slots * m, 0.0F);
  std::vector<float> reference;
  for (int tile_cols = kFirst; tile_cols <= kLast; tile_cols += kStep) {
    qfn_mmq_set_routed_max_expert_rows(static_cast<int>(max_rows));
    qfn_mmq_set_routed_tile_cols(tile_cols);
    float* d_out = Upload(zeros);
    if (qfn_mmq_moe_raw(static_cast<int>(type), d_w, d_x, d_ids, d_out,
                        static_cast<int>(m), static_cast<int>(k),
                        static_cast<int>(n_tokens), static_cast<int>(experts),
                        static_cast<int>(used), nullptr) != 0)
      throw std::runtime_error("routed width MMQ launch failed");
    CheckHip(hipDeviceSynchronize(), "routed width MMQ");
    const auto out = Download(d_out, zeros.size());
    CheckHip(hipFree(d_out), "routed width MMQ free");
    if (reference.empty()) {
      reference = out;
      continue;
    }
    for (std::size_t s = 0; s < slots; ++s) {
      if (std::memcmp(reference.data() + s * m, out.data() + s * m,
                      m * sizeof(float)) != 0) {
        throw std::runtime_error(
            std::string("routed projection depends on the tile width: ") +
            TypeName(type) + " n=" + std::to_string(n_tokens) +
            " used=" + std::to_string(used) + " E=" + std::to_string(experts) +
            " m=" + std::to_string(m) + " k=" + std::to_string(k) + " slot=" +
            std::to_string(s) + " width=" + std::to_string(tile_cols) + " vs " +
            std::to_string(kFirst));
      }
    }
  }
  std::cout << TypeName(type) << " routed width exact n=" << n_tokens
            << " used=" << used << " E=" << experts << " m=" << m << " k=" << k
            << "\n";
  for (void* p : {static_cast<void*>(d_w), static_cast<void*>(d_x),
                  static_cast<void*>(d_ids)})
    CheckHip(hipFree(p), "routed width free");
}

/// One separate-route F32 launch over the full compaction pipeline: the
/// host tile map at 16-row tiles (the routed gate/up view of a prefill
/// batch), RoutedCompact and the GEMM.
std::vector<float> RoutedLaunch(q::WeightType type, const std::uint8_t* d_w,
                                const __half* d_x_half, std::size_t n_tokens,
                                const std::vector<std::int32_t>& ids,
                                std::size_t used, std::size_t experts,
                                std::size_t m, std::size_t k) {
  const std::size_t slots = n_tokens * used;
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids) {
    ++counts[e];
  }
  std::int32_t* d_ids = Upload(ids);
  std::uint32_t* d_counts = Upload(counts);
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(std::vector<std::int32_t>(compact, 0));
  std::int32_t* d_rows_slot = Upload(std::vector<std::int32_t>(compact, 0));
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  std::vector<std::int32_t> tiles;
  for (std::size_t e = 0; e < experts; ++e) {
    const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
    for (std::uint32_t j = 0; j < (padded + 15u) / 16u; ++j) {
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
  }
  std::int32_t* d_tiles = Upload(tiles);
  float* d_out = Upload(std::vector<float>(slots * m, 0.0F));
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), 16, d_bounds,
                        d_rows_token, d_rows_slot, nullptr, d_out, nullptr, m,
                        k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM rejected the shape");
  }
  CheckHip(hipDeviceSynchronize(), "routed F16 GEMM");
  auto out = Download(d_out, slots * m);
  CheckHip(hipFree(d_ids), "free ids");
  CheckHip(hipFree(d_counts), "free counts");
  CheckHip(hipFree(d_bounds), "free bounds");
  CheckHip(hipFree(d_cursors), "free cursors");
  CheckHip(hipFree(d_rows_token), "free rows_token");
  CheckHip(hipFree(d_rows_slot), "free rows_slot");
  CheckHip(hipFree(d_tiles), "free tiles");
  CheckHip(hipFree(d_out), "free out");
  return out;
}

/// The compaction permutes the bucket rows by atomics and a batch's rows
/// spread over more tiles than a tail's: every routed output row must stay
/// bit-identical across repeats and across the batch width that contains
/// it (the catch-up audit relies on both).
void CheckRoutedBatchExact(q::WeightType type, std::size_t n_full,
                           std::size_t skip, std::size_t used,
                           std::size_t experts, std::size_t m, std::size_t k,
                           std::uint32_t seed) {
  const Experts w = MakeExperts(type, experts, m, k, seed);
  std::vector<std::int32_t> ids(n_full * used);
  std::uint32_t state = seed ^ 0xAB12CD34U;
  for (std::size_t t = 0; t < n_full; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(n_full * k);
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_half[i] = __float2half(x[i]);
  }
  const std::size_t n_tail = n_full - skip;
  std::vector<__half> x_tail(x_half.begin() + skip * k, x_half.end());
  std::vector<std::int32_t> ids_tail(ids.begin() + skip * used, ids.end());
  std::uint8_t* d_w = Upload(w.packed);
  __half* d_x_half = Upload(x_half);
  __half* d_x_tail = Upload(x_tail);
  const auto full1 =
      RoutedLaunch(type, d_w, d_x_half, n_full, ids, used, experts, m, k);
  const auto full2 =
      RoutedLaunch(type, d_w, d_x_half, n_full, ids, used, experts, m, k);
  const auto tail =
      RoutedLaunch(type, d_w, d_x_tail, n_tail, ids_tail, used, experts, m, k);
  for (std::size_t s = 0; s < full1.size(); ++s) {
    if (std::memcmp(&full1[s], &full2[s], sizeof(float)) != 0) {
      throw std::runtime_error(
          "routed F16 route depends on the compaction order: " +
          std::string(TypeName(type)) + " row " + std::to_string(s));
    }
  }
  for (std::size_t s = 0; s < tail.size(); ++s) {
    if (std::memcmp(&full1[(skip * used * m) + s], &tail[s], sizeof(float)) !=
        0) {
      throw std::runtime_error("routed F16 route depends on the batch width: " +
                               std::string(TypeName(type)) + " row " +
                               std::to_string(s));
    }
  }
  std::cout << TypeName(type) << " routed batch exact n=" << n_full
            << " tail=" << n_tail << " E=" << experts << " m=" << m
            << " k=" << k << "\n";
  CheckHip(hipFree(d_w), "free w");
  CheckHip(hipFree(d_x_half), "free x");
  CheckHip(hipFree(d_x_tail), "free x tail");
}

/// Decode-shaped gated experts (640 x 2560, top-10 of 32): a multi-token
/// launch must equal one launch per token bit for bit, with and without
/// caller-quantized rows, because a batched decode cycle and an isolated
/// one must produce the same tokens.
void CheckGatedDecodeShape() {
  constexpr int experts = 32, rows = 640, cols = 2560, used = 10, tokens = 8;
  for (const auto type :
       {q::WeightType::kQ4_K, q::WeightType::kQ5_K, q::WeightType::kQ8_0}) {
    const auto make = [&](std::uint32_t seed) {
      return type == q::WeightType::kQ4_K ? MakeQ4K(experts, rows, cols, seed)
             : type == q::WeightType::kQ5_K
                 ? MakeQ5K(experts, rows, cols, seed)
                 : MakeQ8_0(experts, rows, cols, seed);
    };
    const auto a = make(101), b = make(202);
    std::vector<float> x(tokens * cols);
    std::uint32_t seed = 99;
    for (auto& v : x)
      v = Uniform(&seed, 0.05F);
    std::vector<std::int32_t> ids(tokens * used);
    for (int t = 0; t < tokens; ++t)
      for (int j = 0; j < used; ++j)
        ids[t * used + j] = (t * 3 + j * 7) % experts;
    auto* wa = Upload(a.packed);
    auto* wb = Upload(b.packed);
    auto* dx = Upload(x);
    auto* di = Upload(ids);
    const std::size_t count = std::size_t{tokens} * used * rows;
    auto* single = Upload(std::vector<float>(count, 0.0F));
    auto* batch = Upload(std::vector<float>(count, 0.0F));
    for (int t = 0; t < tokens; ++t)
      if (qfn_mmq_moe_gated_vec(static_cast<int>(type), wa, wb, dx + t * cols,
                                di + t * used,
                                single + std::size_t{t} * used * rows, rows,
                                cols, 1, experts, used, nullptr))
        throw std::runtime_error("single-token gated launch failed");
    const auto reference = Download(single, count);
    for (int n = 2; n <= tokens; ++n) {
      if (qfn_mmq_moe_gated_vec(static_cast<int>(type), wa, wb, dx, di, batch,
                                rows, cols, n, experts, used, nullptr))
        throw std::runtime_error("multi-token gated launch failed");
      const auto out = Download(batch, count);
      if (std::memcmp(reference.data(), out.data(),
                      std::size_t{n} * used * rows * sizeof(float)) != 0) {
        std::size_t i = 0;
        while (std::memcmp(&reference[i], &out[i], sizeof(float)) == 0)
          ++i;
        throw std::runtime_error(
            std::string(
                "gated decode shape differs from single-token launches: ") +
            TypeName(type) + " n=" + std::to_string(n) + " first index " +
            std::to_string(i));
      }
    }
    std::cout << TypeName(type) << " gated 640x2560 top-10: 2..8 tokens equal "
              << "per-token launches\n";
    for (void* p : {static_cast<void*>(wa), static_cast<void*>(wb),
                    static_cast<void*>(dx), static_cast<void*>(di),
                    static_cast<void*>(single), static_cast<void*>(batch)})
      (void)hipFree(p);
  }
}

/// Routing over `experts` with host-built tile maps for one token range.
struct Routing {
  std::vector<std::int32_t> ids;
  std::vector<std::uint32_t> counts;
  std::int32_t* d_bounds = nullptr;
  std::int32_t* d_rows_token = nullptr;
  std::int32_t* d_rows_slot = nullptr;
  std::size_t slots = 0;

  Routing(const std::vector<std::int32_t>& all_ids, std::size_t first,
          std::size_t n_tokens, std::size_t used, std::size_t experts)
      : ids(all_ids.begin() + first * used,
            all_ids.begin() + (first + n_tokens) * used),
        counts(experts, 0),
        slots(n_tokens * used) {
    for (const auto e : ids)
      ++counts[e];
    auto* d_ids = Upload(ids);
    auto* d_counts = Upload(counts);
    auto* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
    const std::size_t compact = q::RoutedCompactRows(slots, experts);
    d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
    d_rows_token = Upload(std::vector<std::int32_t>(compact, 0));
    d_rows_slot = Upload(std::vector<std::int32_t>(compact, 0));
    q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                     d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                     static_cast<std::uint32_t>(used),
                     static_cast<std::uint32_t>(experts), nullptr);
    CheckHip(hipDeviceSynchronize(), "routing compaction");
    for (void* p : {static_cast<void*>(d_ids), static_cast<void*>(d_counts),
                    static_cast<void*>(d_cursors)})
      (void)hipFree(p);
  }
  ~Routing() {
    for (void* p :
         {static_cast<void*>(d_bounds), static_cast<void*>(d_rows_token),
          static_cast<void*>(d_rows_slot)})
      (void)hipFree(p);
  }
  std::int32_t* Tiles(std::uint32_t tile_rows, std::uint32_t* n) const {
    std::vector<std::int32_t> tiles;
    for (std::size_t e = 0; e < counts.size(); ++e)
      for (std::uint32_t j = 0; j < (counts[e] + tile_rows - 1) / tile_rows;
           ++j)
        tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    *n = static_cast<std::uint32_t>(tiles.size());
    return tiles.empty() ? nullptr : Upload(tiles);
  }
};

/// Paired 128-row gate/up launch (the wide prefill route): F16 SwiGLU rows.
std::vector<__half> PairedSwiglu(const Routing& r, const void* gate,
                                 const void* up, q::WeightType type,
                                 const __half* x, std::size_t m,
                                 std::size_t k) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(128, &n);
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedGatedF16Gemm(gate, up, type, x, tiles, n, 128, r.d_bounds,
                             r.d_rows_token, r.d_rows_slot, out, m, k, nullptr))
    throw std::runtime_error("paired routed launch rejected");
  CheckHip(hipDeviceSynchronize(), "paired routed launch");
  auto host = Download(out, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(out);
  return host;
}

/// Separate gate (F32) and up (SwiGLU, F16) launches at one tile height (the
/// short-pass and decode-batch route). `gate_out` receives the F32 gate.
std::vector<__half> SeparateSwiglu(const Routing& r, const void* gate,
                                   const void* up, q::WeightType type,
                                   const __half* x, std::size_t m,
                                   std::size_t k, std::uint32_t tile_rows,
                                   std::vector<float>* gate_out = nullptr) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(tile_rows, &n);
  auto* g = Upload(std::vector<float>(r.slots * m, -7.0F));
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedF16Gemm(gate, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_token, r.d_rows_slot, nullptr, g, nullptr, m,
                        k, nullptr) ||
      !q::RoutedF16Gemm(up, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_token, r.d_rows_slot, g, nullptr, out, m, k,
                        nullptr))
    throw std::runtime_error("separate routed launch rejected");
  CheckHip(hipDeviceSynchronize(), "separate routed launch");
  auto host = Download(out, r.slots * m);
  if (gate_out != nullptr)
    *gate_out = Download(g, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(g);
  (void)hipFree(out);
  return host;
}

/// Counts differing F16 bit patterns between `a` rows and `b` rows, where
/// b's slot s corresponds to a's slot s + a_offset; reports the first.
std::size_t CountDiffs(const std::vector<__half>& a, std::size_t a_offset,
                       const std::vector<__half>& b, std::size_t m,
                       const std::string& what) {
  std::size_t diffs = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    std::uint16_t x, y;
    std::memcpy(&x, &a[a_offset * m + i], 2);
    std::memcpy(&y, &b[i], 2);
    if (x != y) {
      if (diffs == 0)
        std::cout << "  " << what << ": first diff slot " << i / m << " row "
                  << i % m << ": " << __half2float(a[a_offset * m + i])
                  << " vs " << __half2float(b[i]) << '\n';
      ++diffs;
    }
  }
  std::cout << "  " << what << ": " << diffs << " of " << b.size()
            << " values differ\n";
  return diffs;
}

/// Packed random blocks without the dequantized copy (model-sized shapes):
/// every byte random, then sane F16 scales (Q4_K/Q5_K d and dmin; Q5_1 d and
/// m; Q8_0 d; the GSQ formats' per-block d).
std::vector<std::uint8_t> MakePacked(q::WeightType type, std::size_t e,
                                     std::size_t m, std::size_t k,
                                     std::uint32_t seed) {
  const std::size_t block =
      type == q::WeightType::kQ5_1 || type == q::WeightType::kQ8_0
          ? 32
          : QuantBlockElements(type);
  const std::size_t bytes = type == q::WeightType::kQ4_K   ? 144
                            : type == q::WeightType::kQ5_K ? 176
                            : type == q::WeightType::kQ5_1 ? 24
                            : type == q::WeightType::kQ8_0
                                ? 34
                                : QuantBlockBytes(type);
  const bool k_affine = type == q::WeightType::kQ4_K ||
                        type == q::WeightType::kQ5_K ||
                        type == q::WeightType::kQ5_1;
  const bool k_wide = block == 256;
  std::vector<std::uint8_t> packed(e * m * (k / block) * bytes);
  for (auto& b : packed)
    b = static_cast<std::uint8_t>(NextRandom(&seed) >> 24);
  for (std::size_t b = 0; b < packed.size(); b += bytes) {
    // Model-like magnitudes: weights near 0.02 against unit activations.
    const float d = (k_wide ? 4e-4F : 1.5e-3F) * (1.0F + Uniform(&seed, 0.5F));
    const __half dh = __float2half(d);
    std::memcpy(packed.data() + b, &dh, 2);
    if (k_affine) {
      const __half mh =
          __float2half(type == q::WeightType::kQ5_1 ? -16.0F * d : 0.5F * d);
      std::memcpy(packed.data() + b + 2, &mh, 2);
    }
  }
  return packed;
}

/// Routed F16 down projection (slot rows in and out) at one tile height.
std::vector<__half> RoutedDown(const Routing& r, const void* w,
                               q::WeightType type, const __half* x,
                               std::size_t m, std::size_t k,
                               std::uint32_t tile_rows) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(tile_rows, &n);
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedF16Gemm(w, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_slot, r.d_rows_slot, nullptr, nullptr, out, m,
                        k, nullptr))
    throw std::runtime_error("routed down launch rejected");
  CheckHip(hipDeviceSynchronize(), "routed down launch");
  auto host = Download(out, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(out);
  return host;
}

/// A prompt row's expert outputs must not depend on the pass that computes
/// it: the wide prefill pass (paired gate/up and down, 128-row tiles over
/// every token) against short passes over some tokens alone (up to eight
/// rows: separate 16-row tiles; more: the wide routes again, and the 48-row
/// separate tiles), and every separate tile height against the paired route,
/// bit for bit. Model shapes (640 x 2560 gate/up, top-10, ragged buckets
/// over many experts; 2560 x 640 down).
bool CheckPassRoutes(q::WeightType gate_type, q::WeightType down_type,
                     const std::vector<std::uint8_t>* gate_bytes = nullptr,
                     const std::vector<std::uint8_t>* up_bytes = nullptr,
                     std::size_t experts = 128, std::size_t k = 2560) {
  constexpr std::size_t m = 640, used = 10, n_tokens = 1619;
  const auto gate =
      gate_bytes ? *gate_bytes : MakePacked(gate_type, experts, m, k, 0xA11CE);
  const auto up =
      up_bytes ? *up_bytes : MakePacked(gate_type, experts, m, k, 0xB0B0);
  const auto down = MakePacked(down_type, experts, k, m, 0xD0D0);
  auto* d_gate = Upload(gate);
  auto* d_up = Upload(up);
  auto* d_down = Upload(down);
  std::uint32_t state = 0xC2C0C2C0U ^ static_cast<std::uint32_t>(gate_type);
  std::vector<std::int32_t> ids(n_tokens * used);
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e = static_cast<std::int32_t>(
          (r % 3 == 0 ? r / 3 % 16 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
        chosen.push_back(e);
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<__half> x(n_tokens * k);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = __float2half(Uniform(&state, (i / k) % 3 == 0 ? 0.05F : 3.0F));
  auto* d_x = Upload(x);
  const std::string name =
      std::string(TypeName(gate_type)) + "/" + TypeName(down_type);
  bool ok = true;
  const Routing all(ids, 0, n_tokens, used, experts);
  const auto paired = PairedSwiglu(all, d_gate, d_up, gate_type, d_x, m, k);
  // Q4_K/Q5_K keep the separate 64-row tile for the down view only; the GSQ
  // formats take it for the pair too.
  const std::vector<std::uint32_t> separate_tiles =
      gate_type == q::WeightType::kQ4_K || gate_type == q::WeightType::kQ5_K
          ? std::vector<std::uint32_t>{16U, 48U}
          : std::vector<std::uint32_t>{16U, 48U, 64U};
  for (std::uint32_t tile : separate_tiles) {
    ok = CountDiffs(
             paired, 0,
             SeparateSwiglu(all, d_gate, d_up, gate_type, d_x, m, k, tile), m,
             name + " gate/up paired vs separate " + std::to_string(tile)) ==
             0 &&
         ok;
  }
  auto* d_act = Upload(paired);
  const auto wide_down = RoutedDown(all, d_down, down_type, d_act, k, m, 128);
  for (std::uint32_t tile : {16U, 48U, 64U}) {
    ok = CountDiffs(wide_down, 0,
                    RoutedDown(all, d_down, down_type, d_act, k, m, tile), k,
                    name + " down 128 vs " + std::to_string(tile)) == 0 &&
         ok;
  }
  // Short passes: a restored prompt's tail, ragged middle chunks, and the
  // smallest wide passes.
  for (const auto [first, count] : {std::array<std::size_t, 2>{n_tokens - 7, 7},
                                    std::array<std::size_t, 2>{n_tokens - 1, 1},
                                    std::array<std::size_t, 2>{n_tokens - 9, 9},
                                    std::array<std::size_t, 2>{300, 33},
                                    std::array<std::size_t, 2>{701, 95},
                                    std::array<std::size_t, 2>{1000, 96}}) {
    const Routing part(ids, first, count, used, experts);
    const std::string what = name + " " + std::to_string(count) +
                             "-token pass at " + std::to_string(first);
    const std::uint32_t tile = count <= 8 ? 16 : 48;
    const auto gated = SeparateSwiglu(part, d_gate, d_up, gate_type,
                                      d_x + first * k, m, k, tile);
    ok = CountDiffs(paired, first * used, gated, m, what + " gate/up") == 0 &&
         ok;
    const auto short_down = RoutedDown(part, d_down, down_type,
                                       d_act + first * used * m, k, m, tile);
    ok = CountDiffs(wide_down, first * used, short_down, k, what + " down") ==
             0 &&
         ok;
    if (count > 8) {
      ok = CountDiffs(paired, first * used,
                      PairedSwiglu(part, d_gate, d_up, gate_type,
                                   d_x + first * k, m, k),
                      m, what + " paired gate/up") == 0 &&
           ok;
      ok = CountDiffs(wide_down, first * used,
                      RoutedDown(part, d_down, down_type,
                                 d_act + first * used * m, k, m, 128),
                      k, what + " wide down") == 0 &&
           ok;
    }
  }
  for (void* p : {static_cast<void*>(d_gate), static_cast<void*>(d_up),
                  static_cast<void*>(d_down), static_cast<void*>(d_x),
                  static_cast<void*>(d_act)})
    (void)hipFree(p);
  return ok;
}

}  // namespace

int main() {
  try {
    if (!OkQuantized(RunLowBit(kQ5_0, 17, 1, 8, 129, 640, 0x51500000U)))
      throw std::runtime_error("Q5_0 routed vector/MMQ differs from reference");
    for (const auto tile : {16U, 48U, 64U, 128U}) {
      if (!Ok(Run(kQ5_0, 97, 1, 8, 129, 640, 0x51500001U, tile)))
        throw std::runtime_error("Q5_0 routed F16 differs from reference");
    }
    CheckSiluDownMmq(kQ5_0);
    CheckMoeWidthExact(kQ5_0, 136, 3, 8, 64, 640, 0x51500002U);
    if (!CheckPassRoutes(q::WeightType::kIQ3_XXS, kQ5_0, nullptr, nullptr, 64))
      throw std::runtime_error("mixed IQ3_XXS/Q5_0 pass routes differ");
    CheckGatedDecodeShape();
    bool routes = true;
    for (const auto gate : {q::WeightType::kQ4_K, q::WeightType::kQ5_K})
      for (const auto down : {q::WeightType::kQ5_1, q::WeightType::kQ8_0})
        routes = CheckPassRoutes(gate, down) && routes;
    // The GSQ-RCO routed pairs: the register-resident low-bit branch against
    // the separate 16-, 48- and 64-row tiles and the short-pass routes. The
    // down types follow the mixes (Q2_0 for the xxs gate/up formats, IQ4_NL
    // for the rest); the down route itself is unchanged here.
    for (const auto gate : {q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
                            q::WeightType::kIQ2_S, q::WeightType::kIQ3_XXS,
                            q::WeightType::kIQ3_S, q::WeightType::kIQ4_XS,
                            q::WeightType::kIQ4_NL, q::WeightType::kQ2_0}) {
      const auto down = gate == q::WeightType::kIQ2_XXS ||
                                gate == q::WeightType::kIQ2_XS ||
                                gate == q::WeightType::kIQ2_S ||
                                gate == q::WeightType::kIQ3_XXS
                            ? q::WeightType::kQ2_0
                            : q::WeightType::kIQ4_NL;
      routes = CheckPassRoutes(gate, down, nullptr, nullptr, 64) && routes;
    }
    // A short K still takes the register pair while it stays a whole number
    // of 256-element groups.
    routes = CheckPassRoutes(q::WeightType::kIQ2_S, q::WeightType::kQ2_0,
                             nullptr, nullptr, 16, 512) &&
             routes;
    // Below that the legacy fallback keeps the same rows.
    routes = CheckPassRoutes(q::WeightType::kQ2_0, q::WeightType::kIQ4_NL,
                             nullptr, nullptr, 16, 320) &&
             routes;
    if (!routes)
      throw std::runtime_error("routed expert rows depend on the pass route");
    ReportVectorAccuracy();
    CheckVectorGrouping();
    CheckVectorGrouping(true);
    CheckSingleExpertRouted();
    CheckWideGatedBatch();
    CheckDenseGatedExact();
    for (q::WeightType type :
         {q::WeightType::kQ4_K, q::WeightType::kQ5_K, q::WeightType::kQ6_K,
          q::WeightType::kQ5_1, q::WeightType::kQ8_0, q::WeightType::kQ2_0,
          q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
          q::WeightType::kIQ2_S, q::WeightType::kIQ3_XXS, q::WeightType::kIQ3_S,
          q::WeightType::kIQ4_NL, q::WeightType::kIQ4_XS}) {
      CheckPairedMmq(type);
      CheckSiluDownMmq(type);
    }
    for (q::WeightType type :
         {q::WeightType::kQ4_K, q::WeightType::kQ5_K, q::WeightType::kQ6_K,
          q::WeightType::kQ5_1, q::WeightType::kQ8_0, q::WeightType::kQ2_0,
          q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
          q::WeightType::kIQ2_S, q::WeightType::kIQ3_XXS, q::WeightType::kIQ3_S,
          q::WeightType::kIQ4_NL, q::WeightType::kIQ4_XS}) {
      CheckMoeWidthExact(type, 136, 3, 8, 64, 512,
                         0x17E1D000U + static_cast<std::uint32_t>(type));
    }
    CheckMoeWidthExact(q::WeightType::kIQ4_XS, 136, 3, 8, 640, 2560,
                       0x5151D001U);
    CheckMoeWidthExact(q::WeightType::kQ4_K, 136, 3, 8, 640, 2560, 0x5151D002U);
    // The catch-up audit's geometry: a 224-row batch against its 96-row tail
    // over 512 experts, top-10, at the 16-row tiles both widths take.
    CheckRoutedBatchExact(q::WeightType::kQ4_K, 224, 128, 10, 512, 640, 2560,
                          0x5151A11CU);
    CheckRoutedBatchExact(q::WeightType::kQ8_0, 224, 128, 10, 512, 640, 2560,
                          0x5151A11DU);
    bool ok = true;
    // Gate/up view: 64 experts, top-10, 640 x 2560 Q4_K.
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x1234ABCDU)) &&
         ok;
    // Down view: single-expert slot rows, 2560 x 640 Q5_1.
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x0BADF00DU,
                128)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 97, 1, 8, 129, 640, 0x51516464U, 128)) &&
         ok;
    // Q5_K gate/up view (one layer).
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x5A5A0001U)) &&
         ok;
    // Q8_0 down view (five layers keep Q8_0 down projections).
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x0C0FFEE0U,
                128)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 97, 1, 8, 129, 640, 0x0C0FFEE1U, 128)) &&
         ok;
    // Ragged rows against the 128-row tile and a tiny batch.
    ok = Ok(Run(q::WeightType::kQ4_K, 40, 4, 8, 201, 512, 0xDEADBEEFU)) && ok;
    // Paired waves must retain unsaturated SiLU arithmetic and protect the
    // last odd output row in short and partial token groups.
    const std::vector<q::WeightType> silu_types = {
        q::WeightType::kQ4_K,   q::WeightType::kQ5_K,   q::WeightType::kIQ2_XXS,
        q::WeightType::kIQ2_XS, q::WeightType::kIQ2_S,  q::WeightType::kIQ3_XXS,
        q::WeightType::kIQ3_S,  q::WeightType::kIQ4_XS, q::WeightType::kIQ4_NL,
        q::WeightType::kQ2_0};
    for (std::size_t f = 0; f < silu_types.size(); ++f) {
      for (std::size_t rows : {1U, 8U, 9U, 32U, 33U, 65U, 129U}) {
        ok = Ok(Run(silu_types[f], rows, 1, 1, 65, 256,
                    0x5A1711U + static_cast<std::uint32_t>(f), 48, 0.002F)) &&
             ok;
      }
    }
    // The 16-row tile (small buckets) on every type.
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x16161616U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x16160002U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x16160003U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x16160004U,
                16)) &&
         ok;
    // GSQ-RCO expert formats on the F16 route: gate/up and down views
    // against the CPU dequantization of the same packed blocks.
    for (q::WeightType type : {q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
                               q::WeightType::kIQ2_S, q::WeightType::kIQ3_XXS,
                               q::WeightType::kIQ3_S, q::WeightType::kIQ4_XS}) {
      ok = Ok(Run(type, 300, 10, 64, 640, 2560,
                  0x2A000000U + static_cast<std::uint32_t>(type))) &&
           ok;
    }
    for (q::WeightType type : {q::WeightType::kQ2_0, q::WeightType::kIQ4_NL}) {
      ok = Ok(Run(type, 3000, 1, 64, 2560, 640,
                  0x2B000000U + static_cast<std::uint32_t>(type), 64)) &&
           ok;
    }
    // The wide prefill down view on the register-resident 128-row route:
    // model shape, ragged rows and both short-K shapes against the 48-row
    // tiles and the F64 reference.
    for (q::WeightType type : {q::WeightType::kQ2_0, q::WeightType::kIQ4_NL}) {
      const auto seed = 0x2D000000U + static_cast<std::uint32_t>(type);
      ok = Ok(Run(type, 256, 1, 64, 2560, 640, seed, 128)) && ok;
      ok = Ok(Run(type, 97, 1, 8, 129, 640, seed + 1, 128)) && ok;
      ok = Ok(Run(type, 24, 1, 8, 129, 64, seed + 2, 128)) && ok;
      ok = Ok(Run(type, 40, 1, 8, 201, 320, seed + 3, 128)) && ok;
    }
    // Ragged rows, a tiny batch and the 16-row tile on the GSQ formats;
    // Q2_0 single-block rows pin the tail indexing of the 64-block.
    ok = Ok(Run(q::WeightType::kIQ2_S, 40, 4, 8, 201, 512, 0x2C00BEEFU, 16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kIQ3_S, 97, 1, 8, 129, 512, 0x2C00CAFEU, 48)) &&
         ok;
    ok = Ok(Run(q::WeightType::kIQ4_XS, 40, 4, 8, 201, 512, 0x2C00D00DU, 64)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ2_0, 24, 3, 8, 129, 64, 0x2C00E00EU)) && ok;
    ok = Ok(Run(q::WeightType::kIQ4_NL, 48, 1, 8, 2560, 64, 0x2C00F00FU, 64)) &&
         ok;
    // GSQ-RCO expert formats: gate/up and down views against the CPU
    // dequantization of the same packed blocks.
    for (q::WeightType type :
         {q::WeightType::kQ2_0, q::WeightType::kIQ2_XXS, q::WeightType::kIQ2_XS,
          q::WeightType::kIQ2_S, q::WeightType::kIQ3_XXS, q::WeightType::kIQ3_S,
          q::WeightType::kIQ4_XS, q::WeightType::kQ6_K}) {
      ok = OkQuantized(
               RunLowBit(type, 24, 3, 8, 640, 2560,
                         0xB1000000U + static_cast<std::uint32_t>(type))) &&
           ok;
    }
    for (q::WeightType type : {q::WeightType::kQ2_0, q::WeightType::kIQ4_NL}) {
      ok = OkQuantized(
               RunLowBit(type, 48, 1, 8, 2560, 640,
                         0xD0000000U + static_cast<std::uint32_t>(type))) &&
           ok;
    }
    // Ragged rows and a tiny batch on the GSQ formats.
    ok = OkQuantized(RunLowBit(q::WeightType::kIQ3_S, 97, 1, 8, 129, 512,
                               0x5151BEEFU)) &&
         ok;
    ok = OkQuantized(RunLowBit(q::WeightType::kQ2_0, 40, 4, 8, 201, 512,
                               0xDEADBEEFU)) &&
         ok;
    // Q2_0 is the only 64-element block type: single-block rows and a
    // trailing four-block tile holding one valid block pin the loader's
    // tail indexing and its per-half scale duplication.
    ok = OkQuantized(
             RunLowBit(q::WeightType::kQ2_0, 24, 3, 8, 129, 64, 0x0C20B10CU)) &&
         ok;
    ok = OkQuantized(RunLowBit(q::WeightType::kQ2_0, 40, 4, 8, 201, 320,
                               0x0C20B200U)) &&
         ok;
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
