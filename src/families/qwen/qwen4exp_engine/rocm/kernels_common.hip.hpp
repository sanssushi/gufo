#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_COMMON_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_COMMON_HIP_HPP_

// Device helpers and kernels that more than one of the qwen4exp kernel units
// (kernels*.hip.cpp) launch. Private to those units: everything is in an
// anonymous namespace, so each unit compiles its own copy, as when they were
// one file.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gufo/ext/experimental/steering_device.hpp>
#include <hipcub/block/block_radix_sort.hpp>
#include <stdexcept>
#include <type_traits>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_kernels/step_mark.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr unsigned kThreads = 256;

constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes
constexpr unsigned kWideGemmRows = 2;
constexpr unsigned kWideGemmTokens = 8;
constexpr unsigned kSmallGemmRows = 4;

// The projection shapes of the known geometries (config.hpp), for the tuned
// launch orders below; every other shape takes the generic tiles. All
// known models share 4 hyper-connection streams, 16 GDN key heads of 128,
// 2 KV heads and 256-wide attention heads.
template<typename Pred>
constexpr bool AnyKnownGeometry(Pred pred) noexcept {
  for (const Geometry& g : kKnownGeometries) {
    if (pred(g))
      return true;
  }
  return false;
}

constexpr std::size_t SsmValueRows(const Geometry& g) noexcept {
  return std::size_t{g.ssm_v_heads} * 128;
}

/// [hc_dim, rank]: the HC up projection.
constexpr bool IsHcUpShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry([&](const Geometry& g) {
    return m == 4 * std::size_t{g.hidden} && k == g.hc_rank;
  });
}

/// [hidden, value_dim]: the GDN output projection (and, at the same shape,
/// the attention output projection).
constexpr bool IsSsmOutShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry(
      [&](const Geometry& g) { return m == g.hidden && k == SsmValueRows(g); });
}

/// [hidden, value_dim / 2]: a TP2 rank's GDN output projection, over half of
/// the value heads.
constexpr bool IsTpSsmOutShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry([&](const Geometry& g) {
    return m == g.hidden && 2 * k == SsmValueRows(g);
  });
}

/// [q|k|v|z or q|gate|k|v, hidden]: the GDN and attention input projections.
constexpr bool IsInputProjectionShape(std::size_t m, std::size_t k) noexcept {
  return AnyKnownGeometry([&](const Geometry& g) {
    const std::size_t qkvz = 2 * 2048 + 2 * SsmValueRows(g);
    const std::size_t attn_qkv = (2 * std::size_t{g.heads} + 4) * 256;
    return k == g.hidden && (m == qkvz || m == attn_qkv);
  });
}

static_assert(IsHcUpShape(10240, 320) && IsHcUpShape(8192, 256));

static_assert(IsSsmOutShape(2560, 6144) && IsSsmOutShape(2048, 4096));
static_assert(IsTpSsmOutShape(2560, 3072));

static_assert(IsInputProjectionShape(16384, 2560) &&
              IsInputProjectionShape(13312, 2560) &&
              IsInputProjectionShape(12288, 2048) &&
              IsInputProjectionShape(9216, 2048));

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}

/// One block_q8_1 (mmq's decode activation format): d and the row sum, then
/// the 32 codes.
struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};

static_assert(sizeof(Q8_1Block) == 36);

/// Keeps fast-math from folding a stored value's arithmetic into what
/// follows: the quantization must see exactly the float that was stored.
__device__ __forceinline__ float Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

/// Lane i receives lane (i ^ offset)'s value, as __shfl_xor(v, offset) does
/// across a wave32. On RDNA 3.5 (gfx1151 Strix Halo, gfx1150 Strix Point) it
/// is a DPP row_xmask (offsets below 16) or v_permlanex16 (16): a register
/// move instead of an LDS crossbar round trip (ds_bpermute). Only the
/// transport differs, so reductions stay bitwise; every lane must be active,
/// as the shuffle's callers already require.
__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1150__) || defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ unsigned XorLane(unsigned v, int offset) {
  return static_cast<unsigned>(XorLane(static_cast<int>(v), offset));
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float, XorLane(__builtin_bit_cast(int, v), offset));
}

/// mmq's quantize_q8_1 for element `i` of contiguous rows (row width a
/// multiple of 32), byte for byte: lane i % 32 of an aligned 32-lane group
/// holds element i, and all 32 lanes call this together. A producer that
/// stores `v` and calls this saves the separate quantization launch while
/// handing the projection identical codes.
__device__ __forceinline__ void QuantizeQ8_1Lane(float v, void* y,
                                                 std::size_t i) {
  const float xi = Materialize(v);
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  const std::int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  // The block sum is d*sum(q), as in quantize_q8_1. The steps are spelled
  // out: after the divergent `q`, a `#pragma unroll` loop stays rolled and
  // dispatches XorLane's switch at run time, doubling HcCombineKernel.
  int sumq = q;
  sumq += XorLane(sumq, 16);
  sumq += XorLane(sumq, 8);
  sumq += XorLane(sumq, 4);
  sumq += XorLane(sumq, 2);
  sumq += XorLane(sumq, 1);
  Q8_1Block* blocks = static_cast<Q8_1Block*>(y);
  blocks[i / 32].qs[i % 32] = q;
  if (i % 32 == 0) {
    blocks[i / 32].ds = make_half2(d, d * sumq);
  }
}

__device__ __forceinline__ float Bf16ToF32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

/// Reads element i of a Q8_0 / F32 / BF16 / F16 row.
template<bool kInjBf16>
__device__ __forceinline__ float InjectElement(const void* w, std::size_t i) {
  return kInjBf16 ? Bf16ToF32(static_cast<const std::uint16_t*>(w)[i])
                  : static_cast<const float*>(w)[i];
}
template<bool kInjBf16>
__device__ __forceinline__ float4 InjectLoad4(const void* w, std::size_t i) {
  if constexpr (kInjBf16) {
    const auto* p = static_cast<const std::uint16_t*>(w) + i;
    const std::uint32_t lo = *reinterpret_cast<const std::uint32_t*>(p);
    const std::uint32_t hi = *reinterpret_cast<const std::uint32_t*>(p + 2);
    return float4{Bf16ToF32(static_cast<std::uint16_t>(lo)),
                  Bf16ToF32(static_cast<std::uint16_t>(lo >> 16)),
                  Bf16ToF32(static_cast<std::uint16_t>(hi)),
                  Bf16ToF32(static_cast<std::uint16_t>(hi >> 16))};
  } else {
    return *reinterpret_cast<const float4*>(static_cast<const float*>(w) + i);
  }
}
__device__ __forceinline__ uint4 Bf16ToHalf8(uint4 v) {
  const auto lane = [](std::uint32_t packed) {
    const auto half_bits = [&](std::uint16_t b) {
      return static_cast<std::uint32_t>(__builtin_bit_cast(
          std::uint16_t, __float2half_rn(__uint_as_float(
                             static_cast<std::uint32_t>(b) << 16))));
    };
    return half_bits(static_cast<std::uint16_t>(packed)) |
           (half_bits(static_cast<std::uint16_t>(packed >> 16)) << 16);
  };
  return uint4{lane(v.x), lane(v.y), lane(v.z), lane(v.w)};
}

__device__ __forceinline__ float RowElement(const void* row, WeightType type,
                                            std::uint32_t i) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<const float*>(row)[i];
    case WeightType::kBF16:
      return Bf16ToF32(static_cast<const std::uint16_t*>(row)[i]);
    case WeightType::kF16:
      return __half2float(static_cast<const __half*>(row)[i]);
    case WeightType::kQ8_0: {
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 32) * 34;
      const __half d = *reinterpret_cast<const __half*>(blk);
      const auto q = static_cast<const std::int8_t*>(
          static_cast<const void*>(blk + 2))[i % 32];
      return __half2float(d) * static_cast<float>(q);
    }
    case WeightType::kIQ3_S:
      return gufo::hip::QuantBlockElement(gufo::core::GgmlType::kIQ3_S, row, i);
    case WeightType::kIQ4_XS:
      return gufo::hip::QuantBlockElement(gufo::core::GgmlType::kIQ4_XS, row,
                                          i);
    default:
      __builtin_trap();
  }
}

__device__ __forceinline__ std::size_t RowBytes(WeightType type,
                                                std::uint32_t k) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<std::size_t>(k) * 4;
    case WeightType::kBF16:
    case WeightType::kF16:
      return static_cast<std::size_t>(k) * 2;
    case WeightType::kQ8_0:
      return static_cast<std::size_t>(k / 32) * 34;
    case WeightType::kIQ3_S:
      return gufo::hip::QuantRowBytes(gufo::core::GgmlType::kIQ3_S, k);
    case WeightType::kIQ4_XS:
      return gufo::hip::QuantRowBytes(gufo::core::GgmlType::kIQ4_XS, k);
    default:
      __builtin_trap();
  }
}

/// Sum over one wave; every lane receives the total. The wave-per-row
/// kernels split rows across lanes (gfx1151 runs wave32).
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  return v;
}

/// Block-wide sum over kThreads threads; every thread receives the total.
template<bool kOrdered = false>
__device__ float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
    if constexpr (kOrdered)
      total = Materialize(total);
  }
  return total;
}

/// Four adjacent hidden lanes per thread. This keeps the stream arithmetic in
/// registers while cutting the number of blocks and inject partials by almost
/// four for the model's 2,560-wide, four-stream rows.
__device__ __forceinline__ float4 Load4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}

/// Four halves already loaded as one 8-byte word.
__device__ __forceinline__ float4 Unpack4(uint2 raw) {
  const float2 lo = __half22float2(__builtin_bit_cast(__half2, raw.x));
  const float2 hi = __half22float2(__builtin_bit_cast(__half2, raw.y));
  return float4{lo.x, lo.y, hi.x, hi.y};
}

__device__ __forceinline__ float4 Load4(const __half* p) {
  const auto packed = *reinterpret_cast<const __half2*>(p);
  const auto packed_hi = *reinterpret_cast<const __half2*>(p + 2);
  const float2 lo = __half22float2(packed);
  const float2 hi = __half22float2(packed_hi);
  return float4{lo.x, lo.y, hi.x, hi.y};
}

/// Residual rows of a wide prefill pass: F32, or BF16 bits (Loom's
/// layout; rounded to nearest even on store) between the pass's combines.
__device__ __forceinline__ float4 LoadRes4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ float4 LoadRes4(const std::uint16_t* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return float4{__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u)};
}

__device__ __forceinline__ void StoreRes4(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}

__device__ __forceinline__ std::uint32_t Bf16Bits(float x) {
  const std::uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ void StoreRes4(std::uint16_t* p, float4 v) {
  *reinterpret_cast<uint2*>(p) = uint2{Bf16Bits(v.x) | (Bf16Bits(v.y) << 16),
                                       Bf16Bits(v.z) | (Bf16Bits(v.w) << 16)};
}

/// The steering scale of block output row `src` for thread `tx` of a
/// kThreads part of a block (SteerRowScale: SteerKernel's order, through the
/// part's kThreads floats `partial`). `width` 0 (a part past the last token)
/// adds nothing. Every part of the block must call it: it holds block
/// barriers.
__device__ __forceinline__ float SteerScale4(const float* src,
                                             const hip::SteeringTerm& steer,
                                             std::uint32_t width,
                                             std::uint32_t tx, float* partial) {
  static_assert(kThreads == hip::kSteerThreads);
  return hip::SteerRowScale([src](std::uint32_t i) { return src[i]; }, steer,
                            width, partial, tx);
}
__device__ __forceinline__ float4 Steer4(float4 b, float scale,
                                         const hip::SteeringTerm& steer,
                                         std::uint32_t i) {
  const float4 v = *reinterpret_cast<const float4*>(steer.v + i);
  return float4{fmaf(scale, v.x, b.x), fmaf(scale, v.y, b.y),
                fmaf(scale, v.z, b.z), fmaf(scale, v.w, b.w)};
}
/// Stores row `src` steered in place once every lane of the block has read
/// it (a block barrier: every part must call it).
__device__ __forceinline__ void StoreSteered4(float* src, float scale,
                                              const hip::SteeringTerm& steer,
                                              std::uint32_t width,
                                              std::uint32_t tx) {
  __syncthreads();
  for (std::uint32_t i = tx * 4; i < width; i += kThreads * 4) {
    auto* p = reinterpret_cast<float4*>(src + i);
    *p = Steer4(*p, scale, steer, i);
  }
}

/// The W8A8 GEMM's activation tiles: 16 tokens x one 32-wide K block,
/// codes in fragment order (two 256-byte halves of 16 tokens x 16 codes)
/// followed by the sixteen per-token scales.
constexpr std::size_t kQ8ActTileTokens = 16;

constexpr std::size_t kQ8ActTileBytes = 576;

constexpr std::size_t kQ8ActScaleOffset = 512;

__device__ __forceinline__ std::int8_t* Q8ActTile(void* base,
                                                  std::size_t num_blocks,
                                                  std::size_t tt,
                                                  std::size_t kb) {
  return static_cast<std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}

/// One token per block keeps independent rows in flight. The FP32 mixed
/// row, optional F16/Q8 projection inputs and inject partials share one
/// read of the four residual streams. Grid: (inject parts, tokens).
template<bool kMix = true, bool kInjBf16 = false, bool kStrided = false>
__global__ void HcMixEpilogueF16Kernel(const __half* xn, const float* gate,
                                       const void* inject_w, float* mixed,
                                       __half* mixed_half, void* mixed_q8,
                                       float* inject, std::uint32_t hidden,
                                       std::uint32_t norm_stride = 0,
                                       std::size_t half_stride = 0,
                                       std::size_t xn_pad = 0) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t part = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (part * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::size_t row =
      static_cast<std::size_t>(t) * (kStrided ? norm_stride : hc_dim);
  const bool live = i < hidden;
  float4 wq[kStreams][kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[o][s] =
          live && inject_w != nullptr
              ? InjectLoad4<kInjBf16>(
                    inject_w, (static_cast<std::size_t>(o) * hc_dim) +
                                  (static_cast<std::size_t>(s) * hidden) + i)
              : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t gate_idx = (static_cast<std::size_t>(t) * hc_dim) +
                                 (static_cast<std::size_t>(s) * hidden) + i;
    const std::size_t idx = row + (static_cast<std::size_t>(s) * hidden) + i;
    v[s] = live ? Load4(xn + idx + t * xn_pad) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (kMix && live) {
      const float4 g = *reinterpret_cast<const float4*>(gate + gate_idx);
      acc.x = __fmaf_rn(v[s].x, SigmoidF(g.x), acc.x);
      acc.y = __fmaf_rn(v[s].y, SigmoidF(g.y), acc.y);
      acc.z = __fmaf_rn(v[s].z, SigmoidF(g.z), acc.z);
      acc.w = __fmaf_rn(v[s].w, SigmoidF(g.w), acc.w);
    }
  }
  if (kMix && live) {
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
    if (mixed_half != nullptr) {
      __half* out =
          mixed_half + (static_cast<std::size_t>(t) * half_stride) + i;
      *reinterpret_cast<__half2*>(out) = __floats2half2_rn(acc.x, acc.y);
      *reinterpret_cast<__half2*>(out + 2) = __floats2half2_rn(acc.z, acc.w);
    }
  }
  if (kMix && mixed_q8 != nullptr) {
    // Eight lanes hold one 32-wide block (every lane joins the reduction).
    float max_abs = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)),
                          fmaxf(fabsf(acc.z), fabsf(acc.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (live) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.w * id))));
      const std::size_t kb = i / 32;
      const std::uint32_t pos = i % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(mixed_q8, hidden / 32, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if (inject_w == nullptr) {
    return;
  }
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    // HcInjectPart's order, pinned: one product, then FMAs in stream and
    // component order. A plain `dot +=` chain is contracted and reassociated
    // differently per instantiation under fast-math, so a short prefill
    // pass (this epilogue) and a wide one (the combine's fused partials)
    // gave the same token different inject logits in the last bit.
    float dot = __fmul_rn(wq[o][0].x, v[0].x);
    dot = __fmaf_rn(wq[o][0].y, v[0].y, dot);
    dot = __fmaf_rn(wq[o][0].z, v[0].z, dot);
    dot = __fmaf_rn(wq[o][0].w, v[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[o][s].x, v[s].x, dot);
      dot = __fmaf_rn(wq[o][s].y, v[s].y, dot);
      dot = __fmaf_rn(wq[o][s].z, v[s].z, dot);
      dot = __fmaf_rn(wq[o][s].w, v[s].w, dot);
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }

  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < kThreads / 32; ++w) {
      total = __fadd_rn(total, partial[threadIdx.x][w]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           part] = total;
  }
}

/// One weight row of SmallGemmKernel on the calling wave.
template<WeightType type, unsigned tokens, bool kWhole, unsigned kWideSteps = 0>
__device__ __forceinline__ void SmallGemmRow(const void* w, const float* x,
                                             float* out, std::uint32_t m,
                                             std::uint32_t k, std::uint32_t row,
                                             std::uint32_t lane) {
  const auto* wrow =
      static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * row;
  // A lane's steps are loaded kSteps at a time so their reads overlap (one
  // step at a time leaves a decode-sized projection latency-bound); the
  // steps still accumulate one after another, in order.
  // kWideSteps: more steps in flight for wide decode projections (the
  // products and their order are the same at any step count).
  constexpr unsigned kSteps = kWideSteps != 0         ? kWideSteps
                              : kWhole || tokens <= 2 ? 4
                                                      : 2;
  const std::uint32_t stride = warpSize * 4;
  float acc[tokens] = {};
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    float wv[kSteps][4];
    float xv[kSteps][tokens][4];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if constexpr (kWhole) {
        // Rows of whole passes (k a multiple of stride * kSteps): every step
        // is in range, so the four elements arrive as one load: 16 bytes for
        // F32, 8 bytes for F16/BF16 (widened exactly, as RowElement does).
        if constexpr (type == WeightType::kF32) {
          const float4 w4 = reinterpret_cast<const float4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          wv[st][0] = w4.x;
          wv[st][1] = w4.y;
          wv[st][2] = w4.z;
          wv[st][3] = w4.w;
        } else {
          static_assert(type == WeightType::kF16 || type == WeightType::kBF16);
          const ushort4 h4 = reinterpret_cast<const ushort4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          if constexpr (type == WeightType::kBF16) {
            wv[st][0] = Bf16ToF32(h4.x);
            wv[st][1] = Bf16ToF32(h4.y);
            wv[st][2] = Bf16ToF32(h4.z);
            wv[st][3] = Bf16ToF32(h4.w);
          } else {
            wv[st][0] = __half2float(__ushort_as_half(h4.x));
            wv[st][1] = __half2float(__ushort_as_half(h4.y));
            wv[st][2] = __half2float(__ushort_as_half(h4.z));
            wv[st][3] = __half2float(__ushort_as_half(h4.w));
          }
        }
#pragma unroll
        for (unsigned j = 0; j < tokens; ++j) {
          const float4 x4 = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(j) * k)[i0 / 4];
          xv[st][j][0] = x4.x;
          xv[st][j][1] = x4.y;
          xv[st][j][2] = x4.z;
          xv[st][j][3] = x4.w;
        }
        continue;
      }
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        wv[st][r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float* xr = x + static_cast<std::size_t>(j) * k + i0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          xv[st][j][r] = i0 + r < k ? xr[r] : 0.0f;
        }
      }
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if (!kWhole && i0 >= k) {
        break;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        if constexpr (kWhole) {
          // The bounds-checked path compiles acc + dot to one FMA chain
          // from acc in element order; spelled out so it cannot reassociate.
          float a = acc[j];
#pragma unroll
          for (unsigned r = 0; r < 4; ++r) {
            a = __builtin_fmaf(wv[st][r], xv[st][j][r], a);
          }
          acc[j] = Materialize(a);
          continue;
        }
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          dot += wv[st][r] * xv[st][j][r];
        }
        acc[j] = Materialize(acc[j] + dot);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

/// SsmConvKernel with one thread per (channel, kTokensPerThread tokens) for
/// the 4-tap kernel: the taps stay in one float4 and the window slides in
/// registers, so a token costs one load and one store instead of eight
/// loads. Lanes run along channels, so every access is a contiguous row.
constexpr std::uint32_t kSsmConvTaps = 4;

/// The four-tap convolution of one channel, SiLU applied, in one pinned
/// F32 order. Every route uses it: a prefill pass of eight rows or fewer
/// (SsmConv4Kernel<true, ...>), a wider one (SsmConv4Kernel<false, ...>) and
/// the fused projection over its LDS tile, so a token's convolution does not
/// depend on the pass width.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}

// YaRN frequency. The product is kept opaque so every rope site rounds the
// angle identically: fast-math may otherwise reassociate position * freq *
// multiplier differently per kernel and break cross-site byte identity.
__device__ __forceinline__ float YarnFrequency(float freq, std::uint32_t pair,
                                               const YarnRope& yarn) {
  float scaled = freq * YarnPairMultiplier(yarn, pair);
  asm volatile("" : "+v"(scaled));
  return scaled;
}

// YaRN attention factor on cos and sin, opaque for the same reason: the
// sites rotate with different expressions (explicit FMA or fast-math
// contraction), which must all see the same rounded scaled values.
__device__ __forceinline__ void YarnScale(float& sine, float& cosine,
                                          const YarnRope& yarn) {
  sine *= yarn.mscale;
  cosine *= yarn.mscale;
  asm volatile("" : "+v"(sine), "+v"(cosine));
}

// F16 WMMA fragments (wave32): sixteen halves per lane, eight F32
// accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;

using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// A barrier for kernels whose waves exchange data through LDS only.
// __syncthreads also waits for every outstanding global load and drops the
// L0 cache, which serializes register prefetches behind the barrier. The
// global inputs are read-only here, so completing LDS traffic is enough.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// W8A8 int8 WMMA GEMM over the GGUF Q8_0 weights, ported from the Qwen 27B
// route (src/families/qwen/kernels/prefill_quant_gemm.hip,
// opt-c163-blocked-w8a8 with the opt-c179 addressing). Weights stay in their
// row-major 34-byte block_q8_0 layout; activations are quantized per 32-wide
// block into WMMA B-fragment order:
//
//   tile(tt, kb) = [b0: 16 tokens x 16 bytes]   offset   0
//                  [b1: 16 tokens x 16 bytes]   offset 256
//                  [16 fp32 token scales    ]   offset 512
//
// with tt = token / 16 and kb the 32-element K block, 576 bytes per tile.
struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};

static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};

static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};

static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;

/// block_q6_K: 128 low-nibble bytes, 64 high-bit bytes, 16 int8 scales of 16
/// elements each, then d (F16). K block b of a superblock (half n = b / 4,
/// quarter q = b % 4) takes element l (0-31) from nibble q / 2 of
/// ql[64 n + 32 (q % 2) + l] and bits 2q of qh[32 n + l], with scale
/// 8 n + 2 q + l / 16; the value is d * scale * (code - 32).
constexpr std::size_t kQ6KBlockBytes = 210;

/// Publishes the block's writes, then counts its item done.
__device__ __forceinline__ void FusedDone(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// Waits for `count` done items, then reads their writes from L2.
__device__ __forceinline__ void FusedWait(unsigned* counter, unsigned count) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_AGENT) < count) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/// Zeroes a counter no other block of this launch uses any more.
__device__ __forceinline__ void FusedClear(unsigned* counter) {
  __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).

/// Rows of the 128-row tile that starts at row `first` of its bucket.
__device__ __forceinline__ int RoutedTileRows(int bucket_rows, int first) {
  return min(128, bucket_rows - first);
}

/// Where the paired gate/up projection leaves column `col` of row `t` of the
/// tile at row `first` when it writes no slots: the compact rows of the down
/// projection's own tile, as 64-column panels [m / 64][rows][64]. One block
/// writes, and one K64 stage reads, whole panels.
__device__ __forceinline__ std::size_t RoutedPanelAt(int bucket_begin,
                                                     int bucket_rows, int first,
                                                     int t, int col,
                                                     std::size_t m) {
  return static_cast<std::size_t>(bucket_begin + first) * m +
         static_cast<std::size_t>(
             col / 64 * RoutedTileRows(bucket_rows, first) + t) *
             64 +
         col % 64;
}

/// Lane i receives lane i ^ 16's value (XorLane(v, 16)) without tying the
/// result to v: every lane is active, so the instruction's old operand is
/// never read and needs no copy of v.
__device__ __forceinline__ std::uint32_t SwapHalves(std::uint32_t v) {
  std::uint32_t old;
  asm("" : "=v"(old));
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                                   0x76543210, 0xfedcba98, false, false));
}

__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}
__device__ __forceinline__ std::uint32_t HeaderByte(const uint4& h,
                                                    std::uint32_t i) {
  const std::uint32_t word = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
  return (word >> (8U * (i & 3U))) & 0xFFU;
}
__device__ __forceinline__ float SiluScaleElement(float v, float scale) {
  const float t = Materialize(v * scale);
  return Materialize(SiluF(t));
}

/// block_q6_K: 128 low-nibble bytes, 64 high-bit bytes, 16 int8 scales of 16
/// elements each, then d (F16). K block b of a superblock (half n = b / 4,
/// quarter q = b % 4) takes element l (0-31) from nibble q / 2 of
/// ql[64 n + 32 (q % 2) + l] and bits 2q of qh[32 n + l], with scale
/// 8 n + 2 q + l / 16; the value is d * scale * (code - 32).
constexpr std::size_t kQ6KBlockBytes = 210;

/// The 16 codes (0-63, one per byte) of elements 16 `part` + 0..15 of K
/// block `b` of a Q6_K superblock.
__device__ __forceinline__ void Q6KCodes(const std::uint8_t* sb, int b,
                                         int part, std::uint32_t (&codes)[4]) {
  const int n = b / 4;
  const int q = b % 4;
  std::uint32_t ql[4];
  std::uint32_t qh[4];
  __builtin_memcpy(ql, sb + 64 * n + 32 * (q % 2) + 16 * part, 16);
  __builtin_memcpy(qh, sb + 128 + 32 * n + 16 * part, 16);
  const unsigned lo_shift = 4U * static_cast<unsigned>(q / 2);
  const unsigned hi_shift = 2U * static_cast<unsigned>(q);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    codes[i] = ((ql[i] >> lo_shift) & 0x0F0F0F0FU) |
               (((qh[i] >> hi_shift) & 0x03030303U) << 4U);
  }
}

/// d * scale of 16-element group `g` (0-15) of a Q6_K superblock.
__device__ __forceinline__ float Q6KScale(const std::uint8_t* sb, int g) {
  const auto sc = static_cast<std::int8_t>(sb[192 + g]);
  std::uint16_t d;
  __builtin_memcpy(&d, sb + 208, 2);
  return __half2float(__ushort_as_half(d)) * static_cast<float>(sc);
}

// Compressed BF16 projections (DeviceTensor::c12; layout in kernels.hpp).
/// Two weights of a group of eight (C12Decode8): code bytes p and p + 1 of
/// `mword` (seven mantissa bits, then the sign) beside bytes p and p + 1 of
/// `ebytes` (one exponent byte per weight), as (exponent << 8) | code in
/// each half.
__device__ __forceinline__ std::uint32_t C12Gather(std::uint32_t mword,
                                                   std::uint32_t ebytes,
                                                   unsigned p) {
  return __builtin_amdgcn_perm(
      ebytes, mword, ((5 + p) << 24) | ((p + 1) << 16) | ((4 + p) << 8) | p);
}

/// Eight decoded weights: code words m0 and m1 (weights 0-3 and 4-7) and
/// their exponent nibbles `n` (byte i: weight i low, weight i + 4 high) of a
/// block with base `h`. F16 (HalfProjection's rounding) unless kBf16.
template<bool kBf16 = false>
__device__ __forceinline__ uint4 C12Decode8(std::uint32_t m0, std::uint32_t m1,
                                            std::uint32_t n, std::uint32_t h) {
  if constexpr (!kBf16) {
    // Each weight's sign and mantissa with exponent field code + 1 (always
    // normal), times the block's scale 2^(h - 113): the product is the BF16
    // value exactly, so the one F16 multiply rounds it as __float2half_rn
    // does (exactly when normal, to nearest-even when subnormal, to
    // infinity past the F16 range). Every kept base has that scale an F16
    // (EncodeC12): normal from h = 99, subnormal below.
    static_assert(kC12MinBase >= 89 && kC12MaxBase <= 128);
    const std::uint32_t sc = h >= 99u ? (h - 98u) << 10 : 1u << (h - 89u);
    const std::uint32_t sc2 = sc | (sc << 16);
    const std::uint32_t e_lo = (n & 0x0f0f0f0fu) + 0x01010101u;
    const std::uint32_t e_hi = ((n >> 4) & 0x0f0f0f0fu) + 0x01010101u;
    const auto pair = [&](std::uint32_t mword, std::uint32_t e, unsigned p) {
      // (exponent << 10) | (mantissa << 3) | (sign << 2) per half: neither
      // half reaches its top bit. Adding 0x8000 - 4 per set sign bit moves
      // it to bit 15 without a carry.
      const std::uint32_t g = C12Gather(mword, e, p);
      const std::uint32_t y = (g << 2) + ((g & 0x00010001u) * 0x7ffcu);
      return __builtin_bit_cast(std::uint32_t,
                                __hmul2(__builtin_bit_cast(__half2, y),
                                        __builtin_bit_cast(__half2, sc2)));
    };
    return make_uint4(pair(m0, e_lo, 0), pair(m0, e_lo, 2), pair(m1, e_hi, 0),
                      pair(m1, e_hi, 2));
  }
  // BF16 bits: sign, base + code, mantissa.
  const std::uint32_t hh = (h << 7) | (h << 23);
  const std::uint32_t c_lo = n & 0x0f0f0f0fu;
  const std::uint32_t c_hi = (n >> 4) & 0x0f0f0f0fu;
  const auto pair = [&](std::uint32_t mword, std::uint32_t c, unsigned p) {
    const std::uint32_t g = C12Gather(mword, c, p);
    return ((g >> 1) & 0x07ff07ffu) + hh + ((g & 0x00010001u) << 15);
  };
  return make_uint4(pair(m0, c_lo, 0), pair(m0, c_lo, 2), pair(m1, c_hi, 0),
                    pair(m1, c_hi, 2));
}

/// Row t of a batch launch: its session's position and local row index.
/// Single-session launches (kRows false) keep their own arguments.
template<bool kRows>
__device__ __forceinline__ std::uint32_t BatchPosition(
    AttentionBatchTable table, const std::uint32_t* start_pos,
    std::uint32_t t) {
  if constexpr (kRows) {
    const AttentionBatchRow row = table.rows[t];
    return *row.start_pos + row.local;
  } else {
    return *start_pos + t;
  }
}

/// One workgroup per row. Writes row t's selected complete blocks, in
/// ascending order, to lists[t * capacity ..] and their number to counts[t].
/// AttentionKernel would otherwise rebuild this list in every (head, split)
/// block, walking all of the row's mask words each time.
/// Invariant: a row has at most `capacity` selected blocks. SelectMarkKernel
/// marks at most budget = indexer_top_k / compress_ratio blocks per row and
/// the executor passes that budget as `capacity`, so the guards below never
/// trigger; they only keep a broken invariant from writing out of bounds.
template<std::uint32_t kBlock, std::uint32_t kWords>
__device__ __forceinline__ void CompactSelection(const std::uint32_t* mask,
                                                 std::uint32_t mask_words,
                                                 std::uint32_t n_complete,
                                                 std::uint32_t* lists,
                                                 std::uint32_t* counts,
                                                 std::uint32_t capacity) {
  constexpr std::uint32_t kChunk = kBlock * kWords;
  constexpr std::uint32_t kWaves = kBlock / 32;
  __shared__ std::uint32_t wave_total[kWaves];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  // The position comes from the device, the row size from the host: blocks
  // past mask_words have no mask bits and are not selected.
  const std::uint32_t n_words = min((n_complete + 31) / 32, mask_words);
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
  std::uint32_t written = 0;  // selected blocks of the earlier passes
  for (std::uint32_t c0 = 0; c0 < n_words; c0 += kChunk) {
    std::uint32_t bits[kWords];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      bits[j] = w < n_words ? words[w] : 0u;
      // Only complete blocks are listed.
      if ((w + 1) * 32 > n_complete) {
        bits[j] &= w * 32 >= n_complete ? 0u : (1u << (n_complete % 32)) - 1u;
      }
      count += __popc(bits[j]);
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    std::uint32_t total = 0;
    if constexpr (kWords == 1) {
      // The narrow selector uses up to 32 waves. Scan their counts in
      // parallel rather than accumulating 32 dependent LDS reads.
      std::uint32_t prefix = lane < kWaves ? wave_total[lane] : 0;
#pragma unroll
      for (std::uint32_t off = 1; off < kWaves; off <<= 1) {
        const auto v = __shfl_up(prefix, off);
        prefix += lane >= off ? v : 0u;
      }
      const auto prev = __shfl(prefix, (wave + 31) % 32);
      base = wave == 0 ? 0 : prev;
      total = __shfl(prefix, kWaves - 1);
    } else {
      for (std::uint32_t w = 0; w < wave; ++w)
        base += wave_total[w];
      for (std::uint32_t w = 0; w < kWaves; ++w)
        total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      for (std::uint32_t b = bits[j]; b != 0; b &= b - 1) {
        if (slot < capacity) {
          out[slot] = (w * 32) + static_cast<std::uint32_t>(__builtin_ctz(b));
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next pass
  }
  if (i == 0) {
    counts[t] = min(written, capacity);
  }
}

// F16 WMMA fragments, shared by the selection and attention kernels.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ4_K   ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ5_1 ? (k / 32) * sizeof(Q5_1Block)
         : kType == WeightType::kQ8_0
             ? (k / 32) * sizeof(Q8_0Block)
             : (k /
                gufo::hip::QuantBlockQK(static_cast<core::GgmlType>(kType))) *
                   gufo::hip::QuantBlockBytes(
                       static_cast<core::GgmlType>(kType));
}
template<bool kInjBf16>
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const void* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden, std::uint32_t tx = threadIdx.x,
    bool store = true) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + tx) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
  float dots[kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float4 wq[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[s] =
          live ? InjectLoad4<kInjBf16>(
                     inject_w, (static_cast<std::size_t>(o) * hc_dim) +
                                   (static_cast<std::size_t>(s) * hidden) + i)
               : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
    // The separate kernel's sum from zero: one product, then FMAs in stream
    // and component order.
    float dot = __fmul_rn(wq[0].x, xh[0].x);
    dot = __fmaf_rn(wq[0].y, xh[0].y, dot);
    dot = __fmaf_rn(wq[0].z, xh[0].z, dot);
    dot = __fmaf_rn(wq[0].w, xh[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[s].x, xh[s].x, dot);
      dot = __fmaf_rn(wq[s].y, xh[s].y, dot);
      dot = __fmaf_rn(wq[s].z, xh[s].z, dot);
      dot = __fmaf_rn(wq[s].w, xh[s].w, dot);
    }
    dots[o] = WaveSum(dot);
  }
  __syncthreads();  // earlier readers of `shared`
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o)
      shared[o][wave] = dots[o];
  }
  __syncthreads();
  if (store && tx < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = __fadd_rn(total, shared[tx][q]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + tx) * parts + part] =
        total;
  }
}
template<typename T, typename S = float>
__global__ void NarrowKernel(const S* x, T* out, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    out[i] = T(static_cast<float>(x[i]));
  }
}
template<bool kMix>
static auto HcMixEpilogueF16Entry(WeightType inject_type, bool strided) {
  if (inject_type == WeightType::kBF16) {
    return strided ? HcMixEpilogueF16Kernel<kMix, true, true>
                   : HcMixEpilogueF16Kernel<kMix, true>;
  }
  return strided ? HcMixEpilogueF16Kernel<kMix, false, true>
                 : HcMixEpilogueF16Kernel<kMix>;
}
template<WeightType kType, int BM, int BN, int BK, bool kPair = false>
__launch_bounds__(256) __global__
    void RoutedLegacyF16GEMMKernel(const void* __restrict__ w,
                                   const __half* __restrict__ x,
                                   const std::int32_t* __restrict__ tiles,
                                   const std::int32_t* __restrict__ pad_bounds,
                                   const std::int32_t* __restrict__ rows_in,
                                   const std::int32_t* __restrict__ rows_out,
                                   const float* __restrict__ swiglu_gate,
                                   float* __restrict__ out,
                                   __half* __restrict__ out_half, std::size_t m,
                                   std::size_t k, std::size_t x_stride,
                                   const void* __restrict__ w_up) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // The GSQ-RCO mixes: packed codes staged as int8 (the QuantSub16 codes)
  // with one (scale, -offset) pair per 16-element sub-block.
  constexpr bool kLowBit =
      kType == WeightType::kQ2_0 || kType == WeightType::kIQ2_XXS ||
      kType == WeightType::kIQ2_XS || kType == WeightType::kIQ2_S ||
      kType == WeightType::kIQ3_XXS || kType == WeightType::kIQ3_S ||
      kType == WeightType::kIQ4_NL || kType == WeightType::kIQ4_XS;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four (and so are
  // the low-bit formats' two int8 sub-blocks).
  constexpr int kChunks = (kQ8 || kLowBit) ? 2 * BK : BK;

  // LDS plan (bytes): the code plane holds BM rows x kChunks 16-byte chunks
  // with the chunks of nearby rows permuted so a fragment read (one row per
  // lane) covers all bank groups; the activation plane is
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  // Q5_1 rows stage their blocks as stored: a row's BK blocks are 16-byte
  // aligned, so whole 16-byte chunks load coalesced and each wave reads its
  // rows' scale, high bits and codes from LDS.
  constexpr int kQ5Bytes = BK * 24;  // one row's blocks per stage
  constexpr int kCodeBytes = kQ5 ? BM * kQ5Bytes : BM * kChunks * 16;
  constexpr int kHighBytes = kQ5K ? BK * BM * 4 : 0;
  // The low-bit formats carry one (scale, -offset) pair per 16-element
  // sub-block, so a K block stages two pairs.
  constexpr int kScaleBytes = kQ5 ? 0 : (kLowBit ? 2 : 1) * BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kLdsBytes = kStageBytes > 8 * 1024 ? kStageBytes : 8 * 1024;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  // Weight fetch: unit u of a thread is (row = tid / 2 + 128 u, chunk c =
  // tid % 2). Q4_K: the two 16-byte halves of one 32-byte nibble group (two
  // K blocks, low and high nibbles); Q5_1: one 24-byte K block each.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1) + (u * 128));
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((tid >> 1) >= kRows) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * m * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];   ///< Q8_0: d; low-bit: first pair
  std::uint32_t f_dm2[kWaveRowTiles];  ///< low-bit: the second sub-block pair
  int f_sb32[kWaveRowTiles];           ///< Q4_K: the K block in its superblock
  constexpr int kActFetch = BN <= 64 ? 2 : 4;
  uint4 a_data[kActFetch];
  // Q5_1 chunk c is part c % kQ5Parts of row c / kQ5Parts.
  constexpr int kQ5Parts = kQ5Bytes / 16;
  constexpr int kQ5Chunks = BM * kQ5Parts;
  constexpr int kQ5Fetch = kQ5 ? (kQ5Chunks + 255) / 256 : 1;
  static_assert(!kQ5 || kQ5Bytes % 16 == 0);
  const std::uint8_t* q5_src[kQ5Fetch];
  uint4 f_q5[kQ5Fetch];
  if constexpr (kQ5) {
#pragma unroll
    for (int i = 0; i < kQ5Fetch; ++i) {
      const int chunk = tid + (i * 256);
      const int r = r_block + (chunk / kQ5Parts);
      q5_src[i] = chunk < kQ5Chunks
                      ? w_expert +
                            (static_cast<std::size_t>(r < m_i ? r : m_i - 1) *
                             row_bytes) +
                            ((chunk % kQ5Parts) * 16)
                      : nullptr;
    }
  }

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    a_src[i] = src >= 0
                   ? x + (static_cast<std::size_t>(src) * x_stride) + (sub * 8)
                   : nullptr;
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = chunk < kActChunks ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        f_q5[i] = q5_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(q5_src[i] + (kb0 * 24))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else if constexpr (kLowBit) {
        // The family decoder expands the packed codes of the two
        // 16-element sub-blocks of this K block; the staged codes stay int8
        // (the Q8_0 fragment path takes them back out) and each sub-block
        // carries its own (scale, -offset) pair.
        const int kb = kb0 + f_c;
        gufo::hip::QuantSub16 lo;
        gufo::hip::QuantSub16 hi;
        if (kb < num_kb) {
          const core::GgmlType ggml = static_cast<core::GgmlType>(kType);
          gufo::hip::DecodeQuantSub16(ggml, f_ptr[u], 2 * kb, lo);
          gufo::hip::DecodeQuantSub16(ggml, f_ptr[u], (2 * kb) + 1, hi);
        } else {
          lo = {};
          hi = {};
        }
        __builtin_memcpy(&f_codes[u], lo.w, 16);
        __builtin_memcpy(&f_codes_hi[u], hi.w, 16);
        f_dm[u] = __builtin_bit_cast(std::uint32_t,
                                     __floats2half2_rn(lo.scale, -lo.offset));
        f_dm2[u] = __builtin_bit_cast(std::uint32_t,
                                      __floats2half2_rn(hi.scale, -hi.offset));
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        if constexpr (kPair) {
          const int group = sb32 / 2;
          // Select register values explicitly: a runtime array index or C++
          // conditional can become an address select and spill the cache.
          // Three cndmask instructions per word also avoid four ANDs and
          // three ORs. These are wave32 predicates; group is uniform.
          const std::uint32_t low = 0u - (group & 1u);
          const std::uint32_t high = 0u - ((group >> 1u) & 1u);
          const auto select = [](std::uint32_t a, std::uint32_t b,
                                 std::uint32_t mask) {
            std::uint32_t value;
            asm("v_cndmask_b32_e64 %0, %1, %2, %3"
                : "=v"(value)
                : "v"(a), "v"(b), "s"(mask));
            return value;
          };
          const uint4& c0 = code_cache[u][0];
          const uint4& c1 = code_cache[u][1];
          const uint4& c2 = code_cache[u][2];
          const uint4& c3 = code_cache[u][3];
          f_codes[u] = make_uint4(
              select(select(c0.x, c1.x, low), select(c2.x, c3.x, low), high),
              select(select(c0.y, c1.y, low), select(c2.y, c3.y, low), high),
              select(select(c0.z, c1.z, low), select(c2.z, c3.z, low), high),
              select(select(c0.w, c1.w, low), select(c2.w, c3.w, low), high));
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      a_data[i] = a_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto commit_stage = [&]() {
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        if (q5_src[i] != nullptr)
          s_codes[tid + (i * 256)] = f_q5[i];
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kQ8 || kLowBit) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0) / (scale, -off)
        if constexpr (kLowBit) {
          s_scale[2 * ((f_c * BM) + row)] = scale_bias;
          s_scale[(2 * ((f_c * BM) + row)) + 1] = f_live[u] ? f_dm2[u] : 0U;
        }
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ8 || kLowBit) {
      } else {
        const int sb32 = f_sb32[u];
        std::uint32_t sc = 0;
        std::uint32_t mn = 0;
        if (sb32 < 4) {
          sc = HeaderByte(f_header[u], 4 + sb32) & 0x3FU;
          mn = HeaderByte(f_header[u], 8 + sb32) & 0x3FU;
        } else {
          sc = (HeaderByte(f_header[u], 8 + sb32) & 0x0FU) |
               ((HeaderByte(f_header[u], sb32) >> 6U) << 4U);
          mn = (HeaderByte(f_header[u], 8 + sb32) >> 4U) |
               ((HeaderByte(f_header[u], 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (!kLowBit) {
        s_scale[(f_c * BM) + row] = scale_bias;
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  const __half2 magic =
      __floats2half2_rn((kQ8 || kLowBit) ? -1152.0F : -1024.0F,
                        (kQ8 || kLowBit) ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kQ8 && !kQ5 && !kLowBit) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
        // Q5_1 block kb of the row: d | m, the high-bit word, 16 codes.
        uint2 q5_head{};
        uint2 q5_lo{};
        uint2 q5_hi{};
        std::uint32_t scale_bias;
        if constexpr (kQ5) {
          const std::uint8_t* blk = lds + (row * kQ5Bytes) + (kb * 24);
          q5_head = *reinterpret_cast<const uint2*>(blk);
          q5_lo = *reinterpret_cast<const uint2*>(blk + 8);
          q5_hi = *reinterpret_cast<const uint2*>(blk + 16);
          scale_bias = r_block + row < m_i ? q5_head.x : 0U;
        } else {
          scale_bias = s_scale[(kb * BM) + row];
        }
        const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
        __half2 scale2 = __low2half2(sb);
        __half2 bias2 = __high2half2(sb);
        __half2 scale2_hi = scale2;
        __half2 bias2_hi = bias2;
        if constexpr (kLowBit) {
          // One (scale, -offset) pair per 16-element sub-block: the first
          // half of the K block and the second.
          const std::size_t idx = 2 * ((kb * BM) + row);
          const __half2 sb0 = __builtin_bit_cast(__half2, s_scale[idx]);
          const __half2 sb1 = __builtin_bit_cast(__half2, s_scale[idx + 1]);
          scale2 = __low2half2(sb0);
          bias2 = __high2half2(sb0);
          scale2_hi = __low2half2(sb1);
          bias2_hi = __high2half2(sb1);
        }
        std::uint32_t nib[8];
        if constexpr (kQ8 || kLowBit) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
          // flipping the sign bit carries q + 128, which the 1152 magic
          // takes back out. The low-bit sub-block codes are int8 weights
          // already and take the same flip.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = words[i] ^ 0x80808080U;
          }
        } else if constexpr (kQ5) {
          // Q5_1: elements 0-15 take the low nibbles of the 16 code
          // bytes, 16-31 the high, plus bit j of the high-bit word.
          const std::uint32_t high = q5_head.y;
          const std::uint32_t words[4] = {q5_lo.x, q5_lo.y, q5_hi.x, q5_hi.y};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(nib[i], magic, kLowBit && i >= 4 ? scale2_hi : scale2,
                        kLowBit && i >= 4 ? bias2_hi : bias2, h[2 * i],
                        h[2 * i + 1]);
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8 || kLowBit) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kPair || ((kQ5 || kQ8 || kLowBit) && BN >= 48)) &&
                      kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  }

  if constexpr (kPair) {
    // Four waves compute gate rows and four compute the matching up rows.
    // Pair them in the existing LDS allocation, keeping the K accumulation
    // order and avoiding the gate's F32 write/read between projections.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t = t_local + j * 16 + flat / kRows;
        const int r = flat % kRows;
        if (t < bucket_rows && r_block + r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const int idx = (r / 16) * plane + (flat / kRows) * stride + r % 16;
            // Preserve the separate projection epilogue's F32 evaluation
            // order before narrowing. Fast-math can otherwise regroup the
            // products and change an F16 rounding tie.
            __half values[2];
#pragma unroll
            for (int v = 0; v < 2; ++v) {
              float product = base[idx + v + 4 * plane] * base[idx + v];
              asm volatile("" : "+v"(product));
              float value = product * SigmoidF(base[idx + v]);
              asm volatile("" : "+v"(value));
              values[v] = __float2half(value);
            }
            const auto offset = static_cast<std::size_t>(dst) * m + r_block + r;
            if (m % 2 == 0 && r_block + r + 1 < m_i) {
              *reinterpret_cast<__half2*>(out_half + offset) =
                  __halves2half2(values[0], values[1]);
            } else {
              out_half[offset] = values[0];
              if (r_block + r + 1 < m_i)
                out_half[offset + 1] = values[1];
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}
template<WeightType type, unsigned tokens>
__global__ void SmallGemmWideKernel(const void* w, const float* x, float* out,
                                    std::uint32_t m, std::uint32_t k) {
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  const std::uint32_t row0 =
      (blockIdx.x * (blockDim.x / warpSize) + wave) * kWideGemmRows;
  float acc[kWideGemmRows][tokens] = {};
  for (std::uint32_t i0 = lane * 8; i0 < k; i0 += warpSize * 8) {
    float xv[tokens][8];
    if (i0 + 8 <= k) {
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        __builtin_memcpy(xv[j], x + static_cast<std::size_t>(j) * k + i0,
                         sizeof(xv[j]));
      }
    } else {
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          xv[j][r] =
              i0 + r < k ? x[static_cast<std::size_t>(j) * k + i0 + r] : 0.0f;
        }
      }
    }
#pragma unroll
    for (unsigned row = 0; row < kWideGemmRows; ++row) {
      const std::uint32_t m_row = row0 + row;
      if (m_row >= m) {
        break;
      }
      const auto* wrow =
          static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * m_row;
      float wv[8];
      if (i0 + 8 <= k) {
        std::uint16_t packed[8];
        __builtin_memcpy(packed, wrow + static_cast<std::size_t>(i0) * 2,
                         sizeof(packed));
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          wv[r] = type == WeightType::kBF16
                      ? Bf16ToF32(packed[r])
                      : __half2float(__builtin_bit_cast(__half, packed[r]));
        }
      } else {
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          wv[r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
        }
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          dot = __builtin_fmaf(wv[r], xv[j][r], dot);
        }
        acc[row][j] = Materialize(acc[row][j] + Materialize(dot));
      }
    }
  }
#pragma unroll
  for (unsigned row = 0; row < kWideGemmRows; ++row) {
#pragma unroll
    for (unsigned j = 0; j < tokens; ++j) {
      acc[row][j] = WaveSum(acc[row][j]);
    }
  }
  if (lane < kWideGemmRows && row0 + lane < m) {
#pragma unroll
    for (unsigned j = 0; j < tokens; ++j) {
      out[static_cast<std::size_t>(j) * m + row0 + lane] = acc[lane][j];
    }
  }
}
template<WeightType type>
__global__ void SmallGemmWideGroupedKernel(const void* w, const float* x,
                                           float* out, std::uint32_t m,
                                           std::uint32_t k,
                                           std::uint32_t rows) {
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  const std::uint32_t row0 =
      (blockIdx.x * (blockDim.x / warpSize) + wave) * kWideGemmRows;
  const std::uint32_t first = blockIdx.y * kWideGemmTokens;
  const std::uint32_t live = min(kWideGemmTokens, rows - first);
  const float* group_x = x + static_cast<std::size_t>(first) * k;
  float* group_out = out + static_cast<std::size_t>(first) * m;
  float acc[kWideGemmRows][kWideGemmTokens] = {};
  for (std::uint32_t i0 = lane * 8; i0 < k; i0 += warpSize * 8) {
    float xv[kWideGemmTokens][8];
    if (i0 + 8 <= k) {
#pragma unroll
      for (unsigned j = 0; j < kWideGemmTokens; ++j) {
        const std::uint32_t src = j < live ? j : 0;
        __builtin_memcpy(xv[j],
                         group_x + static_cast<std::size_t>(src) * k + i0,
                         sizeof(xv[j]));
      }
    } else {
#pragma unroll
      for (unsigned j = 0; j < kWideGemmTokens; ++j) {
        const std::uint32_t src = j < live ? j : 0;
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          xv[j][r] = i0 + r < k
                         ? group_x[static_cast<std::size_t>(src) * k + i0 + r]
                         : 0.0f;
        }
      }
    }
#pragma unroll
    for (unsigned row = 0; row < kWideGemmRows; ++row) {
      const std::uint32_t m_row = row0 + row;
      if (m_row >= m) {
        break;
      }
      const auto* wrow =
          static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * m_row;
      float wv[8];
      if (i0 + 8 <= k) {
        std::uint16_t packed[8];
        __builtin_memcpy(packed, wrow + static_cast<std::size_t>(i0) * 2,
                         sizeof(packed));
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          wv[r] = type == WeightType::kBF16
                      ? Bf16ToF32(packed[r])
                      : __half2float(__builtin_bit_cast(__half, packed[r]));
        }
      } else {
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          wv[r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
        }
      }
#pragma unroll
      for (unsigned j = 0; j < kWideGemmTokens; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
          dot = __builtin_fmaf(wv[r], xv[j][r], dot);
        }
        acc[row][j] = Materialize(acc[row][j] + Materialize(dot));
      }
    }
  }
#pragma unroll
  for (unsigned row = 0; row < kWideGemmRows; ++row) {
#pragma unroll
    for (unsigned j = 0; j < kWideGemmTokens; ++j) {
      acc[row][j] = WaveSum(acc[row][j]);
    }
  }
  if (lane < kWideGemmRows && row0 + lane < m) {
#pragma unroll
    for (unsigned j = 0; j < kWideGemmTokens; ++j) {
      if (j < live) {
        group_out[static_cast<std::size_t>(j) * m + row0 + lane] = acc[lane][j];
      }
    }
  }
}

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp kernels: the GSQ-RCO MoE combine and BF16 weight narrowing.

template<bool kNormalize, typename ExpertT, bool kPrior = false,
         bool kInject = false, bool kInjBf16 = false, bool kQ8Out = true,
         bool kPackedQ8 = false, typename ResIn = float,
         typename ResOut = float, std::uint32_t kHalves = 1,
         bool kSteer = false>
__global__ void HcCombineMoeKernel(
    ResOut* res, const ExpertT* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8_arg, std::uint32_t hidden,
    float eps, const float* prior_out, const float* prior_w,
    const void* inject_w, float* inject_out, std::uint32_t xn_stride = 0,
    const ResIn* res_src = nullptr, std::uint32_t n_tokens = ~0U,
    hip::SteeringTerm steer = {}, std::size_t xn_pad = 0,
    std::size_t expert_stride = 0) {
  // The tiled Q8 norm exists only for a Q8_0 down projection; when the next
  // mixer's down projection reads the F16 norm, compiling the quantizer out
  // removes its registers and branch from the wide combine.
  void* xn_q8 = kQ8Out ? xn_q8_arg : nullptr;
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 3;  // 2560 / 4 / kThreads, rounded up
  // kHalves tokens per block, one per 256-thread part: the parts read the
  // same gamma and inject weights at the same time, so all but the first
  // read hit the CU's caches. Each part runs the one-token code.
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  // A part past the last token reads that token and stores nothing.
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::uint32_t limit = tok_live ? hidden : 0;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::size_t xn_row =
      (!kPackedQ8 && xn_stride != 0 ? xn_stride : hc_dim) + xn_pad;
  expert_stride = expert_stride != 0 ? expert_stride : hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    // The partials in order from zero, pinned like InjectParts::Sum: every
    // instantiation (deferring, inject-writing, MoE-fused) must give a token
    // the same stream weights whichever pass route computes it.
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  ResOut* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const ResIn* src_res = res_src + static_cast<std::size_t>(t) * hc_dim;
  // The block output: sum of the weighted expert rows plus the gated shared
  // expert, per hidden chunk.
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const ExpertT* rows =
      expert_out + static_cast<std::size_t>(t) * used * expert_stride;
  // A steered row is built whole before the residual pass. Its projection
  // reads the row back from shared memory in SteerKernel's order.
  float4 steered[kSteer ? kMaxChunks : 1];
  if constexpr (kSteer) {
    __shared__ float4 steer_rows[kHalves][kMaxChunks * kThreads];
    __shared__ float steer_parts[kHalves][kThreads];
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 b{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
#pragma unroll 8
        for (std::uint32_t k = 0; k < used; ++k) {
          const float wk = weights[t * used + k];
          const float4 e =
              Load4(rows + static_cast<std::size_t>(k) * expert_stride + i);
          b.x = __fmaf_rn(wk, e.x, b.x);
          b.y = __fmaf_rn(wk, e.y, b.y);
          b.z = __fmaf_rn(wk, e.z, b.z);
          b.w = __fmaf_rn(wk, e.w, b.w);
        }
        const float4 sh = *reinterpret_cast<const float4*>(
            shared_out + static_cast<std::size_t>(t) * hidden + i);
        b.x += g * sh.x;
        b.y += g * sh.y;
        b.z += g * sh.z;
        b.w += g * sh.w;
      }
      steered[c] = b;
      if (steer.ablate)
        steer_rows[half][c * kThreads + tx] = b;
    }
    float scale = steer.coefficient;
    if (steer.ablate) {
      __syncthreads();
      const float* row = reinterpret_cast<const float*>(steer_rows[half]);
      scale = hip::SteerRowScale([row](std::uint32_t i) { return row[i]; },
                                 steer, limit, steer_parts[half], tx);
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      if (i < limit)
        steered[c] = Steer4(steered[c], scale, steer, i);
    }
  }
  float4 v[kStreams][kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kPrior) {
      if (i < limit)
        prior = *reinterpret_cast<const float4*>(
            prior_out + static_cast<std::size_t>(t) * hidden + i);
    }
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kSteer) {
      b = steered[c];
    } else if (i < limit) {
      for (std::uint32_t k = 0; k < used; ++k) {
        const float wk = weights[t * used + k];
        const float4 e =
            Load4(rows + static_cast<std::size_t>(k) * expert_stride + i);
        b.x += wk * e.x;
        b.y += wk * e.y;
        b.z += wk * e.z;
        b.w += wk * e.w;
      }
      const float4 sh = *reinterpret_cast<const float4*>(
          shared_out + static_cast<std::size_t>(t) * hidden + i);
      b.x += g * sh.x;
      b.y += g * sh.y;
      b.z += g * sh.z;
      b.w += g * sh.w;
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        float4 r = LoadRes4(src_res + e);
        if constexpr (kPrior) {
          const float pw = prior_w[static_cast<std::size_t>(t) * kStreams + s];
          r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                     __fmaf_rn(prior.z, pw, r.z), __fmaf_rn(prior.w, pw, r.w)};
          // Retain the previous combine's F32 rounding boundary without
          // storing and reloading the intermediate residual.
          asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
        }
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        StoreRes4(dst + e, v[s][c]);
        {
          // One square-accumulation order for every instantiation. The
          // deferred path must stay bit-identical to the separate-store
          // path, and fast-math reorders a plain `ss += x*x + ...`
          // differently per template instantiation (gfx1151 stream 3), so
          // the two would start from sums differing in the last F32 bits
          // and disagree in the Q8 block scales. The pinned order is the
          // compiled order of the separate-store build this defers.
          const float4 n = v[s][c];
          if (s == 3) {
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
          } else {
            if (s == 0 && c == 0) {
              ss[s] = __fmul_rn(n.y, n.y);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            }
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
          }
        }
      }
    }
  }
  if constexpr (!kNormalize)
    return;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = Materialize(total + shared[k][q]);
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
  const std::size_t tl = t % kQ8ActTileTokens;
  // The next mixer's inject partials (HcMixEpilogueF16Kernel<false>): its
  // part c gives thread x the four streams of the elements this thread
  // holds, so the F16 norm is read back from registers.
  float4 xh[kInject ? kStreams : 1][kInject ? kMaxChunks : 1] = {};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      // Every lane of the wave takes part in the block reductions below,
      // so lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        const float4 g =
            float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                   __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
        n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                   __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
        __half* out = xn + (static_cast<std::size_t>(t) * xn_row) + e;
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          xh[s][c] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                            __high2float(hi)};
        }
      }
      if constexpr (!kPackedQ8) {
        if (xn_q8 == nullptr)
          continue;
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each
      // lane stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < limit) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
  }
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      if (c >= parts)
        break;
      const float4 part[kStreams] = {xh[0][c], xh[1][c], xh[2][c], xh[3][c]};
      HcInjectPart<kInjBf16>(part, inject_w, inject_out, shared, t, c, parts,
                             hidden, tx, tok_live);
    }
  }
}
template<typename ExpertT, bool kQ8Out, bool kPackedQ8 = false>
static bool HcCombineMoeLaunchQ8(
    float* res, const ExpertT* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream,
    const float* prior_out, const float* prior_w, float* inject_out,
    const void* inject_w, WeightType inject_type, std::uint32_t norm_stride,
    std::uint16_t* res16, bool res16_in, const hip::SteeringTerm& steer,
    std::size_t xn_pad, std::size_t expert_stride) {
  constexpr std::uint32_t kHalves = 2;
  const auto typed = [&]<bool kSteer, typename In, typename Out>(Out* out,
                                                                 const In* in) {
    const auto combine =
        inject_w != nullptr
            ? (!kPackedQ8 && inject_type == WeightType::kBF16
                   ? HcCombineMoeKernel<true, ExpertT, true, true, true, kQ8Out,
                                        kPackedQ8, In, Out, kHalves, kSteer>
                   : HcCombineMoeKernel<true, ExpertT, true, true, false,
                                        kQ8Out, kPackedQ8, In, Out, kHalves,
                                        kSteer>)
        : prior_out != nullptr
            ? (gamma ? HcCombineMoeKernel<true, ExpertT, true, false, false,
                                          kQ8Out, kPackedQ8, In, Out, kHalves,
                                          kSteer>
                     : HcCombineMoeKernel<false, ExpertT, true, false, false,
                                          kQ8Out, kPackedQ8, In, Out, kHalves,
                                          kSteer>)
            : (gamma ? HcCombineMoeKernel<true, ExpertT, false, false, false,
                                          kQ8Out, kPackedQ8, In, Out, kHalves,
                                          kSteer>
                     : HcCombineMoeKernel<false, ExpertT, false, false, false,
                                          kQ8Out, kPackedQ8, In, Out, kHalves,
                                          kSteer>);
    hipLaunchKernelGGL(combine, dim3((n_tokens + kHalves - 1) / kHalves),
                       dim3(kThreads * kHalves), 0, stream, out, expert_out,
                       weights, shared_out, gate, gate_stride, used, inject,
                       inject_parts, gamma, xn, xn_q8, hidden, eps, prior_out,
                       prior_w, inject_w, inject_out, norm_stride, in, n_tokens,
                       steer, xn_pad, expert_stride);
  };
  // A BF16 residual (res16) receives the update; it is read from res16 or,
  // the first time in a pass, from the F32 rows.
  const auto launch = [&]<bool kSteer>() {
    if (res16 == nullptr)
      typed.template operator()<kSteer, float, float>(res, res);
    else if (res16_in)
      typed.template operator()<kSteer, std::uint16_t, std::uint16_t>(res16,
                                                                      res16);
    else
      typed.template operator()<kSteer, float, std::uint16_t>(res16, res);
  };
  if (steer.v != nullptr)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  return true;
}
template<typename ExpertT>
static bool HcCombineMoeLaunch(
    float* res, const ExpertT* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream,
    const float* prior_out = nullptr, const float* prior_w = nullptr,
    float* inject_out = nullptr, const void* inject_w = nullptr,
    WeightType inject_type = WeightType::kF32, std::uint32_t norm_stride = 0,
    std::uint16_t* res16 = nullptr, bool res16_in = false,
    const hip::SteeringTerm& steer = {}, std::size_t xn_pad = 0,
    std::size_t expert_stride = 0) {
  if (streams != 4 || hidden % 128 != 0 || hidden > 3 * 4 * kThreads ||
      (inject_w != nullptr && (gamma == nullptr || prior_out == nullptr))) {
    return false;
  }
  if constexpr (std::is_same_v<ExpertT, __half>) {
    if (gamma != nullptr && xn_q8 != nullptr && norm_stride == 0 &&
        (inject_w == nullptr || inject_type == WeightType::kF32)) {
      return HcCombineMoeLaunchQ8<ExpertT, true, true>(
          res, expert_out, weights, shared_out, gate, gate_stride, used, inject,
          inject_parts, gamma, xn, xn_q8, n_tokens, hidden, streams, eps,
          stream, prior_out, prior_w, inject_out, inject_w, inject_type, 0,
          res16, res16_in, steer, xn_pad, expert_stride);
    }
  }
  return gamma != nullptr && xn_q8 != nullptr
             ? HcCombineMoeLaunchQ8<ExpertT, true>(
                   res, expert_out, weights, shared_out, gate, gate_stride,
                   used, inject, inject_parts, gamma, xn, xn_q8, n_tokens,
                   hidden, streams, eps, stream, prior_out, prior_w, inject_out,
                   inject_w, inject_type, norm_stride, res16, res16_in, steer,
                   xn_pad, expert_stride)
             : HcCombineMoeLaunchQ8<ExpertT, false>(
                   res, expert_out, weights, shared_out, gate, gate_stride,
                   used, inject, inject_parts, gamma, xn, xn_q8, n_tokens,
                   hidden, streams, eps, stream, prior_out, prior_w, inject_out,
                   inject_w, inject_type, norm_stride, res16, res16_in, steer,
                   xn_pad, expert_stride);
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_COMMON_HIP_HPP_
