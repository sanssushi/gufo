#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_routed_q8.hip.hpp"

// qwen4exp kernels: the routed expert projections (Q4_K, Q5_K, Q5_1 and Q8_0
// weights, F16 activations). They follow the layouts and operator formulas in
// reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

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

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.

template<WeightType kType, int BM, int BN, int BK>
__launch_bounds__(256) __global__
    void RoutedF16GEMMKernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             const float* __restrict__ swiglu_gate,
                             float* __restrict__ out,
                             __half* __restrict__ out_half, std::size_t m,
                             std::size_t k, std::size_t x_stride) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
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
      kType == WeightType::kQ5_0 || kType == WeightType::kQ2_0 ||
      kType == WeightType::kIQ2_XXS || kType == WeightType::kIQ2_XS ||
      kType == WeightType::kIQ2_S || kType == WeightType::kIQ3_XXS ||
      kType == WeightType::kIQ3_S || kType == WeightType::kIQ4_NL ||
      kType == WeightType::kIQ4_XS;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four (and so are
  // the low-bit formats' two int8 sub-blocks).
  constexpr int kChunks = (kQ8 || kLowBit) ? 2 * BK : BK;

  // Codes and affine parameters are staged in LDS, with nearby rows
  // permuted across the bank groups. The activation plane is
  // [kb][16-element quarter][token][16 B], so a fragment read is 256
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
  constexpr int kEpilogueBytes = 8 * 1024;
  constexpr int kLdsBytes =
      kStageBytes > kEpilogueBytes ? kStageBytes : kEpilogueBytes;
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
  const int r_block = static_cast<int>(blockIdx.x) * BM;

  // Thread tid fetches 16-byte chunk tid % 2 of row tid / 2 + 128u.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r = r_block + (tid >> 1) + (u * 128);
    f_live[u] = r < m_i;
    f_ptr[u] = w_expert +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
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
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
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
      if constexpr (kKQuant) {
        const int sb32 = f_sb32[u];
        // The first four scale/min bytes live in y/z. Their remaining
        // low nibbles share w; the high two bits reuse those same y/z bytes.
        // Decode the fixed words directly, avoiding header-member selection.
        const uint4 h = f_header[u];
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const std::uint32_t scale_byte = h.y >> shift;
        const std::uint32_t min_byte = h.z >> shift;
        std::uint32_t sc;
        std::uint32_t mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const std::uint32_t packed = h.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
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
          // Q8_0/LowBit: the block's 32 signed bytes are chunks 2 kb and
          // 2 kb + 1; flipping the sign bit carries q + 128, which the 1152
          // magic takes back out.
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
        if constexpr ((kQ5 || kQ8 || kLowBit) && BN >= 48) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kQ5 || kQ8 || kLowBit) && BN >= 48 && kTokTiles > 1) {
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

  const auto run_stage = [&](int kb0) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  };
  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    run_stage(kb0);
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

/// Row `t` of a tile's activations: token row rows_in[...] of x, or without
/// rows_in the tile's own rows (RoutedPanelAt). Null past the bucket.
__device__ __forceinline__ const __half* RoutedInput(
    const __half* x, std::size_t x_stride, const std::int32_t* rows_in,
    int bucket_begin, int bucket_rows, int first, int t, std::size_t k) {
  if (first + t >= bucket_rows)
    return nullptr;
  if (rows_in == nullptr)
    return x + RoutedPanelAt(bucket_begin, bucket_rows, first, t, 0, k);
  const std::int32_t src = rows_in[bucket_begin + first + t];
  return src >= 0 ? x + static_cast<std::size_t>(src) * x_stride : nullptr;
}

// Wide routed down projection (Q5_1 / Q8_0 weights, F16 rows in
// and out) over 128-token tiles: RoutedF16GEMMKernel's arithmetic, laid out
// like the paired gate/up waves. Each wave owns sixteen rows and keeps their
// codes in registers; activations are the only LDS stage.
//
// A gfx1151 WMMA reads the A operand of row r from one lane only: lane r for
// even rows, lane r + 16 for odd ones (the other copy is ignored). So each
// lane decodes one K16 half of its row's K32 block, the half the WMMA
// reading it needs first (lo in a reading lane, hi in its partner), and one
// v_permlanex16 per dword hands every reading lane its other half. Every
// weight is decoded once per wave instead of twice, with no selects.
//
// Every output keeps RoutedF16GEMMKernel's values exactly: the same F16
// weights (code + magic, then one packed FMA with the same scale and bias),
// the same F16 activations, the same chain of two K16 WMMAs per K32 block in
// K order from zero, and one round-to-nearest F16 store. Rows therefore do
// not depend on the tile height or on the other rows in the pass.
//
// grid (ceil(m / 128), tiles): `tiles[y]` is expert | (128-token tile << 16).
template<WeightType kType>
__launch_bounds__(256) __global__
    void RoutedDownF16Kernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             __half* __restrict__ out, std::size_t m,
                             std::size_t k, std::size_t x_stride,
                             std::size_t out_stride) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage
  constexpr int kTokTiles = BN / 16;
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  // The GSQ-RCO down formats: one (scale, -offset) pair per 16-element
  // sub-block, decoded from the family grid decoders in registers.
  constexpr bool kLowBit = kType == WeightType::kQ5_0 ||
                           kType == WeightType::kQ2_0 ||
                           kType == WeightType::kIQ4_NL;
  // Q5_K: 256-element superblocks (header, high bits, codes), decoded per
  // K32 block as RoutedF16GEMMKernel does.
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  // Q6_K: each lane builds its K16 half's 16 codes (one scale) at fetch.
  constexpr bool kQ6K = kType == WeightType::kQ6_K;
  constexpr int kBlockBytes = kQ5 ? 24 : 34;
  // Activation stage: [kb][16-element quarter][token][16 B], as in
  // RoutedF16GEMMKernel, one padding slot per quarter plane.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // Epilogue: half the tile's F16 results at a time, rows padded to keep
  // 16-byte alignment and spread the 2-byte writes across banks.
  constexpr int kOutStride = 128 + 8;
  constexpr int kEpiTokens = 64;
  constexpr int kEpiBytes = kEpiTokens * kOutStride * 2;
  constexpr int kLdsBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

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

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * 128;
  // The K16 half this lane decodes: lo where the WMMA reads A, hi in the
  // partner lane.
  const int f_c = half_id ^ (sub_lane & 1);
  const int row = r_block + (wave_id * 16) + sub_lane;
  const bool row_live = row < m_i;
  const std::uint8_t* w_row =
      static_cast<const std::uint8_t*>(w) +
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
          row_bytes;

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; four per thread.
  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    a_src[i] = RoutedInput(x, x_stride, rows_in, bucket_begin, bucket_rows,
                           t_local, t, k);
    if (a_src[i] != nullptr)
      a_src[i] += sub * 8;
    a_slot[i] = (sub * kActStride) + t;
  }

  const std::size_t x_step =
      rows_in != nullptr ? 64 : 64 * RoutedTileRows(bucket_rows, t_local);

  // Raw weights (scale word and 16 code bytes per K32 block) in two sets:
  // a stage computes from one while the next stage loads into the other.
  // Activations pass through registers into LDS before each stage.
  uint4 w_codes[2][BK];
  std::uint32_t w_head[2][BK];   ///< Q8_0: d; Q5_1: d | m
  std::uint32_t w_high[2][BK];   ///< Q5_1: the block's high-bit word
  uint4 q6k_high[kQ6K ? 2 : 1];  ///< Q6_K: the blocks' shared high bits
  uint4 q5k_h[kQ5K ? 2 : 1];
  uint4 q5k_qh[kQ5K ? 2 : 1];
  uint4 q5k_c[kQ5K ? 2 : 1];
  // Padding tokens keep whatever their slots held: their columns are never
  // stored, and WMMA columns do not mix.
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);
  const auto fetch_stage = [&]<int S>(int kb0) {
    if constexpr (kQ5K) {
      // Superblock: d, dmin, 12 scale/min bytes | 32 high-bit bytes |
      // 128 code bytes; kb0 and kb0 + 1 share the same 32-byte nibble group.
      const int sb32 = kb0 % 8;
      const auto* sb = reinterpret_cast<const uint4*>(
          w_row + static_cast<std::size_t>(kb0 / 8) * kQ5KBlockBytes);
      q5k_h[S] = sb[0];
      q5k_qh[S] = sb[1 + f_c];
      q5k_c[S] = sb[3 + (sb32 / 2) * 2 + f_c];
    } else if constexpr (kQ6K) {
      // The stage's two blocks take one nibble of their own low bytes and
      // share the high-bit bytes; decoded when computed, so the loads stay in
      // flight.
      const std::uint8_t* sb = w_row + (kb0 / 8) * kQ6KBlockBytes;
      const int n = kb0 % 8 / 4;
      __builtin_memcpy(&q6k_high[S], sb + 128 + 32 * n + 16 * f_c, 16);
      std::uint16_t d;
      __builtin_memcpy(&d, sb + 208, 2);
#pragma unroll
      for (int b = 0; b < BK; ++b) {
        __builtin_memcpy(&w_codes[S][b], sb + 64 * n + 32 * b + 16 * f_c, 16);
        w_head[S][b] = sb[192 + 2 * (kb0 % 8 + b) + f_c];
      }
      w_high[S][0] = d;
    } else {
#pragma unroll
      for (int b = 0; b < BK; ++b) {
        const int kb = kb0 + b;
        if constexpr (kType == WeightType::kQ5_0) {
          if (kb < num_kb) {
            const std::uint8_t* blk = w_row + kb * 22;
            std::uint16_t d;
            __builtin_memcpy(&d, blk, 2);
            __builtin_memcpy(&w_high[S][b], blk + 2, 4);
            __builtin_memcpy(&w_codes[S][b], blk + 6, 16);
            w_head[S][b] =
                row_live ? __builtin_bit_cast(
                               std::uint32_t,
                               __floats2half2_rn(
                                   __half2float(__builtin_bit_cast(__half, d)),
                                   -0.0F))
                         : 0U;
          } else {
            w_high[S][b] = 0U;
            w_codes[S][b] = make_uint4(0U, 0U, 0U, 0U);
            w_head[S][b] = 0U;
          }
        } else if constexpr (kLowBit) {
          // This lane's own 16-element sub-block of the K32 block, with its
          // half-rounded (scale, -offset) pair.
          gufo::hip::QuantSub16 sub;
          if (kb < num_kb) {
            gufo::hip::DecodeQuantSub16(static_cast<core::GgmlType>(kType),
                                        w_row, (2 * kb) + f_c, sub);
          } else {
            sub = {};
          }
          w_codes[S][b] = make_uint4(sub.w[0], sub.w[1], sub.w[2], sub.w[3]);
          w_head[S][b] = row_live
                             ? __builtin_bit_cast(
                                   std::uint32_t,
                                   __floats2half2_rn(sub.scale, -sub.offset))
                             : 0U;
        } else if constexpr (kQ5) {
          const std::uint8_t* blk = w_row + (kb * kBlockBytes);
          const uint2 head = *reinterpret_cast<const uint2*>(blk);
          w_head[S][b] = head.x;
          w_high[S][b] = head.y;
          w_codes[S][b] = *reinterpret_cast<const uint4*>(blk + 8);
        } else {
          const std::uint8_t* blk = w_row + (kb * kBlockBytes);
          w_head[S][b] = *reinterpret_cast<const std::uint16_t*>(blk);
          __builtin_memcpy(&w_codes[S][b], blk + 2 + (16 * f_c), 16);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(
            a_src[i] + static_cast<std::size_t>(kb0 / BK) * x_step);
    }
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  constexpr float kMagic = (kQ5 || kQ5K)                ? -1024.0F
                           : kType == WeightType::kQ5_0 ? -1040.0F
                           : kQ6K                       ? -1056.0F
                                                        : -1152.0F;
  const __half2 magic = __floats2half2_rn(kMagic, kMagic);
  const auto compute_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      // This lane's K16 half of the row's block, as RoutedF16GEMMKernel
      // forms it: (scale, bias) = (d, 0) for Q8_0, (d, m) for Q5_1.
      std::uint32_t scale_bias;
      std::uint32_t q5k_high = 0;
      uint4 c;
      if constexpr (kQ5K) {
        const int sb32 = (kb0 % 8) + kb;
        const uint4 h = q5k_h[S];
        const uint4 qh = q5k_qh[S];
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const std::uint32_t scale_byte = h.y >> shift;
        const std::uint32_t min_byte = h.z >> shift;
        std::uint32_t sc;
        std::uint32_t mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const std::uint32_t packed = h.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, h.x);
        const float scale =
            row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
        const std::uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          q5k_high |= GatherBit(qhw[i], sb32) << (4 * i);
        const unsigned nib_shift = 4U * static_cast<unsigned>(kb);
        const uint4 codes = q5k_c[S];
        c = make_uint4((codes.x >> nib_shift) & 0x0F0F0F0FU,
                       (codes.y >> nib_shift) & 0x0F0F0F0FU,
                       (codes.z >> nib_shift) & 0x0F0F0F0FU,
                       (codes.w >> nib_shift) & 0x0F0F0F0FU);
      } else if constexpr (kQ6K) {
        const int q = kb0 % 4 + kb;  // the block's quarter
        const auto half_d = static_cast<std::uint16_t>(w_high[S][0]);
        const float scale =
            __half2float(__ushort_as_half(half_d)) *
            static_cast<float>(static_cast<std::int8_t>(w_head[S][kb]));
        scale_bias = __builtin_bit_cast(
            std::uint32_t, __floats2half2_rn(row_live ? scale : 0.0F, 0.0F));
        // The zero bias stays an operand: it turns the -0 of a zero code under
        // a negative scale into +0, and the matrix cores round sums with the
        // two differently.
        asm volatile("" : "+v"(scale_bias));
        const uint4 low = w_codes[S][kb];
        const uint4 high = q6k_high[S];
        const auto code = [q](std::uint32_t lo, std::uint32_t hi) {
          return ((lo >> (4 * (q / 2))) & 0x0F0F0F0FU) |
                 (((hi >> (2 * q)) & 0x03030303U) << 4U);
        };
        c = make_uint4(code(low.x, high.x), code(low.y, high.y),
                       code(low.z, high.z), code(low.w, high.w));
      } else {
        scale_bias = kQ5 ? w_head[S][kb] : (row_live ? w_head[S][kb] : 0U);
        c = w_codes[S][kb];
      }
      const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
      const __half2 scale2 = __low2half2(sb);
      const __half2 bias2 = __high2half2(sb);
      const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
      __half2 h[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::uint32_t nib;
        if constexpr (kQ5 || kType == WeightType::kQ5_0) {
          nib = ((words[i] >> (4U * f_c)) & 0x0F0F0F0FU) |
                SpreadHighBits((w_high[S][kb] >> (16 * f_c + 4 * i)) & 0xFU);
        } else if constexpr (kQ5K) {
          nib = words[i] | SpreadHighBits((q5k_high >> (4 * i)) & 0xFU);
        } else if constexpr (kQ6K) {
          nib = words[i];
        } else {
          nib = words[i] ^ 0x80808080U;
        }
        CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
      }
      using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
      v8u own;
      __builtin_memcpy(&own, &h[0], 32);
      v8u peer;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        peer[i] = SwapHalves(own[i]);
      const v16h a_lo = __builtin_bit_cast(v16h, own);
      const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  const auto run_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
    __syncthreads();
    if (kb0 + BK < num_kb)
      fetch_stage.template operator()<1 - S>(kb0 + BK);
    __builtin_amdgcn_sched_barrier(0);
    compute_stage.template operator()<S>(kb0);
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
    run_stage.template operator()<0>(kb0);
    if (kb0 + BK < num_kb)
      run_stage.template operator()<1>(kb0 + BK);
  }

  // Lane (token n, rows 2i + half) holds acc[j][i]: stage F16 values per
  // half tile, then store each token's 128 rows as 16-byte chunks.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int part = 0; part < BN / kEpiTokens; ++part) {
    if (part * (kEpiTokens / 16) >= live_tok_tiles)
      break;
    if (part > 0)
      __syncthreads();
#pragma unroll
    for (int jj = 0; jj < kEpiTokens / 16; ++jj) {
      const int j = part * (kEpiTokens / 16) + jj;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        scratch[((jj * 16) + sub_lane) * kOutStride + (wave_id * 16) + (2 * i) +
                half_id] = __float2half(acc[j][i]);
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < kEpiTokens * 16 / 256; ++unit) {
      const int flat = (unit * 256) + tid;
      const int tr = flat / 16;
      const int chunk = flat % 16;
      const int t = t_local + (part * kEpiTokens) + tr;
      const int r = r_block + (chunk * 8);
      if (t >= bucket_rows || r >= m_i)
        continue;
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst < 0)
        continue;
      const __half* src = scratch + (tr * kOutStride) + (chunk * 8);
      __half* o = out + (static_cast<std::size_t>(dst) * out_stride) + r;
      if (m % 8 == 0) {
        *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(src);
      } else {
        for (int e = 0; e < 8 && r + e < m_i; ++e)
          o[e] = src[e];
      }
    }
  }
}
// Paired K-quant gate/up projection with SwiGLU over 128-token tiles (F16
// rows in and out). Each wave owns eight gate rows and their matching up
// rows as one 16-row WMMA tile, with the codes in registers; activations
// are the only LDS stage. A stage is one 32-byte nibble group: K32 blocks
// 2g (low nibbles) and 2g + 1 (high), whose 16-byte halves each hold one
// K16 fragment of both blocks.
//
// As in RoutedDownF16Kernel, each lane decodes the K16 fragment its WMMA
// reads first (lo in the lane the hardware reads, hi in its partner) and
// one v_permlanex16 per dword supplies the other. A superblock's codes and
// header are loaded raw one stage ahead and decoded when their stage is
// committed, so no stage waits on the loads it has just issued.
//
// Every output keeps the previous paired route's arithmetic: the same F16
// weights (code * (d * sc) - dmin * mn, rounded once to F16 pairs), the same
// chain of two K16 WMMAs per K32 block from zero in K order, and the same
// SwiGLU rounding, so a row matches the separate gate and up projections at
// every tile height.
//
// grid (ceil(m / 64), tiles): `tiles[y]` is expert | (128-token tile << 16).
template<WeightType kType>
__launch_bounds__(256) __global__
    void RoutedPairF16Kernel(const void* __restrict__ w_gate,
                             const void* __restrict__ w_up,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             __half* __restrict__ out, std::size_t m,
                             std::size_t k, std::size_t x_stride) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage: one nibble group
  constexpr int kTokTiles = BN / 16;
  constexpr int kRows = 64;  // output rows (gate/up pairs) per block
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  // The GSQ-RCO mixes: one (scale, -offset) pair per 16-element sub-block,
  // decoded through the family grid decoders instead of nibble extraction.
  constexpr bool kLowBit =
      kType == WeightType::kQ2_0 || kType == WeightType::kIQ2_XXS ||
      kType == WeightType::kIQ2_XS || kType == WeightType::kIQ2_S ||
      kType == WeightType::kIQ3_XXS || kType == WeightType::kIQ3_S ||
      kType == WeightType::kIQ4_NL || kType == WeightType::kIQ4_XS;
  constexpr std::size_t kBlockBytes = kQ5K ? kQ5KBlockBytes : sizeof(Q4KBlock);
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  constexpr int kPairStride = kRows + 2;
  constexpr int kEpilogueBytes = BN * kPairStride * 2;
  constexpr int kLdsBytes =
      kActBytes > kEpilogueBytes ? kActBytes : kEpilogueBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_sb = static_cast<int>(k / 256);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;
  // Tile rows 0-7 are gate rows, 8-15 the matching up rows.
  const int row = r_block + (wave_id * 8) + (sub_lane % 8);
  const bool row_live = row < m_i;
  const int f_c = half_id ^ (sub_lane & 1);
  const std::uint8_t* w_row =
      static_cast<const std::uint8_t*>(sub_lane < 8 ? w_gate : w_up) +
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
          row_bytes;

  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0
                   ? x + (static_cast<std::size_t>(src) * x_stride) + (sub * 8)
                   : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  // A superblock's raw header, high bits and this lane's code chunks,
  // loaded with its first stage's fetch and decoded at that stage's commit.
  uint4 raw_header;
  uint4 raw_codes[4];  ///< chunk f_c of groups 0-3
  uint4 raw_qh[2];     ///< Q5_K: the 32 high-bit bytes
  // Low-bit formats decode this lane's own 16-element sub-block of the
  // stage's two K32 blocks, with its (scale, -offset) pair.
  uint4 raw_own[BK];
  std::uint32_t raw_own_scale[BK];
  // The committed superblock: header, nibble-packed codes per group.
  uint4 header = make_uint4(0u, 0u, 0u, 0u);
  uint4 codes[4];
  uint4 qh[2];
  uint4 own[BK];
  std::uint32_t own_scale_pair[BK];
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);

  const auto fetch_stage = [&]<int G>(int sb) {
    if constexpr (!kLowBit) {
      if constexpr (G == 0) {
        const std::uint8_t* blk = w_row + (sb * kBlockBytes);
        const auto* chunks = reinterpret_cast<const uint4*>(blk);
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        raw_header = chunks[0];
        if constexpr (kQ5K) {
          raw_qh[0] = chunks[1];
          raw_qh[1] = chunks[2];
        }
#pragma unroll
        for (int g = 0; g < 4; ++g)
          raw_codes[g] = chunks[kCodeChunk + (g * 2) + f_c];
      }
    } else {
      const auto ggml = static_cast<core::GgmlType>(kType);
#pragma unroll
      for (int kb = 0; kb < BK; ++kb) {
        gufo::hip::QuantSub16 sub;
        gufo::hip::DecodeQuantSub16(ggml, w_row,
                                    2 * ((sb * 8) + (G * 2) + kb) + f_c, sub);
        raw_own[kb] = make_uint4(sub.w[0], sub.w[1], sub.w[2], sub.w[3]);
        raw_own_scale[kb] =
            row_live
                ? __builtin_bit_cast(std::uint32_t,
                                     __floats2half2_rn(sub.scale, -sub.offset))
                : 0U;
      }
    }
    const int kb0 = (sb * 8) + (G * 2);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  // The committed stage's (scale, bias) for K32 block kb of the group, and
  // Q5_K's high-bit word.
  std::uint32_t own_scale = 0;  ///< block 2G + f_c
  std::uint32_t own_high = 0;   ///< Q5_K: block 2G + f_c
  const auto commit_stage = [&]<int G>() {
    if constexpr (!kLowBit) {
      if constexpr (G == 0) {
        header = raw_header;
#pragma unroll
        for (int g = 0; g < 4; ++g)
          codes[g] = raw_codes[g];
        if constexpr (kQ5K) {
          qh[0] = raw_qh[0];
          qh[1] = raw_qh[1];
        }
      }
      const int sb32 = (2 * G) + f_c;
      // The first four scale/min bytes live in y/z; the others' low nibbles
      // share w, their high two bits reuse those y/z bytes.
      const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
      const std::uint32_t scale_byte = header.y >> shift;
      const std::uint32_t min_byte = header.z >> shift;
      std::uint32_t sc;
      std::uint32_t mn;
      if (sb32 < 4) {
        sc = scale_byte & 0x3FU;
        mn = min_byte & 0x3FU;
      } else {
        const std::uint32_t packed = header.w >> shift;
        sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
        mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
      }
      const __half2 dm = __builtin_bit_cast(__half2, header.x);
      const float scale =
          row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
      const float offset =
          row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
      own_scale =
          __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, -offset));
      if constexpr (kQ5K) {
        // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
        const std::uint32_t q[8] = {qh[0].x, qh[0].y, qh[0].z, qh[0].w,
                                    qh[1].x, qh[1].y, qh[1].z, qh[1].w};
        std::uint32_t high = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          high |= GatherBit(q[i], sb32) << (4 * i);
        own_high = high;
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < BK; ++kb) {
        own[kb] = raw_own[kb];
        own_scale_pair[kb] = raw_own_scale[kb];
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  const __half2 magic = __floats2half2_rn(kLowBit ? -1152.0F : -1024.0F,
                                          kLowBit ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]<int G>() {
    std::uint32_t words[4] = {0U, 0U, 0U, 0U};
    std::uint32_t peer_scale = 0;
    std::uint32_t peer_high = 0;
    if constexpr (!kLowBit) {
      const uint4 c = codes[G];
      words[0] = c.x;
      words[1] = c.y;
      words[2] = c.z;
      words[3] = c.w;
      peer_scale = SwapHalves(own_scale);
      peer_high = kQ5K ? SwapHalves(own_high) : 0U;
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      __half2 h[8];
      if constexpr (kLowBit) {
        // The staged sub-block is this lane's own parity of block kb with
        // its own affine; the signed bytes take the Q8-style 1152 magic.
        const __half2 sb = __builtin_bit_cast(__half2, own_scale_pair[kb]);
        const std::uint32_t own_words[4] = {
            own[kb].x ^ 0x80808080U, own[kb].y ^ 0x80808080U,
            own[kb].z ^ 0x80808080U, own[kb].w ^ 0x80808080U};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          CodesToHalves(own_words[i], magic, __low2half2(sb), __high2half2(sb),
                        h[2 * i], h[2 * i + 1]);
        }
      } else {
        const __half2 sb =
            __builtin_bit_cast(__half2, f_c == kb ? own_scale : peer_scale);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        const std::uint32_t high =
            kQ5K ? ((f_c == kb ? own_high : peer_high) >> (16U * f_c)) : 0U;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          std::uint32_t nib = (words[i] >> (4U * kb)) & 0x0F0F0F0FU;
          if constexpr (kQ5K)
            nib |= SpreadHighBits((high >> (4 * i)) & 0xFU);
          CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
        }
      }
      using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
      v8u own_h;
      __builtin_memcpy(&own_h, &h[0], 32);
      v8u peer;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        peer[i] = SwapHalves(own_h[i]);
      const v16h a_lo = __builtin_bit_cast(v16h, own_h);
      const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  const auto run_stage = [&]<int G>(int sb) {
    commit_stage.template operator()<G>();
    __syncthreads();
    if constexpr (G < 3)
      fetch_stage.template operator()<G + 1>(sb);
    else if (sb + 1 < num_sb)
      fetch_stage.template operator()<0>(sb + 1);
    compute_stage.template operator()<G>();
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int sb = 0; sb < num_sb; ++sb) {
    run_stage.template operator()<0>(sb);
    run_stage.template operator()<1>(sb);
    run_stage.template operator()<2>(sb);
    run_stage.template operator()<3>(sb);
  }

  // Lane (token n, rows 2l + half) holds gate rows in acc[j][l] and the
  // matching up rows in acc[j][l + 4]. SwiGLU in registers, then all F16
  // results are staged once so stores cover the full 64-column output row.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j >= live_tok_tiles)
      continue;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float product = acc[j][l + 4] * acc[j][l];
      asm volatile("" : "+v"(product));
      float value = product * SigmoidF(acc[j][l]);
      asm volatile("" : "+v"(value));
      scratch[(j * 16 + sub_lane) * kPairStride + wave_id * 8 + 2 * l +
              half_id] = __float2half(value);
    }
  }
  __syncthreads();
#pragma unroll
  for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
    const int flat = (unit * 256 + tid) * 2;
    const int t = t_local + flat / kRows;
    const int r = r_block + flat % kRows;
    if (t < bucket_rows && r < m_i) {
      const std::int32_t dst =
          rows_out != nullptr ? rows_out[bucket_begin + t] : 0;
      if (dst >= 0) {
        const auto offset = rows_out != nullptr
                                ? static_cast<std::size_t>(dst) * m + r
                                : RoutedPanelAt(bucket_begin, bucket_rows,
                                                t_local, t - t_local, r, m);
        const int src = (flat / kRows) * kPairStride + flat % kRows;
        if (m % 2 == 0 && r + 1 < m_i) {
          *reinterpret_cast<__half2*>(out + offset) =
              *reinterpret_cast<const __half2*>(scratch + src);
        } else {
          out[offset] = scratch[src];
          if (r + 1 < m_i)
            out[offset + 1] = scratch[src + 1];
        }
      }
    }
  }
}
/// Compacts the routed assignments by expert with 16-row padded buckets.
/// One block: exclusive scan of the padded counts into pad_bounds[0..E].
__global__ void RoutedPadBoundsKernel(const std::uint32_t* __restrict__ counts,
                                      std::int32_t* __restrict__ pad_bounds,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ rows_token,
                                      std::int32_t* __restrict__ rows_slot,
                                      std::uint32_t n_experts) {
  __shared__ std::int32_t padded[1024];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += padded[e];
    }
    pad_bounds[n_experts] = running;
  }
  __syncthreads();
  // Scatter overwrites every occupied row. Only the padding can retain a
  // previous batch's assignments; clear it while the bucket bounds are hot.
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    for (std::uint32_t row = counts[e];
         row < static_cast<std::uint32_t>(padded[e]); ++row) {
      const auto at = pad_bounds[e] + row;
      rows_token[at] = -1;
      rows_slot[at] = -1;
    }
  }
}

/// rows_token[c] / rows_slot[c] for every routed (token, slot); the order
/// inside a bucket is whatever the atomics produce, which changes nothing:
/// every output row is computed from its own inputs only.
__global__ void RoutedScatterKernel(const std::int32_t* __restrict__ ids,
                                    const std::int32_t* __restrict__ pad_bounds,
                                    std::int32_t* __restrict__ cursors,
                                    std::int32_t* __restrict__ rows_token,
                                    std::int32_t* __restrict__ rows_slot,
                                    std::uint32_t slots, std::uint32_t k) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots) {
    return;
  }
  const std::int32_t e = ids[slot];
  if (e < 0) {
    return;
  }
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}

}  // namespace

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}

template<int BN>
bool LaunchRoutedF16(const void* w, WeightType type, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     const float* swiglu_gate, float* out, __half* out_half,
                     std::size_t m, std::size_t k, hipStream_t stream,
                     std::size_t x_stride) {
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ5_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, x_stride);
      return true;
    case WeightType::kQ4_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, x_stride);
        return true;
      }
    case WeightType::kQ5_1:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_1, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, x_stride);
      return true;
    case WeightType::kQ8_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, x_stride);
      return true;
    case WeightType::kQ5_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, x_stride);
        return true;
      }
    case WeightType::kQ2_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ2_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, x_stride);
      return true;
    case WeightType::kIQ2_XXS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ2_XXS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, x_stride);
      return true;
    case WeightType::kIQ2_XS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ2_XS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, x_stride);
      return true;
    case WeightType::kIQ2_S:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ2_S, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, x_stride);
      return true;
    case WeightType::kIQ3_XXS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ3_XXS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, x_stride);
      return true;
    case WeightType::kIQ3_S:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ3_S, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, x_stride);
      return true;
    case WeightType::kIQ4_NL:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ4_NL, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, x_stride);
      return true;
    case WeightType::kIQ4_XS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ4_XS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, x_stride);
      return true;
    default:
      return false;
  }
}

bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   std::size_t x_stride, std::size_t out_stride) {
  x_stride = x_stride != 0 ? x_stride : k;
  out_stride = out_stride != 0 ? out_stride : m;
  if (m == 0 || k == 0 || n_tiles == 0 ||
      !RoutedF16Type(static_cast<core::GgmlType>(type), k) ||
      (out_half == nullptr) == (out == nullptr) ||
      ((rows_in == nullptr || out_stride != m) && tile_rows != 128)) {
    return false;
  }
  switch (tile_rows) {
    case 16:
      return LaunchRoutedF16<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, x_stride);
    case 48:
      return LaunchRoutedF16<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, x_stride);
    case 64:
      return LaunchRoutedF16<64>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, x_stride);
    case 128: {
      if (out_half == nullptr || swiglu_gate != nullptr)
        return false;
      const dim3 grid(static_cast<unsigned int>((m + 127) / 128), n_tiles);
      const auto kernel =
          type == WeightType::kQ5_0   ? RoutedDownF16Kernel<WeightType::kQ5_0>
          : type == WeightType::kQ5_1 ? RoutedDownF16Kernel<WeightType::kQ5_1>
          : type == WeightType::kQ8_0 ? RoutedDownF16Kernel<WeightType::kQ8_0>
          : type == WeightType::kQ2_0 ? RoutedDownF16Kernel<WeightType::kQ2_0>
          : type == WeightType::kIQ4_NL
              ? RoutedDownF16Kernel<WeightType::kIQ4_NL>
          : type == WeightType::kQ5_K ? RoutedDownF16Kernel<WeightType::kQ5_K>
          : type == WeightType::kQ6_K ? RoutedDownF16Kernel<WeightType::kQ6_K>
                                      : nullptr;
      if (kernel != nullptr) {
        hipLaunchKernelGGL(kernel, grid, dim3(kThreads), 0, stream, w, x, tiles,
                           pad_bounds, rows_in, rows_out, out_half, m, k,
                           x_stride, out_stride);
        return true;
      }
      // The remaining GSQ low-bit down projections keep the 128-token map on
      // the legacy per-format kernel (IQ2/IQ3/IQ4_XS).
      switch (type) {
        case WeightType::kIQ2_XXS:
          hipLaunchKernelGGL(
              (RoutedLegacyF16GEMMKernel<WeightType::kIQ2_XXS, 128, 128, 2>),
              grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
              rows_out, nullptr, nullptr, out_half, m, k, x_stride, nullptr);
          return true;
        case WeightType::kIQ2_XS:
          hipLaunchKernelGGL(
              (RoutedLegacyF16GEMMKernel<WeightType::kIQ2_XS, 128, 128, 2>),
              grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
              rows_out, nullptr, nullptr, out_half, m, k, x_stride, nullptr);
          return true;
        case WeightType::kIQ2_S:
          hipLaunchKernelGGL(
              (RoutedLegacyF16GEMMKernel<WeightType::kIQ2_S, 128, 128, 2>),
              grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
              rows_out, nullptr, nullptr, out_half, m, k, x_stride, nullptr);
          return true;
        case WeightType::kIQ3_XXS:
          hipLaunchKernelGGL(
              (RoutedLegacyF16GEMMKernel<WeightType::kIQ3_XXS, 128, 128, 2>),
              grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
              rows_out, nullptr, nullptr, out_half, m, k, x_stride, nullptr);
          return true;
        case WeightType::kIQ3_S:
          hipLaunchKernelGGL(
              (RoutedLegacyF16GEMMKernel<WeightType::kIQ3_S, 128, 128, 2>),
              grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
              rows_out, nullptr, nullptr, out_half, m, k, x_stride, nullptr);
          return true;
        case WeightType::kIQ4_XS:
          hipLaunchKernelGGL(
              (RoutedLegacyF16GEMMKernel<WeightType::kIQ4_XS, 128, 128, 2>),
              grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
              rows_out, nullptr, nullptr, out_half, m, k, x_stride, nullptr);
          return true;
        default:
          return false;
      }
    }
    default:
      return false;
  }
}

constexpr std::size_t kQ8PairRows = 128;

template<int BN>
bool LaunchRoutedLegacyGatedF16(
    const void* gate, const void* up, WeightType type, const __half* x,
    const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    std::size_t x_stride, hipStream_t stream) {
  if (m == 0 || !RoutedF16Type(static_cast<core::GgmlType>(type), k) ||
      n_tiles == 0 || out == nullptr) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
  switch (type) {
    case WeightType::kQ5_1:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kQ5_1, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kQ8_0:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kQ8_0, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kQ4_K:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kQ4_K, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kQ5_K:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kQ5_K, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kQ2_0:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kQ2_0, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kIQ2_XXS:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kIQ2_XXS, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kIQ2_XS:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kIQ2_XS, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kIQ2_S:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kIQ2_S, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kIQ3_XXS:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kIQ3_XXS, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kIQ3_S:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kIQ3_S, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kIQ4_NL:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kIQ4_NL, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    case WeightType::kIQ4_XS:
      hipLaunchKernelGGL(
          (RoutedLegacyF16GEMMKernel<WeightType::kIQ4_XS, 128, BN, 2, true>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, x_stride, up);
      return true;
    default:
      return false;
  }
}

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        std::size_t x_stride) {
  x_stride = x_stride != 0 ? x_stride : k;
  if (m == 0 || k == 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  if (type == WeightType::kQ4_K || type == WeightType::kQ5_K) {
    if (k % 256 != 0)
      return false;
    const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
    const auto kernel = type == WeightType::kQ4_K
                            ? RoutedPairF16Kernel<WeightType::kQ4_K>
                            : RoutedPairF16Kernel<WeightType::kQ5_K>;
    hipLaunchKernelGGL(kernel, grid, dim3(kThreads), 0, stream, gate, up, x,
                       tiles, pad_bounds, rows_in, rows_out, out, m, k,
                       x_stride);
    return true;
  }
  if (type == WeightType::kQ8_0) {
    if (k % 64 != 0 || (rows_out == nullptr && m % 64 != 0))
      return false;
    const std::size_t rows = kQ8PairRows;
    const dim3 grid(static_cast<unsigned int>((m + rows - 1) / rows), n_tiles);
    hipLaunchKernelGGL((RoutedPairQ8F16Kernel<kQ8PairRows / 64>), grid,
                       dim3(kThreads), 0, stream, gate, up, x, tiles,
                       pad_bounds, rows_in, rows_out, out, m, k, x_stride);
    return true;
  }
  // The low-bit pairs decode each lane's sub-block from registers instead of
  // staging codes in LDS once K is a whole number of 256-element groups.
  if (k % 256 == 0 && RoutedF16Type(static_cast<core::GgmlType>(type), k)) {
    const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
    switch (type) {
      case WeightType::kQ2_0:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kQ2_0>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      case WeightType::kIQ2_XXS:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kIQ2_XXS>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      case WeightType::kIQ2_XS:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kIQ2_XS>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      case WeightType::kIQ2_S:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kIQ2_S>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      case WeightType::kIQ3_XXS:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kIQ3_XXS>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      case WeightType::kIQ3_S:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kIQ3_S>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      case WeightType::kIQ4_NL:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kIQ4_NL>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      case WeightType::kIQ4_XS:
        hipLaunchKernelGGL((RoutedPairF16Kernel<WeightType::kIQ4_XS>), grid,
                           dim3(kThreads), 0, stream, gate, up, x, tiles,
                           pad_bounds, rows_in, rows_out, out, m, k, x_stride);
        return true;
      default:
        break;
    }
  }
  // GSQ low-bit pairs whose K is not a whole 256-element group count keep the
  // fork-owned 128-token LDS-staged kernel.
  return LaunchRoutedLegacyGatedF16<128>(gate, up, type, x, tiles, n_tiles,
                                         pad_bounds, rows_in, rows_out, out, m,
                                         k, x_stride, stream);
}

}  // namespace gufo::models::qwen4exp::rocm
