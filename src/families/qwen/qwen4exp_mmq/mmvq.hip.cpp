#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "mmvq.hpp"
#include "unary.hpp"
#include "vecdotq.hpp"

// Each wave handles up to eight dense inputs for one weight row on gfx1151.
// `scatter` reduces the inputs' sums together and stores them from one lane
// each (same bits as reducing each sum on every lane and storing from lane 0).
template<int ncols_dst, bool has_gate, int token_waves = 1, bool ragged = false,
         bool scatter = false>
__launch_bounds__(32 * token_waves, 1) static __global__
    void mul_mat_vec_q8(const void* __restrict__ weights,
                        const void* __restrict__ gate,
                        const block_q8_1* __restrict__ input,
                        float* __restrict__ output, const uint32_t ncols_x,
                        const uint32_t nrows_x, const uint32_t stride_col_y,
                        const uint32_t valid_tokens = ncols_dst) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = token_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  float gate_sum[ncols_dst] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // The last wave may contain fewer than eight inputs. Its inactive
      // columns reuse a valid row; their results are never stored.
      const int token =
          ragged ? min(first_token + j, int(valid_tokens) - 1) : first_token + j;
      sum[j] += vec_dot_q8_0_q8_1(
          weights, input + token * stride_col_y + kbx,
          row_offset + kbx, kqs);
      if constexpr (has_gate) {
        gate_sum[j] += vec_dot_q8_0_q8_1(
            gate, input + token * stride_col_y + kbx, row_offset + kbx, kqs);
      }
    }
  }
  if constexpr (scatter) {
    static_assert(token_waves == 1 && !ragged);
    constexpr int shift = 5 - ScatterLevels(ncols_dst);
    // Both reductions run on the full wave; only the stores are per lane.
    float value = scatter_reduce_sum(sum, lane);
    float gate_value = 0.0f;
    if constexpr (has_gate)
      gate_value = scatter_reduce_sum(gate_sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < ncols_dst) {
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_value);
      output[token * nrows_x + row] = value;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if constexpr (has_gate)
      gate_sum[j] = warp_reduce_sum<32>(gate_sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      float value = sum[j];
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_sum[j]);
      output[(first_token + j) * nrows_x + row] = value;
    }
  }
}

__device__ __forceinline__ float Q8Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

// mul_mat_vec_q8 for one input (the draft block's 4-row HC inject at K 10240,
// and decode rows): a wave is a row's whole latency chain, so each lane
// loads `steps` of its blocks before the first product. The lane's
// blocks, products and order are the one-row kernel's, spelled out as it
// compiles them: d0 * sumi, then one fma with d1 into the sum.
template<int steps>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q8_ahead(const void* __restrict__ weights,
                              const block_q8_1* __restrict__ input,
                              float* __restrict__ output,
                              const uint32_t ncols_x) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const block_q8_0* bx =
      static_cast<const block_q8_0*>(weights) + row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum = 0.0f;
  for (int kb = lane / (qi / vdr); kb < blocks_per_row;
       kb += steps * blocks_per_iter) {
    int v[steps][vdr];
    int u[steps][vdr];
    half d0[steps];
    half d1[steps];
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      const block_q8_0* w = bx + kb + s * blocks_per_iter;
      const block_q8_1* y = input + kb + s * blocks_per_iter;
#pragma unroll
      for (int i = 0; i < vdr; ++i) {
        v[s][i] = get_int_b2(w->qs, kqs + i);
        u[s][i] = get_int_b4(y->qs, kqs + i);
      }
      d0[s] = w->d;
      d1[s] = __low2half(y->ds);
    }
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      int sumi = 0;
#pragma unroll
      for (int i = 0; i < vdr; ++i)
        sumi = ggml_hip_dp4a(v[s][i], u[s][i], sumi);
      const float p =
          Q8Materialize(__half2float(d0[s]) * static_cast<float>(sumi));
      sum = Q8Materialize(__builtin_fmaf(p, __half2float(d1[s]), sum));
    }
  }
  sum = warp_reduce_sum<32>(sum);
  if (lane == 0)
    output[row] = sum;
}

// Integer matrix products reuse each Q8 weight across up to 48 inputs.
// Keep four separate K8 sums per wave: merging them into a K32 integer sum
// would change the scalar kernel's rounded products, FMA chain and reduction.
// A K8 product fills half of a K16 tile, so a `packed` last tile of up to
// eight inputs takes two parts per product: columns 0-7 hold parts 0 and 2
// of its inputs, columns 8-15 parts 1 and 3 (the same sums, at half the
// products and conversions of a full tile).
// With `biased` sums each product starts at 1.5 * 2^23, so its integer bits
// read as the float 1.5 * 2^23 + dot (|dot| <= 2^17 < 2^22). One fma with
// the exact -d0 * 1.5 * 2^23 (d0 has 11 significant bits) then rounds
// d0 * dot once, as d0 * float(dot) does, without the conversion. Two plain
// tiles keep the conversion: their multiplies already pair (VOPD).
template<int token_tiles, bool ragged, bool grouped = false,
         bool packed = false>
__launch_bounds__(256) static __global__ void mul_mat_q8_decode_batch(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input, float* __restrict__ output,
    int k, int rows, int input_stride, int tokens) {
  if constexpr (grouped) {
    input += std::size_t{blockIdx.y} * token_tiles * 16 * input_stride;
    output += std::size_t{blockIdx.y} * token_tiles * 16 * rows;
  }
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  __shared__ float partial[16 * 16 * 32];
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int first_row = blockIdx.x * 16;
  const int blocks = k / QK8_0;
  static_assert(!packed || !ragged);
  float acc[token_tiles][4][8]{};
  float acc_packed[2][8]{};
  constexpr bool biased = token_tiles != 2 || packed;
  constexpr int kBias = 0x4B400000;  // 1.5 * 2^23
  constexpr Int8 start = biased ? Int8{kBias, kBias, kBias, kBias, kBias,
                                       kBias, kBias, kBias}
                                : Int8{};
  // d0 * dot from a product: see `biased` above
  const auto scaled = [](float d0, int dot, float bias) {
    return biased ? __fmaf_rn(d0, __int_as_float(dot), bias)
                  : __fmul_rn(d0, float(dot));
  };
  const int odd = sub / 8;  // a packed column's part parity
  const int packed_token = min(token_tiles * 16 + sub % 8, tokens - 1);
  for (int kb = wave; kb < blocks; kb += 8) {
    const auto* w = weights + min(first_row + sub, rows - 1) * blocks + kb;
    const float scale = __half2float(w->d);
    float scales[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      scales[i] = __shfl(scale, 2 * i + half, 32);
    float bias[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bias[i] = __fmul_rn(scales[i], -12582912.0f);
    Int4 codes[4];
#pragma unroll
    for (int part = 0; part < 4; ++part)
      codes[part] = {get_int_b2(w->qs, 2 * part),
                     get_int_b2(w->qs, 2 * part + 1), 0, 0};
#pragma unroll
    for (int tile = 0; tile < token_tiles; ++tile) {
      const int token = ragged && tile == token_tiles - 1
                            ? min(tile * 16 + sub, tokens - 1)
                            : tile * 16 + sub;
      const auto* x = input + token * input_stride + kb;
      const float x_scale = __low2float(x->ds);
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const Int4 values = {get_int_b4(x->qs, 2 * part),
                              get_int_b4(x->qs, 2 * part + 1), 0, 0};
        Int8 dots = start;
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, codes[part], true, values, dots, false);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[tile][part][i] =
              __fmaf_rn(x_scale, scaled(scales[i], dots[i], bias[i]),
                        acc[tile][part][i]);
      }
    }
    if constexpr (packed) {
      const auto* x = input + packed_token * input_stride + kb;
      const float x_scale = __low2float(x->ds);
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int part = 2 * pair + odd;
        const Int4 two_parts = {codes[2 * pair][0], codes[2 * pair][1],
                                codes[2 * pair + 1][0],
                                codes[2 * pair + 1][1]};
        const int a0 = get_int_b4(x->qs, 2 * part);
        const int a1 = get_int_b4(x->qs, 2 * part + 1);
        const Int4 values = odd ? Int4{0, 0, a0, a1} : Int4{a0, a1, 0, 0};
        Int8 dots = start;
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, two_parts, true, values, dots, false);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc_packed[pair][i] =
              __fmaf_rn(x_scale, scaled(scales[i], dots[i], bias[i]),
                        acc_packed[pair][i]);
      }
    }
  }
  // Reuse the 32 KiB transpose for each token tile. One thread reduces each
  // output in the original lane-zero tree, avoiding duplicate wave sums.
#pragma unroll
  for (int tile = 0; tile < token_tiles + packed; ++tile) {
    if (tile < token_tiles) {
#pragma unroll
      for (int part = 0; part < 4; ++part) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out = sub * 16 + 2 * i + half;
          const int swizzle = (out ^ (out >> 4)) & 31;
          partial[out * 32 + ((wave * 4 + part) ^ swizzle)] =
              acc[tile][part][i];
        }
      }
    } else {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out = sub % 8 * 16 + 2 * i + half;
          const int swizzle = (out ^ (out >> 4)) & 31;
          partial[out * 32 + ((wave * 4 + 2 * pair + odd) ^ swizzle)] =
              acc_packed[pair][i];
        }
      }
    }
    __syncthreads();
    const int out = threadIdx.x;
    const int swizzle = (out ^ (out >> 4)) & 31;
    float sums[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      sums[i] = partial[out * 32 + (i ^ swizzle)];
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
#pragma unroll
      for (int i = 0; i < delta; ++i)
        sums[i] = __fadd_rn(sums[i], sums[i + delta]);
    }
    const int row = first_row + out % 16;
    const int token = tile * 16 + out / 16;
    if (row < rows && ((!ragged && !packed) || token < tokens))
      output[token * rows + row] = sums[0];
    __syncthreads();
  }
}

typedef float (*vec_dot_q_hip_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_hip_t get_vec_dot_q_hip(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

template<ggml_type type, int c_rows_per_block, bool gated = false,
         int row_tile_blocks = 0>
__launch_bounds__(mmvq_moe_max_batch(type) * (gated ? 64 : 32),
                  1) static __global__
    void mul_mat_vec_q_moe(const void* __restrict__ weights,
                           const void* __restrict__ vy,
                           const int32_t* __restrict__ ids,
                           float* __restrict__ dst, const uint32_t ncols_x,
                           const uint32_t nrows_x, const uint32_t stride_row_x,
                           const uint32_t stride_col_y,
                           const uint32_t stride_col_dst,
                           const uint32_t stride_channel_x,
                           const uint32_t stride_channel_dst,
                           const uint32_t ncols_dst, const uint32_t ids_stride,
                           const void* __restrict__ up_weights = nullptr,
                           const int32_t* __restrict__ dst_slots = nullptr) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int warp_size = 32;

  constexpr vec_dot_q_hip_t vec_dot_q_hip = get_vec_dot_q_hip(type);

  const uint32_t row_block = row_tile_blocks == 0
                                 ? blockIdx.x
                                 : blockIdx.z * row_tile_blocks +
                                       blockIdx.x % row_tile_blocks;
  const uint32_t token_block =
      row_tile_blocks == 0 ? blockIdx.z : blockIdx.x / row_tile_blocks;
  const bool is_up = gated && threadIdx.y != 0;
  const uint32_t token_idx =
      gated ? 0 : token_block * blockDim.y + threadIdx.y;
  const void* vx = is_up ? up_weights : weights;
  const int row0 = c_rows_per_block * row_block;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const uint32_t channel_dst = blockIdx.y;

  if (token_idx >= ncols_dst ||
      (row_tile_blocks != 0 && uint32_t(row0) >= nrows_x)) {
    return;
  }

  // Inactive experts still write zero to every output row. The expert ID
  // and its validity are uniform within a wave.
  const int32_t id_raw = ids[channel_dst + token_idx * ids_stride];
  const bool invalid_id = id_raw < 0;
  // Expert-ordered slot rows store to their source slot; the load is issued
  // with the expert's, not after the dot product.
  const uint32_t dst_token = dst_slots ? dst_slots[token_idx] : token_idx;
  const uint32_t channel_x = invalid_id ? 0u : (uint32_t)id_raw;

  const block_q8_1* y = ((const block_q8_1*)vy) + token_idx * stride_col_y;
  uint32_t row_offsets[c_rows_per_block];
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        // A ragged tile reads the last valid row again for its unused lane.
        // Keep the bounds check out of the quantized dot-product loop.
        const uint32_t row = min(uint32_t(row0 + i), nrows_x - 1);
        row_offsets[i] = channel_x*stride_channel_x + row*stride_row_x;
    }

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_hip(vx, &y[kby], row_offsets[i] + kbx, kqs);
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    if constexpr (gated) {
      // Separate waves preserve each projection's original dot-product
      // grouping. Combining two accumulators in one wave lets fast-math
      // reassociate their shared input scales.
      __shared__ float values[2][c_rows_per_block];
      if (threadIdx.x < c_rows_per_block) {
        const float value = tmp[threadIdx.x];
        values[is_up][threadIdx.x] = isfinite(value) ? value : 0.0f;
      }
      __syncthreads();
      if (!is_up && threadIdx.x < c_rows_per_block &&
          uint32_t(row0 + threadIdx.x) < nrows_x) {
        const float g = values[0][threadIdx.x];
        const float u = values[1][threadIdx.x];
        dst[channel_dst * stride_channel_dst + row0 + threadIdx.x] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
      }
      return;
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        const float value = tmp[threadIdx.x];
        dst[channel_dst*stride_channel_dst + dst_token*stride_col_dst + row0 + threadIdx.x] =
            isfinite(value) ? value : 0.0f;
    }
}

// A dense projection routes every token to its single expert slot, so one
// warp can compute them all per weight-row pair: the token sweep reuses each
// weight fragment from cache instead of re-reading it once per token wave.
// Rows, per-token dot products, quantized inputs and reductions are those of
// the one-token waves above. `blockIdx.y` selects a further eight-row group of
// a wider batch; a decode-width call leaves it zero.
template<ggml_type type, int tokens>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q_dense_multi(const void* __restrict__ weights,
                                   const void* __restrict__ vy,
                                   const int32_t* __restrict__ ids,
                                   float* __restrict__ dst,
                                   const uint32_t ncols_x,
                                   const uint32_t nrows_x,
                                   const uint32_t stride_row_x,
                                   const uint32_t stride_col_y,
                                   const uint32_t stride_col_dst) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int warp_size = 32;

  constexpr vec_dot_q_hip_t vec_dot_q_hip = get_vec_dot_q_hip(type);

  const int row0 = 2 * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  // The single expert slot is uniform across the token rows.
  const int32_t id_raw = ids[0];
  const bool invalid_id = id_raw < 0;
  const uint32_t channel_x = invalid_id ? 0u : (uint32_t)id_raw;

  const block_q8_1* y =
      (const block_q8_1*)vy + size_t(blockIdx.y) * tokens * stride_col_y;
  float* out = dst + size_t(blockIdx.y) * tokens * stride_col_dst;
  uint32_t row_offsets[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        // A ragged tile reads the last valid row again for its unused lane.
        // Keep the bounds check out of the quantized dot-product loop.
        const uint32_t row = min(uint32_t(row0 + i), nrows_x - 1);
        row_offsets[i] = channel_x*stride_row_x + row*stride_row_x;
    }

    // partial sum for each token
    float tmp[tokens][2] = {};

    for (int kbx = threadIdx.x / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            const block_q8_1* yt = y + t * stride_col_y;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                tmp[t][i] += vec_dot_q_hip(weights, &yt[kby], row_offsets[i] + kbx, kqs);
            }
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            tmp[t][i] = warp_reduce_sum<warp_size>(tmp[t][i]);
        }
    }

    // Write results
    if (threadIdx.x < 2 && (uint32_t(row0 + threadIdx.x) < nrows_x)) {
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            const float value = tmp[t][threadIdx.x];
            out[t*stride_col_dst + row0 + threadIdx.x] =
                isfinite(value) ? value : 0.0f;
        }
    }
}

// The scalar six-bit lane map: lane `lane`, partial i, of one weight block.
using Int4 = __attribute__((ext_vector_type(4))) int;
using Int8 = __attribute__((ext_vector_type(8))) int;
__device__ __forceinline__ int Q6LaneCodes(const block_q6_K* w, int lane,
                                           int i) {
  const int vl = get_int_b2(w->ql, lane);
  const int vh = get_int_b2(w->qh, 8 * (lane / 16) + lane % 8) >>
                 (2 * ((lane % 16) / 8));
  const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
  const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
  // Codes are in [0, 63], so adding 96 cannot carry between bytes.
  return ((uint32_t(vil | vih) + 0x60606060u) ^ 0x80808080u);
}

// The scalar five-bit lane map: its two four-byte groups of partial i.
__device__ __forceinline__ void Q5LaneCodes(const block_q5_K* w, int lane,
                                            int i, int& v0, int& v1) {
  const int bq8_offset = 2 * ((lane % 16) / 4);
  const int ql = 16 * bq8_offset + 4 * (lane % 4);
  const int qh = 4 * (lane % 4);
  const int* qlp = reinterpret_cast<const int*>(w->qs + ql);
  const int* qhp = reinterpret_cast<const int*>(w->qh + qh);
  const int vh0 = qhp[0] >> bq8_offset;
  const int vh1 = qhp[4] >> bq8_offset;
  v0 = ((qlp[0] >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
  v1 = ((qlp[4] >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
}

// The packed scale/min pair of lane group j, in the scalar helper's byte order.
__device__ __forceinline__ int Q5LaneScalePair(const block_q5_K* w, int j) {
  const uint16_t* scales = reinterpret_cast<const uint16_t*>(w->scales);
  uint16_t aux[2];
  if (j < 2) {
    aux[0] = scales[j + 0] & 0x3f3f;
    aux[1] = scales[j + 2] & 0x3f3f;
  } else {
    aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
    aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
  }
  return (aux[0] & 0xff) | (aux[0] & 0xff00) | ((aux[1] & 0xff) << 16) |
         ((aux[1] & 0xff00) << 16);
}

// A wide verification batch reuses each six-bit weight row across sixteen
// tokens in one grid: eight waves own four of the scalar wave's logical lanes
// each, and every lane keeps its two separate four-byte dots and FP32
// epilogue. Only the integer dot becomes a zero-padded 16x16x16 WMMA; the 32
// lane partials then reduce in the scalar wave's 16/8/4/2/1 tree.
// Transposed operands keep each lane's weight scales local across its tokens.
__launch_bounds__(256) static __global__
    void mul_mat_vec_q6_K_wmma(const block_q6_K* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               const int32_t* __restrict__ ids,
                               float* __restrict__ output, int k, int rows,
                               int input_stride) {
  __shared__ float partial[16 * 16 * 32];
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int first_row = blockIdx.x * 16;
  const int blocks = k / QK_K;
  const block_q8_1* xrow =
      input + std::size_t(blockIdx.y) * 16 * input_stride + sub * input_stride;
  const block_q6_K* wrow =
      weights + std::size_t(min(first_row + sub, rows - 1)) * blocks;
  // scale_base is constant across a wave's four lanes.
  const int sb = 8 * (wave / 4) + (wave % 4);
  const bool invalid_id = ids[0] < 0;
  float acc[4][8] = {};
  for (int kb = 0; kb < blocks && !invalid_id; ++kb) {
    const block_q6_K* wb = wrow + kb;
    const int scpair = (wb->scales[sb] & 0xff) |
                       ((wb->scales[sb + 4] & 0xff) << 16);
    const float down = __half2float(wb->d);
    const float sc[2] = {float(int8_t(scpair)), float(int8_t(scpair >> 16))};
#pragma unroll
    for (int li = 0; li < 4; ++li) {
      const int L = 4 * wave + li;
      const int boff = 4 * (L / 16) + (L % 16) / 8;
      float sumf[8] = {};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const block_q8_1* x = xrow + kb * (QK_K / QK8_1) + boff + 2 * i;
        const Int4 a = {Q6LaneCodes(wb, L, i), 0, 0, 0};
        const Int4 b = {get_int_b4(x->qs, L % QI8_1), 0, 0, 0};
        Int8 dots{};
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a,
                                                          dots, false);
        const float d8 = __low2float(x->ds);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          // Both integer factors and their product fit FP32 exactly. Keep
          // that product separate from the activation-scale multiplication.
          float scaled = float(dots[j]) * sc[i];
          asm("" : "+v"(scaled));
          sumf[j] += __shfl(d8, 2 * j + half) * scaled;
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[li][j] = __fmaf_rn(sumf[j], down, acc[li][j]);
    }
  }
#pragma unroll
  for (int li = 0; li < 4; ++li) {
    const int part = 4 * wave + li;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int out = (2 * j + half) * 16 + sub;
      const int swizzle = (out ^ (out >> 4)) & 31;
      partial[out * 32 + (part ^ swizzle)] = acc[li][j];
    }
  }
  __syncthreads();
  const int out = threadIdx.x;
  const int swizzle = (out ^ (out >> 4)) & 31;
  float sums[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    sums[i] = partial[out * 32 + (i ^ swizzle)];
#pragma unroll
  for (int delta = 16; delta; delta /= 2) {
#pragma unroll
    for (int i = 0; i < delta; ++i)
      sums[i] = __fadd_rn(sums[i], sums[i + delta]);
  }
  const int row = first_row + out % 16;
  const int token = blockIdx.y * 16 + out / 16;
  if (row < rows)
    output[token * rows + row] = isfinite(sums[0]) ? sums[0] : 0.0f;
}

// The five-bit form of the same wide verification tile. Lanes 0-15 walk even
// weight blocks and 16-31 odd blocks, so four waves cover each parity.
__launch_bounds__(256) static __global__
    void mul_mat_vec_q5_K_wmma(const block_q5_K* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               const int32_t* __restrict__ ids,
                               float* __restrict__ output, int k, int rows,
                               int input_stride) {
  __shared__ float partial[16 * 16 * 32];
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int first_row = blockIdx.x * 16;
  const int blocks = k / QK_K;
  const block_q8_1* xrow =
      input + std::size_t(blockIdx.y) * 16 * input_stride + sub * input_stride;
  const block_q5_K* wrow =
      weights + std::size_t(min(first_row + sub, rows - 1)) * blocks;
  const int j = wave % 4;
  const bool invalid_id = ids[0] < 0;
  float acc[4][8] = {};
  for (int kb = wave / 4; kb < blocks && !invalid_id; kb += 2) {
    const block_q5_K* wb = wrow + kb;
    const int scpair = Q5LaneScalePair(wb, j);
    const float2 dm = __half22float2(wb->dm);
    int sc[8][2], sm[8][2];
    float dmx[8], dmy[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int s = __shfl(scpair, 2 * r + half);
      sc[r][0] = int(uint8_t(s));
      sc[r][1] = int(uint8_t(s >> 8));
      sm[r][0] = int(uint8_t(s >> 16));
      sm[r][1] = int(uint8_t(s >> 24));
      dmx[r] = __shfl(dm.x, 2 * r + half);
      dmy[r] = __shfl(dm.y, 2 * r + half);
    }
#pragma unroll
    for (int li = 0; li < 4; ++li) {
      const int L = 4 * wave + li;
      float sumf_d[8] = {};
      float sumf_m[8] = {};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const block_q8_1* x = xrow + kb * (QK_K / QK8_1) + 2 * j + i;
        int v0, v1;
        Q5LaneCodes(wb, L, i, v0, v1);
        const int* q8 = reinterpret_cast<const int*>(x->qs) + (L % 4);
        const int u0 = q8[0], u1 = q8[4];
        const Int4 a = {v0, v1, 0, 0};
        const Int4 b = {u0, u1, 0, 0};
        Int8 dots{};
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b,
                                                          dots, false);
        const int sum8 =
            ggml_hip_dp4a(0x01010101, u0, ggml_hip_dp4a(0x01010101, u1, 0));
        const float d8 = __low2float(x->ds);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          sumf_d[r] += d8 * (dots[r] * sc[r][i]);
          sumf_m[r] += d8 * (sum8 * sm[r][i]);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r)
        // The scalar helper inlines its caller's `tmp +=` into these two dm
        // products in this order; keep that compiled contraction.
        acc[li][r] = __fmaf_rn(-sumf_m[r], dmy[r],
                               __fmaf_rn(sumf_d[r], dmx[r], acc[li][r]));
    }
  }
#pragma unroll
  for (int li = 0; li < 4; ++li) {
    const int part = 4 * wave + li;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int out = sub * 16 + 2 * r + half;
      const int swizzle = (out ^ (out >> 4)) & 31;
      partial[out * 32 + (part ^ swizzle)] = acc[li][r];
    }
  }
  __syncthreads();
  const int out = threadIdx.x;
  const int swizzle = (out ^ (out >> 4)) & 31;
  float sums[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    sums[i] = partial[out * 32 + (i ^ swizzle)];
#pragma unroll
  for (int delta = 16; delta; delta /= 2) {
#pragma unroll
    for (int i = 0; i < delta; ++i)
      sums[i] = __fadd_rn(sums[i], sums[i + delta]);
  }
  const int row = first_row + out % 16;
  const int token = blockIdx.y * 16 + out / 16;
  if (row < rows)
    output[token * rows + row] = isfinite(sums[0]) ? sums[0] : 0.0f;
}

template<ggml_type type>
static void launch_dense_wmma(const void* weights, const block_q8_1* input,
                              const int32_t* ids, float* output, int k, int rows,
                              int groups, int input_stride,
                              hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && groups > 0);
  const dim3 grid((rows + 15) / 16, groups);
  if constexpr (type == GGML_TYPE_Q5_K)
    mul_mat_vec_q5_K_wmma<<<grid, 256, 0, stream>>>(
        static_cast<const block_q5_K*>(weights), input, ids, output, k, rows,
        input_stride);
  else
    mul_mat_vec_q6_K_wmma<<<grid, 256, 0, stream>>>(
        static_cast<const block_q6_K*>(weights), input, ids, output, k, rows,
        input_stride);
}

template<ggml_type type, int tokens = 2>
static void launch_dense_multi(const void* weights, const block_q8_1* input,
                               const int32_t* ids, float* output, int k, int rows,
                               int tokens_, int input_stride,
                               hipStream_t stream) {
  GGML_ASSERT(k % ggml_blck_size(type) == 0 && rows > 0);
  if (tokens_ == tokens) {
    mul_mat_vec_q_dense_multi<type, tokens>
        <<<(rows + 1) / 2, 32, 0, stream>>>(
            weights, input, ids, output, k, rows, k / ggml_blck_size(type),
            input_stride, rows);
    return;
  }
  if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
    launch_dense_multi<type, tokens + 1>(weights, input, ids, output, k, rows,
                                         tokens_, input_stride, stream);
    return;
  }
  GGML_ABORT("invalid dense vector batch width");
}

// Keep one anchor per expert and a slot mask for each token. Duplicate
// experts share their weights; inactive slots still get explicit zeroes.
// Two anchor lists follow the groups, each a count and then its anchors in
// ascending order: list 0 holds the inactive slots and the groups the first
// launch computes, list 1 (split launches only) the groups with one active
// token. One block of at most kMoeGroupAnchors threads covers every anchor.
constexpr int kMoeGroupAnchors = 256;

static __global__ void group_moe_slots(const int32_t* ids, int32_t* groups,
                                       int tokens, int experts_used,
                                       bool split) {
  const int anchors = tokens * experts_used;
  const int anchor = threadIdx.x;
  // The scans below read the routing from LDS, not one dependent global
  // load per step.
  __shared__ int32_t routed[kMoeGroupAnchors];
  if (anchor < anchors)
    routed[anchor] = ids[anchor];
  __syncthreads();
  int list = -1;
  if (anchor < anchors) {
    const int expert = routed[anchor];
    int32_t* group = groups + anchor * (tokens + 1);
    group[0] = -1;
    if (expert < 0) {
      group[0] = -2;
      list = 0;
    } else {
      bool leader = true;
#pragma unroll 8
      for (int i = 0; i < anchor; ++i)
        leader &= routed[i] != expert;
      if (leader) {
        group[0] = expert;
        int active = 0;
        for (int t = 0; t < tokens; ++t) {
          uint32_t slots = 0;
          for (int j = 0; j < experts_used; ++j)
            if (routed[t * experts_used + j] == expert)
              slots |= uint32_t{1} << j;
          group[t + 1] = static_cast<int32_t>(slots);
          active += slots != 0;
        }
        list = split && active == 1 ? 1 : 0;
      }
    }
  }
  // Each list keeps its anchors in ascending order: a rank is the members
  // in lower lanes of this wave plus the members of lower waves.
  __shared__ int wave_counts[2][kMoeGroupAnchors / 32];
  const int lane = anchor % 32;
  const int wave = anchor / 32;
  const uint32_t member[2] = {static_cast<uint32_t>(__ballot(list == 0)),
                              static_cast<uint32_t>(__ballot(list == 1))};
  if (lane == 0) {
    wave_counts[0][wave] = __popc(member[0]);
    wave_counts[1][wave] = __popc(member[1]);
  }
  __syncthreads();
  int32_t* lists = groups + anchors * (tokens + 1);
  const int waves = blockDim.x / 32;
  if (anchor == 0) {
    int counts[2] = {};
    for (int w = 0; w < waves; ++w) {
      counts[0] += wave_counts[0][w];
      counts[1] += wave_counts[1][w];
    }
    lists[0] = counts[0];
    lists[anchors + 1] = counts[1];
  }
  if (list < 0)
    return;
  int rank = __popc(member[list] & ((uint32_t{1} << lane) - 1));
  for (int w = 0; w < wave; ++w)
    rank += wave_counts[list][w];
  lists[list * (anchors + 1) + 1 + rank] = anchor;
}


template<ggml_type type, int tokens, bool single_request = false>
__launch_bounds__(64) static __global__
    void mul_mat_vec_moe_grouped(const void* __restrict__ gate,
                                 const void* __restrict__ up,
                                 const block_q8_1* __restrict__ input,
                                 const int32_t* __restrict__ groups,
                                 const int32_t* __restrict__ list,
                                 float* __restrict__ output, int k, int rows,
                                 int experts_used, int input_stride) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr auto dot = get_vec_dot_q_hip(type);
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * 2;
  const int listed = list != nullptr ? list[0] : static_cast<int>(gridDim.y);
  for (int entry = blockIdx.y; entry < listed; entry += gridDim.y) {
  const int anchor = list != nullptr ? list[1 + entry] : entry;
  const int32_t* group = groups + anchor * (tokens + 1);
  const int expert = group[0];
  if (expert < 0) {
    if (!single_request && expert == -2 && tid < 2 && row0 + tid < rows)
      output[anchor * rows + row0 + tid] = 0.0f;
    continue;
  }

  constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
  // The low-bit IQ formats decode each weight fragment once per row and K
  // block, then reuse it across the group's tokens.
  constexpr bool iq_fragment =
      type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
      type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS ||
      type == GGML_TYPE_IQ3_S;
  constexpr int columns = single_request ? 1 : tokens;
  int token = 0;
  if constexpr (split) {
    int active = 0;
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      if (group[t + 1] != 0) {
        ++active;
        token = t;
      }
    }
    if (single_request ? active != 1 : active <= 1)
      continue;
  }
  const void* weights = is_up ? up : gate;
  const int blocks_per_row = k / qk;
  uint32_t slots[columns];
#pragma unroll
  for (int t = 0; t < columns; ++t)
    slots[t] = static_cast<uint32_t>(group[(single_request ? token : t) + 1]);
  float sum[columns][2] = {};
  for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
    const int kqs = vdr * (lane % (qi / vdr));
    if constexpr (split && !single_request) {
      const Q4MoeFragment w0(
          weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
      const Q4MoeFragment w1(
          weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
          kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        sum[t][0] += w0.Dot(x, kqs);
        sum[t][1] += w1.Dot(x, kqs);
      }
    } else if constexpr (iq_fragment && !single_request) {
      const IqMoeFragment<type> w0(
          weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
      const IqMoeFragment<type> w1(
          weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
          kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        sum[t][0] += w0.Dot(x, kqs);
        sum[t][1] += w1.Dot(x, kqs);
      }
    } else if constexpr (iq_fragment && !single_request) {
      const IqMoeFragment<type> w0(
          weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
      const IqMoeFragment<type> w1(
          weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
          kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        sum[t][0] += w0.Dot(x, kqs);
        sum[t][1] += w1.Dot(x, kqs);
      }
    } else {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sum[t][r] += dot(
              weights,
              input + (single_request ? token : t) * input_stride +
                  kb * (qk / QK8_1),
              (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
              kqs);
      }
    }
  }

  // Gate and up stay in separate waves to retain the scalar projection's
  // sum order, including the treatment of nonfinite quantization scales.
  __shared__ float values[columns][2][2];
#pragma unroll
  for (int t = 0; t < columns; ++t) {
    if (slots[t] == 0)
      continue;
#pragma unroll
    for (int r = 0; r < 2; ++r)
      sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
    if (lane < 2)
      values[t][is_up][lane] = isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
  }
  __syncthreads();
  if (!is_up && lane < 2 && row0 + lane < rows) {
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0)
        continue;
      const float g = values[t][0][lane];
      const float u = values[t][1][lane];
      uint32_t bits = slots[t];
      while (bits) {
        const int slot = __ffs(static_cast<int>(bits)) - 1;
        output[((single_request ? token : t) * experts_used + slot) * rows +
               row0 + lane] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
        bits &= bits - 1;
      }
    }
  }
  // The next listed group rewrites values.
  __syncthreads();
  }
}

// Group equal experts across the complete request batch. Each distinct token
// appears once; its mask retains duplicate output slots. Experts shared by
// 2..8 tokens append a multi-token group, experts one token uses append a
// single-token group. The append order affects scheduling only: no two groups
// write the same output element.
static __global__ void group_moe_batch_split(const int32_t* ids,
                                             int32_t* storage, int tokens,
                                             int experts_used) {
  const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
  if (anchor >= tokens * experts_used)
    return;
  const int expert = ids[anchor];
  const int first = anchor / experts_used;
  auto* multi_groups = reinterpret_cast<MoeBatchGroup*>(storage + 2);
  auto* single_groups = multi_groups + tokens * experts_used;
  if (expert < 0) {
    auto& group = multi_groups[atomicAdd(storage, 1)];
    group.expert = -2;
    group.anchor = anchor;
    return;
  }
  for (int j = 0; j < anchor % experts_used; ++j)
    if (ids[first * experts_used + j] == expert)
      return;
  int before = 0;
  for (int t = 0; t < first; ++t) {
    bool found = false;
    for (int j = 0; j < experts_used; ++j)
      found |= ids[t * experts_used + j] == expert;
    before += found;
  }
  if (before % MMVQ_MAX_BATCH_SIZE != 0)
    return;
  MoeBatchGroup g;
  g.expert = expert;
  g.anchor = anchor;
  int count = 0;
  for (int t = first; t < tokens && count < MMVQ_MAX_BATCH_SIZE; ++t) {
    uint32_t mask = 0;
    for (int j = 0; j < experts_used; ++j)
      if (ids[t * experts_used + j] == expert)
        mask |= uint32_t{1} << j;
    if (mask) {
      g.token[count] = t;
      g.slots[count++] = mask;
    }
  }
  if (count == 1) {
    auto& group = single_groups[atomicAdd(storage + 1, 1)];
    group.expert = expert;
    group.anchor = anchor;
    group.token[0] = g.token[0];
    group.slots[0] = g.slots[0];
    return;
  }
  for (int i = count; i < MMVQ_MAX_BATCH_SIZE; ++i) {
    g.token[i] = 0;
    g.slots[i] = 0;
  }
  multi_groups[atomicAdd(storage, 1)] = g;
}

static __global__ void group_moe_batch(const int32_t* ids, int32_t* storage,
                                       int tokens, int experts_used) {
  const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
  if (anchor >= tokens * experts_used)
    return;
  const int expert = ids[anchor];
  const int first = anchor / experts_used;
  auto* groups = reinterpret_cast<MoeBatchGroup*>(storage + 1);
  if (expert < 0) {
    auto& group = groups[atomicAdd(storage, 1)];
    group.expert = -2;
    group.anchor = anchor;
    return;
  }
  for (int j = 0; j < anchor % experts_used; ++j)
    if (ids[first * experts_used + j] == expert)
      return;
  int before = 0;
  for (int t = 0; t < first; ++t) {
    bool found = false;
    for (int j = 0; j < experts_used; ++j)
      found |= ids[t * experts_used + j] == expert;
    before += found;
  }
  if (before % MMVQ_MAX_BATCH_SIZE != 0)
    return;
  auto& group = groups[atomicAdd(storage, 1)];
  group.expert = expert;
  group.anchor = anchor;
  int count = 0;
  for (int t = first; t < tokens && count < MMVQ_MAX_BATCH_SIZE; ++t) {
    uint32_t mask = 0;
    for (int j = 0; j < experts_used; ++j)
      if (ids[t * experts_used + j] == expert)
        mask |= uint32_t{1} << j;
    if (mask) {
      group.token[count] = t;
      group.slots[count++] = mask;
    }
  }
  for (; count < MMVQ_MAX_BATCH_SIZE; ++count) {
    group.token[count] = 0;
    group.slots[count] = 0;
  }
}

// The complete-batch grouped gate/up. The compact list holds groups of up to
// eight tokens that share one expert, so each decoded weight fragment serves
// the whole group; gate and up keep separate 32-lane halves and every token
// keeps the single-row dot order, reduction and SwiGLU spelling.
template<ggml_type type, bool single_request = false>
__launch_bounds__(64) static __global__
    void mul_mat_vec_moe_batch_groups(const void* __restrict__ gate,
                                      const void* __restrict__ up,
                                      const block_q8_1* __restrict__ input,
                                      const int32_t* __restrict__ storage,
                                      float* __restrict__ output, int k,
                                      int rows, int experts_used,
                                      int input_stride) {
  constexpr int tokens = MMVQ_MAX_BATCH_SIZE;
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr auto dot = get_vec_dot_q_hip(type);
  // The low-bit IQ formats decode each weight fragment once per row and K
  // block, then reuse it across the group's tokens.
  constexpr bool iq_fragment =
      type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
      type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS ||
      type == GGML_TYPE_IQ3_S;
  const int count = storage[0];
  const int32_t* groups = storage + 1;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * 2;
  // Every block consumes a bounded slice of the compact device list.
  for (int anchor = blockIdx.y; anchor < count; anchor += gridDim.y) {
    const auto& group = reinterpret_cast<const MoeBatchGroup*>(groups)[anchor];
    const int expert = group.expert;
    if (expert < 0) {
      if (!single_request && expert == -2 && tid < 2 && row0 + tid < rows)
        output[group.anchor * rows + row0 + tid] = 0.0f;
      continue;
    }
    constexpr int columns = single_request ? 1 : tokens;
    int active = 0;
    int token = 0;
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      if (group.slots[t] != 0) {
        ++active;
        token = t;
      }
    }
    if (single_request ? active != 1 : active <= 1)
      continue;
    const void* weights = is_up ? up : gate;
    const int blocks_per_row = k / qk;
    uint32_t slots[columns];
#pragma unroll
    for (int t = 0; t < columns; ++t)
      slots[t] = group.slots[single_request ? token : t];
    float sum[columns][2] = {};
    for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
      const int kqs = vdr * (lane % (qi / vdr));
      if constexpr (iq_fragment && !single_request) {
        const IqMoeFragment<type> w0(
            weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
        const IqMoeFragment<type> w1(
            weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
            kqs);
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
          const auto* x =
              input + group.token[t] * input_stride + kb * (qk / QK8_1);
          sum[t][0] += w0.Dot(x, kqs);
          sum[t][1] += w1.Dot(x, kqs);
        }
      } else {
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
#pragma unroll
          for (int r = 0; r < 2; ++r)
            sum[t][r] += dot(
                weights,
                input + group.token[single_request ? token : t] * input_stride +
                    kb * (qk / QK8_1),
                (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
                kqs);
        }
      }
    }

    // Gate and up stay in separate waves to retain the scalar projection's
    // sum order, including the treatment of nonfinite quantization scales.
    __shared__ float values[columns][2][2];
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0)
        continue;
#pragma unroll
      for (int r = 0; r < 2; ++r)
        sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
      if (lane < 2)
        values[t][is_up][lane] = isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
    }
    __syncthreads();
    if (!is_up && lane < 2 && row0 + lane < rows) {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const float g = values[t][0][lane];
        const float u = values[t][1][lane];
        uint32_t bits = slots[t];
        while (bits) {
          const int slot = __ffs(static_cast<int>(bits)) - 1;
          output[(group.token[single_request ? token : t] * experts_used +
                  slot) *
                     rows +
                 row0 + lane] =
              (g * (1.0f / (1.0f + __expf(-g)))) * u;
          bits &= bits - 1;
        }
      }
    }
    // The next listed group rewrites values.
    __syncthreads();
  }
}

template<ggml_type type>
static void launch_moe_batch_groups(const void* gate, const void* up,
                                    const block_q8_1* input,
                                    const int32_t* groups, float* output,
                                    int k, int rows, int experts_used,
                                    int input_stride, hipStream_t stream) {
  // Bounded slices of the compact list, then the single-token groups, which
  // decode one token per block and never reuse a fragment.
  constexpr int kListRows = 32;
  const dim3 grid((rows + 1) / 2, kListRows);
  mul_mat_vec_moe_batch_groups<type><<<grid, 64, 0, stream>>>(
      gate, up, input, groups, output, k, rows, experts_used, input_stride);
  mul_mat_vec_moe_batch_groups<type, true><<<grid, 64, 0, stream>>>(
      gate, up, input, groups, output, k, rows, experts_used, input_stride);
}


template<ggml_type type, int tokens = 2>
static void launch_moe_grouped(const void* gate, const void* up,
                               const block_q8_1* input, const int32_t* groups,
                               float* output, int k, int rows, int n_tokens,
                               int experts_used, int input_stride,
                               hipStream_t stream) {
  if (n_tokens == tokens) {
    // Q4_K splits groups across two launches from three tokens on, so most
    // of a block row per slot would only read a group header and exit. Block
    // rows walk each launch's anchor list instead: forty, since each walks its
    // groups in turn (with two, ~20 each; 8-row verification gate/up 468 ->
    // 443 us). Two tokens keep one block row per slot.
    constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
    constexpr int kListRows = 40;
    const int anchors = tokens * experts_used;
    const int32_t* lists = split ? groups + anchors * (tokens + 1) : nullptr;
    const dim3 grid((rows + 1) / 2,
                    split ? std::min(kListRows, anchors) : anchors);
    mul_mat_vec_moe_grouped<type, tokens><<<grid, 64, 0, stream>>>(
        gate, up, input, groups, lists, output, k, rows, experts_used,
        input_stride);
    if constexpr (split) {
      mul_mat_vec_moe_grouped<type, tokens, true><<<grid, 64, 0, stream>>>(
          gate, up, input, groups, lists + anchors + 1, output, k, rows,
          experts_used, input_stride);
    }
  } else if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
    launch_moe_grouped<type, tokens + 1>(gate, up, input, groups, output, k,
                                         rows, n_tokens, experts_used,
                                         input_stride, stream);
  } else {
    GGML_ABORT("invalid gated vector batch width");
  }
}

template <int tokens>
static void launch_q8(const void* weights, const void* gate, const block_q8_1* input,
                      float* output, int k, int rows, int input_stride, hipStream_t stream) {
    if (gate && tokens > 1) {
        mul_mat_vec_q8<tokens, true, 1, false, true><<<rows, 32, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else if (gate) {
        mul_mat_vec_q8<tokens, true><<<rows, 32, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else if (tokens == 1 && rows <= 64 && k % (32 * 8 * 20) == 0) {
        // Few rows cannot hide a lane's load latency behind other waves.
        mul_mat_vec_q8_ahead<20><<<rows, 32, 0, stream>>>(weights, input,
                                                          output, k);
    } else if (tokens == 1 && k % (32 * 8 * 5) == 0) {
        // One decode row: five (K 2560) or four (K 6144) of a lane's
        // iterations in flight. The plain loop leaves these row counts
        // waiting on single loads, also from the MALL prefetch.
        mul_mat_vec_q8_ahead<5><<<rows, 32, 0, stream>>>(weights, input,
                                                         output, k);
    } else if (tokens == 1 && k % (32 * 8 * 4) == 0) {
        mul_mat_vec_q8_ahead<4><<<rows, 32, 0, stream>>>(weights, input,
                                                         output, k);
    } else if (tokens > 1) {
        mul_mat_vec_q8<tokens, false, 1, false, true><<<rows, 32, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    } else {
        mul_mat_vec_q8<tokens, false><<<rows, 32, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    }
}

template<int waves, bool has_gate = false>
static void launch_q8_batch(const void* weights, const void* gate,
                            const block_q8_1* input, float* output, int k,
                            int rows, int tokens, int input_stride,
                            hipStream_t stream) {
  if (tokens % 8 != 0) {
    mul_mat_vec_q8<8, has_gate, waves, true>
        <<<rows, 32 * waves, 0, stream>>>(weights, gate, input, output, k, rows,
                                          input_stride, tokens);
  } else {
    mul_mat_vec_q8<8, has_gate, waves><<<rows, 32 * waves, 0, stream>>>(
        weights, gate, input, output, k, rows, input_stride, tokens);
  }
}

template<int token_tiles>
static void launch_q8_matrix(const void* weights, const block_q8_1* input,
                             float* output, int k, int rows, int tokens,
                             int input_stride, hipStream_t stream) {
  if (tokens > 16 * token_tiles)
    mul_mat_q8_decode_batch<token_tiles, false, false, true>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
  else if (tokens == 16 * token_tiles)
    mul_mat_q8_decode_batch<token_tiles, false>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
  else
    mul_mat_q8_decode_batch<token_tiles, true>
        <<<(rows + 15) / 16, 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
}

int prepare_q8_decode() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(
             &attributes,
             reinterpret_cast<const void*>(mul_mat_vec_q8<1, false>)) ==
                 hipSuccess
             ? 0
             : -2;
}

// Q4_K dense projection (the MTP draft head) of 1..8 rows: each wave reads a
// weight row once and keeps the routed-expert Q4MoeFragment dot, its
// accumulation (Accumulate) and the 32-lane reduction per input, so a row's
// logits do not depend on the batch width.
template<int ncols_dst>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q4k_dense(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output,
                               const uint32_t ncols_x, const uint32_t nrows_x,
                               const uint32_t stride_col_y) {
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK_K;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    const Q4MoeFragment w(weights, row_offset + kbx, kqs);
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j)
      sum[j] = w.Accumulate(sum[j], input + j * stride_col_y + kby, kqs);
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if (lane == 0)
      output[j * nrows_x + row] = sum[j];
  }
}

template<int tokens>
static void launch_q4k(const void* weights, const block_q8_1* input,
                       float* output, int k, int rows, int input_stride,
                       hipStream_t stream) {
  mul_mat_vec_q4k_dense<tokens><<<rows, 32, 0, stream>>>(
      weights, input, output, k, rows, input_stride);
}

void mul_mat_vec_q4k_dense_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 && tokens <= 8);
  switch (tokens) {
    case 1:
      launch_q4k<1>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 2:
      launch_q4k<2>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 3:
      launch_q4k<3>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 4:
      launch_q4k<4>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 5:
      launch_q4k<5>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 6:
      launch_q4k<6>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 7:
      launch_q4k<7>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 8:
      launch_q4k<8>(weights, input, output, k, rows, input_stride, stream);
      break;
  }
}

// Q6_K dense projection (an output head kept in its GGUF format) of 1..8
// rows: upstream's vec_dot_q6_K_q8_1 per lane and one 32-lane reduction per
// input, so a row's logits do not depend on the batch width. A wave takes
// `wave_rows` adjacent weight rows and loads each input once for all of
// them: past one input the head is bound by input loads, not by weights.
template<int ncols_dst, int wave_rows>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q6k_dense(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output,
                               const uint32_t ncols_x, const uint32_t nrows_x,
                               const uint32_t stride_col_y) {
  constexpr int qi = QI6_K;
  constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row0 = blockIdx.x * wave_rows;
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[wave_rows][ncols_dst] = {};
  // vec_dot_q6_K_q8_1 with the weight decode hoisted out of the input loop:
  // each input keeps its products, sum order and final scale.
  const int iqs = kqs;
  const int bq8_offset =
      2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset =
      (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
    const int kby = kbx * (QK_K / QK8_1);
    int vi[wave_rows][QR6_K];
    int sc[wave_rows][QR6_K];
    float d[wave_rows];
#pragma unroll
    for (int r = 0; r < wave_rows; ++r) {
      // Rows past the end decode the last row; their sums are not stored.
      const int row = min(row0 + r, static_cast<int>(nrows_x) - 1);
      const block_q6_K* bq6_K = static_cast<const block_q6_K*>(weights) +
                                row * blocks_per_row + kbx;
      const int vl = get_int_b2(bq6_K->ql, iqs);
      const int vh =
          get_int_b2(bq6_K->qh,
                     (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >>
          vh_shift;
      d[r] = bq6_K->d;
#pragma unroll
      for (int i = 0; i < QR6_K; ++i) {
        sc[r][i] = bq6_K->scales[scale_offset + 4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        vi[r][i] = __vsubss4((vil | vih), 0x20202020);
      }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      const block_q8_1* bq8_1 = input + j * stride_col_y + kby;
      int u[QR6_K];
      float d8[QR6_K];
#pragma unroll
      for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
      }
#pragma unroll
      for (int r = 0; r < wave_rows; ++r) {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
          sumf += d8[i] * (ggml_hip_dp4a(vi[r][i], u[i], 0) * sc[r][i]);
        }
        sum[r][j] += d[r] * sumf;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < wave_rows; ++r) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      sum[r][j] = warp_reduce_sum<32>(sum[r][j]);
      if (lane == 0 && row0 + r < static_cast<int>(nrows_x))
        output[j * nrows_x + row0 + r] = sum[r][j];
    }
  }
}

template<int tokens, int wave_rows>
static void launch_q6k_rows(const void* weights, const block_q8_1* input,
                            float* output, int k, int rows, int input_stride,
                            hipStream_t stream) {
  mul_mat_vec_q6k_dense<tokens, wave_rows>
      <<<(rows + wave_rows - 1) / wave_rows, 32, 0, stream>>>(
          weights, input, output, k, rows, input_stride);
}

template<int tokens>
static void launch_q6k(const void* weights, const block_q8_1* input,
                       float* output, int k, int rows, int input_stride,
                       hipStream_t stream) {
  // Two rows per wave from two inputs on: C4/C8 verification steps of 3-6
  // rows per session ran 2-5% faster in the cost audit; four or eight rows
  // per wave gained less.
  if constexpr (tokens == 1)
    launch_q6k_rows<1, 1>(weights, input, output, k, rows, input_stride, stream);
  else
    launch_q6k_rows<tokens, 2>(weights, input, output, k, rows, input_stride,
                               stream);
}

void mul_mat_vec_q6k_dense_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 && tokens <= 8);
  switch (tokens) {
    case 1: launch_q6k<1>(weights, input, output, k, rows, input_stride, stream); break;
    case 2: launch_q6k<2>(weights, input, output, k, rows, input_stride, stream); break;
    case 3: launch_q6k<3>(weights, input, output, k, rows, input_stride, stream); break;
    case 4: launch_q6k<4>(weights, input, output, k, rows, input_stride, stream); break;
    case 5: launch_q6k<5>(weights, input, output, k, rows, input_stride, stream); break;
    case 6: launch_q6k<6>(weights, input, output, k, rows, input_stride, stream); break;
    case 7: launch_q6k<7>(weights, input, output, k, rows, input_stride, stream); break;
    default: launch_q6k<8>(weights, input, output, k, rows, input_stride, stream); break;
  }
}

// The ordered unsigned image of a float: larger floats map to larger words,
// and 0 lies below every finite value.
static __device__ __forceinline__ uint32_t sketch_order(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

static __device__ __forceinline__ float sketch_unorder(uint32_t word) {
  return __uint_as_float((word & 0x80000000u) != 0 ? word & 0x7FFFFFFFu
                                                   : ~word);
}

constexpr int kSketchGroups = 3;  // 32-weight groups per lane, K <= 3072
constexpr int kSketchRowsPerWave = 4;
constexpr int kSketchWaves = 8;

// Approximate logits of one row from the two-bit sketch (SketchQ4K): each
// lane holds its groups' Q8_1 inputs, and the block's largest logit goes to
// *max_word as sketch_order bits.
__launch_bounds__(32 * kSketchWaves) static __global__ void mul_mat_vec_sketch2(
    const uint2* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_word, int groups,
    int rows) {
  __shared__ float block_max[kSketchWaves];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  int xq[kSketchGroups][8];
  float xd[kSketchGroups], xs[kSketchGroups];
#pragma unroll
  for (int g = 0; g < kSketchGroups; ++g) {
    const int gi = lane + 32 * g;
    const block_q8_1& x = input[gi < groups ? gi : 0];
    __builtin_memcpy(xq[g], x.qs, sizeof(xq[g]));
    xd[g] = __low2float(x.ds);
    xs[g] = __high2float(x.ds);
  }
  float best = -INFINITY;
  const int row0 = (blockIdx.x * kSketchWaves + wave) * kSketchRowsPerWave;
#pragma unroll
  for (int r = 0; r < kSketchRowsPerWave; ++r) {
    const int row = row0 + r;
    if (row >= rows)
      break;
    float acc = 0.0f;
    const float row_scale = row_scales[row];
#pragma unroll
    for (int g = 0; g < kSketchGroups; ++g) {
      const int gi = lane + 32 * g;
      if (gi < groups) {
        const uint2 c = codes[static_cast<size_t>(row) * groups + gi];
        const float dw =
            row_scale *
            exp2f(-0.0625f *
                  static_cast<float>(
                      scales[static_cast<size_t>(row) * groups + gi]));
        int isum = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          isum = __builtin_amdgcn_sudot4(false, (c.x >> (2 * s)) & 0x03030303,
                                         true, xq[g][s], isum, false);
          isum = __builtin_amdgcn_sudot4(false, (c.y >> (2 * s)) & 0x03030303,
                                         true, xq[g][4 + s], isum, false);
        }
        acc += dw * (xd[g] * static_cast<float>(isum) - 1.5f * xs[g]);
      }
    }
    acc = warp_reduce_sum<32>(acc);
    if (lane == 0)
      output[row] = acc;
    best = fmaxf(best, acc);
  }
  if (lane == 0)
    block_max[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = block_max[0];
    for (int w = 1; w < kSketchWaves; ++w)
      m = fmaxf(m, block_max[w]);
    if (m > -INFINITY)
      atomicMax(max_word, sketch_order(m));
  }
}

// mul_mat_vec_q4k_dense<1> again for the rows whose sketch logit lies within
// `margin` of the largest: one wave per 32 rows, each candidate row with
// that kernel's loop and reduction. The last block clears the counters.
__launch_bounds__(32, 1) static __global__ void mul_mat_vec_q4k_rescore(
    const void* __restrict__ weights, const block_q8_1* __restrict__ input,
    float* __restrict__ output, uint32_t* __restrict__ max_word,
    uint32_t* __restrict__ exited, const uint32_t ncols_x,
    const uint32_t nrows_x, const float margin) {
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const float threshold =
      sketch_unorder(__hip_atomic_load(max_word, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT)) -
      margin;
  const int base = blockIdx.x * 32;
  const bool candidate = base + lane < static_cast<int>(nrows_x) &&
                         output[base + lane] >= threshold;
  uint32_t pending = static_cast<uint32_t>(__ballot(candidate));
  const int blocks_per_row = ncols_x / QK_K;
  const int kqs = vdr * (lane % (qi / vdr));
  while (pending != 0) {
    const int row = base + __builtin_ctz(pending);
    pending &= pending - 1;
    const int row_offset = row * blocks_per_row;
    float sum = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
         kbx += blocks_per_iter) {
      const int kby = kbx * (QK_K / QK8_1);
      const Q4MoeFragment w(weights, row_offset + kbx, kqs);
      sum = w.Accumulate(sum, input + kby, kqs);
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == 0)
      output[row] = sum;
  }
  if (lane == 0 &&
      __hip_atomic_fetch_add(exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    __hip_atomic_store(max_word, 0u, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(exited, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

void mul_mat_vec_q4k_sketch_dispatch(const void* codes, const void* scales,
                                     const float* row_scales,
                                     const void* weights,
                                     const block_q8_1* input, float* output,
                                     uint32_t* counters, int k, int rows,
                                     float margin, hipStream_t stream) {
  const int groups = k / 32;
  GGML_ASSERT(k % QK_K == 0 && groups <= 32 * kSketchGroups);
  constexpr int rows_per_block = kSketchRowsPerWave * kSketchWaves;
  mul_mat_vec_sketch2<<<(rows + rows_per_block - 1) / rows_per_block,
                        32 * kSketchWaves, 0, stream>>>(
      static_cast<const uint2*>(codes), static_cast<const uint8_t*>(scales),
      row_scales, input, output, counters, groups, rows);
  mul_mat_vec_q4k_rescore<<<(rows + 31) / 32, 32, 0, stream>>>(
      weights, input, output, counters, counters + 1, k, rows, margin);
}

void mul_mat_vec_q8_dispatch(const void* weights, const void* gate,
                             const block_q8_1* input, float* output, int k,
                             int rows, int tokens, int input_stride,
                             hipStream_t stream) {
  // Every ungated projection of at least 256 rows (k is a multiple of QK8_0)
  // keeps the eight-row vector arithmetic in the integer matrix tiles.
  const bool matrix_shape = rows >= 256 && k % QK8_0 == 0;
  if (!gate && matrix_shape && tokens > 48 && tokens % 32 == 0) {
    // Independent 32-row tiles retain the cache-invariant arithmetic.
    // Put the tile loop in the grid instead of launching once per tile.
    mul_mat_q8_decode_batch<2, false, true>
        <<<dim3((rows + 15) / 16, tokens / 32), 256, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, 32);
    return;
  }
  if (!gate && matrix_shape && tokens >= 9 && tokens <= 48) {
    // 17-24 and 33-40 inputs: full tiles and a packed one
    if (tokens <= 24)
      launch_q8_matrix<1>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    else if (tokens <= 40)
      launch_q8_matrix<2>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    else
      launch_q8_matrix<3>(weights, input, output, k, rows, tokens, input_stride,
                           stream);
    return;
  }
  GGML_ASSERT(k % QK8_0 == 0 && rows > 0);
  if (tokens > 8) {
    GGML_ASSERT(tokens <= 32);
    // Each wave retains the eight-row arithmetic. Adjacent waves work
    // on the same weight row, reusing cache lines across requests.
    if (gate) {
      if (tokens <= 16) {
        launch_q8_batch<2, true>(weights, gate, input, output, k, rows, tokens,
                                 input_stride, stream);
      } else if (tokens <= 24) {
        launch_q8_batch<3, true>(weights, gate, input, output, k, rows, tokens,
                                 input_stride, stream);
      } else {
        launch_q8_batch<4, true>(weights, gate, input, output, k, rows, tokens,
                                 input_stride, stream);
      }
    } else {
      if (tokens <= 16) {
        launch_q8_batch<2, false>(weights, nullptr, input, output, k, rows,
                                  tokens, input_stride, stream);
      } else if (tokens <= 24) {
        launch_q8_batch<3, false>(weights, nullptr, input, output, k, rows,
                                  tokens, input_stride, stream);
      } else {
        launch_q8_batch<4, false>(weights, nullptr, input, output, k, rows,
                                  tokens, input_stride, stream);
      }
    }
    return;
  }
  switch (tokens) {
    case 1:
      launch_q8<1>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 2:
      launch_q8<2>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 3:
      launch_q8<3>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 4:
      launch_q8<4>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 5:
      launch_q8<5>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 6:
      launch_q8<6>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 7:
      launch_q8<7>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    case 8:
      launch_q8<8>(weights, gate, input, output, k, rows, input_stride, stream);
      break;
    default:
      GGML_ABORT("invalid vector batch width");
  }
}

template<ggml_type type, int rows_per_wave = 2, int row_tile_blocks = 0>
static void launch_moe(const void* weights, const block_q8_1* input,
                       const int32_t* ids, float* output, int k, int rows,
                       int tokens, int experts_used, int input_stride,
                       hipStream_t stream,
                       const int32_t* dst_slots = nullptr) {
  GGML_ASSERT(k % ggml_blck_size(type) == 0 && rows > 0);
  GGML_ASSERT(tokens > 0);
  const int block_tokens = std::min(tokens, mmvq_moe_max_batch(type));
  const int row_stride = k / ggml_blck_size(type);
  const int row_blocks = (rows + rows_per_wave - 1) / rows_per_wave;
  const int token_blocks = (tokens + block_tokens - 1) / block_tokens;
  const dim3 grid = row_tile_blocks == 0
                        ? dim3(row_blocks, experts_used, token_blocks)
                        : dim3(row_tile_blocks * token_blocks, experts_used,
                               (row_blocks + row_tile_blocks - 1) /
                                   row_tile_blocks);
  mul_mat_vec_q_moe<type, rows_per_wave, false, row_tile_blocks>
      <<<grid, dim3(32, block_tokens), 0, stream>>>(
          weights, input, ids, output, k, rows, row_stride, input_stride,
          rows * experts_used, rows * row_stride, rows, tokens, experts_used,
          nullptr, dst_slots);
}

void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream,
                             const int32_t* dst_slots) {
    // dst_slots (expert-ordered slot rows) is only used by the down view.
    // The down views of Flash-Next (K 640) and Qwen4-35B-A3B (K 512).
    const bool down_view = (k == 640 || k == 512) && experts_used == 1 &&
                           tokens > 1;
    GGML_ASSERT(!dst_slots ||
                (down_view &&
                 (type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 ||
                  type == GGML_TYPE_Q5_K)));
    switch (type) {
        case GGML_TYPE_Q5_0:
            launch_moe<GGML_TYPE_Q5_0>(weights, input, ids, output, k, rows,
                                       tokens, experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
          // Down projection slots have independent inputs. Wider row tiles
          // reuse each short input without changing its dot-product sum.
          if (down_view) {
            if (tokens > 20) {
              launch_moe<GGML_TYPE_Q5_1, 8>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream, dst_slots);
            } else {
              launch_moe<GGML_TYPE_Q5_1, 4>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream, dst_slots);
            }
            break;
          }
            launch_moe<GGML_TYPE_Q5_1>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
          // Down projection slots have independent inputs. Four rows reuse
          // each short input across more weights without changing its sum.
          if (down_view) {
            launch_moe<GGML_TYPE_Q8_0, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream, dst_slots);
            break;
          }
            launch_moe<GGML_TYPE_Q8_0>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_moe<GGML_TYPE_Q4_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
          if (down_view) {
            launch_moe<GGML_TYPE_Q5_K, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream, dst_slots);
            break;
          }
            launch_moe<GGML_TYPE_Q5_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_moe<GGML_TYPE_Q6_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
          // Down projection slots have independent inputs. Four rows reuse
          // each short input across more weights without changing its sum.
          if (k == 640 && experts_used == 1 && tokens > 1) {
            launch_moe<GGML_TYPE_Q2_0, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream, dst_slots);
            break;          }
            launch_moe<GGML_TYPE_Q2_0>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            launch_moe<GGML_TYPE_IQ2_XXS>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            launch_moe<GGML_TYPE_IQ2_XS>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            launch_moe<GGML_TYPE_IQ2_S>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            launch_moe<GGML_TYPE_IQ3_XXS>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            launch_moe<GGML_TYPE_IQ3_S>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
          // Sweep a bounded row slice across the slot groups before advancing
          // rows, so repeated experts reuse weights without sorting the slots.
          if (k == 640 && experts_used == 1 && tokens > 80) {
            launch_moe<GGML_TYPE_IQ4_NL, 2, 256>(
                weights, input, ids, output, k, rows, tokens, experts_used,
                input_stride, stream);
            break;          }
            launch_moe<GGML_TYPE_IQ4_NL>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            launch_moe<GGML_TYPE_IQ4_XS>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        default: GGML_ABORT("unsupported vector weight format");
    }
}

// A wider single-expert dense batch keeps the eight-row waves: the full
// groups ride blockIdx.y of one launch, and the ragged tail keeps the narrower
// specializations (one row takes the routed entry's one-token waves).
template<ggml_type type>
static void launch_dense_multi_grouped(const void* weights,
                                       const block_q8_1* input,
                                       const int32_t* ids, float* output,
                                       int k, int rows, int tokens,
                                       int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % ggml_blck_size(type) == 0 && rows > 0 &&
              tokens > MMVQ_MAX_BATCH_SIZE);
  // Q5_K/Q6_K reuse each weight block across sixteen tokens with the scalar
  // lane partials; the ragged remainder keeps the eight-row groups.
  if constexpr (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
    const int wide = tokens / 16;
    if (wide > 0) {
      launch_dense_wmma<type>(weights, input, ids, output, k, rows, wide,
                              input_stride, stream);
      const int done = wide * 16;
      input += size_t(done) * input_stride;
      output += size_t(done) * rows;
      tokens -= done;
      if (tokens == 0)
        return;
    }
  }
  const int groups = tokens / MMVQ_MAX_BATCH_SIZE;
  const int tail = tokens - groups * MMVQ_MAX_BATCH_SIZE;
  if (groups > 0)
    mul_mat_vec_q_dense_multi<type, MMVQ_MAX_BATCH_SIZE>
        <<<dim3((rows + 1) / 2, groups), 32, 0, stream>>>(
            weights, input, ids, output, k, rows, k / ggml_blck_size(type),
            input_stride, rows);
  if (tail == 0)
    return;
  const block_q8_1* tail_input =
      input + size_t(groups) * MMVQ_MAX_BATCH_SIZE * input_stride;
  float* tail_output = output + size_t(groups) * MMVQ_MAX_BATCH_SIZE * rows;
  if (tail == 1) {
    mul_mat_vec_moe_dispatch(weights, type, tail_input, ids, tail_output, k,
                             rows, 1, 1, input_stride, stream);
    return;
  }
  launch_dense_multi<type>(weights, tail_input, ids, tail_output, k, rows,
                           tail, input_stride, stream);
}

// The dense projection of a decode or verification batch: every token is
// routed to the single expert, so the multi-token waves above apply. The
// caller guarantees n_experts == n_expert_used == 1.
void mul_mat_vec_dense_multi(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids,
                             float* output, int k, int rows, int tokens,
                             int input_stride, hipStream_t stream) {
#define LAUNCH_DENSE_MULTI(vendored_type)                                   \
  do {                                                                      \
    if (tokens > MMVQ_MAX_BATCH_SIZE)                                       \
      launch_dense_multi_grouped<vendored_type>(                             \
          weights, input, ids, output, k, rows, tokens, input_stride,       \
          stream);                                                          \
    else                                                                    \
      launch_dense_multi<vendored_type>(weights, input, ids, output, k,     \
                                        rows, tokens, input_stride, stream); \
  } while (0)
  switch (type) {
    case GGML_TYPE_Q4_K:
      LAUNCH_DENSE_MULTI(GGML_TYPE_Q4_K);
      return;
    case GGML_TYPE_Q5_K:
      LAUNCH_DENSE_MULTI(GGML_TYPE_Q5_K);
      return;
    case GGML_TYPE_Q6_K:
      LAUNCH_DENSE_MULTI(GGML_TYPE_Q6_K);
      return;
    case GGML_TYPE_Q8_0:
      LAUNCH_DENSE_MULTI(GGML_TYPE_Q8_0);
      return;
    case GGML_TYPE_Q2_0:
      LAUNCH_DENSE_MULTI(GGML_TYPE_Q2_0);
      return;
    case GGML_TYPE_IQ2_XXS:
      LAUNCH_DENSE_MULTI(GGML_TYPE_IQ2_XXS);
      return;
    case GGML_TYPE_IQ2_XS:
      LAUNCH_DENSE_MULTI(GGML_TYPE_IQ2_XS);
      return;
    case GGML_TYPE_IQ2_S:
      LAUNCH_DENSE_MULTI(GGML_TYPE_IQ2_S);
      return;
    case GGML_TYPE_IQ3_XXS:
      LAUNCH_DENSE_MULTI(GGML_TYPE_IQ3_XXS);
      return;
    case GGML_TYPE_IQ3_S:
      LAUNCH_DENSE_MULTI(GGML_TYPE_IQ3_S);
      return;
    case GGML_TYPE_IQ4_NL:
      LAUNCH_DENSE_MULTI(GGML_TYPE_IQ4_NL);
      return;
    case GGML_TYPE_IQ4_XS:
      LAUNCH_DENSE_MULTI(GGML_TYPE_IQ4_XS);
      return;
    default:
      GGML_ABORT("unsupported dense vector weight format");
  }
#undef LAUNCH_DENSE_MULTI
}

template <ggml_type type>
static void launch_moe_gated(const void* gate, const void* up,
                             const block_q8_1* input, const int32_t* ids,
                             int32_t* groups, float* output, int k, int rows,
                             int tokens, int experts_used, int input_stride,
                             hipStream_t stream) {
  if (tokens > 1) {
    GGML_ASSERT(groups && experts_used <= 32);
    const int anchors = tokens * experts_used;
    GGML_ASSERT(anchors <= kMoeGroupAnchors);
    group_moe_slots<<<1, (anchors + 31) / 32 * 32, 0, stream>>>(
        ids, groups, tokens, experts_used,
        type == GGML_TYPE_Q4_K && tokens >= 3);
    launch_moe_grouped<type>(gate, up, input, groups, output, k, rows, tokens,
                             experts_used, input_stride, stream);
    return;
  }
  const int row_stride = k / ggml_blck_size(type);
  const dim3 grid((rows + 1) / 2, experts_used);
  const dim3 block(32, 2);
  mul_mat_vec_q_moe<type, 2, true><<<grid, block, 0, stream>>>(
      gate, input, ids, output, k, rows, row_stride, input_stride,
      rows * experts_used, rows * row_stride, rows, 1, experts_used, up);
}

void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream) {
  GGML_ASSERT(tokens > 0 && tokens <= MMVQ_MAX_ROUTED_BATCH);
  if (tokens > MMVQ_MAX_BATCH_SIZE) {
    GGML_ASSERT(groups && experts_used <= 32);
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
      group_moe_batch_split<<<(tokens * experts_used + 127) / 128, 128, 0,
                              stream>>>(ids, groups, tokens, experts_used);
      mul_mat_vec_moe_batch_wave32_split(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream,
                                         type == GGML_TYPE_Q5_K);
      return;
    }
    group_moe_batch<<<(tokens * experts_used + 127) / 128, 128, 0, stream>>>(
        ids, groups, tokens, experts_used);
    switch (type) {
      case GGML_TYPE_IQ2_XXS:
        launch_moe_batch_groups<GGML_TYPE_IQ2_XXS>(
            gate, up, input, groups, output, k, rows, experts_used,
            input_stride, stream);
        return;
      case GGML_TYPE_IQ2_XS:
        launch_moe_batch_groups<GGML_TYPE_IQ2_XS>(
            gate, up, input, groups, output, k, rows, experts_used,
            input_stride, stream);
        return;
      case GGML_TYPE_IQ2_S:
        launch_moe_batch_groups<GGML_TYPE_IQ2_S>(
            gate, up, input, groups, output, k, rows, experts_used,
            input_stride, stream);
        return;
      case GGML_TYPE_IQ3_XXS:
        launch_moe_batch_groups<GGML_TYPE_IQ3_XXS>(
            gate, up, input, groups, output, k, rows, experts_used,
            input_stride, stream);
        return;
      case GGML_TYPE_IQ3_S:
        launch_moe_batch_groups<GGML_TYPE_IQ3_S>(
            gate, up, input, groups, output, k, rows, experts_used,
            input_stride, stream);
        return;
      case GGML_TYPE_IQ4_XS:
        launch_moe_batch_groups<GGML_TYPE_IQ4_XS>(
            gate, up, input, groups, output, k, rows, experts_used,
            input_stride, stream);
        return;
      default:
        GGML_ABORT("unsupported grouped gated weight format");
    }
  }
  switch (type) {
    case GGML_TYPE_Q4_K:
      launch_moe_gated<GGML_TYPE_Q4_K>(gate, up, input, ids, groups, output, k,
                                       rows, tokens, experts_used, input_stride,
                                       stream);
      break;
    case GGML_TYPE_Q5_K:
      launch_moe_gated<GGML_TYPE_Q5_K>(gate, up, input, ids, groups, output, k,
                                       rows, tokens, experts_used, input_stride,
                                       stream);
      break;
    case GGML_TYPE_Q6_K:
      launch_moe_gated<GGML_TYPE_Q6_K>(gate, up, input, ids, groups, output, k,
                                       rows, tokens, experts_used, input_stride,
                                       stream);
      break;
    case GGML_TYPE_Q8_0:
      launch_moe_gated<GGML_TYPE_Q8_0>(gate, up, input, ids, groups, output, k,
                                       rows, tokens, experts_used, input_stride,
                                       stream);
      break;
    case GGML_TYPE_Q2_0:
      launch_moe_gated<GGML_TYPE_Q2_0>(gate, up, input, ids, groups, output, k,
                                       rows, tokens, experts_used, input_stride,
                                       stream);
      break;
    case GGML_TYPE_IQ2_XXS:
      launch_moe_gated<GGML_TYPE_IQ2_XXS>(gate, up, input, ids, groups, output,
                                          k, rows, tokens, experts_used,
                                          input_stride, stream);
      break;
    case GGML_TYPE_IQ2_XS:
      launch_moe_gated<GGML_TYPE_IQ2_XS>(gate, up, input, ids, groups, output,
                                         k, rows, tokens, experts_used,
                                         input_stride, stream);
      break;
    case GGML_TYPE_IQ2_S:
      launch_moe_gated<GGML_TYPE_IQ2_S>(gate, up, input, ids, groups, output, k,
                                        rows, tokens, experts_used, input_stride,
                                        stream);
      break;
    case GGML_TYPE_IQ3_XXS:
      launch_moe_gated<GGML_TYPE_IQ3_XXS>(gate, up, input, ids, groups, output,
                                          k, rows, tokens, experts_used,
                                          input_stride, stream);
      break;
    case GGML_TYPE_IQ3_S:
      launch_moe_gated<GGML_TYPE_IQ3_S>(gate, up, input, ids, groups, output, k,
                                        rows, tokens, experts_used, input_stride,
                                        stream);
      break;
    case GGML_TYPE_IQ4_NL:
      launch_moe_gated<GGML_TYPE_IQ4_NL>(gate, up, input, ids, groups, output,
                                         k, rows, tokens, experts_used,
                                         input_stride, stream);
      break;
    case GGML_TYPE_IQ4_XS:
      launch_moe_gated<GGML_TYPE_IQ4_XS>(gate, up, input, ids, groups, output,
                                         k, rows, tokens, experts_used,
                                         input_stride, stream);
      break;
    default:
      GGML_ABORT("unsupported gated vector weight format");
  }
}

}  // namespace qwen4exp_mmq
