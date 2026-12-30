# Quantized HIP kernels

Adapted from `ggml-org/llama.cpp` at
`5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (MIT; see `LICENSE`).
The upstream source directory is `ggml/src/ggml-cuda`; Gufo builds these
sources with HIP for AMD RDNA 3.5 APUs (`gfx1151` Strix Halo, `gfx1150`
Strix Point).

`qwen4exp_mmq.h` is the public adapter. It supplies dense, shexpert and head
projections for Q8_0, Q2_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS, and routed expert projections for the
same formats plus Q5_0 and Q5_1. Q5_0 is accepted only for down projections;
the fused SwiGLU gate/up vector path excludes Q5_0 and Q5_1.
`qwen4exp_ggml_stubs.*` supplies the minimal context and
scratch pool without the ggml graph runtime. Gufo owns scheduling and HIP graphs.
`mmvq.hip.cpp` dispatches Q5_0 through its existing Q5_0 vector-dot helper
and block geometry for routed down projections.

Local additions beyond the import (GSQ-RCO support) live beside their
upstream neighbors. Per-file vendored obligations:

- `ggml-common.h`: `block_q2_0` plus `QK2_0`/`QI2_0`/`QR2_0`. Q2_0 (GGUF
  type id 42) is absent from the pinned llama.cpp revision; current llama.cpp
  uses the same id and block layout. `QI2_0` counts vec-dot chunks, not packed
  int32s.
- `qwen4exp_ggml_stubs.h`: `GGML_TYPE_Q2_0 = 42`, its type size (18) and block
  size (64).
- `common.hpp`: the `ggml_hip_type_traits` specialization for Q2_0.
- `mmq.hpp`: `load_tiles_q2_0`, the Q2_0 `mmq_type_traits`/tile/DS-layout
  cases, the requested `mmq_args::mmq_x_request` column-width selection, and
  the `__fadd_rn`/`__fmaf_rn` pinning of shared MMQ vec-dot accumulation.
- `vecdotq.hpp`: `vec_dot_q2_0_q8_1` with
  `VDR_Q2_0_Q8_1_MMVQ`/`VDR_Q2_0_Q8_1_MMQ`, the Q6_K MMVQ vec-dot packed
  signed-byte decode (`add 0x60606060`, `xor 0x80808080`; codes are in
  [0, 63] so the add cannot carry), `IqMoeFragment` (one specialization per
  IQ2/IQ3 routed gate/up format) with its `IqMoeScale` asm pin, and the
  `__fadd_rn`/`__fmaf_rn` vec-dot pins.
- `mmid.hip.cpp`/`mmid.hpp`: `mm_ids_split_bounds_kernel` and
  `ggml_hip_launch_mm_ids_helper_split` (separate block-base region for
  formats that do not use the in-place prefix scan; Q8_0/Q4_K/Q5_K/Q5_1 keep
  the in-place scan).
- `mmvq.hip.cpp`/`mmvq.hpp`: GSQ format vec-dot routes, fused gated vector
  path and grouped multi-token gated batches (`IqMoeFragment` reuse), dense
  multi-token waves, Q5_K/Q6_K sixteen-token WMMA tiles, low-bit/Q2_0/IQ4_NL
  row-tile routes, progress hooks, `mmvq_moe_grouped_gated` and
  `mul_mat_vec_dense_multi`.
- `quantize.hip.cpp`/`quantize.hpp`: the upstream plain quantizer. The
  GSQ-only SwiGLU quantizer has moved to the Gufo-owned
  `quantize_silu.{hpp,hip.cpp}` (not a vendored edit); keep its arithmetic
  aligned with `SiluF`/`SwigluKernel` in `kernels.hip.cpp` when re-importing.
  The plain Q8_0 host adapter only dispatches the standalone quantizer.

The shared MMQ vec-dot accumulation pins with `__fadd_rn`/`__fmaf_rn` ensure
`-ffast-math` cannot reassociate it; chunk-width exactness depends on this
(`test(qwen38-flash-next): cover chunk-width exactness` pins it). The legacy
routed planner retains its setup cost of 16; the low-bit planner uses 32.
`qwen4exp_mmq_set_routed_tile_cols` and `dense_tile_cols` feed
`mmq_x_request`; the plain `quantize_mmq_q8_1` has no SwiGLU input or
branch.

The kernels use native HIP runtime, hipBLAS and HIP numeric types. The
upstream runtime aliases, NVIDIA capability dispatch and PTX branches have
been removed; retained matrix fragments use AMD WMMA/MFMA. Headers use the
`.hpp` suffix. Gufo owns scheduling and HIP graphs.

When importing an upstream fix, preserve the Gufo namespace, adapter and
HIP-only dispatch, update the pin, and run the operator tests of every model
that links this tier (`src/models/qwen38_flash_next/tests/` and
`src/models/qwen4_35b_a3b/tests/`) plus the AR/MTP session replay.
The routed GEMM test compares supported formats against a floating-point
reference and checks the paired adapter against two separate projections.
Build and validate through Nix as described in `AGENTS.md`.
