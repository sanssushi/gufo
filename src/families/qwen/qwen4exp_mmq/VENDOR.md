# Quantized HIP kernels

Adapted from `ggml-org/llama.cpp` at
`5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (MIT; see `LICENSE`).
The upstream source directory is `ggml/src/ggml-cuda`; Gufo builds these
sources with HIP for AMD RDNA 3.5 APUs (`gfx1151` Strix Halo, `gfx1150`
Strix Point).

`qwen4exp_mmq.h` is the public adapter. It supplies dense, shexpert and head
projections for Q8_0, Q2_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS, and routed expert projections for the
scratch pool without the ggml graph runtime. Gufo owns scheduling and HIP graphs.

Local additions beyond the import (GSQ-RCO support) live beside their
upstream neighbors: `block_q2_0` plus `QK2_0`/`QI2_0`/`QR2_0` in
`ggml-common.h`, `load_tiles_q2_0` and the `mmq_type_traits` case in
`mmq.hpp`, `vec_dot_q2_0_q8_1` with `VDR_Q2_0_Q8_1_MMVQ`/`VDR_Q2_0_Q8_1_MMQ`
in `vecdotq.hpp`, and the `ggml_hip_type_traits` case in `common.hpp`. Q2_0
(`vec_dot_q6_K_q8_1_impl_mmvq`) converts each group of unsigned six-bit
codes to signed bytes with one packed add of `0x60606060` and an XOR of
`0x80808080`; the codes are in [0, 63], so the add cannot carry between
bytes. `IqMoeFragment` (one specialization per IQ2/IQ3
routed gate/up format) with its `IqMoeScale` asm pin in `vecdotq.hpp`
decodes each weight fragment once per row and K block for
`mul_mat_vec_moe_grouped`'s multi-token groups; the pin fixes the
scale-product association to the scalar routed path's. The shared MMQ
vec-dot accumulation is pinned
with `__fadd_rn`/`__fmaf_rn` (every typed vec-dot case in `mmq.hpp` from
~line 520, plus the `vecdotq.hpp` impls) so `-ffast-math` cannot reassociate
it; chunk-width exactness depends on this (`test(qwen38-flash-next): cover
chunk-width exactness` pins it). `mmq_args::mmq_x_request` and the host
requested-width selection (`mmq.hpp:4085`, `4324-4329`) let the caller pick
the column-tile width; `qwen4exp_mmq_set_routed_tile_cols` and `dense_tile_cols`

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
