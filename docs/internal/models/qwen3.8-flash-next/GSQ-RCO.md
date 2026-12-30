# GSQ-RCO support in gufo — state of the solution

Branch: `feat/gsq-rco` (based on `main`).

This reference documents the fork's GSQ-RCO support: the quantization types,
the loader rules, the GPU paths, the exactness contracts those paths
preserve, how the result is verified, its measured performance, and the
files involved.

GSQ-RCO support is specific to this fork.

## Summary

gufo runs three Qwen3.8-Flash-Next targets: ISTA-DASLab GSQ-RCO IQ3_XXS
("iq3-xxs", 3.00 bits per weight), GSQ-RCO IQ3_S ("iq3-s", 3.50 bits per
weight) and unsloth UD-IQ4_XS ("iq4-xs"). All three support the same features as
unsloth UD-Q4_K_XL ("q4"): AR and MTP generation (with the shared Q8_0 MTP
sidecar), image input (BF16 mmproj sidecar), the chat template, graph capture,
batched sessions (up to 16 concurrent requests with MTP, host LoRA and
mixed stock/steered passes) and serving modes.

MTP token generation at a 32768-token context measures the multi-row
verification forward pass when prompt-lookup drafts bypass the neural draft
head. Depth-0 MTP speed depends on the draft acceptance trajectory.

On the implementation side, the IQ2/IQ3 prefill decoder builds each group of
signed bytes directly from the quantization grid words, using packed sign
masks. Mixed-type SSM layers fuse the four-tap convolution into their
standalone QKV projection; the gate keeps its own projection type. Same-type
attention QKV stacks run the head normalization, RoPE and KV stores in the
projection epilogue for the Q8_0 and K-quant/IQ formats; the executor
dispatches that fused pass on the quantized stack instead of a separate
projection and preparation pass. The packed projection derives its head
from the tile row without reading a head offset. Mixed-type attention
layers run the same epilogue separately for the query/gate, key and value
matrices, each in its own quantization type: the query/gate matrix carries
projection heads 0-47, and the key and value matrices carry heads 48-49 and
50-51. The GDN
output epilogue writes F16 rows with a padded pitch for the wide quantized
SSM output projection. The wide WMMA causal-attention kernel writes its
gated F16 result directly at a 32-half row pitch for the Q4_K, Q5_K and
Q6_K attention-output projections; the executor dispatches those
projections on the half rows instead of the F32 context and a separate
narrow pass. Shorter, other-format and last-tile calls use a separate F32
kernel specialization with a contiguous store and no output-pitch argument.
The shared-expert SwiGLU writes its F16 rows directly for the quantized dense
projections.
Decode dense projections share one Q8_1 activation row set across the
quantized formats that read it, including the producer-written
hyper-connection, attention-output gate and GDN epilogue rows. A wider
verification batch quantizes all rows once and runs the full eight-row dense
waves in one grouped launch from nine rows; a ragged tail keeps the narrower
specializations. Routed experts group the same batch by expert from nine
rows, so each gate/up weight fragment serves up to eight matching tokens;
the down projection then runs once over the batch's slot rows. The decode
combine writes the next mixer's norm Q8_1 rows only when that mixer's down
projection reads them; a BF16 or F32 down projection takes the plain
combine and no rows are written. The shared expert's gate/up pair fuses
both projections and SwiGLU into one gated vector launch when the two weights
share a format; Q6_K, Q2_0 and IQ4_NL keep their separate dense waves at the
widths where those are faster. Ordinary short-K F16/BF16 small projections
use a four-element lane partition with a multi-step preload, exact 16-bit
loads and a pinned FMA chain, while the long-K BF16 hyper-connection down
projection keeps its eight-element wide GEMV and accumulates both its
single-width and grouped kernels through one pinned FMA chain. The BF16
hyper-connection down projection at wide prefill uses a 128-row x 128-token
tile and reads F16 norm rows with a 32-half pad that the previous combine
writes directly; the fused up epilogue reads the same pitch. The
BF16 hyper-connection up projection at decode uses a 256-row x 16-token
tile; the wide fused mixer keeps its 128-row tile. BF16 PLE, K-quant/IQ
attention's BF16 indexer, and non-fused BF16 mixer-up projections take
the 128-row × 128-token tile at 512 or more tokens and the 64-row tile
below. Packed Q8_0 attention uses BF16 activation BLAS for its
matrix-width indexer projections outside the batched key path.
Routed Q2_0 down projections use four weight rows per wave for multi-row
decode and verification batches. The wide mixers omit their F32 mixed row in
layers whose consumers read only the producer-written F16 rows: the GSQ
attention, SSM, shared-expert and routed projections.

Prefill runs the DeltaNet recurrence in row-split blocks, with the gated
output norm fused into the epilogue. Passes of 2048 or more tokens split
the recurrence at whole 128-token tiles (`RecurrenceInParts`); each part
passes its history rows to the convolution with their row pitch
(`history_stride`), and a part boundary matches the unsplit pass. The
stacked SSM projection puts its Z rows on a second stream after the QKV
tiles; the epilogue waits for them before it reads them. A shared expert
with quantized weights also runs on a second stream beside the routed
experts at wide prefill; its gate/up projections read token rows that the
main stream narrowed, so the side stream never writes them. In decode, a
shared expert with quantized weights also overlaps when startup
calibration selects that layout.

The same calibration enables read-only weight prefetch into MALL for
decode passes of up to eight rows. A separate stream reads up to 12 MiB of
the SSM or dense attention output projection and up to 4 MiB of each
mixer down projection. Sparse attention skips the output-and-mixer
prefetch; the next layer's mixer down projection can still be prefetched
after the MoE, and the draft layer prefetches its draft head's sketch
when it has one. Prefill does not queue these reads, and each decode pass
joins the stream before the pass or its graph capture ends.
Models whose trunk projections carry C11/C12 copies and whose experts run
the one-launch Q8_0 route (Qwen4 UD-Q8_K_XL), and models whose trunk
projections and vector-route experts run as stored
(`ModelTraits::reads_stored_steps`; Flash-Next UD-Q4_K_XL), record a
captured decode step as a `StepPlan` (`step_reader.{hpp,cpp}`,
`kernels_step_reader.hip.cpp`): the step's `StepMark` counters and the
vector launches' `qwen4exp_mmq_progress` reports mark launch progress and a
side-stream reader loads its weights into the last-level cache ahead of the
launches. GSQ mixes do not meet `StepReaderCovers` and use the MALL prefetch
path.

Decode-sized target head passes can be screened: `ScreenPlan` gives each
row its top count, span, allowed-token mask and penalty bound, and the
planar head writes only its kept entries. `ReadScreenedRow` returns those
entries with the row's mask and threshold; `ReadAllowedRow` projects a
masked row through the planar head when a grammar needs it, and
`MaskBuilder` builds uncached grammar masks on a worker thread beside the
pass. A planar Q8_0 head screens through
`qwen4exp_mmq_q8_0p_screen_head_preq`; a planar Q6_K head screens through
`qwen4exp_mmq_q6_Kp_screen_head_preq`.
The Q6_K layout covers gfx1151 with 32-lane warps, 2048 columns, at least
256 rows in multiples of 8 and 128-byte alignment; other heads keep the
dense unscreened path. A BF16 GGUF output head keeps its stored rows for
target scoring (`HeadBF16`, `qwen4exp_mmq_bf16_head_sketch`/screen/rows),
with the Q8_0 copy reserved for drafters; Q6_K heads keep the planar
Q6_K path.

Eligible narrow decode passes fuse the router projection with expert
selection, the sparse indexer projections with key updates and pooling, and
the DeltaNet convolution with recurrence and output normalization. The fused
Q8_0 HC mixer can prefetch the next projection and consume the previous
layer's deferred MoE epilogue. BF16 mixers keep their own projection path.
Native decode can keep DeltaNet updates in a bounded chain and materialize
the recurrent state for prefill or snapshot consumers. Custom stages keep
the materialized state path.

The executor uses permanent narrow scratch and demand-mapped wide scratch for
lone prefill passes. Both sets reserve padded BF16 mixer norm rows when needed
and share the fixed zero expert IDs used by decode. Wide scratch is released
before decoding and when the runner becomes idle.
Custom attention, SSM and MoE stages receive the F32 mixer output even when
the default path can use F16 rows alone. Packed prompt prefill carries the
inject weight type through the stage seam. LoRA adapters use the shared
target-pass structures (`LoraBatch`/`LoraRun`, `AddLoraRows`/`AddLoraSlots`)
across adapter scales; a layer with mixer-input or adapter-output updates
keeps the separate projection or output path so the adapter update lands
around the fused GSQ kernels.

## Targets and artifacts

| Item | Description |
| --- | --- |
| iq3-xxs | [ISTA-DASLab GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), installed as `qfn-iq3-xxs` with the BF16 mmproj and shared Q8_0 MTP sidecars |
| iq3-s | [ISTA-DASLab GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), installed as `qfn-iq3-s` with the BF16 mmproj and shared Q8_0 MTP sidecars |
| iq4-xs | [unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (4 shards), installed as `qfn-iq4-xs` with the shared MTP and image sidecars |
| q4 control | unsloth UD-Q4_K_XL (4 shards): the speed and quality baseline |
| Reference implementation | GSQHalo.cpp (a llama.cpp fork): read-only reference for the formats and kernel ideas |

Install a target with `gufo model install qfn-iq3-xxs`,
`gufo model install qfn-iq3-s` or `gufo model install qfn-iq4-xs`.
Pass its ID to `--model`, or use the path of a separately downloaded GGUF.
The install output gives the sidecar paths for `--mtp-model` and `--mmproj`.

Facts that shape the implementation:

- Shard 2 of a GSQ mix contains a single tensor, the per-layer token-embedding
  (PLE) table (`per_layer_token_embd.weight`, IQ4_NL); shard discovery
  handles this unbalanced layout.
- Images and MTP use the shared BF16 and Q8_0 sidecars. These attach by
  identity keys, not by weight type, so they work with iq3-xxs, iq3-s and iq4-xs.
- UD-IQ4_XS has a metadata-only first shard; its experts mix IQ3_XXS,
  IQ2_S and IQ4_XS gate/up projections with Q5_0, Q2_0 and IQ4_NL down
  projections. Its token embedding is IQ4_XS and its output is Q6_K.
- The two GSQ mixes store these types per role:

| Role | Types |
| --- | --- |
| dense attention and SSM projections | IQ4_XS, IQ3_S, Q6_K, Q5_K, Q4_K |
| shared-expert projections | Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, IQ4_NL, Q2_0, Q8_0 |
| routed experts | Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| PLE key/value | BF16 |
| hyper-connection mixers (`hc_*`) | BF16 |
| `token_embd` | IQ3_S (iq3-xxs) or IQ4_XS (iq3-s) |
| `output` | Q5_K (iq3-xxs) or Q6_K (iq3-s) |
| `ple_conv1d` | F16 |
| router, `ffn_gate_inp_shexp` and GDN alpha/beta | BF16 |

- Only 4 of 12 attention layers in iq3-xxs and 5 of 12 in iq3-s, plus 9 of 36
  SSM layers in iq3-xxs and 12 of 36 in iq3-s, have all their projections in
  one quantization type. Attention and SSM stacking therefore merges only
  those groups (see "Stacked attention and SSM projections").

## Type layer (`src/core`)

- `gguf_reader.hpp` `GgmlType` includes `kIQ2_XS = 17`, `kIQ3_XXS = 18`,
  `kIQ2_S = 22` and `kQ2_0 = 42`. The numbers are GGUF type ids; all other
  ids keep their values (never renumber). Q2_0 uses the same id and
  `block_q2_0` layout as GSQHalo and current llama.cpp: an fp16 scale,
  16 code bytes and 64 weights per block. Keep it isolated in the quant layer.
- `quant/ggml_dequant.{hpp,cpp}` defines the block structs, row sizes, CPU
  dequantization and f32 dot products for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
  IQ3_S, IQ4_NL, IQ4_XS and Q2_0. Its grid and sign tables match GSQHalo's
  `ggml-common.h`. The CPU entry points (`quant::Dequantize`/`quant::Dot`,
  `cpu::DequantizeRow`) handle all of these types; unknown types abort
  instead of silently filling with zeroes.
- `DescribeQwenGemmFormat` lists these types and sets `block_elements`
  for the quantized-only group, so enabling a format directly cannot hit
  `kMisalignedQuantK` through a missing block size.
- `tests/runtime/quant/ggml_dequant_test.cpp` covers hand-built blocks, row-size
  rules and test vectors that distinguish correct decoding from plausible
  mistakes (IQ2_S high grid bits in `qh`, the two IQ3_XXS grid halves, sign
  indices beyond 0 and 1). With `GUFO_GSQ_MODEL` set, it also checks rows
  from the real shards against frozen per-type samples; the results are
  bit-exact against an independent port of GSQHalo's `ggml-quants.c`.

## Loader and upload checks

`src/families/qwen/qwen4exp_model/weights.cpp`:

- Tensor dimensions read from GGUF drop trailing singleton axes while
  keeping at least rank 2.
- `FormatOf` maps each type to its block geometry (elements and bytes):
  Q5_0 {32,22}, Q2_0 {64,18}, IQ2_XXS {256,66}, IQ2_XS {256,74}, IQ2_S {256,82},
  IQ3_XXS {256,98}, IQ3_S {256,110}, IQ4_XS {256,136}. The values duplicate
  `core::QuantizedBlockElements`/`QuantizedRowBytes`; the two definitions
  agree.
- Per-role allowed-type lists. The lists cover the GSQ mixes, UD-Q4_K_XL
  and UD-IQ4_XS. Q5_0 is accepted for routed down projections and the
  CPU-read PLE table (`per_layer_token_embd.weight`). The GSQ types by
  role are:

| Role | Types |
| --- | --- |
| dense (attn_*, ssm_qkv/gate/out, indexer, PLE key/value, nextn.eh_proj) | Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S |
| shared expert (ffn_*_shexp) | Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S, IQ4_NL, Q2_0 |
| experts (ffn_*_exps) | IQ4_NL, Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS |
| embd (token_embd) | IQ3_S, IQ4_XS |
| PLE table (`per_layer_token_embd.weight`) | IQ4_NL, Q8_0, Q5_0, BF16 |
| output | Q5_K (iq3-xxs), Q6_K (iq3-s) |
| router, ffn_gate_inp_shexp, GDN alpha/beta | BF16 |
| ple_conv1d | F16 |
| hc_*, ssm_alpha/beta | BF16 |

`device_model.cpp`:

- `Stack` narrows F32 or BF16 router and GDN alpha/beta stacks to F16
  for the projection kernels. The indexer keeps its stored BF16 weights.
- The Q6_K type check allows the LM head (Q6_K head kernels exist) and
  deliberately rejects Q6_K `token_embd` and routed experts: no supported
  mix stores Q6_K there, and the expert paths are untested. Keep this check
  strict.
- `ple_conv1d` is F16 in GSQ. Both consumers read it according to its
  encoding. The GPU dispatch selects the weight type before launch: F32
  taps load directly, and F16 taps widen to F32 before accumulation. Both
  kernels use the same causal history and tap order.
- Weight uploads include a zeroed `kTailMargin` tail. The wide MMQ path
  reads whole 256-element k-iterations past the end of short rows; an
  uninitialized tail can poison the accumulator (0 × inf) and make
  `qwen4exp_mmq_sanitize_f32` zero whole rows. Test uploads must include the
  zeroed tail too.
- `qwen38_flash_next.weights` checks each role's accepted types and that
  disallowed types are rejected.
- The provider probe accepts the supported GSQ expert formats and Q5_0 down
  projections, and declines unsupported trunk expert formats.
  `qwen38_flash_next.probe` checks accepted and rejected roles.
- A planar output head is planned at load only where its layout is supported:
  a Q8_0 head through the planar Q8_0 eligibility rules, and a Q6_K head on
  gfx1151 with 32-lane warps, 2048 columns, at least 256 rows in multiples
  of 8 and 128-byte alignment (`qwen4exp_mmq_q6_Kp_supported` and
  `qwen4exp_mmq_q6_Kp_convertible`). Other heads keep their native rows.
  `qwen4exp.q6k_head_screen` returns skip code 77 on a GPU without the
  layout.
- Load-time buffers and executor scratch are taken through a
  `hip::BufferSink`: `AllocatingSink` allocates them and `CountingSink`
  totals the identical requests for `Executor::Count` and the model's
  announced memory need. `Executor::TakeBuffers` takes every session
  pointer, including the GSQ `shexp_ids` scratch and the planar screen
  buffers. `qwen4exp_uncounted_allocations_test` pins that no load-time
  allocation bypasses the sink.

## GPU execution paths

Kernel sources are under `src/families/qwen/qwen4exp_engine/rocm/`,
and the gufo-owned adapter plus vendored llama.cpp MMQ code are under
`src/families/qwen/qwen4exp_mmq/`; `kernels.hip.cpp` holds shared
GEMV/GEMM kernels. Vendored policy: `mmq.hpp`, `ggml-common.h` and the
other vendored files stay at or near zero diff; gufo owns
`qwen4exp_mmq.h`/`qwen4exp_mmq.hip.cpp`, `executor.cpp`,
`src/families/qwen/qwen4exp_model/weights.cpp` and `core/quant`. Every
local addition to a vendored file is recorded in
`src/families/qwen/qwen4exp_mmq/VENDOR.md` as something to re-apply when the
vendored code is re-imported (see "Vendored-code obligations").

### Routed experts (MoE): the main compute path

- Gate/up projections use IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS
  or Q2_0 (plus Q4_K, Q5_K, Q5_1 and Q8_0). Down projections
  use IQ4_NL, Q2_0 or Q5_0 (plus Q5_K, Q5_1 and Q8_0).
- Small batches (up to 8 rows) use MMVQ. `moe_vector_projection` covers every
  routed format; its supported set is the set defined by
  `qwen4exp_mmq_moe_gated_type`, plus Q5_0 and Q5_1. The fused SwiGLU gated vector path in
  `mmvq.hip.cpp` excludes Q5_0 and Q5_1 and handles up to
  eight rows, apart from the formats that take the grouped batch below. For a
  group's shared expert, the grouped gated kernel decodes a weight fragment
  once per row and K block, then reuses it for every token in the group.
  `Q4MoeFragment` handles Q4_K;
  `IqMoeFragment` handles IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S
  (`vecdotq.hpp`). `qwen4exp_mmq_moe_gated_type`
  is the single definition of the gated-format set (in the adapter, exported
  through `qwen4exp_mmq.h`); the executor's `GatedMoeType` delegates to it, so the
  two sets cannot differ.
- A verification batch wider than eight rows groups its rows by expert.
  The device-side lists hold groups of up to eight tokens sharing one expert,
  and the kernels consume them without downloading their counts. Q4_K uses
  `group_moe_batch_split` and the wave32 batch kernels, with separate lists for
  single-token and multi-token groups. The low-bit IQ gate/up formats
  (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
  IQ3_S, IQ4_XS) run `mul_mat_vec_moe_batch_groups` in `mmvq.hip.cpp`: two
  block rows walk the list from `group_moe_batch` and the gate and up halves stay in separate
  waves. The five IQ2/IQ3 formats decode each group's `IqMoeFragment` once
  per row and K block and apply it to every token of the group; IQ4_XS
  applies its vector dot product per token. Groups with one active token
  take a separate single-token launch, and the two launches cover disjoint
  parts of the list. `qwen4exp_mmq_moe_gated_batch_type`, exported through
   `qwen4exp_mmq.h`, is the single definition of the grouped formats. The grouped
   route covers nine to 64 rows; a shorter batch keeps the eight-row grouped
   vector waves, and every other gated format keeps them at every width.
   At three to eight rows, the Q4_K anchor lists use up to 40 block rows per
   launch. The two-row route keeps one block row per slot.
- `MoeBatch` takes that route when the gate and up projections share a format
  and shape, that format is a grouped one, and the batch uses at most 32
  experts per token. It then runs grouped gate/up over the whole batch,
  one vector down call over the batch's `rows x experts_used` slot rows, and
  one epilogue. Any other routed format keeps the eight-row `MoeExperts`
  chunks. The multi-token single-expert waves belong to the dense entry
  only; a routed call keeps its per-token ids at every width, so inactive
  slots stay zero and every routed format takes its own dispatch.
- The routed Q2_0 down projection at the expert shape (K 640) uses four
  weight rows per wave when a multi-row slot batch routes one expert per
  row. Each row keeps the two-row wave's dot-product order, warp reduction
  and inactive-slot zero write; other formats and shapes keep their existing
  row tiles.
- The routed IQ4_NL down projection at the same shape sweeps 256 original
  two-row blocks (512 output rows) across all slot groups before advancing
  the row slice when a slot batch has one expert per row and more than 80
  slot rows. Each wave keeps its two rows, dot helper, K accumulation, lane
  reduction, nonfinite clamp and original slot store; the row and token
  mapping is a bijection over the live grid, and padded row blocks and ragged
  slot waves keep their checks. The sweep needs no expert sort, activation
  reorder, scatter, weight repack, allocation or extra kernel. Calls with 80
  or fewer slot rows, single-row calls and other formats keep their row-tile
  plans.
- Wide batches also use MMQ: `mul_mat_q_case` instantiations plus the
  type-generic `qwen4exp_mmq_moe_raw` and `qwen4exp_mmq_moe_pair_unique` in
  `qwen4exp_mmq.hip.cpp`. The routed tile width comes from
  `qwen4exp_mmq_routed_tile_cols_for_counts` for the standard formats and
  `qwen4exp_mmq_low_bit_tile_cols_for_counts` for a layer with a low-bit
  expert; `kPanel 32` is the measured optimum. A smaller width costs more
  than a larger one, because each column tile streams and re-decodes a full
  slice of a weight row.
- `RouteHints` takes the layer pointer and low-bit flag and shares one tile
  map with upstream's INT8 Q4_K prefill expert route
  (`Int8Experts`/`RoutedInt8Q4K`) when all three expert projections are
  Q4_K. The GSQ mixes keep their F16-tile and MMQ routes.
- Short Q4_K and Q5_K routed F16 tiles unpack the scale and minimum fields
  directly from the three fixed GGUF header words. The 128-row paired
  gate/up tiles use the register-resident decoder for those formats.
- For the low-bit expert formats, the main prefill path is the F16-tile WMMA
  route. `RoutedF16GEMMKernel` uses `kLowBit` sub-block staging to dequantize
  rows of the nine low-bit expert formats into F16 tiles with the shared
  `DecodeQuantSub16` decoders (`src/families/qwen/hip_common/quant_ops.hpp`). The
  paired gate/up SwiGLU fusion runs in the same pass. The IQ2/IQ3 sub-block
  decoders build four signed-byte words from the grid entries one group at
  a time (two 64-bit IQ2 words or four 32-bit IQ3 words per 16-element
  sub-block). They keep
  the sign bytes in registers and negate per byte; Q2_0 expands a packed
  code word. Magnitudes and signs are decoded per group, not per element.
  Q5_1 rows stage their 24-byte blocks as stored in shared memory (LDS);
  the scale, high word and codes are read per K block. K-quant and IQ rows
  stage codes plus their per-block affine. The separate projections keep the
  F16 LDS tile epilogue.
- The wide routed gate/up pair decodes its weights in registers:
  `RoutedPairF16Kernel` owns 64 output pairs per block over a 128-token map,
  and each lane holds its own 16-element sub-block of both K32 blocks of a
  stage plus that sub-block's half-rounded `(scale, -offset)` pair. K-quant
  rows stage one nibble group per stage with cached headers,
  `cndmask`-based code-group selection and the `HeaderByte` decoder; the
  low-bit formats decode the sub-block through `DecodeQuantSub16` and take
  the same packed-half affine with the signed-byte magic. The partner lane
  supplies the other K16 half of the same K32 block (`SwapHalves`), so a
  stage costs one sub-block decode per lane and every live token tile reuses
  it. SwiGLU runs on the gate and up rows in registers, and the F16 results
  are staged once so every store covers a full 64-column output row. The
  register pair covers Q4_K, Q5_K and every low-bit format whose K is a
  whole number of 256-element groups; the low-bit formats' remaining K keeps
  the LDS-staged `RoutedLegacyF16GEMMKernel`.
- The wide routed down projection decodes its weights in registers:
  `RoutedDownF16Kernel` owns 128 output rows per block over the 128-token
  map, sixteen rows per wave, and each lane decodes its own 16-element
  sub-block of both K32 blocks of a stage. Q5_1 and Q8_0 read their stored
  block forms; Q5_0 loads its packed codes and high bits ahead of compute,
  then expands four codes at a time. Its 1040 F16 magic maps unsigned codes
  to the same signed values as the separate projection. Q2_0 and IQ4_NL
  decode through `DecodeQuantSub16` and take the sub-block's half-rounded
  `(scale, -offset)` pair with the signed-byte magic. The partner lane supplies
  the other K16 half of each K32 block
  (`SwapHalves`), the two K16 WMMA per block run in K order, and the F16
  results are stored once per row. Every output keeps the separate
  projections' bytes at every tile height. The other low-bit down formats
  keep the LDS-staged `RoutedLegacyF16GEMMKernel` over the same map.
- Within the MMQ path, wide batches use the 64-token down-projection map and
  the 128-token paired gate/up map (`routed_64_tiles_` / `routed_pair_*`).
  `WmmaExperts` selects the path; its condition includes the `RoutedF16Type`
  check. (`WmmaExperts` is upstream's helper shape.)
- The id-map bounds scan reads the per-expert counts without modifying them
  and writes each expert's block base next to its count. The MoE epilogue
  folds into the combine through the `moe_pending_` deferral: the residual
  (`kPrior`) and the fused inject (`kInject`) are carried until
  `HcApplyDeferred` applies them. The routed SwiGLU is computed during the
  down-projection activation quantization (`quantize_mmq_q8_1_silu`),
  which avoids an extra F32 round trip. The combine's square-sum uses one
  pinned `__fmaf_rn` chain in both the deferred and separate paths.
- Wide prefill passes of a model whose traits enable `bf16_prefill_residual`
  keep the hyper-connection residual as BF16 between their combines
  (`s_.res16`): the combines read and write those rows (`LoadRes4`/
  `StoreRes4`) and every other reader expands them to F32 first
  (`EnsureRes32`; the last layer, the PLE layer, pass hooks, a non-normed
  mixer read and the F32-rows routed MoE epilogue). A model with the trait
  disabled keeps the F32 residual and the float instantiations.
- Q2_0 is wired end to end inside the vendored layer (recorded in
  `VENDOR.md`): `block_q2_0` and `QK2_0`/`QI2_0`/`QR2_0` in
  `ggml-common.h`; `vec_dot_q2_0_q8_1`, which decodes 2-bit groups per lane
  with `__builtin_amdgcn_perm`; `load_tiles_q2_0`, which unpacks blocks into
  a Q8_0 tile so the Q8_0 vector dot products apply; and the
  `mmq_type_traits` and tile/DS-layout cases in
  `mmq.hpp`/`common.hpp`/`vecdotq.hpp`.
- `moe_wave32.hip.cpp` implements the Q4_K grouped batch kernels.

### Dense projections, heads and embeddings

- `qwen4exp_mmq_dense(weight_type, …)` handles the dense and shared-expert set:
  Q8_0, Q2_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
  IQ4_NL and IQ4_XS. `qwen4exp_mmq_dense_vec(M, N, K)` (same argument order as
  its siblings) routes through `moe_vector_projection` with
  `n_experts = n_expert_used = 1` and a pool-allocated zeroed ids buffer. It
  accepts the same formats as the gated path; Q5_0 and Q5_1 are rejected by
  both, so decode and prefill cannot disagree. The single-expert entry keeps the
  eight-row waves for a decode-width batch; a wider batch runs every full
  group in one grid (`blockIdx.y`) and the ragged tail on the narrower
  specializations, up to the wide verification width.
- `Executor::Dense` keeps the Q8_0 fast path and sends other quantized
  matrices through MMVQ at decode width, F16 tiles for wide K-quant/IQ
  matrices and MMQ for other wide formats. The generic fallback rejects
  other types with an error. The error path distinguishes an unsupported
  format (probed through
  `qwen4exp_mmq_moe_gated_type`) from a launch failure. From nine rows
  `DenseBatch` quantizes an adapter format's whole activation batch once and
  projects it with one grouped dense-vector call; other matrices keep
  Dense's chunked dispatch.
   The Q4_K copy of a Q8_0 draft-head prefix uses the dedicated Q4_K dense
   kernel on Q8_1 activations at one to eight rows. It reuses matching Q8_1
   rows when available. Ordinary Q4_K projections and native Q4_K heads,
   including a native prefix view, use the adapter dense routes.
- Decode projections share one Q8_1 activation row set across the formats
  that read it. The attention Q/K/V, SSM QKV/gate and PLE key/value groups
  quantize once when at least two members are quantized, and the
  shared-expert gate/up pair does the same; a single quantized projection
  quantizes in its own entry, and F16/BF16/F32 consumers trigger no pass.
  Every adapter format consumes the same rows:
  `qwen4exp_mmq_dense_vec_preq` passes them to the routed vector kernel with a
  zeroed single-expert id, so a K-quant/IQ projection reads the producer's
  codes, half `d` and `d*sum(q)` instead of re-quantizing the F32 rows. The
  MMVQ quantizer ignores the weight type, so rows written by
  `qwen4exp_mmq_quantize_q8_1`, the hyper-connection combine and the mix
  epilogue are interchangeable. A projection whose source already has
  producer-written rows consumes them directly.
  The decode GDN and attention-output producers write Q8_1 rows for every
  quantized output format; their projections consume the rows directly.
- MMQ scratch allocations come from the calling stream's arena. The executor
  releases its arena with its stream, so concurrent streams (the target and
  the MTP drafter) never share live quantized activations.
- Q6_K is fully supported by the adapter (`WeightType::kQ6_K = 14`; the
  MMVQ, MMQ and gated cases exist).
- `DecodeQuantSub16` folds the Q6_K and Q3_K biases with two-op carry-free
  SWAR subtraction (`SubU6Bias32`, `SubU3Bias4`); Q2_0 and the IQ2/IQ3 grid
  sign masks use the general `SubBytes` helper. The decoded bytes match the
  per-byte two's-complement form.
- Wide dense GEMMs (prefill): `DenseF16GEMMKernel` decodes the k-quant/IQ
  weights into F16 and feeds the shared LDS/WMMA path used by Q8_0
  (`DenseQuantF16Gemm`). The Q4_K and Q5_K scale and minimum fields decode
  with three byte loads and fixed shifts, without a sub-block branch; Q6_K
  reads one signed scale byte per sub-block. A producer that already holds
  the activation writes its F16 rows directly: the GDN output epilogue for
  a wide K-quant/IQ `ssm_out`, and the shared-expert SwiGLU for a wide
  K-quant/IQ `shexp_down`. Their bytes equal the F32 producer output
  followed by the activation narrow. For the wide [2560,6144] `ssm_out`, the GDN epilogue
  writes `cols + 32` halves per row and `DenseQuantF16Gemm` reads that
  pitch on its five-row-group launch plan; the padded rows stay inside the
  F32-sized output scratch. Every other caller keeps the contiguous pitch.
  The wide WMMA causal-attention kernel writes its gated F16 result directly
  at a 32-half row pitch for the Q4_K, Q5_K and Q6_K attention-output
  projections; the executor dispatches those projections on the half rows
  instead of the F32 context and a separate narrow pass. Shorter,
  other-format and last-tile calls use the contiguous F32 specialization for
  both dense and sparse attention tiles. Only the padded F16 specialization
  takes an output pitch.
  Other wide inputs are narrowed from F32 through `PrepareHalfInput`. The
  int8 WMMA route
  (`KQuantWmmaGemm`/`Q8ActFillSums`) is not used. Rebuilding it over the
  per-lane decoder family at the 256-row stack geometry measures slower:
  the per-accumulator-element fixups cost more than the 2x int8 WMMA rate
  gains (see "Performance state").
- The shared expert's decode gate/up pair takes one gated vector launch when
  both projections share a format. The single-expert launch uses a stable
  zero id and reads the shared Q8_1 rows; it reproduces the dense
  prequantized pair plus SwiGLU byte for byte. Q6_K, Q2_0 and IQ4_NL keep
  the separate dense pair at four, six and seven rows respectively, where
  those measure faster; other formats fuse at every decode width up to eight
  rows. Mixed-format pairs keep the separate projections, and wide prefill
  keeps the dense F16-tile plan for both projections.
- The shared expert's F16 handoff applies to its Q8_0 and K-quant/IQ down
  formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S). Q2_0 and the
  other adapter-MMQ consumers keep the F32 SwiGLU. Routed experts read the
  router's F16 token rows in `s_.x_half`; the shared expert's SwiGLU rows use
  a separate F16 buffer.
- Wide prefill SSM projections fuse the four-tap convolution into the
  quantized projection (`DenseQuantF16SsmGemm`, with `kSsmConv` epilogue
  instantiations for the K-quant/IQ `ssm_in` types) behind the executor
  check `KQuantWmmaType(ssm_in.type) && cols <= max_half_cols`, alongside
  `DenseF16Route`. Mixed-type layers keep QKV and gate separate; their
  standalone [10240][2560] QKV projection takes the same fused epilogue in
  wide prefill behind the check on `ssm_qkv.type`, and the independently
  typed gate keeps its own projection. The epilogue reads only the
  accumulated tile, `conv_w` and the history, so it does not depend on the
  weight format. The
  Q8_0 route keeps each wave's decoded weight rows in registers; the GSQ
  stacks stage their decoded fragments in shared memory (`LDS`), because
  the register variant is slower for them (see "Performance state").
  The stacked [QKV; gate] projection, Q8_0 or K-quant/IQ, splits its Z rows
  into a second launch on the side stream after the QKV tiles; the epilogue
  waits for them before it reads z. The quantized route passes the prepared
  activation row stride (`input_stride`) and, in a split recurrence, the
  previous part's raw history pitch (`history_stride`) through
  `SsmConvBoundaryKernel`, which keeps its 32-token transpose tiles; the
  non-quantized RegW route keeps 128-token tiles.
- `UnquantizedF16Gemm` takes F16 activation rows. F16 weights use 64-row ×
  64-token tiles below 1,024 tokens and 128-row × 128-token tiles from 1,024.
  BF16 weights stage as F16 and generally use 64-row × 128-token tiles.
  BF16 rows over the small-K group (the PLE key/value, indexer after
  K-quant/IQ attention and non-fused mixer up projections) take a 128-row ×
  128-token tile at 512 or more tokens and the 64-row tile below; both
  stage BF16 to F16 and keep the same K order per output. In the batched
  PLE projection, a BF16 key or value matrix with at least 2,048 output
  rows narrows the embedding rows and calls `UnquantizedF16Gemm`; narrower
  BF16 matrices keep the whole-row small-GEMM route. The BF16
  [320,10240] mixer down projection at
  1,024 or more tokens uses a 128-row × 128-token tile and an optional
  32-half activation pitch; its third row block masks the 64 rows past
  m=320. A padded pitch is rejected for other shapes and below 1,024
  tokens. The accumulation order along K is fixed per output, so results
  stay bit-exact across every prefill chunk width, between the two plans
  and between packed and padded activation rows. The BF16 [10240,320] mixer
  up projection at 1-8 tokens uses a 256-row × 16-token tile with the same
  staged BF16 rounding and two K16 accumulator chains. From nine rows the
  batched projection route narrows every activation row once and issues
  one call for the whole batch; the same per-output K order makes its bytes
  equal the eight-row groups. The 256-row tile also serves the HC down
  fusion, the BF16 indexer after K-quant/IQ attention, the alpha/beta
  projections and the tuned F16 BLAS shapes. Grouped BF16 prefill GEMMs
  take `TryLaunchBf16PrefillWave64` in `bf16_prefill_wave64.hip`, compiled
  without SLP vectorization; each dot product keeps decode's FP32 order.
- For packed Q8_0 Q/K/V, the indexer narrows activations to BF16 and uses
  `BlasLt::Gemm` on the matrix path. Decode-width projections use
  `SmallGemm`. When the batch already supplies the Q/K/V projections, its
  indexer key still uses `DenseBatch` with F32 activations and BF16 weights.
- Embeddings: `EmbeddingType`/`SmallType` and the gather (`RowElement`/
  `RowBytes` via `gufo::hip::QuantBlockElement`) accept the GSQ `token_embd`
  types. Unmapped types trap on the device (`__builtin_trap()`) and throw on
  the host. The LM head (Q5_K/Q6_K) runs through the same dense dispatch.
- Decode with few rows: `mul_mat_vec_q_dense_multi` (`mmvq.hip.cpp`) shares
  weight rows across the token batch. For dense projections at 2-8 tokens,
  one warp computes all tokens for its two weight rows; the per-row and
  per-token dot products match the one-token waves. Routed calls never use
  this path; it is enabled only when `n_experts == n_expert_used == 1`.
- From sixteen rows, Q5_K and Q6_K reuse each weight row across sixteen
  tokens: `mul_mat_vec_q5_K_wmma`/`mul_mat_vec_q6_K_wmma` run one
  16-row × 16-token tile per `blockIdx.y` group. Eight waves own four of the
  scalar wave's 32 logical lanes each; every lane keeps its own K-block
  sequence, its two separate four-byte (Q6_K) or eight-byte (Q5_K) integer
  dots and the scalar helper's FP32 products, scale/min pair and
  super-block scale. The integer dot is a zero-padded 16×16×16 integer
  WMMA, and the 32 lane partials reduce in the scalar wave's 16/8/4/2/1
  tree. The Q6_K local decoder and the MMVQ Q6_K vector dot turn each group
  of unsigned six-bit codes into signed bytes with one packed add
  (`0x60606060`) and XOR (`0x80808080`); the codes are in [0, 63], so the add
  cannot carry between bytes. The Q6 integer-WMMA operands are transposed, so
  each lane keeps its weight scales local across its tokens; the integer dot
  and its weight-scale product are formed in FP32 (the product is exact),
  and a materialization barrier keeps that product separate from the
  activation-scale multiply. The tile keeps the original integer dots, FP32
  partial sequence and 32-lane reduction tree. The eight-row groups
  and 1-7-row specializations cover a ragged remainder, so width 20 runs one
  sixteen-token tile and the unchanged four-row tail; widths below sixteen
  keep the eight-row waves.
- Short-K F16/BF16 small projections (router, GDN alpha/beta and indexer;
  k=2560): `SmallGemmKernel` keeps one wave per weight row, maps four
  consecutive weights and activations per lane, preloads the weight and
  activation groups for every step, reads whole-pass F16/BF16 weights with
  exact `ushort4` loads and activations with `float4` loads, and accumulates
  through one pinned per-output FMA chain.
- 16-bit few-row long-K GEMVs (the BF16 `hc` down projection at [320,
  10240]): `SmallGemmWideKernel` computes two weight rows per wave
  (320 ≤ m ≤ 512, k ≥ 8192, 1-8 tokens) with its own eight-element lane
  partition. With four
  rows per wave, the 320-row shape leaves too few resident waves; two rows
  raise cold-cache throughput from 82 to 116 GB/s. The control's Q8_0 `hc`
  down projection keeps its specialized `qfn_q8_hc_down` path. A batch wider
  than eight rows runs `SmallGemmWideGroupedKernel` through
  `SmallGemmWideBatch`: one grid whose second dimension selects the eight-row
  group, so the shape's 40 blocks per group fill the device instead of
  serializing (80 blocks at 16 rows, 120 at 20). A ragged final group clamps
  its invalid token rows to a live row and stores only its live rows; every
  row keeps the eight-row wave's bytes. Both wide kernels accumulate each
  eight-element dot with `__builtin_fmaf` and combine the per-wave partials
  through `Materialize` at every token width, so single-width, grouped and
  eight-row outputs keep the same bytes. A generic whole-width `SmallGemm`
  call uses a different four-element lane partition and is not
  byte-equivalent; Qwen4's 256-row BF16 mixer down projection stays on the
  generic `SmallGemm`, whose bytes match the packed C12 fused mixer.

### Stacked attention and SSM projections

The `stackable` check in `device_model.cpp` accepts the same quantized dense
formats as the executor's dense dispatch, so the two cannot disagree. `Stack`
concatenates those formats the same way as Q8_0: the same zeroed
`kTailMargin` tail; `max_q8_cols` stays unchanged for Q8_0; and the K-quant
stacks also register `max_half_cols`, from which the F16-tile route sizes
activation rows. Same-type `attn_q`/`attn_k`/`attn_v` triplets merge into one
[13312][2560] GEMM. The executor dispatches that stack through
`AttentionF16Gemm` when it is Q8_0 or one of the K-quant/IQ formats, fusing
the projection, Q/K normalization, RoPE and KV stores in one launch. Its
Q/gate rows and K/V cache bytes equal the separate projection followed by
`PrepareAttention`. Same-type `ssm_qkv`/`ssm_gate` pairs merge over the
`ssm_in` layout. Mixed-type groups are not stacked: the exactness
requirement that operator outputs match a CPU reference forbids requantizing
weights, so each tensor keeps its own rows and type; the attention ones take
the per-projection fused chain below.

Mixed-type attention layers keep Q, K and V as separate matrices. The same
fused epilogue runs three launches under one projection-head numbering: the
query/gate matrix [12288,2560] carries heads 0-47 and retains the four-tile
launch grouping, while the independently typed key and value matrices
[512,2560] carry heads 48-49 and 50-51 with one tile per group. Each launch
uses its local row to address its own matrix; only the global projection
head selects the epilogue destination. Query and gate rows stay F32; K and
V round to F16 at exactly the existing cache boundary. The executor
dispatches this chain at wide prefill only, under the same max-batch, shape
and `projections_ready` conditions as the same-type fusion; decode and
verification keep the separate path.

### Hyper-connection (BF16 mixers)

Three fused paths accept BF16 weights, where UD-Q4_K_XL stores Q8_0:

- Inject fusion: the mix epilogues (`HcMixEpilogue`/`Vec4`/`Vec4F16` and
  `HcMixF16Gemm`'s inject launch) and the deferred wide combines
  (`HcCombineF16`/`HcCombineMoeF16`) take `WeightType inject_type`
  (kF32/kBF16) and read BF16 through the exact `Bf16ToF32` expansion
  (`InjectElement`/`InjectLoad4`). `HcInjectPart` writes the deferred
  combine's next-mixer partials for both encodings. `fused_inject` accepts
  kBF16 in `HcMix` and `HcMixBatch`.
- Wide route and gate-mix: `wide_mixer_` accepts a BF16 down projection; the
  normalization output is staged as F16 (W8A8 uses the tiled-Q8 norm path).
  `fused_projection` accepts BF16 down and up projections. The down
  projection reads the F16 norm through `UnquantizedF16Gemm` with
  `kStageBf16` on `DenseF16GEMMKernel`, using the 128-row × 128-token tile
  at 1,024 or more tokens; BF16 rows are rounded to F16 when written to
  shared memory, which is exact for every BF16 value in F16's range, and
  the route keeps the same two-chain K order as the F16 path.
  `HcMixF16Gemm` runs the up projection as `kHalfWeights + kStageBf16` on
  the 128-row `kHcMix` tile (32 hidden channels per tile across the four
  streams, with the same two K16 chains and 128-token width as the Q8_0
   256-row specialization). The packed Q8_0 mixer uses the upstream
   fixed-pitch epilogue: it visits both token groups for each 16-token tile
   and writes F32, F16 and tiled-Q8 output only where requested. The BF16
   up tile and padded Q8_0 up tile read the supplied norm pitch. The
   standalone combine, mix and inject kernels select fixed-pitch device
   code for packed norms and a stride-aware specialization for padded
   norms. The SiLU'd rank rows reach the gate buffer as F16. F32 down projections
  re-normalize into the F32 scratch buffer on the wide route.
- Two pinned caveats: the mixed row's tiled-Q8 copy is taken only when a
  following Q8_0 dense projection consumes it and `hidden <= max_q8_cols`.
  A GSQ upload without the Q8_0 MTP sidecar has `max_q8_cols == 0`, which
  is how the probe runs; chat attaches the sidecar automatically. The
  epilogue's mix and inject operations are pinned because the build uses
  `-ffast-math` and reassociation would break the byte-exactness contracts.
  The F32 vec4 inject uses the control model's per-output accumulation order
  for F32 and BF16 weights. F16-input paths retain their separate order.
- The wide combine writes the next mixer's F16 norm for every consumer and
  its tiled Q8 copy only when that mixer's down projection is Q8_0; the GSQ
  BF16 down projections read the F16 norm. The decode combine writes the
  next mixer's Q8_1 rows only when that mixer's down projection is a
  quantized dense format; a BF16 down projection takes the same combine
  without the Q8_1 write. A wide BF16 down projection
  reserves 32 halves of padding after each norm row, and the combine writes
  the row at that pitch; the mix and inject epilogues read the same pitch.
  The mix epilogue likewise writes the mixed row's tiled Q8 copy only when
  a following dense projection is Q8_0 (an attention or SSM stack, the
  router, or the shared expert). The fused MoE combine has a no-Q8 form,
  selected when the next mixer's down projection reads only the F16 norm:
  the tiled-Q8 quantizer and its branch are compiled out, while its
  residual, normalization, deferred-update and inject paths are unchanged.
   The packed F16 expert combine with a tiled Q8 norm and no inject or F32
   inject uses a fixed norm pitch and writes the tiled codes without a runtime
   Q8 output check. Padded rows and BF16 inject use the stride-aware route.
- Wide BF16 mixer norms use a 10240-half row. On the wide BF16 down route
  the row occupies 10272 halves, with the last 32 halves unwritten padding.
  The executor allocates the padded rows and preserves their pitch and bytes
  when layered prefill yields to another session.
  For a next mixer that needs a norm, the scalar decode combine writes an
  F32 norm. A quantized dense down projection also receives its Q8_1 copy;
  the BF16 down projection reads the F32 norm without a Q8_1 write.
- Decode-sized batched HC mixes also produce reusable Q8_1 rows. An eligible
  immediate Q8_0 FFN combine and mix runs through the fused scalar mixer;
  other formats and wider batches retain the batched path.
- In layers whose consumers all read the producer-written F16 rows, the
  wide mixer omits its F32 mixed row. The K-quant/IQ attention and SSM
  projections decode into F16 tiles, the router, alpha/beta and the indexer
  are 16-bit, so those layers read the F16 rows. The FFN mixer likewise
  omits the F32 row when the router is 16-bit and the shared-expert gate/up
  projections take the F16 route (K-quant/IQ or Q8_0). The F16 rows are
  written in every eligible layer and `half_src_` records their source; a
  Q8_0 consumer's tiled Q8 copy is written when it exists.
- Packed BF16 mixers (`DeviceTensor::packed`, 12.25-bit `c12` rows with
  their side blocks) apply to the Qwen4 2048x256 geometry (`KeepsMixer`/
  `HcMixTakesC12`), where the fused mixer, down/up projections and
  `DenseC12` read the packed copy. GSQ's 2560x320 BF16 mixers keep their
  stored F16-staged block routes described above.
- The BF16 hyper-connection weights are within |w| ≤ 8.56, so F16 staging
  cannot overflow. 823 of 640 million values are below 6.1e-8 and flush to
  zero in F16 staging, contributing less than 5e-5; this is accepted.

### MTP catch-up (Q8_0 catch-up branch)

The shared Q8_0 MTP sidecar uses separate routed gate and up MMQs at
matrix widths, applies `Swiglu` to their F32 outputs, and projects down
through Q8_0 MMQ. The F32 epilogue writes the block output before the
residual combine. Catch-up that needs only the final residual keeps the
full router and shared-expert shapes and evaluates the routed experts for
the last row on the same MMQ path. Legacy routed MMQ uses a tile setup
cost of 16 and compacts expert IDs with an in-place prefix scan. The
low-bit route uses 32 and writes the block bases separately from the
counts. Plain MMQ uses the standalone Q8_1 quantizer; fused SwiGLU
quantization uses a separate launch. The plain Q8_0 adapter does not
branch on a SwiGLU input.

### Multi-session batched decode (more than 8 rows)

Batched decode admits up to 16 concurrent sessions with MTP and host LoRA.
Stock and steered requests also share one decode pass: `SupportsMixedSteering`
admits steering-only adapters with distinct sites on one device without an
output hook, `ForwardBatchImpl` uploads one coefficient per token, and the
combines and fused Q8_0 mixer apply that row's coefficient while zero leaves
the row unsteered. `ReadLoraStatus` checks the F32 head input for non-finite
rows before the screened bound.
When every session's position lies on the same side of the sparse-attention
budget, their attention runs in one launch per kernel; sessions spanning both
sides keep the per-session launches.
Non-Q8_0 adapter projections keep the eight-row MMVQ waves
(`MMVQ_MAX_BATCH_SIZE = kDecodeRows = 8`). The adapter's quantized formats
quantize the whole activation batch once and run every full group in one
grouped launch from nine rows, with a ragged tail on the 1-7-row
specializations and a one-row tail on the routed entry's one-token waves; a
row keeps the eight-row wave's dot-product order and reduction. The derived
Q8_1 rows stay live for later projections over the same rows (Q/K/V or
QKV/gate), and a projection over different rows replaces them.
Q5_K and Q6_K switch to the sixteen-token tile from sixteen rows; every
other adapter format keeps the eight-row groups. Small F32, F16 and BF16
projections run full eight-row groups in one `SmallGemm` grid and dispatch
one narrower tail when needed. The BF16 hyper-connection down projection
uses a different lane partition and its own grouped grid from nine rows.
Long-K F16 GEMVs and large BF16 projections keep their decode-width
arithmetic; the eligible BF16 hyper-connection up projection takes one
whole-batch call from nine rows, and a batched PLE projection routes BF16
key or value matrices with at least 2,048 output rows through the same
narrow-and-GEMM path as single-session decode.
The routed experts take the complete-batch grouped route described under
"Routed experts": one gate/up launch and one down launch per layer cover
every row. Verification must match single-session decode row by row, and the
wide MMQ path only approximates that result (|MMVQ − MMQ| < 2e-2 · scale,
pinned).
Single-user AR runs one row at a time; MTP prompt-lookup verification sends
one chain of up to 64 rows through `ForwardWide`, which drives the same batch
helpers.

GDN rollback restores recurrent state and convolution history for up to 40
linear-attention layers in one launch when the input and output addresses
are 16-byte aligned and the history width is divisible by four floats.
The grouped launch uses the per-layer rollback arithmetic, including the
pinned last-element update. Restores that include a separate start snapshot
and restores that do not fit the grouped launch use the per-layer route.

## Exactness and determinism contracts

These are the contracts that keep results reproducible. *Pinned* means
enforced by a test or by an arithmetic form that must not change.
Breaking any of them silently breaks session or audit replay.

- Mixed steering: stock and steered rows in one decode batch keep their own
  steering coefficients; a zero coefficient leaves the row unsteered, and a
  non-finite head input is flagged before the screened bound.
- Operator tests compare each type and role (dense, routed, paired, gated,
  head, embedding) exactly against F64 references computed by CPU
  dequantization. The `qwen4exp.*` ctest suites contain 27 HIP suites: 19
  operator suites (`mtp_ops`, `head_screen`, `bf16_head_screen`,
  `q6k_head_screen`, `blaslt_ops`, `hc_mix_ops`, `hc_route_ops`,
  `step_reader`, `gdn_ops`, `attention_ops`,
  `moe_epilogue_ops`, `moe_ids_ops`, `projection_ops`, `routed_wmma_ops`,
  `routed_vec_ops`, `select_ops`, `snapshot_copy`, `verification_sampling`,
  `wide_verification`), plus `decode_batch`, `dflash2_ops`, `decode_graph`,
  `invalid_expert_routing` and the four `decode_expert_rows_{640,512,320,256}`
  cases. The 14 CPU suites are `runner_options`, `weight_source`,
  `mtp_format_reject`, `continuation_layout`, `image_context`, `ngram`,
  `script_extension`, `dflash2_metadata`, `screened_row`, `dflash2_policy`,
  `rope_scaling`, `rope_scaling_oracle`, `prompt_lookup` and `tp_partition`.
  The 13 `qwen38_flash_next.*` suites are the model checks (`probe`,
  `config`, `weights`, `catalog`, `mtp_sampling`, `memory_need`) and the HIP
  model suites (`text_lora`, `in_pass_checkpoints`,
  `dflash2_peer_graph_capture`, `layered_prefill`, `stage_seam`,
  `planned_decode`, `tp_refusal`).
- Screened selection: `screened_row` compares `ScreenedArgmax` and
  `ScreenedDistribution` over planned rows (`PlanScreen`, `MaskBuilder`) with
  the sampler's whole-row selection for greedy, sampling, penalties and
  grammars; an undecided row falls back to a masked row or the full head row.
  `head_screen` and `q6k_head_screen` pin the planar Q8_0 and Q6_K layouts,
  their bit-exact logits at every width, screened entries equal to the full
  head's logits, zeroed launch scratch and repeated launches.
- FMA and accumulation: every shared MMQ vector-dot accumulation is pinned
  with `__fadd_rn`/`__fmaf_rn` (`mmq.hpp` typed cases and `vecdotq.hpp`).
  Tests pin chunk-width exactness and the dense MMQ tile width. The Q6_K
  sixteen-token tile pins the integer-dot times weight-scale product in FP32
  before the activation-scale multiply, with a materialization barrier
  against reassociation. `HcCombineKernel` reduces the residual RMS through
  `BlockSum<true>`, keeping the source-order sum across HIP compilers. The
  reason is that `-ffast-math` reassociation
  (one to eight units in the last place)
  breaks downstream byte-exactness assumptions (HC epilogues, batch
  invariance).
- Snapshot restore: `Session::RestoreSnapshotImpl` resets the request's
  copied-row state (`copy_rows_`, `copy_streak_`, `copy_trust_`, `copied_`),
  so a restored request takes the same copied draft rows as a fresh one.
- Invariance checks: routed batch-width exactness (a 224-row batch vs a 96-row
  final chunk), MMQ tile-width invariance (`CheckMoeWidthExact`),
  dense-vector rows bit-identical across 1-64 tokens including the grouped
  full-eight-row groups, the Q5_K/Q6_K sixteen-token tile from sixteen rows,
  ragged tails, both K geometries, explicit eight-row chunks and three
  concurrent streams with distinct activation rows and no host
  synchronization between the grouped launches
  (`CheckDenseVecTokens`/`CheckDenseVecStreams`),
  stacked results bit-exact against separate projections per row for every
  consuming path (`CheckDenseStackExact`), paired gate/up bit-exact against
  separate projections per type, and decode 16-bit GEMVs bit-exact against
  the CPU-expanded reference (`CheckDecodeGemv`), including the batched BF16
  wide groups against explicit eight-row chunks and scalar rows at 9-64 rows
  with odd M, tail K, subnormal weights, output guards and graph replay.
- Batched decode: `decode_batch` pins 16-session logits equal to batches of
  8, 4 and 1 across prompts below, at and above the sparse-attention budget,
  and pins batched attention logits and state equal to the per-session
  launches; a batch mixing both sides of the budget keeps the per-session
  route.
- In-pass prefill checkpoints: a checkpoint captured at any prefix of a
  prefill pass equals a pass ending at that prefix — recurrent state,
  rolling convolution and PLE history, attention query grouping (including
  the sparse tiles' compacted key unions), the frontier residual and the
  checkpoint logits. The fused SSM projection, convolution epilogue and
  attention producers capture the same frontiers for every stacked
  K-quant/IQ format. `in_pass_checkpoints` drives the component path
  against split passes in AR and MTP; `gdn_ops` and `projection_ops` pin
  the checkpoint captures at one or several prefixes.
- Prefill route independence: a row's bytes do not depend on the pass that
  computes it. `hc_route_ops` pins a wide reference pass against 1-, 7-,
  9- and 95-row passes (and a second 96-row wide pass) at the head, middle
  and tail for the HC combines and mixers, the SSM convolution, the W8A8
  GEMMs and the routed experts. `projection_ops` pins W8A8 rows at the head,
  middle and tail of 1,549- and 1,619-row passes; `gdn_ops` pins a 99-row
  prefill split into a prefix and a 1-40-row tail; `blaslt_ops` pins the
  F16/BF16 k = 2560 short tails; `routed_wmma_ops` pins wide-pass routed
  rows against 7-, 1- and 33-token passes, and the wide down projection's
  128-row tiles against the 16-, 48- and 64-row tiles for Q5_1, Q8_0, Q2_0
  and IQ4_NL.
- Wide copy verification: `wide_verification` drives `ForwardWide` over
  chains of 9, 16, 17, 20, 32, 33 and 64 rows, compares every row's logits
  with
  consecutive eight-row verification passes and one-row verification passes,
  rolls back to every kept prefix of the short-prompt chains and to the
  boundary prefixes of the chains that cross the sparse indexer frontier,
  compares the continuation after each rollback, and checks that rows past
  the chain length stay untouched. It runs both with the
  control formats and with the GSQ formats: BF16 hyper-connection down, up
  and inject projections, independently typed attention Q/K/V and output
  matrices, independently typed SSM QKV and gate matrices, IQ2_S/IQ3_XXS
  routed gate/up, Q2_0/IQ4_NL routed down, IQ4_XS and Q6_K shared experts,
  IQ3_S token embeddings and a Q6_K output head. The chain crosses the
  sparse-indexer frontier inside a verification segment. The same fixture
  records the batched projection call ledger, with the row width and weight
  type of every dense, shared-expert and routed call; on the GSQ fixture the
  routed gate/up and down stages each record one call per layer at the
  outer width. The fixture also checks the padded norm allocation and the
  bytes and pitch parked across a layer hook.
- Q4_K executor dispatch: `wide_verification` compares ordinary Q4_K dense
  projections at 1, 8, 9 and 17 rows with their vector or F16-tile
  references and grouped verification with its vector reference. A native
  Q4_K output head uses the same routes. The copied Q4_K draft head matches
  the dedicated dense projection on prequantized inputs at 1 and 8 rows,
  launches no extra quantizer when those inputs are ready, and rejects
  wider calls through both entries.
- Small projection dispatch: `wide_verification` checks grouped launches
  for F32 inject, F16 router and BF16 indexer tensors and compares every live
  row with its scalar result at 9, 16 and 33 rows.
- Packed Q8_0 attention: `wide_verification` compares raw indexer keys and
  normalized, rotated queries with explicit BF16 activation bytes and
  direct BLAS projections, and checks the sidecar's batched key against
  `SmallGemm`. It also compares the shared Q8_0 sidecar's full and last-row
  routed FFN with separate Q8_0 MMQs and the F32 epilogue, and pins the
  legacy and low-bit tile planners at different widths.
- Wide grouped routed gate/up: `routed_wmma_ops` runs the complete-batch
  gated vector entry at 9, 17, 33 and 64 rows for Q4_K and the six low-bit
  IQ gate/up formats, over a disjoint route and a shared route whose groups
  straddle the eight-row chunk boundary. Both routes match the separate
  projections followed by SwiGLU byte for byte, an eight-row chunked pass
  over the same rows matches them too, each projection carries one nonfinite
  scale that clamps to zero, and poisoned output guards bound every write.
  `CheckVectorGrouping` runs the same formats at the grouped widths 9, 16,
  17, 31, 32, 33 and 64 against per-token rows, with duplicate slots,
  inactive slots, repeated experts and an odd output row count.
- Routed down slot sweep: `routed_wmma_ops` pins the IQ4_NL K=640 down
  projection at 81, 159, 200 and 201 slot rows, on both sides of the
  dispatch boundary, against per-slot scalar and paired references, together
  with inactive slots, repeated ids, nonfinite scales, ragged rows and
  poisoned output guards.
- Small projections: `CheckSmallProjection` pins F16/BF16/F32 scalar calls
  against independent FP64 references on the production [513,2560],
  [96,2560], [128,2560] and [512,2560] shapes plus ragged [7,131]. Widths
  1-8 and grouped widths 9, 16, 31, 32, 33 and 64 replay the scalar result
  bit-for-bit, and poison guards bound every write.
- Quantized fused SSM convolution: `CheckSsmProjectionQuant` pins the fused
  `DenseQuantF16SsmGemm` pass bit-exact against the separate
  `DenseQuantF16Gemm` projection for each stacked K-quant/IQ format (same
  decode, same K order per output), through its GatedDeltaNet consumer, at
  a full and a partial final token tile. A replay with the Z tiles on a
  second stream produces the same bytes. The standalone QKV case uses an
  independently typed gate and covers 9-, 33-, 470-, 1,024-, 1,025- and
  2,049-token batches, a nonzero rolling history and mid-tile checkpoint
  prefixes; projection, convolution, recurrent state, history and
  checkpoint bytes match the separate chain. Fixtures verify rejection of
  unsupported shapes.
- F16 producer handoffs: `gdn_ops` pins the GDN epilogue's direct F16 rows
  against the F32 epilogue rounded to F16 (`__float2half_rn`), including
  padded output strides and guard bytes, without changing the recurrent
  state. `projection_ops` pins `SwigluHalf` against `Swiglu` followed by the
  activation narrow, including unsaturated products and F16 ties, so the
  shared expert's handoff keeps the exact bytes the F32 path produced.
  `attention_ops` pins the wide WMMA causal-attention kernel's padded F16
  rows against the F32 gated result narrowed by `NarrowActivations`,
  including row padding and output guards, and keeps the rows bit-identical
  across a full and a chunk-split prefill. The half form is rejected with
  `last_only` and for a pitch below the live width or not a multiple of 8.
  The padded producer and `DenseQuantF16Gemm` consumer run for wide Q4_K,
  Q5_K and Q6_K attention-output projections; their complete chain is
  byte-identical to the F32 producer, narrow and packed projection for the
  real matrices in dense and sparse attention.
- Fused attention projection: `projection_ops` pins the fused Q/gate rows
  and K/V cache bytes against `DenseQuantF16Gemm` followed by
  `PrepareAttention` for the Q8_0 stack and every stacked K-quant/IQ format
  with YaRN unscaled and scaled, at partial and full prefill chunk widths
  and through graph replay, including cache guards.
- Mixed attention projection: `projection_ops` pins the fused mixed chain
  against three separate `DenseQuantF16Gemm` projections followed by
  `UnpackQGate`, both row norms, both RoPE passes and both KV stores for
  independently typed Q/K/V roles covering IQ4_XS, Q4_K, Q5_K and Q6_K, at
  9, 33, 1,024, 1,025 and 2,049 tokens, YaRN unscaled and scaled, nonzero cache
  positions, poisoned guards and graph replay. Sampled projected rows are
  bounded by an independent double-precision dot product of the dequantized
  weights and narrowed activations.
- Padded norm handoff: `hc_mix_ops` pins the wide BF16 HC chain (combine,
  [320,10240] down projection, SiLU/narrow, fused up/mix epilogue and the
  optional F16, Q8 and inject outputs) byte-identical between packed and
  32-half-padded norm rows at 1,024, 1,025 and 2,049 tokens, including
  untouched padding, chunk-split views and deferred stream weights; the
  padded down route is rejected below 1,024 tokens. `moe_epilogue_ops` pins
  the F16- and F32-expert MoE combines' padded norms against their packed
  form at 1,024 and 2,049 tokens. It also checks that the packed F16/Q8
  combine uses a distinct kernel and that padded storage preserves the
  residual, live norm and tiled Q8 bytes.
- F32 inject: `hc_mix_ops` checks unsaturated vec4 inputs against an
  independent CPU reconstruction of each lane's rounded products and FMAs
  and the wave reduction. The F32 and expanded-BF16 weights produce identical
  partials when their values match.
- Shared decode Q8_1 rows: `projection_ops` pins the prequantized dense
  entry byte-identical to the F32 entry for every adapter format at widths
  1-8, with output guards and the padded row stride. The attention output
  gate and the GDN epilogue write those rows for every quantized output
  format; `projection_ops` and `gdn_ops` pin the fused producers' rows
  against the separate sigmoid multiply or epilogue output followed by
  quantization, including round-half ties, zero rows and a nonfinite weight
  scale. `routed_wmma_ops` pins the prequantized gated vector path
  byte-identical to the F32 gated path for every routed format, including
  duplicate experts, inactive slots and nonfinite scales.
- Decode HC norm demand: `hc_mix_ops` pins the plain and Q8-producing
  combines byte-identical on the residual and F32 norm at widths 1-8, with
  one and multiple inject parts. The Q8 rows equal
  `qwen4exp_mmq_quantize_q8_1` over the stored norm and no byte past the width's
  rows is written; a following BF16 down projection produces identical
  bytes from either norm. A null gamma rejects the Q8 entry without
  launching and leaves the residual, norm and Q8 outputs untouched.
- Fused shared-expert pair: `routed_wmma_ops` pins the single-expert gated
  vector launch byte-identical to the dense prequantized gate/up pair plus
  SwiGLU for every gated format at widths 1-8, with one nonfinite scale in
  each projection and poisoned output guards.
- Padded quantized projection: `projection_ops` pins the padded and packed
  [2560,6144] projections byte-identical at 1,023, 1,024, 1,025 and 2,049
  tokens, leaves the activation padding and output guards untouched, and
  rejects pitches outside the wide shape. The 1,023-token call stays on the
  contiguous route.
- The `UnquantizedF16Gemm` route keeps one K order per output:
  `hc_mix_ops` checks the raw F16 launch grid on either side of the
  1,024-token boundary and compares each output with an exact dot product.
  `CheckBf16Gemm` pins the BF16 route bit-exact against the F16-staged route
  across a prefill chunk split and at widths 1-8 on the [10240,320] up
  shape, with poisoned output guards and BF16 values across F16's subnormal
  range and round-to-nearest ties; its 2,049-token call takes the 128-row
  BF16 tile. `CheckBf16UpBatches` pins the one-narrow/one-GEMM batched up
  route against the eight-row groups at 9, 16, 17, 24, 32, 33 and 64 rows,
  with the same weight values, a ragged tail, a split call and graph
  replay. `blaslt_ops_test` pins the F16 route across chunk boundaries.
- HC BF16 byte-exactness: `CheckBf16Down`, `CheckFusedProjectionBf16`,
  `CheckBf16Inject` and `CheckCombineBf16Inject` compare against
  CPU-expanded F16/F32 references; the double-precision CPU mix reference
  stays within 5e-5/1e-4. The deferred combine's fused BF16 inject partials
  are byte-exact against the separate BF16 epilogue over the same F16 norm,
  and the fused residual and norm bytes are unchanged.
- Optional HC side outputs: the norm's tiled Q8 copy, the mixed row's tiled
  Q8 copy and the F32 mixed row are written only for consumers that read
  them. A requested output keeps its exact bytes; an omitted output is left
  untouched while the residual, F16 norm, F16 mixed rows and inject partials
  stay bit-identical. The fused projection's F16-only form (`mixed` null) is
  byte-exact against the separate epilogue over the same F16 rows. The fused
  MoE combine covers the gamma-null case and the deferred and separate paths
  at one-row, 96-row and 2,049-row batches.
- The packed and padded Q8_0 mixer launches produce identical F32, F16,
  and tiled Q8 mixed rows. The PLE test checks separate F32 and F16 launches,
  a CPU convolution and SiLU reference, and exact advancement of history.
- MoE: the fused epilogue residual is byte-exact against
  `MoeEpilogueVec4 + HcCombine`. The combine's square-sum and gamma-scale
  multiplies use the same pinned `__fmaf_rn`/`__fmul_rn` form in the
  deferred (`kPrior`) and separate paths; a split form diverges at Q8
  rounding boundaries in this compilation context. The F32-row combine
  (`HcCombineMoeF32`) takes the full upstream seam (`prior`/`inject` outputs,
  BF16 residual rows, padded norm and expert row stride) and keeps the
  pinned F32 arithmetic. The
  routed SwiGLU-in-down-quantize codes are bit-identical to `SwigluKernel`
  followed by the plain entry for all fourteen routed formats
  (`CheckSiluDownMmq`). The grouped gated vector's IQ2/IQ3 fragment reuse
  keeps each format's integer scale formula, `dp4a` order and float scale
  product. The float scale product uses the same multiplication order as the
  scalar routed path, enforced by an inline-assembly barrier (`IqMoeScale`),
  so the output is byte-exact against the separate projections plus SwiGLU
  at every width, including duplicate and invalid slots and nonfinite scales
  (`routed_wmma_ops`). The four-row Q2_0 down waves produce byte-identical
  rows to the two-row waves at widths 2-640, including ragged rows, repeated
  and invalid ids and poisoned output guards (`routed_wmma_ops`). The fused
  MoE combine's inject logits and inject partials may share one buffer, as
  the executor passes `s_.inject` for both; its residual, F16 norm, inject
  partials and tiled Q8 bytes equal the separate-buffer result, for the
  Q8-producing and no-Q8 forms. The no-Q8 form writes no tiled Q8 bytes.
- Type-id checks: every `WeightType` value is pinned against both
  `core::GgmlType` and the adapter's `ggml_type` in enum order (the raw-cast
  check in `routed_wmma_ops_test`); GGUF type ids are pinned in
  `ggml_dequant_test`. A moved id fails to compile instead of silently
  misrouting.
- Whole-block rules: MMQ entry points require whole weight blocks
  (`K % block_elements == 0`); Q2_0's 64-weight block with K ≡ 32 mod 64
  must fail, not truncate. Q2_0 tail cases at k=64 and k=320, and dense
  tight-K cases, carry zeroed weight tails. Tests verify that Q5_0, Q5_1 and
  Q4_0 are rejected at the executor probe and both dense entry points with
  valid device buffers.
- MTP audit: `--mtp-audit` pins the reference check's down-projection inputs
  to the GPU's SwiGLU outputs (`stage_inputs`), with loose stage comparisons
  (2e-3) and a tight `ffn-experts` comparison (5e-5). Without this,
  ulp-level GPU-vs-F64 noise flips one Q8_1 code and amplifies to 5e-4
  divergence. This is a property of the probe only; production runs on the
  GPU alone and is deterministic. The scalar injection projection uses
  unquantized activations, matching the GPU's F32-expanded injection weights.
  The audit sums every scalar inject partial and compares it with the
  independent projection; wide traces use the vectorized partial layout.
- Draft-vocabulary checks compare the small-head greedy continuation and
  final logits byte-exactly with full-head AR. The MTP audit compares real
  table-row scores and remapped rare-token IDs with a full-head projection;
  it checks the prefix against the draft projection when the prefix is Q4.
  It covers empty-slot masking, table replacement, scalar heads, all-small-head
  batches and mixed full/small-head batches. Its one-row prefix guarantees
  rare-token candidate coverage independently of generated language or
  neural-draft acceptance rate.
- Greedy token-only MTP proposals can use a two-bit sketch of the copied
  Q4_K prefix. Rows within the sketch's score margin are rescored with the
  dense Q4_K dot product; the tail contributes sketch scores to proposal
  confidence. Extension table rows that carry a sketch are scored against
  the largest sketch logit of both the prefix and the table. Candidate-list
  requests use the dense head. A greedy request decoding alone uses a 0.75
  confidence gate; the ordinary greedy gate is 0.85.
- Determinism: at depth 32768 the completion SHA-256 is
  `d856f78e53b98c09031ee55f8a76ba0b49acde5e1186a8330e007361cfd73b57`.
  MTP uses 8 cycles, with 120 drafted and accepted tokens and 110 prompt
  lookup proposals and acceptances. Depth-0 traces are advisory and follow the
  known borderline-argmax case: token ids can differ per model, per binary and
  between runs of one binary while the produced text is identical (not a
  correctness or speed issue).
- Quality checks: `gpu_probe --reference` argmax matches the F32 reference on
  both mixes; KL divergence is 4e-4 to 2e-2 per mix, with a few
  deterministic borderline argmax flips in the known case.

## Verification

From a clone with the iq3-xxs, iq3-s, iq4-xs and q4 GGUFs:

```sh
# Tests (RelWithDebInfo + assertions)
cmake --preset gpu-test && cmake --build --preset gpu-test
ctest --preset gpu-full -R '^qwen38_flash_next\.' --output-on-failure   # 13 suites
ctest --preset gpu-full -R '^qwen4exp\.' --output-on-failure             # 41 suites
ctest --preset gpu-full -R 'ggml_dequant_test|ggml_gemm_parity_test|qwen_gemm_route_test'
# In-pass checkpoint suite (needs the model and MTP shard paths):
QWEN38_FLASH_NEXT_MODEL=FIRST.gguf QWEN38_FLASH_NEXT_MTP_MODEL=MTP.gguf \
  ctest --preset gpu-full -R '^qwen38_flash_next\.in_pass_checkpoints$'

# Measurement binary
cmake --preset release && cmake --build --preset release   # -> build/release/gufo
```

- Session replay: `qwen38_flash_next_session_test` runs with a model path:
  `session_test --model FIRST.gguf --mtp-model MTP.gguf` on
  iq3-xxs/iq3-s/q4/iq4-xs. It covers prefill chunking, image prefill, graph
  capture/replay, batched sessions and serving modes; focused flags exist for
  each area.
- MTP audit: `gpu_probe --model FIRST_SHARD.gguf --prompt TEXT --mtp-model
  MTP.gguf --mtp-audit` on iq3-xxs/iq3-s/q4/iq4-xs. The scalar audit compares
  uploaded projection bytes against independently encoded GGUF rows and scores
  the full head in its stored format (`ProjectHead`: BF16, Q6_K or Q8_0);
  draft-table rows compare against the full head plus the Q4_K draft prefix.
- `qwen38_flash_next_text_lora_test` and the qwen4exp text-LoRA targets also
  compile `mixed_steering_checks.cpp`, covering stock/steered decode batches
  and per-token steering coefficients.
- Reference probe: `gpu_probe --model … --prompt … --reference`.
- Functional API baselines: `tests/functional/run.py --record-baseline`
  then compare; suites `discovery responses conversation batch
  sampling-defaults state-edges`, modes `off` and `mtp` (`off` = zero
  drafts, `mtp` = real draft execution).
- iq4-xs verification covers AR and MTP, session replay, in-pass checkpoints,
  the reference probe and `pp2048/tg128` at depths 0 and 32768.
- The stage-seam test passes for iq3-xxs and q4, including tagged routing,
  the F32 input supplied to custom stages and the reduce-output seam; the
  reduce-output seam diverges for iq4-xs from the third decode step.
- For a 426-token q4 prompt and a fixed two-token continuation, both complete
  logit rows match the control model byte for byte. Broader output parity
  remains unqualified.
- The iq3-xxs layered-prefill test has an intermittent exact log-probability
  mismatch with three batched AR decoders.
- IQ4-XS session replay can diverge in seeded MTP cache replay. Q4 session
  replay can diverge in final target logits after MTP policy restore.
- The real-model session suite covers AR and MTP for all four formats.
  The iq4-xs GPU probe matches the scalar reference's argmax at all five
  positions of its short reference prompt.

## Performance state

On AMD Strix Halo (`gfx1151`), the fork's Q4 throughput at depth 32768 is
within the **1% loss tolerance** in the better of its matched pairs for each
phase and mode. Both binaries use the same completion
hash and MTP trajectory: 8 cycles, 120 accepted drafts and 110 accepted
lookup drafts. The timing tolerance does not apply to correctness.

| Mode | Test | Candidate/main pairs | Best |
| --- | --- | --- | ---: |
| AR | pp2048, d32768 | `-0.81%`, `+1.76%` | +1.76% |
| AR | tg128, d32768 | `-0.47%`, `+1.70%` | +1.70% |
| MTP | pp2048, d32768 | `-0.45%`, `-0.49%` | -0.45% |
| MTP | tg128, d32768 | `-0.11%`, `-0.54%` | -0.11% |

The benchmark setup is `gufo bench`, greedy,
`-p 2048 -n 128 -d 0,32768 -r 1 -v`, single user. Depth (`d`) is the number
of context tokens before generation;
`tg128` is 128 generated tokens and `pp2048` is a 2048-token prompt.
Model loading and prefix preparation are outside both timers.
The shared Q8_0 MTP sidecar is attached in MTP mode for the MTP measurements
and detached (`--speculative none`) for the AR measurements. The host
alternates between a fast and a slower state in which the Q4 control drops by
up to a fifth; a pair whose two runs land in different states does not define
a cell. Each mode's two candidate/main pairs are adjacent alternations (main
first, then candidate first) measured in one host state. Depth-32768 target
cells compare a target and Q4 in a cooled Q4-target-Q4 bracket in the fast
state and take the better same-state pair; depth-0 cells come from the two
alternating rounds and are advisory: they vary with run conditions and, for
MTP decode, draft acceptance. At depth 32768, completion hashes and draft
counts match across the four models. Negative values mean the target is
slower than the control.

| Mode | Test | iq3-xxs vs q4 | iq3-s vs q4 | iq4-xs vs q4 |
| --- | --- | ---: | ---: | ---: |
| AR | pp2048, d0 | -8.20% | -4.20% | +5.08% |
| AR | pp2048, d32768 | -7.46% | -8.21% | -7.11% |
| AR | tg128, d0 | +2.79% | -9.45% | +4.08% |
| AR | tg128, d32768 | -1.88% | -14.11% | -1.38% |
| MTP | pp2048, d0 | -17.80% | -8.81% | -5.14% |
| MTP | pp2048, d32768 | -7.25% | -7.97% | -6.35% |
| MTP | tg128, d0 | -8.90% | -20.39% | +12.29% |
| MTP | tg128, d32768 | +2.89% | -4.26% | -5.28% |

At depth 32768 the AR decode cells are 1.88% below Q4 for IQ3_XXS, 14.11%
below for IQ3_S and 1.38% below for IQ4_XS. MTP decode is 2.89% above Q4 for
IQ3_XXS, 4.26% below for IQ3_S and 5.28% below for IQ4_XS. AR prefill is
7.46% (IQ3_XXS), 8.21% (IQ3_S) and 7.11% (IQ4_XS) below Q4; MTP prefill is
7.25%, 7.97% and 6.35% below. The deep MTP cells time the multi-row
verification forward because the copied prompt-lookup proposals bypass the
draft head.
The depth-32768 cells are same-state bracket pairs in the fast host state,
where the Q4 control reads about 1628-1634 t/s in AR prefill, 34.1-34.2 t/s
in AR decode, 1569-1577 t/s in MTP prefill and 132.0-132.7 t/s in MTP
decode. The slower state drops the Q4 control by up to a fifth while the
target lanes move less, so a pair that spans both states is not comparable.
IQ4_XS measurements describe a separate quantization and carry no parity
threshold.

The depth-32768 ordering places IQ3_XXS and IQ3_S AR decode 1.88% below and
14.11% below Q4, AR prefill 7.46% and 8.21% below, MTP prefill 7.25% and
7.97% below, and MTP decode 2.89% above and 4.26% below. In the
prefill pass the routed gate/up pair runs at parity with the control
(301 ms against 296 ms); the IQ3_S excess sits in its dense and
shared-expert routes, not in the pair stage. Within the dense routes the
K-quant/IQ `ssm_in` projection runs at 28.4 TF/s and the same kernel over
F16 weight rows reaches 32.9 TF/s on the same shapes, so the per-sub-block
decode bounds the recoverable route time at about 22 ms of the 1.47 s
prefill pass. Both lanes place their shared expert on the side stream, and
the GSQ mixes keep it there in decode. The IQ3_S decode gap is kernel time
in the wide verification cycles, the IQ4_NL routed down and the BF16
hyper-connection chain described under Decode.

### Decode

- Decode execution: BF16 HC-down runs one grouped wide grid over the batch's
  eight-row groups. Below sixteen
  rows Q5_K/Q6_K dense projections and heads run grouped eight-row vector
  waves; from sixteen rows they reuse each weight row across the group with
  exact lane-partial integer WMMA at about twice the eight-row Q5_K
  throughput and above the eight-row Q6_K throughput on the production dense
  and head shapes, below the control's Q8_0 integer-WMMA batch path. The iq3-s
  Q6_K head at those widths moves 2.6 GB in 22.1 ms (118 GB/s) against
  196 GB/s for the same run's eight-row head calls and the 216 GB/s measured
  peak, so the sixteen-token head has bandwidth headroom; per token it
  is 1.21x cheaper than the eight-row groups. The routed stages are together
  faster than the control's; within the down stage the IQ4_NL K=640 calls
  use the bounded row-slice order described under routed experts to limit
  weight re-reads across slot groups.
- Q6_K verification widths: in the deep MTP trajectory (verification widths
  8, 8, 8, 8, 16, 16, 32, 32) the sixteen-token Q6_K tile carries 340 calls
  and 95.4 ms, 9.1% of the generation span, one tile per 16-row cycle and two
  per 32-row cycle; the shared-expert Q6_K gate/up pair and the eight-row
  chains keep eight-row groups (49.4 ms). Widths 16 and 20 fill one tile
  exactly or leave a four-row tail, so a 32-token tile cannot serve them, and
  the exact tile alternatives measure slower at those widths. Q6_K dense and
  head verification is a width boundary.
- Decode limits: standalone saturation measurements per format, using the
  true GGUF block layouts and a CPU dot-product check for each measurement,
  give a practical DRAM read peak of 216.2 GB/s. The Q6_K head MMVQ reaches
  98-100% of it, leaving little bandwidth headroom in that measured shape
  (the control's Q8_0 head moves more bytes per token at the same peak).
  The low-bit expert MMVQs reach 85-95%
  of the maximum measured bandwidth of that format (512 experts in
  use, paired gate/up: Q2_0 214, IQ4_NL 211, Q4_K 211, Q5_K 211, Q6_K 213,
  IQ4_XS 208, IQ3_S 153, IQ3_XXS 138, IQ2_S 118, IQ2_XS 110, IQ2_XXS
  102 GB/s; down: IQ4_NL 212, Q2_0 185). Q2_0 and IQ4_NL reach the DRAM
  peak. The IQ2/IQ3 family stays below it because its vector dot products
  decode through a per-lane grid lookup table. Those rates characterize the
  measured decoders, not a lower bound on every exact implementation or on
  multi-row verification. Another costly decode shape is the BF16 `hc`-down
  16-bit GEMV (629 MB at 84 GB/s, against the control's Q8_0 320 MB at
  182 GB/s). Its two-rows-per-wave form reaches 116 GB/s with a cold cache;
  the faster double-tile variant is not worth the extra code.
- Deep MTP verification: verification chains of up to eight rows take the
  single-session mixer; longer chains (the copied-32K trajectory reaches 16
  and 32 rows) take the batch mixer, which runs the combine, BF16 down,
  SiLU, BF16 up and mix epilogue as separate kernels at every width. Those
  launches are hidden behind the GPU work: a graph replay of the same chain
  is within 0.6% of eager submission at 1-32 rows. The chain is bound by the
  BF16 down projection, which moves its 6.55 MB of weights at 74-88 GB/s at
  2-32 rows (117 GB/s at one token) while the same bytes run at
  150-190 GB/s in the up projection. At depth 32768 the IQ3_S and IQ3_XXS
  deep MTP decode cells sit 4.26% below and 2.89% above Q4. IQ4_NL reads
  each expert's K=640 weights once per two-token wave and measures about
  twice the IQ3_XXS Q2_0 down, which uses four-token waves.
- A shared expert with quantized weights runs on the side stream beside the
  routed experts in decode when startup calibration selects the overlap. In
  the 8-row verification cycles it hides about 5 ms of projection work per
  cycle on the Q8_0 set. The calibration covers the low-bit shared experts
  too and enables the decode weight prefetch for their models. Deep MTP
  verification widths (16 and 32 rows) keep the serial dispatch.

### Prefill

- In a warmed 2048-token append at depth 32768, routed gate/up accounts for
  301 ms on IQ3_S (IQ2_S 112 in 20 layers, IQ3_XXS 124 in 17, IQ3_S 65 in 10)
  and 296 ms on Q4 in 47 layers, so the pair stage is at parity with the
  control and takes 18% of the pass. Routed down accounts for 167 ms (IQ4_NL
  141, Q2_0 26) and 154 ms (Q5_1). Every quantized shared expert, low-bit
  mixes included, runs on the side stream beside the routed pair: the side
  stream carries its gate/up projections and SwiGLU calls, and both streams
  stay busy through the pass.
- The IQ2/IQ3 routed gate/up pair is decode-bound. On the synthetic 128-row
  expert tile the pair stage streams its useful weight bytes at 71-100 GB/s
  at 2,048 tokens and 94-147 GB/s at 128 tokens, against 161 and 204 GB/s
  for Q4_K; these formats never reach the 218 GB/s measured DRAM peak, and
  IQ2_S is the slowest per byte despite its smaller blocks. Every measured
  exact decode alternative (packed alphabets, sign-mask lookup, signed-grid
  lookup, LDS grid staging, two-chain dots, compact-list grids, singleton
  splits, tile-first liveness, double-buffered activation staging and the
  transient activation fetch order) is flat or slower. An exact
  integer-WMMA decomposition has no matrix-rate headroom: the int8 and fp16
  WMMA forms carry the same 16x16 result tile and share the instruction's
  issue rate: a four-chain probe measures 57.0 TOPS against 54.9 TFLOPS, and
  an independent eight-chain probe reaches 1,824.8 TOPS against 1,758.6
  TFLOPS, the per-SIMD issue limit for both. Applying the per-32 scale after
  the integer dot adds an integer-to-float conversion and fused
  multiply-add per accumulator element and token tile, where the F16 route
  folds the scale into the weight fragment once per K32 and reuses it for
  every live token tile; the exact int8 inner loop measures 2-6% slower at
  the same WMMA count and bytes.
  A pre-decoded int8 or F16 weight form would read 1 or 2 bytes per element
  and take 7.7 or 15.4 ms per layer at the DRAM peak, against 6.5-7.5 ms for
  the compact forms.
- The BF16 hyper-connection down projection runs an exact F16 WMMA path
  against the control's Q8_0 int8
  path; the routed gate/up pair and down projection run exact low-bit
  register decode; mixed-type SSM and attention layers decode each
  projection in its own format; and the PLE is BF16. Measured component
  alternatives include flat or slower exact routes and a slower approximate
  int8 route. At the prefill shape the BF16 hyper-connection down is
  staging-structure-bound, not byte-bound: a row-fastest block order that
  removes the repeated activation reads leaves the stage unchanged, and an
  F16 weight pre-conversion stays under 2 ms.
  Kernel-family differences are not additive role penalties: the control's
  HC down belongs to its int8 family, and fused SSM projections include
  convolution work.
  The BF16 hyper-connection down projection uses 128-row × 128-token tiles
  at 1,024 or more tokens and 64-row × 128-token tiles below that, with
  F16-staged weights, a 32-half activation pad and two K16 accumulator
  chains. The wide tile is dispatched only at 1,024 or more tokens; smaller
  widths keep the 64-row plan and packed activation rows. The BF16 up
  projection uses the spill-free 128-row fused mixer tile for wide inputs
  and the 256-row × 16-token unquantized tile at 1-8 tokens; from nine rows
  the batched projection route narrows every activation row once and issues
  one call for the whole batch. In the batched PLE projection, a BF16 key or
  value matrix with at least 2,048 output rows narrows the embedding rows
  and calls `UnquantizedF16Gemm`. The BF16
   small-K projections (PLE, the indexer after K-quant/IQ attention and
   the non-fused mixer up) use the
  128-row tile at 512 or more tokens. Quantized dense
  projections decode into F16 tiles, while the GDN producer supplies
  contiguous F16 activation rows at widths below 1,024 and rows with the
  padded pitch at 1,024 or more tokens. The wide WMMA attention kernel
  supplies the Q4_K, Q5_K and Q6_K attention-output projections the same
  way. The same padded norm rows feed the hyper-connection down and up
  epilogues. Depth-0 throughput differences are advisory; their spread
  follows run noise and the control's own depth-0 rate and does not
  indicate a different dispatch path.
- The Q5_0 routed down projection measures 4.12–4.14 ms on a synthetic
  pp2048 expert layer. The independent routed operator checks cover the
  Q5_0 F16 route at 16-, 48-, 64- and 128-token tiles and pin its output
  against the separate projection and CPU-dequantized reference.

### Rejected options

- A side-stream launch of the mixed-type GDN Z projection. The Z rows feed
  only the output norm, but the side lane already carries the shared expert
  and a 2048-token prefill keeps the main stream at about 96% busy: the same
  Z launch moves about 55 ms off the main stream, adds about 90 ms to the
  side lane and leaves matched paired results flat (within 0.3%), with the
  profiled forward span 1.7% longer. The stacked projection keeps its Z
  split because it owns both halves of the launch and delays no separate
  consumer.
- Converting the BF16 hyper-connection down weights to F16 at load: at
  2048 tokens the [320,10240] padded BF16 route measures 0.595 ms per
  launch against 1.279 ms for the F16 route and 0.833 ms for unpadded BF16,
  with identical output bytes. The mixer keeps the file's BF16 type.
- Integer-WMMA/scale decomposition for the IQ2/IQ3 routed pair: the int8
  WMMA carries the same 16x16 result tile as the fp16 form at the same issue
  rate, and applying the per-32 weight and activation scales after the
  integer dot costs more per token tile than the F16 fragment conversion it
  removes. The Prefill section carries the measured rates and the
  pre-decoded-form bandwidth bound; the compact grid decoders stay.
- A halved token tile for the IQ2/IQ3 routed pair to reach two or three
  resident blocks per CU: a 64-token half of the 128-token tile (grid.y
  doubled, a half past the bucket's rows returns before touching weights)
  lowers IQ3_S from 165 to 118 VGPRs at 256 threads and to 134 at 128
  threads, with zero spills, but measures 7.91-7.94 ms and 7.74-7.81 ms
  against 7.15-7.40 ms on the synthetic 2048-token pair with identical
  hashes. The halved tile doubles the decode per token and reads an expert's
  weights about 1.2 times per 128-token tile at 2048-token routing, which
  outweighs the second or third resident block.
- Options that measure slower (not built, and why): the HC up conversion is
  not limited by conversion throughput (`v_cvt` is 2.8% of the kernel body;
  an F16-weights variant of the same shape runs 3.2x faster on 1.9x the
  bytes, so the remaining cost is the staging structure at k=320 plus the
  format's bytes). There is no bit-field conversion path. The dense
  compact-Q8 int8 WMMA route (per-lane decoders, 256-row stack geometry)
  loses its first A/B comparison: IQ4_XS stacks run at 26.0 TF against the
  F16 route's 30.0, Q6_K at 20.1 against 28.3, and Q4_K at 21.4 against 28.3
  (a BM=128 variant measured 856 against 1108 tokens/s). The
  per-accumulator-element fixups cost more than the 2x int8 WMMA rate gains.
  The routed compact-Q8 path depends on this route and is not built. The
  BF16 hyper-connection down projection [320, 10240] keeps the 64×128 tile
  with 64-element K stages below 1,024 tokens and the 128-row tile at 1,024
  or more tokens. A 32-token/256-element-stage variant measures
  about 180 ms and a 128-token/128-element-stage variant about 160 ms,
  against 158 ms in the warmed pp2048 forward pass. The smaller token tile
  multiplies BF16-to-F16 weight staging per token, and at 128 tokens the
  halved barrier count does not offset the larger stage. The register-held
  weight path for SSM projections is Q8_0-only. The register variant
  measures 53.9-54.3 ms (iq3-xxs) and 70.2 ms (iq3-s) on the warmed pp2048
  forward pass, against 48.7-49.2 and 66.2 ms with LDS staging. The half-wave
  exchange costs sixteen lane permutes per K32 block, where the staged path
  costs twelve LDS instructions, and the low-bit decode itself requires the
  LDS round trip.
- A row-fastest block raster for the BF16 wide mixer down `[320, 10240]` at
  1,024 or more tokens, which runs a token tile's row blocks back to back so
  its activations stream once instead of once per row block, keeps the tiles,
  K order and results. The HC-down stage stays flat and a matched pair moves
  -0.76% / +0.53%, so the stage is not activation-traffic bound. The
  `(token, row)` block order stays.
- A GEMM-local Q6_K decoder that keeps the six-bit codes unsigned and uses
  a 1056 F16 magic removes 6.2% of the `[2560,6144]` kernel's VALU
  instructions but leaves the complete projection and whole-model prefill
  unchanged: the 28-call padded SSM output stays flat within run noise, the
  11 contiguous attention output calls do not improve, and the dense family
  is not the iq3-s residual. The signed-byte decoder stays.
- The 64-row narrow tile and the BK=2/WM=8/WN=1 plan are slower for the
  K-quant/IQ dense route. At 2048 tokens the narrow tile reads 4.6-4.7 ms
  against 3.8 ms for the 512-row K/V and indexer projections and is flat at
  640 rows (24.5 against 24.7 ms). The BK=2 plan is flat at the 13312-row
  attention stacks (18.3 against 18.1 ms) and 2-13.6% slower on the separate
  6144-, 10240- and 12288-row projections, worst for IQ4_XS at 12288 rows
  (16.9 against 14.9 ms). The 256×128 tile with one K block per stage and
  four-by-two wave groups keeps every quantized dense shape.
- Transient F16 staging for the BF16 hyper-connection down projection is
  slower: converting each [320, 10240] matrix into one reusable F16 scratch
  per call adds a 6.25 MiB read and write per mixer, and the full 96-mixer
  chain at pp2048 measures 6.5% slower than the direct BF16 route (16 token
  tiles amortize one conversion); at 2,049 tokens it measures 9.7% slower.
  The direct route rounds BF16 rows to F16 as each tile is staged and keeps
  the matrix read once per tile.
- Q8_0 hyper-connection down re-quantization: converting the BF16
  hyper-connection down matrices to Q8_0 would save about 28 ms of deep
  prefill (1.8%) and 0.54 GiB, but it is incompatible with the pinned BF16
  hyper-connection bytes and the exactness contract. The exact BF16 F16 path
  stays.
- A fused BF16 hyper-connection mixer for decode and verification widths has
  no throughput to recover: the separate chain's launches are hidden behind
  the GPU work and a graph replay of the exact chain measures within 0.6%
  of eager submission at 1-32 rows. The chain is bound by the BF16 down
  projection (74-88 GB/s at 2-32 rows, 117 GB/s at one token) and the up
  projection (150-190 GB/s for the same bytes); the combine, SiLU and mix
  epilogue cost about 28 µs of the 161 µs per 32-row mixer, so fusion would
  only remove under 2% of the chain while touching the pinned combine and
  epilogue arithmetic. The separate chain stays.
- Expert-ordered quantization and scatter for the routed IQ4_NL down
  projection (39 of 48 iq3-s layers) measures a 2.5% shorter down stage (186.4
  to 181.7 ms over the 32K verification) and no whole-request gain
  (control-corrected -0.58% and -0.12% in alternating rounds). About 25% of
  the width-8 slot rows repeat an expert, but those weight rows are already
  cache-served. That width-8 result does not bound the wider verification
  cohorts: their slot groups revisit more weight blocks across the 32 MiB
  MALL, which is the locality the bounded row-slice sweep uses. The
  sweep is separate from this rejected sort-and-scatter route and changes
  only the order in which the plain two-row token-order waves visit row
  blocks. At the 32-token verification width the same route measures 9.8%
  shorter IQ4_NL down kernels and 8.4% shorter mixed down stage (2.36% over
  the eight-cycle trajectory); the whole-request rounds measured no gain, so
  the stage saving does not reach request time.
- A grouped down launch for the routed IQ4_NL down projection consumes the
  compact expert list and decodes each 16-weight fragment once per group.
  The 32-token verification width holds 127-134 distinct experts in 320 slot
  rows, so a group averages 2.5 rows; the grouped loop measures 3.7% faster
  at that width, 0.6% slower at 33 tokens and 10.4% slower at 16 tokens.
  A fragment dot rounds one multiply differently from the scalar
  function-pointer dot (1-4 ULP) unless the final multiply stays separate
  from the accumulator. At 64 tokens a group averages 4.5 rows and the
  grouped loop measures 27.3% faster, but no verification width reaches it.
  The eight-warp token-order block with the 256-row slice stays.
- Dense multi-token fragment reuse: the compiler already hoists each weight
  fragment's decode out of the token loop. The main loop is a constant
  decode base plus a per-token dot cost (Q4_K 84 + 53 per token, IQ3_S
  851 + 41 per token at the [640,2560] shape). An explicit fragment form
  leaves Q4_K's kernel within one instruction; on IQ3_S the eight-row loop
  has 22 fewer instructions at 83 VGPRs instead of 60. The plain token loop
  stays.
- Sixteen-token dense-vector reuse: the Q5_K/Q6_K dense-vector kernel at a
  16-token batch width is byte-identical to two eight-row groups but slower
  at the 16- and 20-row verification widths. Q6_K runs 12-27% slower on the
  dense shapes and 12-17% slower on the head; Q5_K runs 2-11% slower on the
  dense shapes at both widths, except +2-3% on the [2560,6144] width-16 cell
  and +2% on the head at width 16 (flat at 20). The clear wins are at 32-64
  rows only. The 16-token body stays spill-free but executes 12-27% more
  instructions per token than the eight-row form and has 8 resident waves
  for Q5_K against 12. The eight-row groups stay below sixteen rows and for
  every other format.
- Packed IQ2/IQ3 grid alphabets: 2-bit IQ2 codes and 4-bit IQ3 codes
  expanded with multiply/mask spreads and `V_PERM_B32` gathers decode
  exactly, but standalone decode stays at 0.05-0.07 ns/sub16 (the
  byte-grid form reads 0.05) and the real IQ2_S/IQ3_XXS/IQ3_S routed
  gate/up pair runs 0 to 12.5% slower at 32, 64 and 128 rows. The constant
  cache already serves the byte-grid loads, so the added expansion costs
  more than the narrower entries save. The byte-grid decoders stay, and the
  routed low-bit gate/up stage is format-bound.
- Packed IQ2/IQ3 sign negation with XOR and per-byte increments matches
  32,512 independent byte-level cases and the synthetic routed-output hashes,
  but its 2,048-token gate/up timings overlap the existing IQ3_XXS timings
  and are slower for IQ2_S. The existing sign path stays.
- Issuing the next activation loads before low-bit weight decoding in the
  routed pair preserves the routed operator checks but does not improve the
  synthetic 2,048-token gate/up stage. IQ3_XXS measures 7.11/6.88 ms against
  7.37/6.93 ms; IQ2_S measures 7.47/7.55 ms against 7.54/7.63 ms. The
  existing fetch order stays.
- Staging the IQ3_XXS grid in each routed-pair block's LDS preserves the
  routed operator checks but leaves the synthetic 2,048-token gate/up stage
  essentially unchanged: 7.158/7.155 ms against 7.145/7.149 ms. The existing
  device-grid reads stay.
- An IQ3_XXS signed-grid lookup uses a 16 KiB table indexed by grid code and
  four sign bits. All 4,096 words match an independent byte formula and the
  routed operator checks pass, but the synthetic 2,048-token gate/up stage
  measures 6.985/7.163 ms against 6.831/7.034 ms. The magnitude-grid and
  sign-application path stays.
- A 16-entry sign-mask lookup for the IQ2_S and IQ3_XXS routed pair passes
  an independent byte-sign oracle and the routed operator checks, but
  synthetic gate/up and real-model prefill screens show no stable gain.
  The existing sign-mask expansion stays.
- Low-bit routed gate/up tile-first liveness, checking each stage's live
  token tiles once, preserves the routed operator checks and the synthetic
  output hashes. The dominant IQ2_S gate/up measures 7.560/7.465 ms against
  7.432/7.395 ms, IQ3_XXS is flat and IQ3_S is modestly faster. The
  existing per-tile checks stay.
- Double-buffered low-bit routed activation staging in LDS preserves the
  synthetic output hashes. IQ2_S and IQ3_XXS are mixed or flat; IQ3_S
  gate/up measures 7.654/7.679 ms against 7.512/8.037 ms. The single
  activation stage stays.
- Packed IQ4_NL shared-down staging, which loads one block ahead and
  delays nibble decode to the LDS commit, measures 110.58 ms summed on the
  shared down against 150.98 ms for the per-half lookup route. The matched
  two-depth IQ3_S prefill moves -0.43% / +0.83% because the shared down
  overlaps routed work; the per-half lookup stays.
- Running the mixed-type SSM gate on the existing side stream preserves
  the deep completions and trajectories but moves matched two-depth IQ3_S
  prefill by -0.38% / +0.96%. The separate launch stays.
- Iterative-ILP scheduling on a standalone Q6_K sixteen-token verification
  tile preserves finite output bytes on the real [6144,2560] projection and
  [248320,2560] head at 16 and 20 rows. The projection measures 104.04/151.75
  µs against 102.80/151.20 µs; the head measures 4123.02/6531.22 µs against
  4111.10/6533.74 µs. The production scheduling stays.
- Four-lane reduction of the Q6_K sixteen-token tile preserves the original
  32-partial FP32 tree and matches the real-weight output bytes, but measures
  slower at widths 16 and 20 on both the [6144,2560] projection and
  [248320,2560] head. The one-thread-per-output reduction stays.
- Separate single-token IQ expert groups in short verification are slower
  for synthetic IQ3_XXS mixed routing at widths 4 and 8 and for IQ2_S
  mixed routing at width 4. IQ2_S at width 8 gains 2.4–2.8% on mixed
  routing but loses 1.1–3.2% on disjoint routing. The existing grouped
  route stays.
- A 64-row compact-list grid for wide IQ gate/up groups measures 2.47–4.28%
  slower for synthetic IQ2_S mixed routing at widths 16 and 20; IQ3_XXS is
  flat or slower. A width-20 spread route with repeated experts is slower for
  both types. The 32-row grid stays.
- Two independent integer dot chains per IQ3_XXS fragment preserve the
  synthetic grouped-output bytes. Width-8 disjoint routing measures
  0.53–0.69% faster, while mixed routing is flat and shared routing is
  0.18–0.43% slower. The single chain stays.
- A combined IQ3_XXS two-chain dot, width-8 IQ2_S singleton split, IQ2_S
  and IQ3_XXS prefill sign-mask lookup, and Q6_K iterative scheduling show
  mixed deep iq3-s timings across alternating comparisons. One depth-0
  decode outlier has an identical completion and draft trajectory; its cause
  is unknown. The existing paths stay.
- Mixed-type SSM and attention launch fusion: one block-uniform launch over
  the 16384-row SSM stack or the 13312-row attention stack does not pay for
  itself. With one type on both sides, so only the launch structure differs,
  the SSM form gains 0.12-0.23 ms per layer for Q4_K/Q5_K/Q6_K and about
  zero for IQ4_XS; the attention form gains 0.7-0.9 ms per layer for
  Q4_K/Q5_K/Q6_K but loses 1.2-1.7 ms for IQ4_XS/IQ3_S. Weighted by the
  mixed layers, the SSM gain is 3.5 ms (iq3-xxs) / 3.7 ms (iq3-s) and the
  attention change is -5.8 ms (iq3-xxs) / -1.5 ms (iq3-s). The separate
  launches stay.
- F32 expansion and F16 pre-conversion of the BF16 small projections:
  storing the BF16 small-K weights as F32 is exact, but the SGEMM route
  measures 41.8 ms on [10240,2560] at 2,048 tokens against 5.2 ms for the
  BF16 tile, and the other group shapes scale the same way. An F16 upload
  copy is byte-identical only where the wide route already stages to F16;
  the decode-width `SmallGemm` path widens BF16 exactly, so an F16 copy
  changes subnormal-weight results. The wide copy measures under 2 ms of
  whole-request gain. The 64x256 BF16 tile is slower than the 128x128 form
  at 2,048 tokens (4.0-4.1 against 3.3-3.4 ms on [10240,2560]); the
  256x128 tile spills 380 B of scratch with more than 200 spilled VGPRs.
  The 128x128 BF16 tile stays for the small-K group at 512 or more tokens.

## Vendored-code obligations

`src/families/qwen/qwen4exp_mmq/VENDOR.md` records everything that must be re-applied
when the vendored code is updated:

- Q2_0 additions to `ggml-common.h`, `mmq.hpp`, `vecdotq.hpp` and
  `common.hpp`.
- The `__fadd_rn`/`__fmaf_rn` pinning of every shared MMQ vector-dot
  accumulation, for chunk-width exactness.
- The Q6_K MMVQ vec-dot's packed signed-byte decode (add `0x60606060`, XOR
  `0x80808080`) in `vecdotq.hpp`.
- `mmq_args::mmq_x_request` with the host-side
  `dense_tile_cols`/requested-width selection; the routed tile-width path
  uses it.
- `quantize_silu.{hpp,hip.cpp}` (gufo-owned, not vendored) takes the gate
  and `x_up` rows during down-projection quantization. The plain vendored MMQ
  quantizer takes no `x_up` argument.

Policy: keep edits to vendored `mmq.hpp`/`ggml-common.h` at or near zero;
re-imports must re-apply the recorded blocks.

## Known quirks and accepted limitations

- `weights.cpp` `FormatOf` block geometry duplicates
  `core::QuantizedBlockElements`/`QuantizedRowBytes`; this is an intentional
  duplicate and the values agree.
- Q2_0 uses type id 42; keep its format handling isolated in the quant layer.
- Multi-session batched decode keeps eight-row dense waves: the adapter's
  quantized formats group their full rows in one launch, while the
  unquantized matrices (except the grouped BF16 hyper-connection projections
  and the wide BF16 PLE route) and the shared-expert gated vector path keep
  their chunked calls (see above).
- `GdnRowSplitKernel`'s 112 B of scratch belongs to upstream code, not this
  feature.
- `GatedDenseBatch` executor-level coverage comes from session replay.
- MTP depth-0 greedy traces are advisory: token ids can differ per model, per
  binary and between runs of one binary while the produced text is identical
  (the borderline-argmax case; accepted).
- Prefill chunk splits are bit-exact against an unsplit pass at every
  boundary.
- The full test suites have a known seeded-sampling borderline case: the
  session-replay cache, lookup-batch and `--mtp-audit` candidate checks can
  flip between process runs. They pass on rerun; within a prompt build and
  path the logits are bit-identical, so this is sampling-boundary noise, not
  a numerics problem.

## File map

| Area | Files |
| --- | --- |
| Type layer | `src/formats/gguf/cpp/gguf_reader.hpp`, `src/runtime/quant/ggml_dequant.{hpp,cpp}`, `src/runtime/quant/ggml_dequant_gsq.cpp`, `src/runtime/quant/ggml_gemm_gsq.{hpp,cpp}` |
| Loader | `src/families/qwen/qwen4exp_model/weights.cpp`, `weights_gsq.hpp` (`WeightFormatOf`, role allowlists), `src/families/qwen/qwen4exp_engine/rocm/device_model.cpp` (upload checks, `Stack`, `kTailMargin`), `src/runtime/hip/buffer_sink.hpp` (`BufferSink`, `CountingSink`, `TakeBuffers` walk) |
| Adapter (gufo-owned) | `src/families/qwen/qwen4exp_mmq/{qwen4exp_mmq.h, qwen4exp_mmq.hip.cpp, mmvq.hip.cpp, quantize.hip.cpp, quantize_silu.hip.cpp, quantize_silu.hpp, bf16_head_screen.hip.cpp, q6k_head_screen.hip.cpp, q6k_planar.hpp}` |
| Vendored MMQ | `src/families/qwen/qwen4exp_mmq/{mmq.hpp, mmvq.hpp, vecdotq.hpp, common.hpp, ggml-common.h, mmid.hip.cpp, quantize.hip.cpp, …}`, `VENDOR.md` |
| Shared decoders | `src/families/qwen/hip_common/quant_ops.hpp` (`DecodeQuantSub16`, IQ2/IQ3 grid-group decode) |
| Executor / dispatch | `src/families/qwen/qwen4exp_engine/rocm/{executor.cpp, executor_gsq.hpp, executor_internal.hpp, executor_layers.cpp, executor_passes.cpp, executor_prefetch.cpp, executor_screen.cpp, step_reader.cpp, kernels_step_reader.hip.cpp, side_launch.hpp}`, `step_reader.hpp`, `engine_screen.cpp`, `screened_row.hpp`, `mask_builder.hpp`, `src/families/qwen/qwen4exp_engine/rocm/batch.cpp` |
| Other kernels | `kernels_common.hip.hpp`, `kernels_gsq_common.hip.hpp`, `kernels_gsq.hip.cpp` (`KQuantWmmaType`, `RoutedF16Type`, `HcCombineMoeF32`, `NarrowBf16Weights`), `kernels.hip.cpp` (`PrefetchRangesKernelLaunch`, `RestoreGdnLayers`, `DenseF16GEMMKernel`/`UnquantizedF16Gemm`, `HcDownF16SiluGemm`, `AttentionF16Gemm`/`AttentionMixedF16Gemm`, `DenseQuantF16SsmGemm`/`SsmConvBoundaryKernel`, `SmallGemmKernel`, `SmallGemmWideKernel`/`SmallGemmWideBatch`), `kernels_regw_gemm.hip.cpp`, `kernels_routed_gemm.hip.cpp`, `w8a8_wave64.hip`, `moe_wave32.hip.cpp` (Q4_K grouped batch), `bf16_prefill_wave64.hip`, small-batch waves under `src/families/qwen/kernels/` |
| Operator tests | `tests/families/qwen/qwen4exp/*_test.cpp`, `mtp_audit.cpp`, `mixed_steering_checks.{hpp,cpp}`, `gpu_probe.cpp`, `reference_probe.cpp`; model suites in `src/models/qwen38_flash_next/tests/` |
| Core quant tests | `tests/runtime/quant/ggml_dequant_test.cpp`, `tests/runtime/quant/ggml_gemm_parity_test.cpp`, `src/models/qwen/tests/gemm_route_test.cpp` |
| Scratch allowances | `tools/ci/kernel-resources.json` |
| Benchmark and profiling tools | `tools/bench/`, `tools/prof/prof.py`, `tools/prof/isa_mix.py` |

## AI assistance

The GSQ-RCO weights support was implemented primarily by AI coding agents.
