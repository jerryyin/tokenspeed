# DeepSeek V4.1 decode monokernels (design)

These kernels run DeepSeek V4.1 Flash's decoder layers for decode and
DSpark verify steps of 1 to 48 rows (8 requests of a 6-token verify chain) as
two persistent launches a layer, K1 and K2, with a third, K2i, on the 8
indexer layers. TP4 comes first, TP2 next (attention TP2, then attention DP2
over MoE TP2); the DSpark draft's three layers run the same K1 / K2 later.
They use the building blocks in [`../README.md`](../README.md) and follow the
invariants of [`docs/design/monokernel.md`](../../../../../../docs/design/monokernel.md).

Modules and the tests that cover them (all under
`tokenspeed-kernel/test/amd/gfx950/ops/monokernel/`; a `_compile` test builds
for gfx950 without a GPU, a `_gfx950` test runs on the GPU):

| module | stages / role | tests |
|---|---|---|
| `dims.py`, `layers.py` | per-rank dimensions, architecture check, row bound; each layer's launches, tag slots, scratch areas | `test_deepseek_v41_dims.py` |
| `seam.py` | the mHC seam: `slice`, `norm`, `mix`, `gate` | `test_deepseek_v41_seam_gfx950.py` |
| `front.py`, `k1.py` | K1 attention front (`qkv_a`, `q_norm`, `kv_insert`, `wq_b`); the front alone and seam + front as one launch | `test_deepseek_v41_front_gfx950.py`, `test_deepseek_v41_front_compile.py` |
| `attn.py` | K2 `attn_split`, `attn_combine` | `test_deepseek_v41_attn_gfx950.py`, `test_deepseek_v41_attn_compile.py` |
| `wo.py` | K2 `wo_a`, `wo_a_quant`, `wo_b`, `wo_b_sum`, `attn_reduce` | `test_deepseek_v41_wo_gfx950.py`, `test_deepseek_v41_k2_gfx950.py` |
| `route.py` | K2 `router`, `route` | `test_deepseek_v41_route_gfx950.py`, `test_deepseek_v41_route_compile.py` |
| `shared.py` | K2 `sh_gate_up`, `sh_act`, `sh_down` | `test_deepseek_v41_shared_gfx950.py`, `test_deepseek_v41_shared_compile.py` |
| `experts.py` | K2 `ex_quant`, `expert_ug`, `expert_down`, `moe_push`, `moe_reduce` | `test_deepseek_v41_experts_gfx950.py`, `test_deepseek_v41_experts_compile.py` |
| `k2.py` | K2 launches: each stage group alone, and attention -> `wo_a` -> `wo_b` -> all-reduce -> FFN seam (-> MoE, `moe=True`) chained | `test_deepseek_v41_k2_gfx950.py`, `test_deepseek_v41_attn_compile.py` |
| `k2i.py` | K2i: `pack`, `score`, `select_part`, `select_merge` (+ `block_max`, `block_part`, `block_merge` on the candidate source) | `test_deepseek_v41_k2i_gfx950.py`, `test_deepseek_v41_k2i_compile.py` |

Not built yet: `compress`, `index_q`, `tap` (K1); see
[Build order](#build-order).

## Why two launches, not one

The step is launch- and sync-bound: at TP4 batch 1 (6 verify rows) the regular
path runs 30 to 45 dependent kernels and two graph all-reduces a layer, far
above the layer's byte floor; the three reference engines run this model and
GPU with persistent per-layer kernels. One launch a layer is not possible on the indexer layers: the
selection (a top-k over the history) must finish before the attention reads
its rows, and a persistent kernel cannot grid-synchronize on a row-dependent
top-k without stalling every CU. So the attention is split at the query: K1
ends with the rotated query and the KV writes, K2 starts with the attention.
Every layer uses the same split, so the indexer layers only add K2i.

## Contract

- A layer launch pair is a drop-in for `DeepseekV41DecoderLayer.forward` in a
  decode forward (`models/deepseek_v41.py`). In: `hidden` (the previous FFN's
  reduced output, BF16 `[M, 5120]`), `residual` (BF16 `[M, 4, 5120]`),
  `pre_mix` (FP32 `[M, 4]`, the previous seam's pre) and the pending
  `V41HCPost` (`post` `[M, 4]`, `comb` `[M, 4, 4]`; none on a settled input).
  Out: the residual after the FFN seam, the FFN seam's pre, and a `V41HCPost`
  of the MoE output (already reduced: `reduce_group` is None) with the FFN
  seam's post and comb. These are the regular layer's boundary tensors, so
  the regular ops between layers (Engram, the DSpark tap, the final head) are
  unchanged.
- What crosses K1 -> K2i -> K2 inside a layer lives in the model's monokernel
  state (`start_step` / `finish_step`), not in the layer's return values:
  the settled residual, the rotated query (`[M, heads, 512]`, as the regular
  attention's `q` input), the attention seam's (pre, post, comb), and on
  index layers the index query and the selection. Each is a fixed device
  buffer (graph-safe) written by one launch and read by the next after the
  kernel boundary, so no tag is needed across launches. This is an extension
  of the "parts" rule of the design doc (a layer's parts hand over the
  regular attention's own intermediate values, not only residual state).
- Caches: the regular path's, in place. SWA rows are TokenSpeed's 528 B
  records (512 E4M3 values and an E8M0 scale per 32, page-planar, 64-row
  pages), compressed rows the 288 B records (512 E2M1 values and an E4M3
  scale per 16), the index keys
  the FP4 index plane of `ops/gfx950/attention/dsv41/indexer.py`, and the
  compressor's ring state as `write_compressor_tail` keeps it. Prefill, the
  regular decode and the monokernel follow each other on one request.
- Rows: request-major, chain 1 (decode) or 6 (verify of 5 drafts). K1
  writes every row's SWA record to the cache and K2, the next launch, reads
  it there, so a verify's own tokens' rows reach the attention through the
  cache (the kernel boundary makes them visible); a stage that read another
  CTA's record within one launch would need the mailbox instead.
- Routing: V4.1 routes every layer with its learned gate (`sqrtsoftplus` +
  `gate.bias`, top-6, renormalized, x 1.5); it has no hash-routed layers
  (TokenSpeed's model refuses `num_hash_layers != 0`, and `dims.
  config_mismatches` too). Decode rows are text tokens, so `gate.bias_vl`
  (the image-token bias) never applies; a step with an image token keeps the
  regular path (it is a prefill row).

## Stages

Task counts at TP4 (`dims.tp(4)`), S = rows. "Replaces" names the regular
decode path's kernels and graph nodes. "Technique from" names the reference feature by
project, path and license; no code is taken, each stage is written in
TokenSpeed's Gluon framework (`mailbox.py`, `mx.py`, `bf16.py`, `plan.py`,
`schedule.py`, `warm.py`).

### K1: attention seam, attention front, KV insert (every layer)

| # | stage | tasks | computes | replaces | technique from |
|---|---|---|---|---|---|
| 1a | `slice` | 160 (32 cols x 4 streams) | fold the pending post into the residual (`mhc_post` order), collapse with the incoming `pre_mix`, partial `hc_attn_fn` projection and sum of squares of the settled residual | `mhc_post`, `mhc_apply_pre` of the attention seam | column-sliced seam: ATOM `kernels/attn_pre.py`, `kernels/mhc_cols.py` (MIT); vLLM `stages/seam.py` (Apache-2.0, from ATOM) |
| 1b | `norm` | S | sum the slices' squares, `attn_norm` RMSNorm, group-32 E4M3 quantization of the input (the `wq_a_wkv` activation quant) | RMSNorm + FP8 quant nodes | same |
| 1c | `mix`, `gate` | 160, S | the 24 mixes of the settled residual (the regular kernel's 160 decode K splits, then its split reduction) -> pre / post / comb (sigmoid, softmax, 20 Sinkhorn iterations) for this seam; off the critical path (only K2's FFN seam needs them) | `mhc_mixes` on the hc aux stream | vLLM `stages/seam.py` gate; ATOM attn_pre; the split itself is TokenSpeed's `gluon_mhc_mixes_*_gfx950` |
| 1d | `qkv_a` | column tiles (`front.gemv_tile`: 16 x 64 up to 16 rows, 28 tiles; 64 x 32 above, 56) x the regular GEMM's K splits (5 up to 32 rows, 4 at 33-48): 140 at 6 rows, 224 at 48, one round | FP8 GEMV of the replicated `wq_a_wkv` (1792 rows, K 5120) -> FP32 split partials | `gluon_mm_mxfp8_decode_gfx950` of `wq_a_wkv` | FP8 GEMV with the rows in the MFMA tile, split partials reduced by their consumer: ATOM `kernels/attn_pre.py`, `kernels/red.py` (MIT) |
| 1e | `q_norm` | S | split sum (split order) -> BF16 `qkv`; `q_norm` of the q latent (1280) to BF16 (the indexer's input), group-32 E4M3 + UE8M0 | `_rmsnorm_fp8_group32_ue8m0` | - |
| 1f | `kv_insert` | S | split sum -> BF16 KV row; `kv_norm` to BF16, RoPE of dims 448-511, the 528 B record (512 E4M3, an UE8M0 per 32) into its page in place | `_swa_rope_insert` (`write_decode_swa`) | TokenSpeed's own record and kernel |
| 1g | `wq_b` | heads x 512 / tile columns (128 at TP4 up to 16 rows, 256 above; one round) | FP8 GEMV of the rank's heads x 512 (K 1280, unsplit) -> BF16, RoPE of each head's last 64 dims (the tail tile takes its partner columns from its own accumulator) -> the padded query buffer `[R, 64, 512]` | `gluon_mm_mxfp8_decode_gfx950` of `wq_b` + `_rope_pad_query` | ATOM attn_pre `wqb` |
| 1h | `compress` (owners 2, 8, 14, 20) | 64 (16 of 1024 or 512 cols) | compressor projection (`wkv` / `wgate`, BF16), the ratio-2 gate or ratio-1 pass, the ring update, `wk` + `k_norm` of the completed entry, the 288 B global record and the FP4 index key | `_write_global_kv`, `write_compressor_tail` (the aux branch) | ATOM `kernels/compress.py` (MIT) |
| 1i | `index_q` (index sources) | 256 + 2 | indexer `wq_b` (4096 rows, FP8) of the q latent, RoPE, FP4 quantization; `weights_proj` (32 rows, BF16) of the normed input | index query nodes of `_prepare_decode_index` | ATOM `kernels/index_query.py`; sgl-amd-mono `gfx950/attention/index_query.py` (Apache-2.0) |
| 1j | `tap` (37, 38, 39) | S | `residual.mean(dim=1)` for the DSpark draft | the tap node | - |

### K2i: indexer score and selection (layers 2, 8, 14, 20, 24, 28, 32, 36)

| # | stage | tasks | computes | replaces | technique from |
|---|---|---|---|---|---|
| 2a | `score` | pages of the history (full: 2, 8, 14, 20) or of the candidate table (reindex: 24-36) | FP4 x FP4 index logits, combined over the heads with `weights_proj` as the regular scorer does; block maxima | `ops/gfx950/attention/dsv41/indexer.py` scorer + its launches | row-group FP4 scorer: ATOM `kernels/index_score_fp4.py`, sgl-amd-mono `gfx950/indexer/{k2i,score_fp4}.py` |
| 2b | `select` | S (+ candidate blocks on 20) | exact top-512 (and layer 20's 2048 x 8 candidate blocks), the regular top-k's tie rule | the top-k kernels of the decode index path | radix / counting exact top-k: ATOM `kernels/topk.py`, `mono/device/select.py` (MIT); sgl-amd-mono `gfx950/indexer/candidate_table.py` |

The selection equals the regular path's as a set; the test compares sets, and
the tie rule is pinned first (ties are the medium accuracy risk in the plan).

### K2: attention back, attention all-reduce, FFN seam, MoE, MoE all-reduce

| # | stage | tasks | computes | replaces | technique from |
|---|---|---|---|---|---|
| 3a | `attn_split` | S x splits of <= 640 keys | flash-decoding over the window (128) and the selection (512) in TokenSpeed's two records, one online softmax with the sink; 16 heads = one MFMA tile | `selected.py` attention + its reduce | split attention over the key table: vLLM `attention/back.py` (Apache-2.0); two-reader dequantization from TokenSpeed's own `selected.py` |
| 3b | `attn_combine` | S x 8 a live 16-head group (64 dims a task), S x 4 a padded one (128) | merge the splits, inverse RoPE, the regular path's group-32 FP8 quantization of the output | split reduce, inverse RoPE | ATOM `kernels/attn_post.py` `irq` |
| 3c | `wo_a`, `wo_a_quant` | 2 groups x tiles x the regular split-K (128 at 6 and 48 rows, 256 at 32), then one a row | grouped BF16 GEMV (2 groups a rank at TP4, 1024 x 4096 each; the regular `BLOCK_K` chain of 16x16x32 MFMAs), split sum, BF16, wo_b's group-32 FP8 quantization | `gluon_mm_a16w16_medium_gfx950` (grouped, `QUANT_OUT`) | ATOM attn_post |
| 3d | `wo_b` + push | 320 (16 rows) | FP8 GEMV of the rank's K share -> BF16 partial, put to every rank's peer region (system scope, tagged) | `wo_b` GEMM | framework peer puts (`mailbox.py`) |
| 3e | `attn_reduce` (folded into 3f's `slice` when the FFN seam is in the launch) | 160 | sum the ranks' partials in the regular all-reduce's order -> attention output | Iris one-shot all-reduce | rank-order exact sum: vLLM `stages/seam.py` reduce |
| 3f | `slice`, `norm`, `mix`, `gate` (FFN) | 160, S, 160, S | the FFN seam as 1a-1c with `hc_ffn_*`, the attention seam's pre / post / comb from 1c; `slice` t sums the ranks' partials of its 32 columns itself (3e folded in) | `mhc_post`, `mhc_mixes`, `mhc_apply_pre`, `ffn_norm` | as 1a-1c |
| 3g | `router` | 24 (16 rows) | BF16 gate GEMV, FP32 logits | `router_gemv.py` | vLLM `stages/router.py` |
| 3h | `route` | S | sqrt-softplus + bias, top-6, renormalize, x 1.5; the step's expert union | `sqrt_softplus_topk.py` | exact small-k selection: ATOM `mono/device/select.py`, `kernels/moe_shape.py` |
| 3i | `ex_quant` | S | MXFP4 (E2M1) quantization of the MoE input, as `fused/moe.py` does (`_mxfp4_quantize_block`'s arithmetic) | `_mxfp4_quantize_cdna4_scale_kernel` | `mx.py` quantizer |
| 3j | `sh_gate_up`, `sh_act`, `sh_down` | 90 (16 rows; 180 above), S, 80 (160 above) | FP8 gate/up GEMV (1152 cols a rank at TP4, the regular 5-way K split), split sum + BF16 + clamped SwiGLU (limit 10) + group-32 FP8, FP8 down GEMV (K 576, the regular K tail) -> BF16 partial | `_forward_shared_experts` on the aux stream | vLLM `stages/moe.py` shared expert; ATOM `kernels/moe.py` |
| 3k | `expert_ug` | S x 6 x 18 (a route and 64 gate/up columns; 128 columns, S x 6 x 9, from 8 rows: `experts.stage_config`) | the regular direct stage 1's program a task: MXFP4 x MXFP4 gate/up of the route's expert, SwiGLU (limit 10), MXFP4 requantization | `decode_stage1` | `mx.py` GEMV; Muse Spark `moe_experts.py` |
| 3l | `expert_down`, `moe_push` | S x 40 (128 columns, `experts.stage_config`), S | the regular finalized stage 2's program a task (six routes in slot order, weighted, BF16), + shared as `torch.add`; the row put to every rank | `decode_stage2`, the `torch.add` join | Muse Spark `moe_experts.py`; ATOM / vLLM `moe.py` `down` |
| 3m | `moe_reduce` | 160 | rank-order sum -> the MoE output of the `V41HCPost` (`wo.attn_reduce_stage` on the MoE regions) | post-MoE Iris all-reduce | as 3e |

A layer replaced this way removes the two graph all-reduces, the hc and
shared-expert aux streams and their joins, and about 40 launches.

## Per-rank dimensions (`dims.Dims.summary()`)

| | TP2 | TP4 | TP8 | DP2 over MoE TP2 | draft TP4 |
|---|---|---|---|---|---|
| query heads | 32 | 16 | 8 | 64 | 16 |
| head tiles (16) | 2 | 1 | 1 | 4 | 1 |
| wo_a groups (K 4096 each) | 4 | 2 | 1 | 8 | 2 |
| wq_b rows | 16384 | 8192 | 4096 | 32768 | 8192 |
| wo_a rows = wo_b K | 4096 | 2048 | 1024 | 8192 | 2048 |
| wq_a_wkv rows (replicated) | 1792 | 1792 | 1792 | 1792 | 1792 |
| indexer wq_b rows (replicated) | 4096 | 4096 | 4096 | 4096 | - |
| expert / shared intermediate | 1152 | 576 | 288 | 1152 | 576 |
| gate/up parts an expert (32 cols) | 36 | 18 | 9 | 36 | 18 |
| wq_b / wo_a / wo_b tasks | 1024 / 128 / 320 | 512 / 64 / 320 | 256 / 32 / 320 | 2048 / 256 / 320 | 512 / 64 / 320 |
| experts a 48-row step can pick | 288 | 288 | 288 | 384 (96 MoE rows) | 128 |
| all-reduce words a peer, 48 rows | 122880 | 122880 | 122880 | 245760 (MoE) | 122880 |

TP8 needs nothing more of the dimensions (the in-scope TP8 point is C=1); the
references pad the TP8 shared expert to 320 columns for their tiles, which
the 16-row GEMV here does not need. Expert parallelism (Petit EP) keeps the
regular path: the monokernel serves the MoE-TP layouts only.

## In-kernel all-reduce

Only K2 talks to peers. Each rank's attention partial (`wo_b_sum`) and MoE
partial (`expert_down`) are put as BF16 rows to the same offset of every
peer's region on the framework's symmetric scratch (`mailbox.py` peer puts,
system scope, tagged with the launch tag): the attention partial as tagged
pairs (`Mailbox.store_pairs_peer`, each pair its own ready flag), the MoE
partial as plain words + one flag a row. The reducing task polls the pairs
(or flags) of all ranks and sums in rank order in FP32, then rounds to BF16,
in the regular all-reduce's order, so the attention output is the regular
one bit for bit where the inputs are.

The regular order K2's `attn_reduce` and `moe_reduce` reproduce
(`tokenspeed_kernel/ops/communication/_iris/all_reduce.py`, the producer
all-reduce the model's `wo_b` and MoE sum write into):

- **One-shot** (`iris_pull_oneshot`): on rank `r`, element by element,
  `acc = float(x_r)`, then `acc += float(x_p)` for `p = 0, 1, .., W-1`
  skipping `r`, in FP32, then one BF16 rounding (RNE). The order starts at
  the local rank, so from 3 ranks up the ranks' sums can differ in the last
  bit (rank 0 sums `((x0 + x1) + x2) + x3`, rank 2 `((x2 + x0) + x1) + x3`);
  K2 reproduces each rank's own order.
- **Two-shot** (`iris_pull_twoshot`): the owner of each 1/W partition sums
  `x_0 + x_1 + .. + x_{W-1}` in rank order in FP32 (`gl.sum` over the W
  values one lane holds), rounds to BF16 and every rank gathers that
  value, so all ranks agree.
- **Which one**: the producer path takes the two-shot when the reduced
  bytes reach `_PRODUCER_TWO_SHOT_MIN_BYTES` (`ops/communication/iris.py`):
  160 KiB at 4 ranks (16 rows and more of 5120 BF16), 96 KiB at 8 ranks
  (10 rows and more), when the payload splits into whole 8-byte words a
  rank (`_use_two_stage_plain`; every row count of 5120 BF16 does); 2
  ranks always take the one-shot. So K2 at TP4 sums
  in the one-shot order up to 15 rows (decode C=1 and C=2 verify steps)
  and in the two-shot order from 16 rows (`wo.attn_reduce_two_shot`; the
  Lamport variants in `iris.py` serve other paths). A change to the
  model's all-reduce selection must be mirrored there.

Peer regions have two copies
picked by the launch parity; K1 and K2i make no peer traffic, so the parity
flips once a layer, and a rank stays within one launch of its peers (each
reduce waits on every rank's push).

Launch tags: `plan.launch_tag(step, layer)`; K1, K2i and K2 of one layer share
the tag, each kind in its own scratch area (`layers.scratch_bases`). The
draft's forward has its own step counter and slots from 0.

## Schedule

MI355X has 256 CUs: one CTA a CU, 256 CTAs, LDS a per-stage union, all
resident (the deadlock rule). Placement follows the framework rule:
weight-streaming stages go on CTAs idle while their inputs are produced and
issue their weight loads before they poll. Each launch's placement table
gives every stage's first CTA (K1, `k1.k1_plan`: `slice`, `mix`, `qkv_a` and
`wq_b` from CTA 0, the row stages `norm`, `gate`, `q_norm`, `kv_insert` one
after another from CTA 160, wrapping past CTA 255).
The target for K2 places `attn_split` first (S x splits), the `wo_a`/`wo_b`
weights warm (`warm.py`) on the CTAs not running attention, the shared
expert's weights and the router's on CTAs idle during the attention reduce,
and `expert_ug` over the step's union (its weights loaded once the route
lands); see [Placement](#placement-techniques-from-the-references). The code
warm task (`code_warm.py`) starts each launch. The trace (`trace.py`) decides
every placement change.

## Correctness

- Per stage: a test per stage module under
  `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_*_gfx950.py`
  against TokenSpeed's own unfused op on the same inputs: `mhc_post`,
  `mhc_mixes`, `mhc_apply_pre`, `RMSNorm`, the FP8 group-32 quantizer and the
  `wq_a_wkv` / `wq_b` / `wo_a` / `wo_b` FP8 GEMMs, `write_decode_swa`,
  `selected.py`, the indexer and top-k, `router_gemv` + `sqrt_softplus_topk`,
  the MXFP4 decode stages, the shared expert, the Iris all-reduce.
- Bits: the design doc prefers bit-identity. The elementwise seam stages,
  the RMSNorm, the quantizers, the route (given equal logits) and the rank-order
  all-reduce are compared with `torch.equal`. GEMV stages whose K order
  differs from the regular GEMM's are compared to an FP64 reference with
  per-stage tolerances, and with the regular kernel; where a stage can follow
  the regular kernel's K order at no cost, it does and is tested with
  `torch.equal`.
- The FP8 GEMVs follow the regular K order: the
  regular `gluon_mm_mxfp8_decode_gfx950` (UE8M0 path) sums each output as
  one BF16 16x16x32 MFMA a 32-wide scale group (exact products, the MFMA's
  FP32 sum), `acc += partial * (row scale x column scale)` in group order
  from zero within a K split, then the splits in split order. A 16-column
  GEMV task with the same MFMA and operand layout reproduces every element
  whatever its tile shape, so `qkv_a`, `wq_b`, `wo_a`, `wo_b` and the
  shared expert are tested with `torch.equal`, not a tolerance. The one
  property this costs: the regular GEMM's K split depends on the row bucket
  (`wq_a_wkv`: 5 splits up to 32 rows, 4 at 33-64), so `qkv_a` takes the
  split of its row count (`front.qkv_splits`) and is bit-identical to the
  regular kernel at every row count, while a row's `qkv` at 33-48 rows can
  differ in the last bit from the same row at 1-32 rows, exactly as on the
  regular path. Should a later performance change need another order (one
  split count for all rows, a split for occupancy), that stage is compared
  instead with an FP64 reference: each output within the FP32 summation
  bound `n_terms x 2^-24 x sum_k |a_k w_k|` plus half a BF16 step, the same
  bound the regular kernel meets, and the 5-layer, GSM8K and acceptance
  gates decide; the change must say so in its commit.
- Rows: every row of a 48-row launch equals its one-row launch bit for bit
  except across the regular GEMMs' row buckets (above), where each row
  equals the regular path's at that row count; a verify of 6 tokens equals
  6 decode steps.
- Layer and model: a 5-layer test (layers 0-4 at first, then 18-22 for the
  ratio switch and candidates, real checkpoint weights, TP4) against the
  regular `DeepseekV41DecoderLayer` chain; then GSM8K agreement, real DSpark
  acceptance length, which must not drop.
- Races: replay alternating 6- and 48-row graphs many times under the stuck
  poll's fail-stop, at TP4 and TP2.

## How the built stages reproduce the regular kernels

- **K1 front** (`front.py`, `k1.py`). `qkv_a` and `wq_b` are FP8 GEMV
  tasks on `front._gemv_chain`: column tiles of 16 x 64 up to 16 rows and
  64 x 32 above (`front.gemv_tile`), each task's chunks of 8 scale groups
  staged through swizzled LDS with every round's weights issued before the
  stages' waits. `qkv_a` takes the regular GEMM's K split of its row count
  (`front.qkv_splits`). The `wq_b` RoPE-tail tile takes its partner columns
  from its own accumulator (`front._pair_swap`). The K1 launch writes the
  SWA record to the cache only: K2 is the next launch, so the record is
  visible to its attention without a mailbox copy, and a verify's own rows
  reach K2 through the cache.
- **K2 attention** (`attn.py`). `selected.py` keeps the bodies of its main
  kernel and split reduce as `@gluon.jit` programs
  (`selected_split_program`, `selected_reduce_program`) that the regular
  kernels call with their program ids and the stages call with their task
  ids: task `t` of `attn_split` is program `(t // (S HB), (t // HB) % S,
  t % HB)`, and `attn_combine`'s tasks are group-major after their row's
  `S x HB` `attn_part` flags: a live 16-head group `g` (holding the
  rank's real heads, `live_heads`) is reduce program `(r, g, b)` at task
  `(g R + r) 8 + b`, the padded groups (zero-query heads no `wo_a` task
  reads) follow in 128-dim blocks, 4 a row (the merge of a column does not
  depend on the block width). With one round for both stages (up to 7 rows
  at TP4) the combine starts on the CTA past the split's. The
  split count and head grouping are `selected_attention_grid`'s at the
  launch's row count, so the split boundaries, the zero-query row-sum
  shortcut, the four-at-a-time merge and the inverse RoPE are the regular
  ones. The output is the BF16 `[R, 64, 512]` that
  `selected_attention_rope` returns, which the TP4 decode feeds to the BF16
  `wo_a` GEMM (`gluon_mm_a16w16_medium_gfx950`), so the stage table's
  "group-32 FP8 quantization" in 3b belongs to the fused-decode path only
  and is not built.
- **`wo_b`** (`wo.py`): the rank's 5120 x K FP8 GEMV on `front._gemv_chain`
  with the regular `gluon_mm_mxfp8_decode_gfx950` split count (1 up to 32
  rows, 2 at 48 rows and K 2048; 4 at every row count and K 4096, TP2;
  `wo.MAX_SPLITS` 4), then a `wo_b_sum` stage of one task a
  row and 1024-column block summing the partials in split order), BF16 out.
- **`wo_a` + `wo_a_quant`** (`wo.py`): the regular grouped decode GEMM's
  chain, `acc = mfma(a, b, acc)` one `BLOCK_K` tile at a time (256 up to 16
  rows, 512 above) over the split's K range, its split count (4, 2 at 48
  rows), the split-order sum, BF16 rounding and the `QUANT_OUT` group-32
  quantization. TP4 (2 groups a rank) and TP2 (4 groups; the regular
  kernel's `(4, 1024, 4096)` entries repeat TP4's configurations, so its
  splits and `BLOCK_K` are TP4's).
- **Chained K2** (`k2.attn_wo_kernel`): `attn_split` -> `attn_combine` ->
  `wo_a` -> `wo_a_quant` -> `wo_b` (-> `wo_b_sum`) in one launch.
  `attn_combine` writes the attention output through
  (`selected_reduce_program`'s `OUT_CACHE` `".wt"`; the regular kernels pass
  `""`) and raises one `attn_out` flag a task; a `wo_a` task polls the
  `attn_out` flags of every row's 8 dim blocks of its live 16-head group before
  its chain; `wo_a_quant` writes codes and scales through and raises one
  `wo_a_row` flag a row; a `wo_b` task issues its weights, then polls every
  row's flag. The stages run in that order on every CTA (`wo_a` from CTA 0,
  `wo_a_quant` on 160.., `wo_b_sum` from 160 on, wrapping round every
  CTA), each polling only earlier ones.
  At `world` > 1 (`attn_wo_plan(world=)`) the attention all-reduce joins
  the launch: the partial's producer, `wo_b_sum` (split or not: an
  unsplit tile stores its FP32 partial for it, `wo.wo_b_row_push`, since a
  tile's own 32-64-pair row pieces reach the peers much later than
  `wo_b_sum`'s 512-pair row blocks), puts BF16 pairs to every rank's `attn_red` copy as tagged pairs (each
  32-bit word in the low half of a pair carrying the launch tag, 16-byte
  write-through stores, no drain and no flag; `Mailbox.store_pairs_peer`),
  and the reduce polls the pairs of its columns; without the seam `attn_reduce` (160 tasks of 32
  columns, CTAs 0-159) sums in the one-shot order below 16 rows at 4 ranks
  and the two-shot `gl.sum` from 16 (`wo.attn_reduce_two_shot`), writes
  `reduced` through and raises `attn_sum` per task. With `ffn_seam=True`
  (`world` > 1 only) 1a-1c's stages follow with `hc_ffn_*` and `ffn_norm`
  (`FFN_SEAM`) and the reduce is folded into `slice`: task `t` loads its
  operands (`seam.slice_operands`), polls the ranks' tagged pairs of
  its 32 columns and sums them in registers in the same order
  (`wo.attn_reduce_tile`), writes `reduced` through and settles the
  streams on that value (`seam.slice_finish`); no `attn_sum` hop, no
  reload; `norm` publishes BF16 + codes + scales under `seam_in`. The seam's 19 operand addresses come from a
  device table (`seam.operand_table`, loaded where the seam runs) rather
  than 19 more pointer arguments, which would spill scalar registers to
  scratch.
- **Router and route** (`route.py`, `k2.router_kernel`): `router`, 60 tasks
  of 64 experts x one 512-wide K split (each wave the regular router GEMV
  program's `mfma` of a `[16, 512] x [512, 16]` tile from zero), partials
  written through, then `route`, one task a row, running the regular top-k
  kernel's own body (`sqrt_softplus_topk_program`, which
  `gluon_sqrt_softplus_topk_gfx950` also calls) on the partials read past
  the caches; bias and hash routing.
- **Shared expert** (`shared.py`, `k2.shared_kernel`): `sh_gate_up` (the
  regular gate/up decode GEMM's K order and its 5-way split at TP4,
  `front._gemv_chain`), `sh_act` (one task a row: split-order sum, BF16,
  then `_silu_and_mul_fp8_group32_ue8m0`'s clamp, `1 / (1 + exp(-x))`, BF16
  and group-32 quantization), `sh_down` (`front._gemv_chain` with `TAIL`:
  K 576 is 2 x 256 + 64, the regular kernel's K-tail tile adds `+0` past K
  as the zero-filled chunk does), BF16 partial written through under
  `sh_out`. `shared_stages(WAIT=True)` makes `sh_gate_up` poll `seam_in`.
  TP2 (intermediate 1152): the same 5-way gate/up split, and a down K of 36
  groups (4 GEMV chunks and 4 groups) whose regular GEMM's `BLOCK_K` 128
  divides K, so it runs no K-tail tile: `sh_down` takes
  `front.EXACT_TAIL` (`shared.down_tail`), the last chunk's groups past K
  adding nothing. TP8's gate/up split (8 over 160 groups) is not whole
  GEMV chunks.
- **The MoE chained into K2** (`k2.attn_wo_plan(world=4 or 2, ffn_seam=True,
  moe=True)`, default off; build step 5, TP4 and TP2): after the FFN seam the
  same launch runs `router` -> `route`, `ex_quant`, `sh_gate_up` ->
  `sh_act` -> `sh_down`, `expert_ug` -> `expert_down` -> `moe_push` ->
  `moe_reduce` (`k2.moe_stages`), each the stand-alone launches' stage
  with the polls the chain needs: `router` issues its gate weights, then
  polls every row's `seam_in`; `ex_quant` and `sh_gate_up` poll `seam_in`;
  `route` raises a `route_row` flag a row, which `expert_ug` polls before
  its `ex_q`; `expert_down` polls the `sh_out` flags of the shared down
  tiles its columns cover before its `ex_ug` flags; `moe_reduce` writes the
  all-reduced MoE output. The 27 MoE addresses come from a device table
  (`k2.moe_operand_table`, `MOE_OPERANDS`), each stage loading the ones it
  reads where it runs (as `seam.operand_table`), and the peers are loaded
  again for the all-reduce. Placement (`k2.moe_bases`): `router` on the
  last 60 CTAs (free of step-4 stages through 7 rows, so its weights stream
  from launch start), the row stages after the seam's `norm` / `gate` rows
  from CTA 160, `sh_gate_up` on the 90 CTAs before the router's, `sh_down`
  on the last 80, `expert_ug` / `expert_down` / `moe_reduce` from CTA 0.
  The down stage takes 64 columns a task here (`k2.MOE_DOWN_BLOCK_N`; 128
  stand-alone): the attention and seam already hold most of a lane's
  VGPRs (a one-wave occupancy target), and a 128-column down task then
  spills VGPRs at 6 rows. At TP2 (down K 1152: 9 K tiles of 128) the down
  task sums the six routes one after another (the regular program's other
  schedule, `SLOT_PARALLEL` off: the same per-route MFMA chain and the same
  slot-order sum, so the same bits): issuing the six routes' 54 K tiles
  together spills VGPRs (`k2.MOE_SLOT_PARALLEL_INTER`).
  `test_deepseek_v41_attn_compile.py` holds the TP4 and TP2 builds at 1,
  6 and 12 rows to no VGPR spill and no scratch; its `--moe-registers`
  prints their register table (and TP4's at 8, 16 and 32 rows).
- **Join with the routed experts**: the regular decode adds the shared
  partial to the finalized routed output with `torch.add(routed, shared)`
  (`deepseek_v41_moe.py` `forward_normal`), i.e. `bf16(f32(bf16 routed) +
  f32(bf16 shared))`: `expert_down`'s row combine rounds the routed sum to
  BF16 first, then adds `sh_out`'s tile (polled by flag) and rounds again,
  before the push to the MoE all-reduce. (Petit's opt-in fused post,
  `TOKENSPEED_PETIT_FUSE_POST`, instead rounds `((shared + r0) + ...) + r5`
  once; a K2 for that mode would start the combine from the shared
  partial.) The references fold the shared down projection into their
  routed down stage the same way (ATOM / vLLM `moe.py` `down_shared`, by
  feature).
- **Routed MXFP4 experts and the MoE all-reduce** (`experts.py`,
  `k2.experts_kernel`): the regular decode at MoE TP runs
  `_mxfp4_quantize_cdna4_scale_kernel` -> `_stage1_mxfp4_direct_mfma_gluon`
  -> `_stage2_mxfp4_direct_mfma_gluon` (finalized) -> `torch.add(routed,
  shared)` -> the producer all-reduce. The stages run those kernels' own
  bodies, `decode_stage1.stage1_direct_program` and
  `decode_stage2.stage2_direct_program` (the regular kernels call them with
  their program id), as tasks after a flag poll, with `".cv"` loads of rows
  other CTAs wrote and `".wt"` stores. `ex_quant` (a task a row) is
  `_mxfp4_quantize_block`'s arithmetic in Gluon (software RNE to E2M1, the
  power-of-two amax exponent - 2), scales stored in the CDNA4 swizzle;
  `expert_ug` (rows x 6 x 18 tasks at TP4, a route and 64-column gate/up
  slice, rows x 6 x 9 of 128 columns from 8 rows, SwiGLU limit 10 and the
  MXFP4 requantization fused, prefetching 4 K tiles) polls its row's `ex_q`;
  `expert_down` (a row and down column tile; the regular slot-parallel
  schedule on 128-column tiles where the regular kernel takes 16 below 12
  rows and 32 from 12: `experts.stage_config`, which changes no element's
  arithmetic) polls its row's `ex_ug` flags (108, or 54 from 8 rows), sums
  the six routes in slot order and with
  `JOIN` adds the shared partial as `torch.add` does; `moe_push` (a row,
  CTAs 160..) puts the joined row as BF16 pairs to every rank's `moe_red`,
  and `moe_reduce` is `wo.attn_reduce_stage` on the MoE regions with one
  producer a row (one-shot order below 16 rows, two-shot from 16, as the
  attention all-reduce). Rows: the regular dispatch runs this family
  through 32 rows at TP4 (`_SLOT_PARALLEL_DIRECT_DECODE_MAX_M`); at 48 rows
  it falls through to another kernel (`_DIRECT_DECODE_MAX_M` is 2 and the
  route-tiled path refuses SwiGLU limits), so `regular_config` refuses 33+
  rows until that kernel's semantics are matched. `expert_ug` reads an
  expert's weights once a route (the regular kernel's order), and the push
  is its own row stage. Where the rank's W13 ends past 2**31 bytes (MoE
  TP2: 384 x 2560 x 2304), `expert_ug` takes the regular launch's
  `W_EXPERT_IN_BASE` (the expert's W13 offset in the buffer base rather
  than the int32 buffer offsets, which wrap there), as a compile-time
  choice from the unpadded size (`experts.w13_expert_in_base`);
  `experts.stride_table` refuses a W13 whose real size disagrees.

- **K2i** (`k2i.py`, `k2i.k2i_kernel`; build step 6, the score and the
  selection; default off). The regular gfx950 index path from the
  post-RoPE index query (`run_dsv41_csa2_index_topk`: `_pack_index_q`,
  `dsv41_index_logits_gfx950`, the two-launch split select, and on the
  candidate source the block maxima and the block select) runs as one
  launch. `pack`, one task a row on the last CTAs, is the regular pack's
  arithmetic (group-32 amax times the rounded reciprocal of six, UE8M0
  ceil-log2 scale, correctly rounded division, E2M1 nearest with ties to
  the even code, FP32 weights; heads past H zero) into the work buffer,
  flagged per row. `score`, `R / G x T` tasks
  (at most 256): task `(g, k)` scores the 64-column tiles `k, k + T, ..`
  of row group `g` once its rows' pack flags are up; on a Full layer a
  group is one request's `G` tokens (`chain`, the step's tokens a
  request: 6 on a verify step), which share the request's page table, so
  a key tile is loaded once and scored with each row's query (a Reindex
  row's candidates are its own: `G` 1). Page ids go two tiles ahead of the
  key loads and keys three tiles ahead of the MFMAs. Each wave runs the
  regular scorer's
  16 x 16 x 128 `mfma_scaled` e2m1 tile a head group, `max(., 0)`, weight
  and 16-head sum (`_qtile_score` at 4 waves x 16 columns; the launch is
  compiled with `enable_fp_fusion=False` as the scorer is), so the logits
  are the regular bits; it writes them through, `-inf` up to the last
  visible 8-row block, into the launch's work buffer and raises its flag.
  `select_part` (`R x NS`) polls its group's `T` score flags and runs the
  regular select kernel's body (`index_topk_select_program`, which
  `gluon_dsv41_index_topk_select_gfx950` also calls; `".cv"` loads, `".wt"`
  stores) as launch 1 of the split select; `select_merge` (`R`) runs it
  again over the slices' survivors with the column map (and the candidate
  map on a Reindex row), as launch 2. `NS` is the regular launcher's
  (`split_select_slices_gfx950` at the launch's rows and logits width, a
  Full row's live width cut on the device), and the body is an exact
  selection with the lowest-column tie rule, so the ids, their order and
  counts are the regular ones. The candidate source adds `block_max`
  (`R x NS`: `gluon_dsv41_index_block_max_gfx950`'s maxima, the newest
  visible block `+inf`), `block_part` and `block_merge` (the same split
  select over the maxima, 2048 slots). The scratch arrays live in one work
  buffer (`k2i.work_words`) so the launch holds 12 pointers; the select body
  spills scalar registers to VGPR lanes as the regular select kernel does
  (no scratch). `run_dsv41_csa2_index_topk_k2i` (`tokenspeed_kernel/ops/
  attention/dsv41/_gluon/indexer.py`) is the `run_dsv41_csa2_index_topk`
  drop-in that launches it; `test_deepseek_v41_k2i_compile.py --isa`
  shows the regular select kernel's instructions unchanged.

The regular kernels whose bodies moved into jit programs (`selected.py`,
`decode_stage1.py`, `decode_stage2.py`, `sqrt_softplus_topk.py`, the index
select in `attention/dsv41/indexer.py`) must keep
their gfx950 instructions: `test_deepseek_v41_attn_compile.py --isa DIR`
(and `test_deepseek_v41_experts_compile.py --isa`,
`test_deepseek_v41_route_compile.py --isa`) write them,
`test_deepseek_v41_attn_compile.py --mono-isa DIR` writes the monokernel
launches a shared-stage change may reach, and `--compare BASE NEW` compares
two such directories.

## Build order

Each step lands with its tests passing, TP4 first:

1. `dims.py`, `layers.py`.
2. K1 seam (`slice`, `norm`, `mix`, `gate`) as a stand-alone launch.
3. K1 front and the whole K1 of an SWA layer (0, 1, 3).
4. K2 attention back, `wo_a`, `wo_b` and the attention all-reduce, at TP4
   on 4 GPUs, then the FFN seam in the same launch.
5. K2 router and route, shared expert, routed experts and the MoE
   all-reduce, each as its own launch; then chained into the K2 launch,
   placed for overlap (see [Placement](#placement-techniques-from-the-references)).
6. Compressor (`compress`) and K2i on layers 2, 8, 14 (full scan), then 20
   (candidates) and 24-36 (reindex): all 40 layers.
7. TP2, then attention DP2 over MoE TP2.
8. The DSpark draft's three layers (`DRAFT_MONOKERNEL_TARGETS`), then the
   step glue.

Steps 1-4 and the stand-alone launches of step 5 exist, and step 7's TP2
for them: K1 (32 heads a rank), the K2 of step 4 (2 ranks, 4 `wo_a`
groups, `wo_b` K 4096 split 4 ways like the regular GEMM) and the experts
stage (1152 columns a rank, through the regular direct decode's 12 rows)
build at TP2 without spill (the `_compile` tests' TP2 cases), and their GPU
tests have TP2 cases; so does the shared-expert stage (TP2's down K takes
`front.EXACT_TAIL`, above). Step 5's chain into
K2 exists at TP4 and TP2 (the chained MoE, above; GPU tests
`test_deepseek_v41_k2_gfx950.py` `test_attn_wo_moe_equals_regular{,_tp2}`).
Of step 6, K2i exists for every index source (Full 2, 8, 14; the candidate
source 20 with its blocks; Reindex 24-36; GPU tests
`test_deepseek_v41_k2i_gfx950.py`); it has no
tensor-parallel dimension (the 32 index heads are replicated), so the one
build serves TP4 and TP2. The query pack (the last part of 1i) runs as
K2i's `pack` stage; `compress` and the rest of `index_q` (K1 1h, and 1i's
indexer `wq_b`, RoPE and `weights_proj`) are not built: the compressor
write and the index query projection keep the regular kernels between K1
and K2i. The runtime
([Runtime](#runtime)) launches K1 and the K2 of step 4 at TP4 and TP2, the
K2 with the MoE chained at both with `TOKENSPEED_DSV41_MONOKERNEL_MOE=1`,
and K2i on the index sources at both with
`TOKENSPEED_DSV41_MONOKERNEL_K2I=1`.

## Runtime

`python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` wires the
launches into TokenSpeed behind `--decode-monokernel`, as the other ports
are wired (`models/monokernel.py`, `docs/design/monokernel.md`):

- **Admission.** `server_args.py` admits `DeepseekV41ForCausalLM` and
  refuses, before startup, every layout but attention TP4 over MoE TP4 or
  attention TP2 over MoE TP2 on gfx950 (`decode_monokernel_layout_refusal`:
  no attention DP, EP, KV / query context parallelism or PP). After loading, `enable_decode_monokernels`
  checks the same layout and the checkpoint geometry (`dims.
  config_mismatches`) and binds every layer; startup fails naming each
  layer it cannot serve and why.
- **Binding** (`bind_layer`): the kernels read TokenSpeed's loaded tensors
  in place, no copies: `wq_a_wkv`, `wq_b`, `wo_b` E4M3 with their canonical
  UE8M0 `weight_scale_inv`, the BF16 `wo_a` viewed `[2, 1024, 4096]`, the
  norms, the `hc_attn_*` / `hc_ffn_*` mixing weights and the layer's RoPE
  and inverse RoPE tables. A layer is refused when a projection holds
  prepared (swizzled / packed) scales, `wo_a` is FP8, the fused-decode
  weights are prepared, or the MoE owns EP communication (the regular path
  then runs other GEMMs than the ones the stages reproduce).
- **Steps** (`forward_chain`): decode steps (one token a request) and DSpark
  verify steps (6 tokens a request, request-major) of at most
  `SERVED_MAX_ROWS` (12) rows a rank (graph padding included; the buffers
  cover `MAX_ROWS`, 32) without a query shard, CED narrowing or image
  rows. Everything else (prefill, mixed batches, larger steps) runs the
  regular layer's code, on the same caches.
- **A layer's step**: K1 (`k1_kernel`; on a settled input, layer 0 and the
  Engram layers 1 and 14, the regular seam kernels then `front_kernel`) ->
  the regular compressor write on the KV owners, the regular indexer and
  `backend.select_global` on compressed layers (with
  `TOKENSPEED_DSV41_MONOKERNEL_K2I=1`, default off, an index source's
  scoring and selection is the K2i launch: `select_global(index_topk=)`
  takes `k2i_index_topk`, the `dsv41.index_topk` contract on K2i's own
  mailbox scratch, tagged with the layer's K1 tag; unserved inputs keep
  `dsv41.index_topk`) -> K2
  (`attn_wo_kernel(world=4, ffn_seam=True)`) -> the regular MoE
  (`_forward_ffn`, its own all-reduce) on K2's FFN input. With
  `TOKENSPEED_DSV41_MONOKERNEL_MOE=1` (default off; TP4 and TP2) K2 is
  `attn_wo_plan(moe=True)` and the layer skips `_forward_ffn`:
  `bind_moe` binds the BF16 gate and its bias, the shared expert's FP8
  weights and the prepared MXFP4 experts in place (refusing MegaMoE,
  Petit, a deferred finalize or other shapes), the state holds the MoE
  buffers and a per-layer MoE operand table. The layer returns the
  regular boundary with the MoE output reduced.
- **Metadata**: positions and requests from the backend's decode query
  metadata; the step's SWA write slots, read slots and lengths from
  `backend.monokernel_decode_window` (made once a step), the SWA and
  compressed pages from `backend.monokernel_layer_caches`.
- **Capture**: all launch buffers live in `DeepseekV41MonokernelState` at
  32 rows (flat, so a launch of R rows has fixed addresses), each layer's
  K2 seam operand table is built before capture, the launch tags are a
  device table (`tags[2 layer + launch]`) that `finish_step` advances inside
  the graph, and the mailbox scratch is on the Iris heap (reserved in
  `post_quant_warmup`, allocated in `prepare_communication_runtime` after
  the attention group's Iris all-reduce exists), with the peers' bases for
  K2's puts.
- **Tests**: `test/runtime/test_deepseek_v41_monokernel_seam.py`
  (admission, refusals, steps, binding, fallback, tags; no GPU work) and
  `test/runtime/test_deepseek_v41_monokernel_decode.py` (4 GPUs, the real
  checkpoint: greedy ids and every token's logprob with and without the
  switch, eager and graphs, `torch.equal`-strict).

## Placement techniques from the references

What K2 takes from the items below: the reduce is folded into `slice`
and the attention partial's peer puts are tagged pairs (item 1); `attn_combine` keeps the regular reduce's
64-dim column tasks for the live head groups and merges the padded ones
in 128-dim tasks (item 2), and starts on the CTAs past the split's only
when both fit in one round (item 4's offset); `wo_a` and `wo_b` issue
their weights before they poll their activations (`wo_a` up to 32 rows),
with `wo_a` from CTA 0 and `wo_b` on the same CTAs (item 3's weight
rule, not its placement). At large S the split and combine rounds still
serialize on the same CTAs. The reference engines' answers, read by feature at the commits
of the table below (no code is taken):

1. **Peer puts and the reduce + seam tail.** A producer that stores plain
   words waits for every remote store to be acknowledged (`vmcnt`), meets
   at a barrier and only then raises the flag; a separate `attn_reduce`
   then sums, raises `attn_sum`, and `slice` polls that again. ATOM
   and vLLM push **tagged pairs**: every 32-bit value stored next to the
   launch's tag, the consumer polling the payload until all tags match, "so
   a hand-off costs one round trip (no store drain, no separate flag)"
   (ATOM `mono/device/sync.py` `Mailbox.put_bf`, used by
   `kernels/attn_post.py` `wob_push`; vLLM `README.md`: "pushes are
   system-scope stores of (value, tag) pairs" on an uncached IPC heap).
   Their reduce is not a stage of its own: ATOM's `slice` (160 tasks) sums
   the TP partials of its 32 columns in rank order and folds the result
   into the residual before the FFN seam (vLLM `README.md`: "FFN seam:
   reduce (the ranks' partials summed in rank order, fp32 -> bf16 ...),
   slice, gate, norm"), removing the `attn_reduce` -> `attn_sum` -> `slice`
   hop. At larger S ATOM also shortens the tail by a reduce-scatter:
   `wob_push` sends a column (sharded seam, `shard_f`) or a token
   (`tok_par`) to its owner rank only, the seam runs on the owner's share,
   and the normed rows are gathered once. TokenSpeed takes the tagged-pair
   puts (`Mailbox.store_pairs_peer`; the bits are the same, only the
   hand-off changes) and `attn_reduce` folded into `slice`.
2. **The attention.** ATOM splits it as `score` (S x 8 tasks a head tile, 8
   key splits a task) and `irq` (S x 16 tasks a head tile, 32 output
   columns a task: PV, split combine, inverse RoPE and the FP8
   quantization), so the PV and combine are spread over 16 tasks a head
   tile instead of one combine; a merge task takes 4 heads up to 6 rows and
   8 up to 12 "so a step's merge spreads over more CTAs"
   (`attention_plan.py` `merge_heads`), and a task's table loads are issued
   before it waits on the merge (`attn_post.py`). For TokenSpeed: spread
   `attn_combine` over column tasks of the head tile and issue its loads
   before the poll; keep `selected.py`'s two-record dequantization.
3. **`wo_a` serialized behind the attention.** ATOM places `wo_a` at
   `woa0`, the CTAs "past the merge tasks, so no wo_a task waits behind a
   merge task to start its weights' loads", each with its weights in flight
   before the wait, and `wo_b` "off the wo_a CTAs, two adjacent 16-row
   tasks a CTA", every CTA's `wo_b` weights in flight before the activation
   wait (`attn_post.py`); vLLM's rule is the same ("a GEMV task issues its
   weight loads before it polls its activations"). For TokenSpeed: put
   `wo_a` / `wo_b` on CTAs the attention leaves idle (`warm.py`), weights
   issued at launch start.
4. **Split and combine rounds at large S.** ATOM starts the merge at its
   own CTA offset past the score tasks (`attn_post.py` `merge0`) and runs a
   CTA's single merge task behind one test, not a task loop, from 4 to 6
   rows (`attention_plan.py` `merge_one_test`). For TokenSpeed: place
   `attn_combine` on CTAs that run no `attn_split` round.
5. **Routed experts.** vLLM's `ug` groups the step's expert union, reading
   each expert once, and its `down` pushes its tile itself.

## Tests and benches

- GPU tests (one GPU; `test_deepseek_v41_experts_gfx950.py` and
  `test_deepseek_v41_k2_gfx950.py` also spawn 4 ranks and skip with fewer
  GPUs), from `tokenspeed-kernel/`:
  `python3 -m pytest test/amd/gfx950/ops/monokernel/test_deepseek_v41_<module>_gfx950.py`.
- Compile tests (no GPU needed; also runnable as `python3 <file>`):
  `test_deepseek_v41_{attn,experts,front,route,shared,k2i}_compile.py`, with
  the `--isa` / `--mono-isa` / `--compare` options above
  (`test_deepseek_v41_k2i_compile.py --registers`: K2i's register table;
  `--asm DIR`: each K2i build's AMDGCN and its score stage's
  `s_waitcnt vmcnt` counts; `test_deepseek_v41_attn_compile.py
  --moe-registers` / `--moe-plan`: the chained MoE's register table and
  its stages and scratch).
- Runtime: `test/runtime/test_deepseek_v41_monokernel_seam.py` and
  `test/runtime/test_deepseek_v41_monokernel_decode.py` (see
  [Runtime](#runtime)).
- Benches: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/`
  (`k1_bench.py`, `k2_bench.py --part attn|shared|moe|moe-chained`,
  `k2i_bench.py`; see its `README.md`).

## Reference sources

Read for techniques only; no code is copied. A stage that adapts a technique
names the project, path and commit in its module docstring and commit
message.

| project | commit | license | read for |
|---|---|---|---|
| ROCm/ATOM `atom/models/deepseek_v41/mono/`, `atom/mono/device/` | `380aeb8a094e6506ae08d31f6e0189af302420c5` | MIT | seam, FP8 GEMV, compressor, FP4 index scorer, exact top-k, MoE shape and stages, peer layout |
| vllm-project/vllm `vllm/models/deepseek_v41/amd/mono/` | `e719b41e2233db39041ba78a70ac8f425a7f03e1` | Apache-2.0 (stages adapted from ATOM) | the K1 / K2 split, the attention back on an engine's own KV records, the rank-order reduce, the router |
| sgl-project/sgl-amd-mono `sgl_amd_mono/deepseek_v41/` | `36f580fcff7cc53087c24fb395e807cd68495f5f` | Apache-2.0 (parts from ATOM, NOTICE) | K2i as its own launch, candidate tables, step glue |
