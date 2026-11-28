# DeepSeek V4.1 decode monokernels (design; being built)

These kernels will run DeepSeek V4.1 Flash's decoder layers for decode and
DSpark verify steps of 1 to 48 rows (8 requests of a 6-token verify chain) as
two persistent launches a layer, K1 and K2, with a third, K2i, on the 8
indexer layers. TP4 comes first, TP2 next (attention TP2, then attention DP2
over MoE TP2); the DSpark draft's three layers run the same K1 / K2 later.
They use the building blocks in [`../README.md`](../README.md) and follow the
invariants of [`docs/design/monokernel.md`](../../../../../../docs/design/monokernel.md).

Status: the CPU-side pieces, `dims.py` (per-rank dimensions, architecture
check, row bound) and `layers.py` (each layer's launches, tag slots,
scratch areas), tested by
`tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_dims.py`,
and the first stages, the whole mHC seam (`seam.py`: `slice`, `norm`,
and 1c as `mix` + `gate`), equal to the regular `mhc_post` /
`mhc_apply_pre` / `mhc_apply_pre_quantize_fp8` / `mhc_mixes` bit for bit
(`test_deepseek_v41_seam_gfx950.py`). The other stages are the plan, in the
order of [Build order](#build-order).

## Why two launches, not one

The step is launch- and sync-bound: at TP4 batch 1 (6 verify rows) the regular
path runs 30 to 45 dependent kernels and two graph all-reduces a layer, about
190 us a layer against a byte floor of about 25 us. The three reference
engines reach 85 to 95 us a layer with persistent per-layer kernels on this
model and GPU. One launch a layer is not possible on the indexer layers: the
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
  regular attention's own intermediate values, not only residual state);
  the doc gets that paragraph with the first launch.
- Caches: the regular path's, in place. SWA rows are TokenSpeed's 528 B
  records (512 E4M3 values and an E8M0 scale per 32, page-planar, 64-row
  pages), compressed rows the 288 B records (512 E2M1 values and an E4M3
  scale per 16), the index keys
  the FP4 index plane of `ops/gfx950/attention/dsv41/indexer.py`, and the
  compressor's ring state as `write_compressor_tail` keeps it. Prefill, the
  regular decode and the monokernel follow each other on one request.
- Rows: request-major, chain 1 (decode) or 6 (verify of 5 drafts); the
  verify's own tokens' SWA rows reach later rows of the launch through the
  mailbox, not the cache (the cache write of another CTA need not be visible).
- Routing: V4.1 routes every layer with its learned gate (`sqrtsoftplus` +
  `gate.bias`, top-6, renormalized, x 1.5); it has no hash-routed layers
  (TokenSpeed's model refuses `num_hash_layers != 0`, and `dims.
  config_mismatches` too). Decode rows are text tokens, so `gate.bias_vl`
  (the image-token bias) never applies; a step with an image token keeps the
  regular path (it is a prefill row).

## Stages

Task counts at TP4 (`dims.tp(4)`), S = rows. "Replaces" names the regular
decode path's kernels and graph nodes (decode plan r0002-a2 §1; µs a layer
there, TP4 C=1, 6 rows). "Technique from" names the reference feature by
project, path and license; no code is taken, each stage is written in
TokenSpeed's Gluon framework (`mailbox.py`, `mx.py`, `bf16.py`, `plan.py`,
`schedule.py`, `warm.py`).

### K1: attention seam, attention front, KV insert (every layer)

| # | stage | tasks | computes | replaces (µs/layer) | technique from |
|---|---|---|---|---|---|
| 1a | `slice` | 160 (32 cols x 4 streams) | fold the pending post into the residual (`mhc_post` order), collapse with the incoming `pre_mix`, partial `hc_attn_fn` projection and sum of squares of the settled residual | `mhc_post`, `mhc_apply_pre` of the attention seam (15) | column-sliced seam: ATOM `kernels/attn_pre.py`, `kernels/mhc_cols.py` (MIT); vLLM `stages/seam.py` (Apache-2.0, from ATOM) |
| 1b | `norm` | S | sum the slices' squares, `attn_norm` RMSNorm, group-32 E4M3 quantization of the input (the `wq_a_wkv` activation quant) | RMSNorm + FP8 quant nodes | same |
| 1c | `mix`, `gate` | 160, S | the 24 mixes of the settled residual (the regular kernel's 160 decode K splits, then its split reduction) -> pre / post / comb (sigmoid, softmax, 20 Sinkhorn iterations) for this seam; off the critical path (only K2's FFN seam needs them) | `mhc_mixes` on the hc aux stream | vLLM `stages/seam.py` gate; ATOM attn_pre; the split itself is TokenSpeed's `gluon_mhc_mixes_*_gfx950` |
| 1d | `qkv_a` | 112 (16 rows) | FP8 GEMV of the replicated `wq_a_wkv` (1792 rows) | `wq_a_wkv` FP8 GEMM (10) | FP8 GEMV with 32x32 UE8M0 blocks, rows packed into MFMA columns: ATOM `kernels/attn_pre.py` `gemv_fp8_mfmas`, `kernels/red.py` (MIT) |
| 1e | `qkv_norm` | S | `q_norm` of the q latent (1280), `kv_norm` + RoPE of the latent KV row (512) | q/kv norm nodes | - |
| 1f | `kv_insert` | S | SWA record of the row (E4M3 + E8M0 per 32, 528 B), into the cache and the mailbox | `write_decode_swa` | TokenSpeed's own record (`selected.py`) |
| 1g | `wq_b` | 512 (16 rows) | FP8 GEMV of the rank's 16 heads x 512 + RoPE (+ the regular path's quantization of q) -> query buffer | `fused_q_weight` FP8 GEMM + RoPE/quant (14) | ATOM attn_pre `wqb` |
| 1h | `compress` (owners 2, 8, 14, 20) | 64 (16 of 1024 or 512 cols) | compressor projection (`wkv` / `wgate`, BF16), the ratio-2 gate or ratio-1 pass, the ring update, `wk` + `k_norm` of the completed entry, the 288 B global record and the FP4 index key | `_write_global_kv`, `write_compressor_tail` (part of the 125-170 µs aux branch) | ATOM `kernels/compress.py` (MIT) |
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

| # | stage | tasks | computes | replaces (µs/layer) | technique from |
|---|---|---|---|---|---|
| 3a | `attn_split` | S x splits of <= 640 keys | flash-decoding over the window (128) and the selection (512) in TokenSpeed's two records, one online softmax with the sink; 16 heads = one MFMA tile | `selected.py` attention + its reduce (28) | split attention over the key table: vLLM `attention/back.py` (Apache-2.0); two-reader dequantization from TokenSpeed's own `selected.py` |
| 3b | `attn_combine` | S x 16 | merge the splits, inverse RoPE, the regular path's group-32 FP8 quantization of the output | split reduce, inverse RoPE | ATOM `kernels/attn_post.py` `irq` |
| 3c | `wo_a` | 64 (32 rows) | grouped FP8 GEMV (2 groups a rank, K = 4096) | `fused_wo_a_weight` grouped GEMM | ATOM attn_post |
| 3d | `wo_b` + push | 320 (16 rows) | FP8 GEMV of the rank's K share -> BF16 partial, put to every rank's peer region (system scope, tagged) | `wo_b` GEMM (26 with wo_a and the all-reduce) | framework peer puts (`mailbox.py`) |
| 3e | `attn_reduce` | 160 | sum the ranks' partials in the regular all-reduce's order -> attention output | Iris one-shot all-reduce | rank-order exact sum: vLLM `stages/seam.py` reduce |
| 3f | `ffn_slice`, `ffn_norm`, `ffn_gate` | 160, S, S | the FFN seam as 1a-1c with `hc_ffn_*`, the attention seam's pre / post / comb from 1c | `mhc_post`, `mhc_mixes`, `mhc_apply_pre`, `ffn_norm` (19) | as 1a-1c |
| 3g | `router` | 24 (16 rows) | BF16 gate GEMV, FP32 logits | `router_gemv.py` (8 with route) | vLLM `stages/router.py` |
| 3h | `route` | S | sqrt-softplus + bias, top-6, renormalize, x 1.5; the step's expert union | `sqrt_softplus_topk.py` | exact small-k selection: ATOM `mono/device/select.py`, `kernels/moe_shape.py` |
| 3i | `act_quant` | S | MXFP4 (E2M1) quantization of the MoE input, as `fused/moe.py` does | the activation quantize node | `mx.py` quantizer |
| 3j | `shared_ug`, `shared_down` | 72, 320 | FP8 gate/up GEMVs (576 cols a rank), clamped SwiGLU (limit 10), FP8 down partial | `_forward_shared_experts` on the aux stream (41) | vLLM `stages/moe.py` shared expert; ATOM `kernels/moe.py` |
| 3k | `expert_ug` | picks x 18 (<= 288 x 18 at 48 rows) | MXFP4 x MXFP4 gate/up of each picked expert for its rows, SwiGLU | `decode_stage1` (58 with stage 2 and the join) | `mx.py` GEMV; Muse Spark `moe_experts.py` |
| 3l | `expert_down` + push | 320 | MXFP4 down of the picks, top-k weighted in the regular combine order, + shared, BF16 partial put to every rank | `decode_stage2`, the `torch.add` join | Muse Spark `moe_experts.py`; ATOM `kernels/moe.py` |
| 3m | `moe_reduce` | 160 | rank-order sum -> the MoE output of the `V41HCPost` | post-MoE Iris all-reduce (14) | as 3e |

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

Only K2 talks to peers. Each rank's `wo_b` (and later `expert_down`) task puts
its BF16 partial rows to the same offset of every peer's region on the
framework's symmetric scratch (`mailbox.py` peer puts, system scope, tagged
with the launch tag; bulk rows as plain words + one flag a task, as the design
doc allows). The reducing task polls the flags of all ranks and sums in rank
order in FP32, then rounds to BF16. The regular Iris one-shot all-reduce's
order is pinned before this stage is written, so the attention output is the
regular one bit for bit where the inputs are. Peer regions have two copies
picked by the launch parity; K1 and K2i make no peer traffic, so the parity
flips once a layer, and a rank stays within one launch of its peers (each
reduce waits on every rank's push).

Launch tags: `plan.launch_tag(step, layer)`; K1, K2i and K2 of one layer share
the tag, each kind in its own scratch area (`layers.scratch_bases`). The
draft's forward has its own step counter and slots from 0.

## Schedule

MI355X has 256 CUs: one CTA a CU, 256 CTAs x 512 threads (8 waves), LDS a
per-stage union, all resident (the deadlock rule). Placement follows the
framework rule: weight-streaming stages go on CTAs idle while their inputs are
produced and issue their weight loads before they poll. At TP4, K1 places
`slice` on CTAs 0-159 and `qkv_a` on 160-255 plus 0-15 (its loads issued
before the `norm` poll), `gate` on the CTAs that finish `slice` first, `wq_b`
across all 256 (2 rounds). K2 places `attn_split` first (S x splits), the
`wo_a`/`wo_b` weights warm (`warm.py`) on the CTAs not running attention, the
shared expert's weights and the router's on CTAs idle during the attention
reduce, and `expert_ug` over the step's union (its weights loaded once the
route lands). The code warm task (`code_warm.py`) starts each launch. The
trace (`trace.py`) decides every placement change.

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
- Rows: every row of a 48-row launch equals its one-row launch bit for bit; a
  verify of 6 tokens equals 6 decode steps.
- Layer and model: a 5-layer test (layers 0-4 at first, then 18-22 for the
  ratio switch and candidates, real checkpoint weights, TP4) against the
  regular `DeepseekV41DecoderLayer` chain; then GSM8K agreement, real DSpark
  acceptance length, which must not drop.
- Races: replay alternating 6- and 48-row graphs many times under the stuck
  poll's fail-stop, at TP4 and TP2.

## Build order

Each step lands with its tests passing, TP4 first:

1. `dims.py`, `layers.py` (done).
2. K1 seam (`slice`, `norm`, `gate`) as a stand-alone launch, against
   `mhc_post` / `mhc_apply_pre` / `mhc_mixes` (bits). `slice` and `norm`
   are done, and `gate` as two stages: `mix` (160 tasks, the regular
   mixes kernel's decode K splits) and `gate` (one task a row, its split
   reduction and Sinkhorn).
3. K1 front: `qkv_a`, `qkv_norm`, `kv_insert`, `wq_b`; the whole K1 of an SWA
   layer (0, 1, 3) against the regular attention front.
4. K2 attention back and attention all-reduce (`attn_split` to `attn_reduce`)
   at TP4 on 4 GPUs.
5. K2 FFN seam, router, route, shared expert, MXFP4 experts, MoE all-reduce:
   the whole K2. Then the runtime seam (`models/deepseek_v41_monokernel.py`,
   `DeepseekV41ForCausalLM` in `DECODE_MONOKERNEL_ARCHITECTURES`) serving the
   SWA and ratio-2 non-index layers, and the 5-layer test.
6. Compressor (`compress`) and K2i on layers 2, 8, 14 (full scan), then 20
   (candidates) and 24-36 (reindex): all 40 layers.
7. TP2, then attention DP2 over MoE TP2.
8. The DSpark draft's three layers (`DRAFT_MONOKERNEL_TARGETS`), then the
   step glue.

## Reference sources

Read for techniques only; no code is copied. A stage that adapts a technique
names the project, path and commit in its module docstring and commit
message.

| project | commit | license | read for |
|---|---|---|---|
| ROCm/ATOM `atom/models/deepseek_v41/mono/`, `atom/mono/device/` | `380aeb8a094e6506ae08d31f6e0189af302420c5` | MIT | seam, FP8 GEMV, compressor, FP4 index scorer, exact top-k, MoE shape and stages, peer layout |
| vllm-project/vllm `vllm/models/deepseek_v41/amd/mono/` | `e719b41e2233db39041ba78a70ac8f425a7f03e1` | Apache-2.0 (stages adapted from ATOM) | the K1 / K2 split, the attention back on an engine's own KV records, the rank-order reduce, the router |
| sgl-project/sgl-amd-mono `sgl_amd_mono/deepseek_v41/` | `36f580fcff7cc53087c24fb395e807cd68495f5f` | Apache-2.0 (parts from ATOM, NOTICE) | K2i as its own launch, candidate tables, step glue |
