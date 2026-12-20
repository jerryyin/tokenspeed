# Gluon Petit MegaMoE

This directory contains the vendored runtime closure of the Gluon MegaMoE
implementation derived from
[causalflow-ai/petit-kernel](https://github.com/causalflow-ai/petit-kernel),
whose package metadata identifies version 0.0.5. The upstream BSD 3-Clause
license is reproduced in `LICENSE.txt`.

TokenSpeed's package boundary adds the vendor root to Python's module search
path so the upstream `lib` and `petit_kernel` imports resolve unchanged. The
vendored runtime retains only the supported MegaMoE execution path.
The vendored sources import Triton through `tokenspeed_kernel._triton`, so they
use `tokenspeed-triton` and no separate Triton package is installed.

The retained runtime supports the registered GFX950 MegaMoE configurations,
including GPT-OSS 120B (EP8, 128 experts, top-4, 2880x3072, biased OpenAI
SwiGLU), DeepSeek V4 (EP8, 384 experts, top-6, 7168x3072, bias-free SiLU),
Muse Spark (EP8, 256 experts, top-8, 4096x4096, bias-free SiLU), and DeepSeek
V4.1 Flash (EP4 and EP8, 384 experts top-6 and its DSpark draft's 128 top-3,
5120x2560 with the intermediate zero-padded from 2,304, SiLU clamped at 10;
at EP8 also 416 slots: the 384 experts with 32 replicas).
The HIP VMM binding is compiled on first use through
`torch.utils.cpp_extension`, so a ROCm development environment is required.

The TokenSpeed adapter lives in `tokenspeed_kernel.ops.moe.gluon` and
registers this runtime as the `gluon` solution with `gluon_petit_*` function
and kernel registration names. The serving options are `--moe-backend gluon_petit`
and `--all2all-backend gluon_petit`; the runtime maps the MoE backend to `gluon`
when selecting a kernel plan.

## Runtime contract

Select the backend with both `--moe-backend gluon_petit` and
`--all2all-backend gluon_petit`. It requires one GFX950 node, EP8/TP1 (EP4/TP1
is also accepted for the DeepSeek V4.1 Flash and DSpark geometries), BF16 model
activations, serialized MXFP4 expert weights, and trivial expert placement
unless the model maps each route to its slot before the call: DeepSeek V4.1
serves a static permutation of its routed experts (`--init-expert-location`,
its draft's `--init-draft-expert-location`) and, at EP8, 32 redundant
experts (`--ep-num-redundant-experts 32`, each route taking a replica by
vLLM's per-route hash, `dispatch_topk_ids_hashed`); online EPLB is not
supported. Its
workspace is sized for the most tokens one rank sends per call (the
`persistent_max_num_tokens_per_gpu` plan field), up to the largest capacity the
workspace layout allows for the profile and EP size (see Workspace addressing).
The registered profiles
are GPT-OSS 120B, Kimi K3, Muse Spark, the DeepSeek V4 expert geometry with
unclamped SiLU, and DeepSeek V4.1 Flash (with its DSpark draft) with SiLU
clamped at 10. Muse Spark and DeepSeek V4 checkpoints that declare a SiLU
activation clamp are rejected, because Petit registers only unclamped SiLU for
those geometries. Explicit FP8 activation requests are also rejected; this
backend quantizes activations to MXFP4.

EP4 reuses the EP8 tiles. Measured on MI350X for DeepSeek V4.1 Flash with DSpark
at about 50K tokens of context, EP4 decodes faster than TP4 at batch 32 and
above and slower at batch 16 and below (0.62-0.85x). With prompts of 32K tokens
or more it prefills slightly faster than TP4 once every GPU has a prompt, and at
0.3x with a single prompt.

## Kernel switches

The launch module (`lib/moe/rocm/mega_moe.py`) reads its `TOKENSPEED_PETIT_*`
switches once at import, each documented by its reader there; TokenSpeed's
caller (`tokenspeed_kernel.ops.moe.gluon`) reads
`TOKENSPEED_PETIT_DIRECT_ROUTES` and `TOKENSPEED_PETIT_FUSED_QUANT`. Every
switch is bit-exact against the path it replaces. For the configurations
`DecodeModesDefault` names (DeepSeek V4.1 Flash's experts at EP8) the decode
modes are on by default: the fused stage two, the pipelined dispatch, the
logical intermediate width, the shared W2 tickets (at the eight-wave stage-1
tile), the weight-load policy and stage one's own quantization of the BF16
rows for calls of up to 1,024 rows a rank, and, at every row count, the
router's ids read directly (finalized calls) and the combine's zeroing of a
padded replay's filler rows. A set variable decides alone
and `0` restores the old path. `TOKENSPEED_PETIT_FUSED_COMBINE` (`1`, or `2`
with vLLM's finish handoff), `TOKENSPEED_PETIT_COMBINE_REDUCERS`,
`TOKENSPEED_PETIT_PUSH_LISTS_AHEAD`, `TOKENSPEED_PETIT_STAGE2_M64` and
`TOKENSPEED_PETIT_TRACE` (per-hop timestamps) are opt-in. Startup's warm-up
(`MegaMoeConfig.compile_variants`) compiles the kernels the switches select;
`MegaMoeConfig.variant_key` names each switch that splits a count class.

One runner switch decides which rows a padded decode-graph replay hands the
launch and is on by default: TokenSpeed's `ForwardStepRunner` arms the live
pair (`gluon_petit_live_requests`) at attention-DP layouts, so stage 1
dispatches and the combine writes only the replay's live rows.
`TOKENSPEED_PETIT_DECODE_LIVE_ROWS=0` (read by `petit_decode_live_requests`
in `tokenspeed/runtime/execution/forward_step.py` when the runner is built)
leaves the pair unarmed: it stays (1, 1) and every filler row is dispatched,
the path before the runner armed it. The kernels are the same either way.

One model switch changes what precedes the launch and is opt-in:
`TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1` (read by `router_fused_remap_enabled`
in `deepseek_v41_moe.py`, whose docstring gives its measurement) makes the
router's top-k write the slot ids itself and forks the shared expert before
the router, so the routed path keeps the top-k's queue. In a traced DP8/EP8
start it removed the top-k-to-launch gap (0.00 against 23.91 us) and
shortened the decode-only step (39.95 against 40.69 ms), but did not reduce
the launch's arrival wait on uneven decode rows (1.024 against 1.083 ms a
rank-step); it stays off by default.

## Workspace addressing

The symmetric heap holds every rank's control record, every rank's receive
slot (mapped in each process at the same offsets) and this rank's private
area. No buffer resource spans it, so it has no 4 GiB limit. Following aiter's
MegaMoE dispatch, a rank slot's base is a 64-bit address computed in scalar
registers (`MegaMoEWorkspace.RankSlotResource`), and the receive areas that
grow past 4 GiB first take a buffer resource per row: the dispatch builds one
for each L1 token row it writes, stage one for each tile of rows it reads,
stage two for each route-output row it writes, and the combine for each
token's route rows. Lanes keep 32-bit offsets inside the row. The receive
counters, arrival masks, token metadata and route weights take one resource
per destination slot, the control records one at the heap base, and the
private area one at its base. Every resource's destination is wave-uniform:
the dispatch copies one row per wave (or per CTA), its producers serve one
destination each, and the stage-two write-back reads each row's source rank
with `readfirstlane`. Only the dispatch's receive-count publication, whose
lanes hold experts of up to several destination ranks, is split: it stores
once per destination rank among a wave's 64 experts.

Each area addressed through one resource must stay below 2^32 bytes, and the
solution id carries the capacity as an 11-bit count of 32-row blocks (at most
65,504 tokens per rank). `MegaMoEWorkspaceTooLarge` names the area that binds,
and `gluon_petit_capacity` reports the largest capacity: 65,504 tokens per rank
for DeepSeek V4.1 Flash at EP4, its DSpark draft at EP4 and EP8, and GPT-OSS
120B; at EP8 the private (local) area binds for DeepSeek V4.1 Flash (61,664),
DeepSeek V4 (51,232), Muse Spark (30,112) and Kimi K3 (19,968). The rank's
own slot and private area are backed by device memory: for DeepSeek V4.1 Flash
at 32,768 tokens per rank, 5.4 GB per GPU at EP4 and 8.6 GB at EP8. Each
expert's receive count is a 32-bit word beside its first pool block, bounded
by the receive pool the capacity sizes: every token of every rank may route to
one expert.

## Route outputs

By default, the combine sums each token's routes on its source rank.
`MegaMoeConfig.run_routes` copies them instead. After the combine handshake,
`SourceRouteReducer` reads each local token's routes with system-coherent
loads. It writes them unsummed, each scaled by its expert weight, into a
`[tokens, topk, model_dim]` BF16 output. Later ordinary kernels therefore
never read peer-written workspace memory.

## Retained API

The vendored runtime exposes MegaMoE only. Unused non-MegaMoE launchers and
their FP8 paths are removed; `Moe2StageConfig` and `fmoe_matmul_2stage_*` are
no longer exported. The registered Gluon Petit backend is unchanged.

## Tensor execution

Dispatch, scheduling, both matrix stages, and combine use distributed Gluon
values with explicit masks for memory side effects. Wave-local polling does
not require other waves to participate in a reduction. The thread compiler
and its scalar stage ABI are removed. Matrix tiles use `amd.cdna4.mfma_scaled` with explicit operand and scale
layouts. The per-wave register contract and K accumulation order are preserved.

Prefix sums, subgroup gathers, quantization maxima, and packed scale-byte
transposes use Gluon tensor operations. Their group axes fit within a wave,
so they do not introduce shared-memory communication or cross-wave barriers.
Ballot and read-first-lane remain explicit in polling and scheduling; instruction
scheduling, memory completion, and low-precision conversion retain their native
contracts.

Partial scale loads suppress inactive lanes at the instruction: an out-of-range
buffer address alone still writes zeros to LDS and can overwrite valid scales.
The barrier utilities document publication scope and payload acquire semantics.

Buffer resource methods call the LLVM adapter directly. The four-word load
helper is shared with callers that need a tuple of register values rather than
the array layout returned by `BufferResource.Load`. Buffer loads retain their
instruction-level predication for LDS writes. Tensor refactors may change
assembly; validate numerical behavior and use repeated full-path benchmark
comparisons to guard performance.

## Validation

Run the GFX950 helper tests and the EP8 sparse-weight numerical reference:

```bash
pytest tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_tensor.py \
  tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_mfma.py
torchrun --standalone --nproc-per-node=8 -m pytest --import-mode=importlib \
  tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py
```

The MFMA test compares all supported tile shapes and wave counts bit for bit
against the original native instruction sequence.
The distributed test covers balanced and uneven input counts, empty ranks,
partial scale tiles, capacity, skewed destinations, refreshed CUDA graphs, and
a 32,768-token prefill step on every rank with one expert receiving all of
them. Set `PETIT_OUTPUT_DIR` to save outputs for exact cross-version
comparisons, with `PETIT_MAX_TOKENS_PER_RANK` set to the other checkout's
capacity so both size the workspace alike and send the same token counts.
`check_gluon_petit_ep8.py` in the same directory additionally compares dense
nonzero weights and records compiled kernel resources; its `--action write`
and `--action check` runs must use the same arguments and reference directory.
Select each checkout through `PYTHONPATH=<checkout>/tokenspeed-kernel/python`.
For cross-checkout pytest comparisons, also set
`PETIT_EXPECTED_RUNTIME_ROOT=<checkout>` and use
`--confcutdir=tokenspeed-kernel/test/amd/ops/moe` to prevent the repository's
parent `conftest.py` from overriding that import path. Include the test directory
in `PYTHONPATH` for its shared utilities.

Use the full-path benchmark for both `gpt_oss_120b` and `dsv4`:

```bash
torchrun --standalone --nproc-per-node=8 \
  benchmarks/amd/gfx950/ops/bench_gluon_petit_megamoe.py \
  --profile gpt_oss_120b --tokens 8 16 32 64 128 256 512 1024 \
  --mode graph --warmup 20 --repeat 100 --graph-iters 16 --seed 42
```

Compare repeated paired runs with the same environment and report `total_ms`.
When evaluating the tensor conversion, keep the original baseline results and
also compare against a baseline with only the partial scale-load predicate fix;
that separates the correctness repair from execution-path differences.
