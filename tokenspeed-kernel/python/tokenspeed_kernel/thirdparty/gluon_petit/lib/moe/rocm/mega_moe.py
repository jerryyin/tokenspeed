"""Native MegaMoE solution registry, launch validation, and input quantizer."""

import os
from dataclasses import dataclass, replace
from functools import cache

import torch
from lib.moe.rocm.fused_moe import (
    FusedMoEDataType,
    FusedMoESolutionId,
    IsGfx950,
    MegaMoEProducerGeometry,
    MegaMoETileShape,
    kFusedMoEErrorInvalidArgument,
    kFusedMoEErrorInvalidSolution,
    kFusedMoEErrorUnsupported,
)
from lib.moe.rocm.mega_moe.fused_prompt import FusedPrompt, JointPrompt
from lib.moe.rocm.mega_moe.joint_decode import JointDecode
from lib.moe.rocm.mega_moe.mega_moe_two_stage_kernel import (
    MegaMoECombine,
    MegaMoECombineKernel,
    MegaMoEStage1,
    MegaMoEStage1Early,
    MegaMoEStage2,
    MegaMoEStage12,
    MegaMoEStage12Combine,
    MegaMoETwoStageCommComputeKernel,
    raw_lds_attrs,
)
from lib.moe.rocm.mega_moe.prompt_combine import MegaMoEPromptCombineKernel
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.mega_moe_config_selector import (
    MegaMoEComputeInterConfig,
    MegaMoEConfigSelector,
    MegaMoEStage1M64W4Config,
    MegaMoEStage1M64W8Config,
    MegaMoEStage1M128W8Config,
    kMegaMoETwoStageMxFp4ClampedSiluSolutionId,
    kMegaMoETwoStageMxFp4KimiSituSolutionId,
    kMegaMoETwoStageMxFp4SiluSolutionId,
    kMegaMoETwoStageMxFp4SolutionId,
)
from lib.moe.rocm.quantization import MxFp4Scale, NativeMxFp4Quantization
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g
from tokenspeed_kernel.ops.moe import joint_decode, joint_prompt
from tokenspeed_kernel.regions import MAIN, RegionKey, RegionRow, RegionTable, Span


@dataclass
class MegaMoEParams:
    out: object
    output_row_stride: int
    w13: object
    w2: object
    scales_w13: object
    scales_w2: object
    input_tokens: object
    input_topk_ids: object
    input_topk_weights: object
    num_tokens: int
    hidden_size: int
    inter_dim: int
    w13_bias: object
    w2_bias: object
    workspace: object
    rank: int
    # If False, the combine copies each token's routes unsummed into out's
    # [topk, hidden] rows.
    reduce_routes: bool
    stream: object = None
    # input_tokens holds BF16 rows that stage 1's producer blocks quantize
    # into the workspace's input rows (the decode modes' fused quantization)
    # instead of MXFP4-packed rows; it needs external top-k ids and weights.
    input_bf16: bool = False
    # The model's logical intermediate width when the weights are padded to
    # inter_dim (0: inter_dim); the decode modes compute only it (rounded up
    # to 256 columns) on the calls they cover.
    logical_inter_dim: int = 0
    # The most rows any rank's call of this round carries (the per-rank row
    # counts every rank holds for the dispatch, max_num_tokens_per_gpu: the
    # same value on every rank, at least num_tokens); it decides whether the
    # round's stage twos return 8-bit rows (MegaMoESolutionAdapter.
    # RoundRouteI8). None: num_tokens (every rank carries this call's rows, as
    # a single-rank tool's call); -1: unknown (every stage two of a process
    # whose table can select 8-bit returns is built to return them).
    round_rows: int | None = None
    min_round_rows: int | None = None


# DeepSeek V4.1 Flash's target experts with 32 redundant slots (EP8 only):
# 384 routed experts + 32 replicas.
DSV41_FLASH_REPLICATED_SLOTS = 416


# Petit's decode modes, one decision for a call of num_tokens rows a rank
# (MegaMoESolutionAdapter.DecodeModes). Each launches exactly the kernels of
# main's path when off, and changes no output bit when on:
# - fused stage two: stage two runs inside the stage-1 launch
#   (MegaMoEStage12): after a CTA's last stage-1 ticket it takes stage two's
#   tickets block-major, each waiting only for its own block's stage-1
#   tiles, so a layer launches one kernel fewer and W2 tiles and their
#   returns run beside the last stage-1 tiles; with an eight-wave stage-1
#   tile a ticket is one 32-row block by two W2 tiles;
# - pipelined dispatch: the stage-1 kernel's dispatch producer blocks copy
#   one payload row a wave and load each row whole one row ahead (its route
#   two rows ahead) of the previous row's stores, so no wave waits for a
#   store to a peer before its next load, and split an expert of 64 rows or
#   more over the destination's producers; its owner block loads its route
#   experts four a thread and every source rank's counts at once;
# - logical intermediate width: weights padded past the model's logical
#   intermediate width (MegaMoEParams.logical_inter_dim; DeepSeek V4.1
#   Flash: 2,304 of 2,560) compute only that width rounded up to 256
#   columns (MegaMoEComputeInterConfig: 9 stage-1 tiles a block and 9
#   stage-2 K steps instead of 10); weights, scales and workspace keep their
#   padded layout;
# - direct routes and fused quantization (tokenspeed_kernel.ops.moe.gluon's
#   finalized calls, through MegaMoeConfig.decode_modes): Stage1 reads the
#   router's top-k ids and weights as they are, and quantizes the BF16 rows
#   it pushes itself, so the layer launches neither the two copies nor the
#   quantize kernel.
# By default they run in PETIT_DECODE_REGIONS: gfx950 (the only target
# MegaMoECompute launches on), EP8, DeepSeek V4.1 Flash's Petit geometries
# (the target's 384 slots, its 416-slot replicated placement, the DSpark
# draft's 128), 1-1,024 rows a rank: the decode calls the DEP8 C=1024 screens
# served them at. Its forcing switch, TOKENSPEED_PETIT_DECODE_MODES (read
# once at import): unset, the table; "1", every call of at least one row;
# "0", main's kernels everywhere.
_DECODE_MODES_EVIDENCE = (
    "dsv41-mi355-dep8-rebuild-on-main r2c-screens-s2: screen pr5-b x1.02426 "
    "(-0.718 ms per output token against ref-a) with the five decode-mode "
    "switches at their served 1,024-row bounds, process-wide (target, "
    "replicated placement and DSpark draft alike); the largest graph replayed "
    "762 rows a rank (r1-shapes); outputs bit-identical "
    "(test_distributed_petit_decode_variants_bit_exact)"
)
# (slots, top-k, hidden, padded intermediate) of DeepSeek V4.1 Flash's Petit
# calls: the target, its 32-replica placement, the DSpark draft.
DSV41_FLASH_PETIT_GEOMETRIES = (
    (384, 6, 5120, 2560),
    (DSV41_FLASH_REPLICATED_SLOTS, 6, 5120, 2560),
    (128, 3, 5120, 2560),
)
PETIT_DECODE_REGIONS = RegionTable(
    name="petit_decode_modes",
    switch="TOKENSPEED_PETIT_DECODE_MODES",
    rows=tuple(
        RegionRow(
            impl="decode_modes",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=Span(1, 1024),
            shape=geometry,
            evidence=_DECODE_MODES_EVIDENCE,
        )
        for geometry in DSV41_FLASH_PETIT_GEOMETRIES
    ),
)
kDecodeModesForced = PETIT_DECODE_REGIONS.forced()


# Petit's shared W2 tickets and weight policy (PR 6), on top of the decode
# modes' fused stage two (MegaMoESolutionAdapter.SharedW2):
# - a call whose stage two the decode modes fuse into an eight-wave stage-1
#   launch takes two adjacent 32-row blocks of one expert (one 64-row
#   stage-1 tile's rows) by two W2 tiles a ticket and loads each W2 K stage
#   once for both blocks, so an expert's W2 tiles are streamed once per 64 of
#   its rows instead of once per 32, as vLLM's fused EP kernel's 64- and
#   128-row GEMM2 blocks stream them once per block; an expert's last single
#   block runs the one-block ticket;
# - each fused ticket picks its weight-load cache policy from its expert's
#   block count, as vLLM's fused EP kernel does for its hot experts
#   (amd-kernels ``fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``, ``kernel.py``
#   528-533 and 716-727): a stage-1 ticket of an expert with more rows than
#   one stage-1 tile, and a stage-2 ticket of an expert with more rows than
#   one ticket (64 with the shared tickets' pairs, else 32), loads its W13 or
#   W2 tiles through the cache, so the concurrent blocks of a hot expert
#   share them in L2; a lone block streams them non-temporally.
# Outputs are bit-identical, and off launches exactly the decode modes'
# kernels. By
# default it runs in PETIT_SHARE_W2_REGIONS, the decode modes' region
# (PETIT_DECODE_REGIONS' rows), where the DEP8 C=1024 screens served it. Its
# forcing switch, TOKENSPEED_PETIT_SHARE_W2 (read once at import): unset, the
# table; "1", wherever the decode modes run (refused with them forced off);
# "0", nowhere.
_SHARE_W2_EVIDENCE = (
    "dsv41-mi355-dep8-rebuild-on-main r2c-screens-s2: screen pr56-b against "
    "pr5-b x1.01032 (-0.310 ms per output token), pr56-b against ref-a "
    "x1.03454, with TOKENSPEED_PETIT_STAGE2_SHARE_W2 and "
    "TOKENSPEED_PETIT_WEIGHT_POLICY at their served 1,024-row bounds beside "
    "the decode modes; outputs bit-identical "
    "(test_distributed_petit_decode_variants_bit_exact)"
)
PETIT_SHARE_W2_REGIONS = RegionTable(
    name="petit_share_w2",
    switch="TOKENSPEED_PETIT_SHARE_W2",
    rows=tuple(
        RegionRow(
            impl="share_w2",
            platform=row.platform,
            model=row.model,
            layout=row.layout,
            rows=row.rows,
            shape=row.shape,
            evidence=_SHARE_W2_EVIDENCE,
        )
        for row in PETIT_DECODE_REGIONS.rows
    ),
)


def _share_w2_forced(decode_modes_forced, environ=os.environ):
    """``PETIT_SHARE_W2_REGIONS``' forcing switch, read from ``environ``;
    forcing it on with the decode modes forced off (whose fused stage two it
    needs) is refused."""
    forced = PETIT_SHARE_W2_REGIONS.forced(environ)
    if forced and decode_modes_forced is False:
        raise ValueError(
            f"{PETIT_SHARE_W2_REGIONS.switch}=1 needs Petit's decode modes, "
            f"which {PETIT_DECODE_REGIONS.switch}=0 turns off"
        )
    return forced


kShareW2Forced = _share_w2_forced(kDecodeModesForced)


# Petit's decode combine (N2c; MegaMoEStage12Combine, decode_combine.py): a
# finalized call (reduce_routes) whose stage two the decode modes fuse into
# the stage-1 launch runs the combine in that launch too, instead of
# MegaMoECombine's launch after it, and clears a padded graph replay's filler
# rows there, so gluon_petit_mxfp4_megamoe_apply launches no
# _zero_padded_moe_rows_kernel before it:
# - stage two returns its rows with system-scope write-through stores, and a
#   CTA past its last ticket drains them and counts its tickets on the rank's
#   finish count; the rank's last ticket signals every rank (MegaMoECombine's
#   epoch words, so a rank whose call takes the separate combine pairs with
#   it);
# - the first 128 CTAs to finish leave the launch at once, so their CUs take
#   the forked shared expert's tail as they do beside the separate combine;
#   the last kDecodeCombineReducers (128, MegaMoECombine's grid) zero their
#   share of the filler rows, wait for every rank and sum the tokens' routes
#   with the separate combine's reducer. No CTA waits for another CTA of its
#   rank.
# Live rows are bit-identical to the separate combine's (each token's routes
# summed in FP32 in route order by one wave whatever the grid) and the filler
# rows hold BF16 +0.0, as the zeroing launch's. r2-n2 (r2-trace's decode-only
# round at 78.5 rows a rank): MegaMoECombine net of its peer wait 24.9 us a
# layer and the zeroing launch 6.75 us, which vLLM's one fused launch does not
# spend. It is not the top3 campaign's TOKENSPEED_PETIT_FUSED_COMBINE=2, which
# the rebuild-on-main campaign did not carry: that kept all 256 CTAs to the end
# of the launch and exposed the shared expert's tail (r7-sx).
# By default it runs only in PETIT_DECODE_COMBINE_REGIONS' rows
# (_DECODE_COMBINE_ROWS: gfx950, EP8, a Petit geometry and the rows a rank
# the EP8 screen timed faster). The table holds no row until that screen, so
# it is off by default; PETIT_DECODE_COMBINE_PROPOSED is the region proposed
# (r3-n2c): the decode modes' rows. Its forcing switch,
# TOKENSPEED_PETIT_DECODE_COMBINE (read once at import): unset, the table;
# "1", every finalized call the decode modes' fused stage two runs (refused
# with the decode modes forced off); "0", none.
kDecodeCombineReducers = 128
_DECODE_COMBINE_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r3-n2c (proposed; screened with "
    "petit_layer.py --stages at EP8, the shared expert forked, before an "
    "hour): r2-n2's reading of r2-trace's decode-only round at 78.5 rows a "
    "rank, MegaMoECombine 24.9 us a layer net of its peer wait and "
    "_zero_padded_moe_rows_kernel 6.75 us; outputs bit-identical "
    "(test_distributed_petit_decode_combine_bit_exact)"
)
# (geometry, rows a rank) of each row: none yet (off by default).
_DECODE_COMBINE_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = ()
PETIT_DECODE_COMBINE_REGIONS = RegionTable(
    name="petit_decode_combine",
    switch="TOKENSPEED_PETIT_DECODE_COMBINE",
    rows=tuple(
        RegionRow(
            impl="decode_combine",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_DECODE_COMBINE_EVIDENCE,
        )
        for geometry, rows in _DECODE_COMBINE_ROWS
    ),
    forced_impl="decode_combine",
)
# The rows a screen would admit into _DECODE_COMBINE_ROWS: the decode modes'.
PETIT_DECODE_COMBINE_PROPOSED = tuple(
    (row.shape, row.rows) for row in PETIT_DECODE_REGIONS.rows
)


def _decode_combine_forced(decode_modes_forced, environ=os.environ):
    """``PETIT_DECODE_COMBINE_REGIONS``' forcing switch, read from
    ``environ``; forcing it on with the decode modes forced off (whose fused
    stage two it runs in) is refused."""
    forced = PETIT_DECODE_COMBINE_REGIONS.forced(environ)
    if forced and decode_modes_forced is False:
        raise ValueError(
            f"{PETIT_DECODE_COMBINE_REGIONS.switch}=1 needs Petit's decode "
            f"modes, which {PETIT_DECODE_REGIONS.switch}=0 turns off"
        )
    return forced


kDecodeCombineForced = _decode_combine_forced(kDecodeModesForced)


# Petit's decode returns (N2s; route_output._DecodeReturnsWriteBack): the
# fused stage two of a call the decode modes run returns its weighted rows as
# vLLM's fused EP kernel's GEMM2 epilogue does (amd-kernels
# ``fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``, ``kernel.py``
# ``_gemm2_tile``): each ticket loads its rows' destinations (route index,
# source rank) before its K loop, lane k of a wave for the wave's row k, and
# returns each row as one 16-byte store a lane, the rows' stores back to back.
# main's epilogue loads each row's destination after the K loop and waits for
# it with s_waitcnt vmcnt(0), which on gfx950 also waits for the previous
# row's four 4-byte stores to their peer: four serial round trips a wave a
# 32-row block (eight in the four-wave tile), and four times the stores ahead
# of the next ticket's loads in the vector-memory counter. The same values go
# to the same bytes, so outputs are bit-identical; with the decode combine
# (PETIT_DECODE_COMBINE_REGIONS) the stores are its write-through ones.
# By default it runs only in PETIT_DECODE_RETURNS_REGIONS' rows
# (_DECODE_RETURNS_ROWS: gfx950, EP8, a Petit geometry and the rows a rank
# the EP8 screen timed faster). The table holds no row until that screen, so
# it is off by default; PETIT_DECODE_RETURNS_PROPOSED is the region proposed
# (r3-n2s): the decode modes' rows. Its forcing switch,
# TOKENSPEED_PETIT_DECODE_RETURNS (read once at import): unset, the table;
# "1", every call the decode modes' fused stage two runs in a round that keeps
# main's BF16 returns (refused with the decode modes forced off); "0", none.
_DECODE_RETURNS_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r3-n2s (proposed; screened with "
    "petit_layer.py --stages at EP8, the shared expert forked, before an "
    "hour): r2-n2's MegaMoEStage12 net of its peer wait 308.1 us a layer "
    "against 277.75 us for vLLM's whole fused launch at 78.5 decode rows a "
    "rank; the dsv41-mi355-dep8-top3 r6-petit hop trace's W2 tickets 17-20 us "
    "with 16-byte write-through returns against 23-38 us with main's; outputs "
    "bit-identical (test_distributed_petit_decode_returns_bit_exact)"
)
# (geometry, rows a rank) of each row: none yet (off by default).
_DECODE_RETURNS_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = ()
PETIT_DECODE_RETURNS_REGIONS = RegionTable(
    name="petit_decode_returns",
    switch="TOKENSPEED_PETIT_DECODE_RETURNS",
    rows=tuple(
        RegionRow(
            impl="decode_returns",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_DECODE_RETURNS_EVIDENCE,
        )
        for geometry, rows in _DECODE_RETURNS_ROWS
    ),
    forced_impl="decode_returns",
)
# The rows a screen would admit into _DECODE_RETURNS_ROWS: the decode modes'.
PETIT_DECODE_RETURNS_PROPOSED = tuple(
    (row.shape, row.rows) for row in PETIT_DECODE_REGIONS.rows
)


def _decode_returns_forced(decode_modes_forced, environ=os.environ):
    """``PETIT_DECODE_RETURNS_REGIONS``' forcing switch, read from
    ``environ``; forcing it on with the decode modes forced off (whose fused
    stage two it runs in) is refused."""
    forced = PETIT_DECODE_RETURNS_REGIONS.forced(environ)
    if forced and decode_modes_forced is False:
        raise ValueError(
            f"{PETIT_DECODE_RETURNS_REGIONS.switch}=1 needs Petit's decode "
            f"modes, which {PETIT_DECODE_REGIONS.switch}=0 turns off"
        )
    return forced


kDecodeReturnsForced = _decode_returns_forced(kDecodeModesForced)


# The logical intermediate width at prompt rows: a call the decode modes do
# not cover (more than 1,024 rows a rank: an eager prompt-carrying forward, up
# to the 32,768-token chunk) computes only the weights' logical intermediate
# columns too (MegaMoEComputeInterConfig: DeepSeek V4.1 Flash's 2,304 of the
# padded 2,560, 9 stage-1 tiles a block and 9 stage-2 K steps instead of 10),
# with stage two in its own launch and main's dispatch as before (no fused
# stage two, no pipelined dispatch). The padded weight rows and columns are
# zero, so every output equals main's bit for bit, and the padded weight
# bytes are no longer streamed. vLLM's fused EP MoE computes the 2,304
# columns at every row.
# By default it runs only in PETIT_PROMPT_LOGICAL_WIDTH_REGIONS' rows
# (_PROMPT_LOGICAL_WIDTH_ROWS: gfx950, EP8, a Petit geometry and the rows a
# rank the EP8 screen timed faster). The table holds no row until that
# screen, so it is off by default; the rows proposed (r2-n1) are the
# target's two geometries (384 slots, and the 416-slot replicated placement)
# at 1,025-32,768 rows a rank. Its forcing switch,
# TOKENSPEED_PETIT_PROMPT_LOGICAL_WIDTH (read once at import): unset, the
# table; "1", every call of at least one row the decode modes do not cover;
# "0", none (the decode modes keep their own logical width).
_PROMPT_LOGICAL_WIDTH_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r2-n1 (predicted, screened with "
    "petit_layer.py at EP8 before an hour): r2-trace's prompt-carrying round "
    "at h2's 200-240k summed prompt tokens spends 115.45 ms in "
    "MegaMoEStage1 and 146.48 ms in MegaMoEStage2 on the setter rank, each "
    "computing 10 of the padding's 2,560-column tiles where 9 hold the "
    "logical 2,304; outputs bit-identical "
    "(test_distributed_petit_prompt_logical_width_bit_exact)"
)
# (geometry, rows a rank) of each row: none yet (off by default).
_PROMPT_LOGICAL_WIDTH_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = ()
PETIT_PROMPT_LOGICAL_WIDTH_REGIONS = RegionTable(
    name="petit_prompt_logical_width",
    switch="TOKENSPEED_PETIT_PROMPT_LOGICAL_WIDTH",
    rows=tuple(
        RegionRow(
            impl="logical_width",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_PROMPT_LOGICAL_WIDTH_EVIDENCE,
        )
        for geometry, rows in _PROMPT_LOGICAL_WIDTH_ROWS
    ),
    forced_impl="logical_width",
)
kPromptLogicalWidthForced = PETIT_PROMPT_LOGICAL_WIDTH_REGIONS.forced()


# The prompt rows' stage two (MegaMoETwoStageCommComputeKernel's
# kPromptStage2): a call the decode modes do not cover (more than 1,024 rows a
# rank: an eager prompt-carrying forward, up to the 32,768-token chunk) runs
# its separate stage-2 launch
# - with the route-output stores issued back to back
#   (MegaMoETwoStage2BatchedEpilogue): main's epilogue waits, before each of
#   a wave's eight rows, until the previous row's stores to its source rank
#   (a peer's memory for 7 of 8 routes at EP8) have completed, because the
#   row's metadata load and those stores share gfx950's vector-memory
#   counter;
# - at 4 waves an EU (128 VGPRs instead of 132) with 4 CTAs a CU, all
#   resident, instead of main's 5 a CU of which 3 fit (Occupancy 3), whose
#   statically strided tickets run in two rounds.
# Stage one, the combine, the tickets and every stored value are main's, so
# every output equals main's bit for bit. r2-pmoe's reading of r2-trace: at
# h2's 200-240k summed prompt tokens the setter rank spends 146.48 ms a
# prompt-carrying round in MegaMoEStage2 (3.66 ms a layer, 11 % of the MXFP4
# peak), and r2-scr's screen found stage two's time unchanged when its K loop
# was 10 % shorter (N1: -0.1 to +1.2 %).
# By default it runs only in PETIT_PROMPT_STAGE2_REGIONS' rows
# (_PROMPT_STAGE2_ROWS: gfx950, EP8, a Petit geometry and the rows a rank the
# EP8 screen timed faster). r2-pmoe proposed the target's two geometries
# (384 slots, and the 416-slot replicated placement) at 1,025-32,768 rows a
# rank; r2-scr2's EP8 screen timed it faster only under the 416-slot plan
# with the shared expert forked, as served, at 16,384-32,768 rows a rank
# (4,096: overlap; the trivial 384-slot routing: overlap at every row), so
# the table holds that one row. Its forcing switch, TOKENSPEED_PETIT_PROMPT_STAGE2
# (read once at import): unset, the table; "1", every call of at least one row
# the decode modes do not cover; "0", none.
_PROMPT_STAGE2_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r2-pmoe (predicted, screened with "
    "petit_layer.py at EP8 before an hour): r2-trace's prompt-carrying round "
    "at h2's 200-240k summed prompt tokens spends 146.48 ms in MegaMoEStage2 "
    "on the setter rank; its epilogue serializes a wave's eight route-output "
    "rows on their stores' completion, and 3 of its 5 CTAs a CU fit; outputs "
    "bit-identical (test_distributed_petit_prompt_stage2_bit_exact)"
)
_PROMPT_STAGE2_SCREEN = (
    "; r2-scr2's EP8 screen (petit_layer.py --stages, eager, layer 9's "
    "recorded load, plan-2d-r32 with the per-route hash, --shared-expert "
    "fork, 3 repetitions, TokenSpeed b40607fb): the call (max over ranks) "
    "batched/main 0.96 [0.95, 0.97] at 16,384 rows a rank, 0.98 [0.97, 1.00] "
    "at 26,934, 0.99 [0.97, 0.99] at 32,768 (all lower), 1.00 [0.98, 1.02] at "
    "4,096; stage two 0.88, 0.97, 0.97"
)
# (geometry, rows a rank) of each row: the 416-slot placement's rows the
# EP8 screen timed faster.
_PROMPT_STAGE2_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = (
    ((416, 6, 5120, 2560), Span(16384, 32768)),
)
PETIT_PROMPT_STAGE2_REGIONS = RegionTable(
    name="petit_prompt_stage2",
    switch="TOKENSPEED_PETIT_PROMPT_STAGE2",
    rows=tuple(
        RegionRow(
            impl="batched_returns",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_PROMPT_STAGE2_EVIDENCE + _PROMPT_STAGE2_SCREEN,
        )
        for geometry, rows in _PROMPT_STAGE2_ROWS
    ),
    forced_impl="batched_returns",
)
kPromptStage2Forced = PETIT_PROMPT_STAGE2_REGIONS.forced()


# Petit's 8-bit route returns at prompt rows: a call the decode modes do not
# cover (more than 1,024 rows a rank: an eager prompt-carrying forward) and
# that this table selects gets its routes back from the expert ranks' stage
# two in 8 bits instead of BF16:
# - its stage one flags every pool row it pushes (kRouteI8Flag in the row's
#   source-rank metadata word);
# - a stage two built kRouteI8Capable (every stage-two launch, fused or not,
#   of a round in which some rank's call may be selected, since any rank's
#   call may serve a flagged row whatever its own rows) quantizes a
#   flagged row's BF16 values, as main's epilogue stages them, to offset
#   INT8 with one E8M0 scale a 32 columns (the reference's served route_i8:
#   5,280 bytes a route at DeepSeek V4.1 Flash's 5,120 columns against main's
#   10,240), and returns every unflagged row with main's stores;
# - its combine dequantizes and sums the routes in FP32 in main's route
#   order, then rounds to BF16 as main's.
# Every receiver decides for its own rows, so ranks of one call may differ:
# a rank whose call is out of the table (decode rows, an empty rank) gets
# main's BF16 rows and outputs bit-identical to main's. A flagged row's
# returned values are within half a quantization step, 2^(e - 128) of its
# group's E8M0 exponent e (at most max|v| / 127 of the group), of main's
# BF16 values; the summed output within the routes' weighted half-steps and
# a BF16 rounding (test_distributed_petit_prompt_route_i8). r2-pmoe's reading of
# r2-trace: at h2's 200-240k summed prompt tokens the setter rank's stage
# two returns 1.455 GB of BF16 rows a layer at 397 GB/s (73.9 % of XGMI
# egress); 8-bit rows halve those bytes and the combine's reads.
# The capable stage two is built per round (P6r-d), not per process: a round
# is capable when its busiest rank's rows (MegaMoEParams.round_rows, the
# maximum of the per-rank row counts every rank already holds for the
# dispatch: max_num_tokens_per_gpu, no new collective) reach the fewest rows
# a rank the table selects (MegaMoESolutionAdapter.RouteI8RoundRows). Every
# rank reads the same counts, so every rank of a round agrees; a rank whose
# call is selected carries at least those rows, so its round is capable on
# every rank. Every other round (every decode-only round, every captured
# decode graph, a prompt-carrying round whose calls are all below the rows)
# launches exactly main's kernels with main's arguments, so it pays no
# capable epilogue (r2-scr3 timed that epilogue at 1.02x of main's decode
# call at 466 rows a rank). The rows' spans end at 32,768 rows a rank, the
# served capacity (test_petit_prompt_route_i8_regions_rows_and_probes), so
# there "the busiest rank reaches the rows" is "some rank's call is in the
# rows"; past a span's end (a larger workspace) a round may be capable with
# no rank selected, which costs the epilogue and changes no output.
# By default it runs only in PETIT_PROMPT_ROUTE_I8_REGIONS' rows
# (_PROMPT_ROUTE_I8_ROWS: gfx950, EP8, a Petit geometry and the rows a rank
# the EP8 screen timed faster, with the hour's GSM8K start in agreement).
# The table holds no row until then, so it is off by default and no kernel
# changes; the rows proposed (r2-p6r) are the target's two geometries (384
# slots, and the 416-slot replicated placement) at 1,025-32,768 rows a rank.
# Its forcing switch, TOKENSPEED_PETIT_PROMPT_ROUTE_I8 (read once at import):
# unset, the table; "1", every call of at least one row the decode modes do
# not cover, of a geometry whose returned columns are its hidden columns
# (MegaMoESolutionAdapter.RouteI8Supported), with every round's stage twos
# built kRouteI8Capable (decode-only rounds too); "0", none, and no stage two
# is built kRouteI8Capable.
_PROMPT_ROUTE_I8_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r2-p6r (predicted -13 to -84 ms a "
    "prompt-carrying round; screened with petit_layer.py at EP8 and its "
    "GSM8K start before an hour): r2-pmoe's reading of r2-trace's setter "
    "rank, whose stage two returns 1.455 GB of BF16 rows a layer at 73.9 % "
    "of XGMI egress; 8-bit returns within half a step of the BF16 values "
    "(test_distributed_petit_prompt_route_i8)"
)
_PROMPT_ROUTE_I8_SCREEN = (
    "; r2-scr3's EP8 screen (petit_layer.py --stages, eager, layer 9's "
    "recorded load, 3 repetitions, TokenSpeed 9b9b5fc4): the call (max over "
    "ranks) r8/main 0.88 / 0.88 / 0.89 / 0.89 and ps2r8/ps2 0.86 / 0.88 / "
    "0.87 / 0.88 at 4,096 / 16,384 / 26,934 / 32,768 rows a rank under "
    "plan-2d-r32 with the shared expert forked (416 slots; no shared expert "
    "0.84-0.88), 0.86-0.89 under the trivial 384-slot routing, all lower; "
    "the capable decode stage two it timed (r8/main 1.01 / 1.02 / 1.00 at "
    "64 / 466 / 1,024 rows) runs, with P6r-d, only in rounds whose busiest "
    "rank reaches these rows"
)
# (geometry, rows a rank) of each row: the target's two geometries at the
# rows a rank the EP8 screen timed (4,096-32,768), every timed count lower.
_PROMPT_ROUTE_I8_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = (
    ((384, 6, 5120, 2560), Span(4096, 32768)),
    ((416, 6, 5120, 2560), Span(4096, 32768)),
)
PETIT_PROMPT_ROUTE_I8_REGIONS = RegionTable(
    name="petit_prompt_route_i8",
    switch="TOKENSPEED_PETIT_PROMPT_ROUTE_I8",
    rows=tuple(
        RegionRow(
            impl="route_i8",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_PROMPT_ROUTE_I8_EVIDENCE + _PROMPT_ROUTE_I8_SCREEN,
        )
        for geometry, rows in _PROMPT_ROUTE_I8_ROWS
    ),
    forced_impl="route_i8",
)
kPromptRouteI8Forced = PETIT_PROMPT_ROUTE_I8_REGIONS.forced()


# The prompt rows' combine (P6f's first step, MegaMoEPromptCombineKernel): a
# call the decode modes do not cover (more than 1,024 rows a rank: an eager
# prompt-carrying forward) runs its combine
# - on every CU (kPromptCombineCtasPerCu CTAs a CU of the solution's
#   kNumSMs: 256 CTAs of 8 waves on gfx950) instead of main's 128 CTAs on
#   half of them;
# - with each wave loading every route of kPromptCombineUnroll 64-vector lane
#   steps of its token before it sums or stores any of them
#   (SourceRouteReducerUnrolled), instead of one step's loads at a time.
# The handshake (grid sync, epoch signal to every peer, wait for every
# peer's) is main's, so ranks running either combine in one call agree; the
# tokens, the route order, the FP32 sum and its BF16 rounding (and P6r's
# 8-bit rows, dequantized exactly) are main's, so every output equals main's
# bit for bit (test_distributed_petit_prompt_combine_bit_exact). r2-pmoe's
# reading of r2-trace: at h2's 200-240k summed prompt tokens the setter rank
# spends 0.795 ms a layer in MegaMoECombine (31.81 ms a prompt-carrying
# round), reading 1.94 GB at 2.44 TB/s (30.5 % of HBM) on 128 CTAs; at
# 26,934 rows a rank each of its 1,024 waves runs about 263 dependent lane
# steps of 2-3 us. Stage one and stage two (P6s2's, P6r's) are untouched.
# By default it runs only in PETIT_PROMPT_COMBINE_REGIONS' rows
# (_PROMPT_COMBINE_ROWS: gfx950, EP8, a Petit geometry and the rows a rank the
# EP8 screen timed faster). The table holds no row until then, so it is off by
# default and no kernel changes; the rows proposed (r3-p6f) are the target's
# two geometries (384 slots, and the 416-slot replicated placement) at
# 1,025-32,768 rows a rank. Its forcing switch, TOKENSPEED_PETIT_PROMPT_COMBINE
# (read once at import): unset, the table; "1", every call of at least one row
# the decode modes do not cover, of a multi-rank solution; "0", none.
_PROMPT_COMBINE_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r3-p6f (predicted -16.0 ms a "
    "prompt-carrying round [-7.9, -22.1] on BF16 returns, -16.5 on P6r's; "
    "screened with "
    "petit_layer.py at EP8 before an hour): r2-pmoe's reading of r2-trace's "
    "setter rank, whose MegaMoECombine takes 0.795 ms a layer at 30.5 % of HBM "
    "on 128 CTAs; outputs bit-identical "
    "(test_distributed_petit_prompt_combine_bit_exact)"
)
_PROMPT_COMBINE_SCREEN = (
    "; r3-scr4's EP8 screen (petit_layer.py --stages, eager, layer 9's "
    "recorded load, 3 repetitions, TokenSpeed 1f8e784f, P6s2 on): the call "
    "(max over ranks) pc/main 0.97 / 0.94 / 0.95 / 0.96 and pcr8/r8 0.99 / "
    "0.94 / 0.96 / 0.96 at 4,096 / 16,384 / 26,934 / 32,768 rows a rank under "
    "plan-2d-r32 with the shared expert forked (416 slots), all lower; "
    "1,025-4,095 untimed, bridged to 1,025 so the startup counts stay "
    "main's; the decode case pc/main 1.00 at 64 / 466 / 1,024 rows"
)
# (geometry, rows a rank) of each row: the served 416-slot geometry at the
# rows its EP8 screen timed lower at every count (4,096-32,768), bridged to
# the decode modes' end. The 384-slot geometry's trivial-fork case was lower
# only at 16,384-32,768 (4,096: 0.98 [0.97, 1.00]), an edge that would add
# startup variants (test_petit_prompt_combine_variants_are_compiled): no row.
_PROMPT_COMBINE_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = (
    ((416, 6, 5120, 2560), Span(1025, 32768)),
)
PETIT_PROMPT_COMBINE_REGIONS = RegionTable(
    name="petit_prompt_combine",
    switch="TOKENSPEED_PETIT_PROMPT_COMBINE",
    rows=tuple(
        RegionRow(
            impl="wide_combine",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_PROMPT_COMBINE_EVIDENCE + _PROMPT_COMBINE_SCREEN,
        )
        for geometry, rows in _PROMPT_COMBINE_ROWS
    ),
    forced_impl="wide_combine",
)
kPromptCombineForced = PETIT_PROMPT_COMBINE_REGIONS.forced()


# The prompt rows' 128-row stage-1 tiles (P6f-3's stage-one half;
# MegaMoEStage1M128W8Config): a call the decode modes do not cover (more
# than 1,024 rows a rank: an eager prompt-carrying forward) whose stage one
# runs the eight-wave tile, of a bias-free geometry, runs its stage-1 launch
# - on tickets of 128 rows (four 32-row pool blocks of one expert) by one
#   128-column W13 tile instead of 64 rows by 256 columns: the eight waves
#   are two 64-row halves by four 32-column slices, each wave running the
#   64-row tile's wave tile (the same MFMAs in the same K order, the same
#   activation and quantization of each 32-column group), so every stored
#   activation and scale equals main's bit for bit; each W13 byte a ticket
#   loads serves 128 rows instead of 64 (r2-pmoe's 35.7 GB of W13 requested
#   a layer at the setter halves; the input rows are read 20 times instead
#   of 10, +4.4 GB), at the 64-row tile's LDS (65,552 bytes);
# - with its tickets claimed by XCD and column tile (the reference's
#   g1_xcd_n and m_group, mega_moe_large_m.py's _claim_xcd_n): in groups of
#   16 blocks, XCD y takes column tiles y and y + 8 of all 16 blocks, then
#   the last 4 tiles of its own 2 blocks, so the blocks sharing one W13 tile
#   run on one XCD and its L2 fetches the tile once;
# - with its stage-2 launch waiting for a block's 20 column tiles (18 at the
#   logical width) instead of 10 (kPromptStage1M128).
# The dispatch, stage two's tickets and arithmetic, and the combine are
# main's. By default it runs only in PETIT_PROMPT_STAGE1_M128_REGIONS' rows
# (_PROMPT_STAGE1_M128_ROWS: gfx950, EP8, a Petit geometry and the rows a
# rank an EP8 screen times faster). The table holds no row until then, so
# it is off by default and no kernel changes; the rows proposed (r3-p6f3)
# are the target's two geometries (384 slots, and the 416-slot replicated
# placement) at 4,096-32,768 rows a rank. Its forcing switch,
# TOKENSPEED_PETIT_PROMPT_STAGE1_M128 (read once at import): unset, the
# table; "1", every call the decode modes leave that runs the eight-wave
# stage-1 tile, of a bias-free geometry; "0", none.
_PROMPT_STAGE1_M128_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r3-p6f3 (predicted, to be screened with "
    "petit_layer.py at EP8 before an hour): r2-pmoe's reading of r2-trace's "
    "setter rank, whose stage one requests 35.7 GB of W13 a layer (64-row "
    "tiles) at 12.4 TB/s and 29.3 % of the MXFP4 peak, 1.32 ms a layer above "
    "its floor; outputs bit-identical "
    "(test_distributed_petit_prompt_stage1_m128_bit_exact)"
)
# (geometry, rows a rank) of each row: none until the EP8 screen times them.
_PROMPT_STAGE1_M128_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = ()
PETIT_PROMPT_STAGE1_M128_REGIONS = RegionTable(
    name="petit_prompt_stage1_m128",
    switch="TOKENSPEED_PETIT_PROMPT_STAGE1_M128",
    rows=tuple(
        RegionRow(
            impl="m128_tiles",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_PROMPT_STAGE1_M128_EVIDENCE,
        )
        for geometry, rows in _PROMPT_STAGE1_M128_ROWS
    ),
    forced_impl="m128_tiles",
)
kPromptStage1M128Forced = PETIT_PROMPT_STAGE1_M128_REGIONS.forced()


# The prompt rows' early stage two (P6f-4; MegaMoEStage1Early): a call the
# decode modes do not cover (more than 1,024 rows a rank: an eager
# prompt-carrying forward) whose stage one runs the eight-wave tile, of a
# bias-free geometry, runs its stage-two tickets partly inside the stage-1
# launch:
# - after its last stage-1 ticket, a CTA claims stage-two pair tickets of up
#   to two 32-row blocks of one expert by two W2 tiles (the fused launch's
#   eight-wave tickets, PR 6's shared-W2 pair: each half of the CTA the
#   four-wave ticket's waves, each wave's W2 loads shared by both blocks, so
#   a CU keeps as many returned rows in flight as the separate launch's 16
#   four-wave waves; the returns' destinations loaded before the K loop and
#   stored back to back, or P6r's 8-bit returns in a capable round) from a
#   shared pair-major queue, each waiting only for its own blocks' stage-1
#   tiles, so the returns start on the XGMI links while stage one still
#   runs;
# - one CTA in K of each claim shard (an XCD) leaves stage one after a
#   ticket claimed past P/16 of the rank's stage-1 tickets (the reference's
#   g2_early: aiter FlyDSL mega_moe_large_m.py, its EP8 tune early_p 7 of
#   16, one CTA in 2); the others leave when their shard's queue is empty;
# - no CTA claims a stage-two ticket once every stage-1 ticket has
#   finished, so the launch ends at most one stage-two ticket after stage
#   one, and the stage-2 launch (kStage2Claimed: one four-wave ticket a
#   claim at its own tile and occupancy, P6s2's batched returns where P6s2
#   runs) claims the tickets left from the same queue.
# Every ticket runs once, and its arithmetic is the separate launch's per
# column (the eight-wave ticket's waves are the four-wave ticket's), so every
# output equals main's bit for bit
# (test_distributed_petit_prompt_early_stage2_bit_exact). r2-pmoe's identity:
# the three serial launches cost +43.5 ms a prompt-carrying round at the
# setter against the reference's one launch, whose GEMM2 starts per tile
# while GEMM1 runs. By default it runs only in PETIT_PROMPT_EARLY_STAGE2_REGIONS'
# rows (_PROMPT_EARLY_STAGE2_ROWS: gfx950, EP8, a Petit geometry and the rows
# a rank an EP8 screen times faster). The table holds no row until then, so
# it is off by default and no kernel changes; the rows proposed (r3-p6f4) are
# the target's two geometries (384 slots, and the 416-slot replicated
# placement) at 4,096-32,768 rows a rank. Its forcing switch,
# TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2 (read once at import): unset, the
# table; "1", every call the decode modes leave that runs the eight-wave
# stage-1 tile, of a bias-free geometry; "0", none. The early set (K, P) is
# kPromptEarlyStage2Set, (2, 7) unless the screen's sub-variant variable
# TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2_SET ("K,P": 2 <= K <= 32, 1 <= P <=
# 16; P 16: no CTA leaves early, the tail only) names another, to be folded
# into the chosen variant once screened.
_PROMPT_EARLY_STAGE2_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r3-p6f4 (predicted, to be screened with "
    "petit_layer.py at EP8 before an hour): r2-pmoe's identity at r2-trace's "
    "setter rank, three serial launches +43.5 ms a prompt-carrying round "
    "against the reference's one launch; outputs bit-identical "
    "(test_distributed_petit_prompt_early_stage2_bit_exact)"
)
# (geometry, rows a rank) of each row: none until the EP8 screen times them.
_PROMPT_EARLY_STAGE2_ROWS: tuple[tuple[tuple[int, int, int, int], Span], ...] = ()
PETIT_PROMPT_EARLY_STAGE2_REGIONS = RegionTable(
    name="petit_prompt_early_stage2",
    switch="TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2",
    rows=tuple(
        RegionRow(
            impl="early_stage2",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=rows,
            shape=geometry,
            evidence=_PROMPT_EARLY_STAGE2_EVIDENCE,
        )
        for geometry, rows in _PROMPT_EARLY_STAGE2_ROWS
    ),
    forced_impl="early_stage2",
)
kPromptEarlyStage2Forced = PETIT_PROMPT_EARLY_STAGE2_REGIONS.forced()
PETIT_PROMPT_EARLY_STAGE2_SET_VARIABLE = "TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2_SET"
kPromptEarlyStage2DefaultSet = (2, 7)


def _prompt_early_stage2_set(environ=os.environ):
    """The early set (K, P): one CTA in K of each claim shard leaves stage
    one past P/16 of the stage-1 tickets. ``TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2_SET``
    ("K,P") names another than kPromptEarlyStage2DefaultSet for a screen;
    K below 2 would leave a shard's stage-1 queue to no CTA."""
    value = environ.get(PETIT_PROMPT_EARLY_STAGE2_SET_VARIABLE, "").strip()
    if not value:
        return kPromptEarlyStage2DefaultSet
    try:
        k, p = (int(part) for part in value.split(","))
    except ValueError:
        k = p = 0
    if not (2 <= k <= 32 and 1 <= p <= 16):
        raise ValueError(
            f"{PETIT_PROMPT_EARLY_STAGE2_SET_VARIABLE}={value!r}: expected "
            "'K,P' with 2 <= K <= 32 and 1 <= P <= 16"
        )
    return (k, p)


kPromptEarlyStage2Set = _prompt_early_stage2_set()


_live_rows_pairs: dict[torch.device, torch.Tensor] = {}


def MegaMoELiveRows(device):
    """Return the int32 (live, padded) pair every launch on ``device`` reads.

    Created as (1, 1) on first use and shared by every caller, so it keeps its
    address for captured graphs. A launch routes only its first
    ``num_tokens * live // padded`` rows; a padded graph replay writes its
    counts before the replay and (1, 1) after it.

    The first use must not be inside a CUDA graph capture: there the (1, 1)
    fill is only recorded, so every launch outside that graph would read
    uninitialized counts (an eager launch after the capture then dispatches
    an arbitrary row count and faults). The workspace build creates the pair
    eagerly; a first use under capture raises instead.
    """
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    pair = _live_rows_pairs.get(device)
    if pair is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MegaMoE live-row pair first requested inside a CUDA graph "
                "capture, where its (1, 1) initialization would only run on "
                "replay; create it before capturing (MegaMoELiveRows, which "
                "the workspace build calls)"
            )
        pair = torch.ones(2, dtype=torch.int32, device=device)
        _live_rows_pairs[device] = pair
    return pair


@dataclass(frozen=True)
class MegaMoEWorkspaceInfo:
    barrier_record_bytes: int
    rank_sym_buffer_base: int
    rank_slot_bytes: int
    local_offset: int
    local_bytes: int
    input_tokens_offset: int
    input_topk_expert_id_offset: int
    input_topk_expert_weight_offset: int
    input_token_bytes: int
    max_tokens_per_rank: int
    num_ranks: int
    num_experts: int
    topk: int
    hidden_size: int
    compute_hidden_size: int
    act_dtype: object


@cache
def _MegaMoESolutions():
    entries = []

    def register(base, ranks, experts, topk, hidden, inter, producers):
        for producer in producers:
            solution = base.WithMegaMoEConfig(
                ranks, experts, topk, hidden, inter, producer, MegaMoETileShape.kN256
            )
            entries.append(solution.Repr())

    P = MegaMoEProducerGeometry
    register(
        kMegaMoETwoStageMxFp4KimiSituSolutionId, 8, 896, 16, 3584, 3072, (P.kCta56,)
    )
    for ranks in (2, 4, 8):
        register(kMegaMoETwoStageMxFp4SolutionId, ranks, 32, 4, 2880, 3072, (P.kCta56,))
    register(
        kMegaMoETwoStageMxFp4SolutionId,
        8,
        128,
        4,
        2880,
        3072,
        (P.kCta56, P.kCta64, P.kCta128),
    )
    register(
        kMegaMoETwoStageMxFp4SiluSolutionId,
        8,
        256,
        8,
        7168,
        2048,
        (P.kCta56, P.kCta128, P.kCta192),
    )
    register(
        kMegaMoETwoStageMxFp4SiluSolutionId,
        8,
        384,
        6,
        7168,
        3072,
        (P.kCta56, P.kCta192),
    )
    register(
        kMegaMoETwoStageMxFp4SiluSolutionId,
        8,
        256,
        8,
        4096,
        4096,
        (P.kCta56, P.kCta128, P.kCta192),
    )
    for ranks in (4, 8):
        for experts, topk in ((384, 6), (128, 3)):
            register(
                kMegaMoETwoStageMxFp4ClampedSiluSolutionId,
                ranks,
                experts,
                topk,
                5120,
                2560,
                (P.kCta56, P.kCta64, P.kCta128, P.kCta192),
            )
    # DeepSeek V4.1 Flash's target with 32 redundant experts at EP8: 416
    # slots, 52 a rank (the solution id encodes num_experts // 32 - 1, so 416
    # is the smallest replicated count it can name). Served only when the
    # caller passes a replicated expert placement.
    register(
        kMegaMoETwoStageMxFp4ClampedSiluSolutionId,
        8,
        DSV41_FLASH_REPLICATED_SLOTS,
        6,
        5120,
        2560,
        (P.kCta56, P.kCta64, P.kCta128, P.kCta192),
    )
    return frozenset(entries)


# The wire format belongs to the whole workspace, even for an idle rank.
# A future region must select by capacity, never by a rank's live rows.
PETIT_SHARE_INPUT_REGIONS = RegionTable(
    name="petit_share_input",
    switch="TOKENSPEED_PETIT_SHARE_INPUT",
    rows=(),
    forced_impl="share_input",
)
kShareInputForced = PETIT_SHARE_INPUT_REGIONS.forced()

PETIT_READY_TILES_REGIONS = RegionTable(
    name="petit_ready_tiles",
    switch="TOKENSPEED_PETIT_READY_TILES",
    rows=(),
    forced_impl="ready_tiles",
)
kReadyTilesForced = PETIT_READY_TILES_REGIONS.forced()


PETIT_FUSED_PROMPT_REGIONS = RegionTable(
    name="petit_fused_prompt",
    switch="TOKENSPEED_PETIT_FUSED_PROMPT",
    rows=(
        RegionRow(
            impl="fused_prompt",
            platform="gfx950",
            model="*",
            layout="ep8",
            shape=(DSV41_FLASH_REPLICATED_SLOTS, 6, 5120, 2560),
            rows=Span(26934, 32768),
            evidence=(
                "EP8 Flash, 32 replicas, fixed layer-9 placement experiment "
                "(c56474da989d07275562389f918ec46392e744c4), eager median ms "
                "through shared add, off to on: 26934 rows 12.03137 to 11.43256, "
                "32768 rows 14.41260 to 13.88693. Interior rows interpolated."
            ),
        ),
    ),
    forced_impl="fused_prompt",
)
kFusedPromptForced = PETIT_FUSED_PROMPT_REGIONS.forced()
# Experiment only. The benchmark switches arms between synchronized calls.
kCommonPrompt = False


class MegaMoESolutionAdapter:
    def __init__(self, solution):
        self.Config = MegaMoEConfigSelector(solution)
        self.Workspace = MegaMoEWorkspace(self.Config)
        # RouteI8RoundRows per (decode switch, decode rows, 8-bit rows).
        self._route_i8_round_rows = {}

    @cache
    def Kernels(
        self,
        external,
        m64,
        w8,
        reduce_routes,
        input_bf16=False,
        fuse_stage2=False,
        pipelined_dispatch=False,
        compute_inter=0,
        share_w2=False,
        weight_policy=False,
        prompt_stage2=False,
        route_i8=False,
        route_i8_capable=False,
        decode_combine=False,
        decode_returns=False,
        prompt_stage1_m128=False,
        early_stage2=(),
        share_input=False,
        ready_tiles=False,
        fused_prompt=False,
        prompt_prologue=False,
        n16=False,
    ):
        # early_stage2 = (K, P) (the prompt rows' early stage two, with w8
        # and without fuse_stage2): the stage-1 kernel runs stage-two tickets
        # after its stage one (MegaMoEStage1Early), its early set (K, P); the
        # stage-2 kernel claims the tickets left (kStage2Claimed).
        # decode_returns (Petit's decode returns, with fuse_stage2): the fused
        # stage two loads its rows' destinations ahead and returns them as
        # 16-byte stores (MegaMoETwoStage2*ReturnsEpilogue).
        # decode_combine (Petit's decode combine, with fuse_stage2 and
        # reduce_routes): the stage-1 launch runs the combine too
        # (MegaMoEStage12Combine); the combine kernel returned is not launched.
        # prompt_stage1_m128 (the prompt rows' 128-row stage-1 tile, with w8
        # and without fuse_stage2): stage one runs
        # MegaMoEStage1M128W8Config's tickets, stage two waits for its
        # 128-column tiles.
        # route_i8 (8-bit route returns, without fuse_stage2): stage one flags
        # its pool rows and the combine reads 8-bit rows. route_i8_capable
        # (every launch of a process whose table can select 8-bit returns):
        # the stage two, fused or not, returns a flagged row in 8 bits.
        # prompt_stage2 (the prompt rows' stage two, without fuse_stage2):
        # the stage-2 kernel's batched route-output stores and resident grid.
        # weight_policy (PR 6's weight policy, with fuse_stage2):
        # each ticket's weight loads cached or streamed by its expert's blocks.
        # share_w2 (PR 6's shared W2, with fuse_stage2 and w8):
        # the fused stage two's tickets share W2 across two blocks.
        # compute_inter (logical width): stage one and two
        # compute that many intermediate columns; the combine is unchanged.
        if n16:
            Config = MegaMoEConfigSelector(self.Config.kSolution, n16=True)
        else:
            Config = (
                self.ComputeInterConfig(compute_inter) if compute_inter else self.Config
            )
        if fused_prompt:
            if not (route_i8 and route_i8_capable and w8) or (
                input_bf16
                or compute_inter not in (0, 2304)
                or share_input
                or ready_tiles
                or fuse_stage2
                or early_stage2
                or prompt_stage1_m128
            ):
                raise ValueError("incompatible fused prompt configuration")
            cls = JointPrompt if prompt_prologue else FusedPrompt
            kernel = cls(Config, external, reduce_routes)
            return kernel, kernel, kernel
        SelectedStage1 = (
            MegaMoEStage1M64W8Config(Config)
            if w8
            else MegaMoEStage1M64W4Config(Config) if m64 else Config
        )
        assert not prompt_stage1_m128 or (w8 and not fuse_stage2)
        if prompt_stage1_m128:
            SelectedStage1 = MegaMoEStage1M128W8Config(Config)
        stage1_kw = {"kInputBf16": True} if input_bf16 else {}
        if share_input:
            assert self.SupportsSharedInput()
            stage1_kw["kShareInput"] = True
        if ready_tiles:
            assert w8 and not (
                share_input or early_stage2 or prompt_stage1_m128 or decode_combine
            )
            stage1_kw.update(
                kReadyTiles=True,
                kFuseStage2=True,
                kShareW2=True,
                kPromptStage2=prompt_stage2,
            )
        if fuse_stage2:
            # The stage-1 kernel runs stage two too (MegaMoEStage12); the
            # stage-2 kernel returned is not launched.
            stage1_kw["kFuseStage2"] = True
            if share_w2:
                stage1_kw["kShareW2"] = True
            if weight_policy:
                stage1_kw["kWeightPolicy"] = True
        if decode_combine:
            assert fuse_stage2 and reduce_routes
            stage1_kw["kDecodeCombine"] = kDecodeCombineReducers
        if decode_returns:
            assert fuse_stage2 and not route_i8_capable
            stage1_kw["kDecodeReturns"] = True
        if pipelined_dispatch:
            # The stage-1 kernel's dispatch pushes pipelined rows.
            stage1_kw["kPipelinedDispatch"] = True
        assert not (prompt_stage2 and fuse_stage2)
        stage2_kw = {"kPromptStage2": True} if prompt_stage2 else {}
        if prompt_stage1_m128:
            stage2_kw["kPromptStage1M128"] = True
        assert route_i8_capable or not route_i8
        assert not (route_i8 and fuse_stage2)
        if route_i8:
            stage1_kw["kRouteI8"] = True
        if early_stage2:
            assert w8 and not (fuse_stage2 or share_w2 or weight_policy)
            assert not (decode_combine or decode_returns)
            stage1_kw["kEarlyStage2"] = tuple(early_stage2)
            stage2_kw["kStage2Claimed"] = True
        if route_i8_capable:
            stage2_kw["kRouteI8Capable"] = True
            if fuse_stage2 or early_stage2 or ready_tiles:
                # The stage-1 launch runs (some of) the stage two
                # (MegaMoEStage12, MegaMoEStage1Early).
                stage1_kw["kRouteI8Capable"] = True
        combine_kw = {"kRouteI8": True} if route_i8 else {}
        return (
            MegaMoETwoStageCommComputeKernel(SelectedStage1, external, **stage1_kw),
            MegaMoETwoStageCommComputeKernel(Config, external, **stage2_kw),
            MegaMoECombineKernel(self.Config, reduce_routes, **combine_kw),
        )

    @cache
    def JointKernel(self, compute_inter, input_bf16):
        config = MegaMoEStage1M64W8Config(self.ComputeInterConfig(compute_inter))
        return JointDecode(config, input_bf16)

    @cache
    def ComputeInterConfig(self, compute_inter):
        return MegaMoEComputeInterConfig(self.Config, compute_inter)

    def GetWorkspaceInfo(self, rank):
        W, C = self.Workspace, self.Config
        # Heap offsets are 64-bit; the local area's helpers count from its start.
        return MegaMoEWorkspaceInfo(
            W.kXGpuBarrierRecordBytes,
            W.kRankSymBufferBase,
            W.kSlotStride,
            W.kLocalOffsetBase,
            W.kLocalBytes,
            W.kLocalOffsetBase + W.InputTokensOffset(),
            W.kLocalOffsetBase + W.InputTokenTopKExpertIDOffset(),
            W.kLocalOffsetBase + W.InputTokenTopKExpertWeightOffset(),
            C.kInputTokenBytes,
            C.kMaxTokensPerRank,
            C.kNumRanks,
            C.kNumExperts,
            C.kTopK,
            C.kHiddenSize,
            C.kComputeHiddenSize,
            C.kActDType,
        )

    def Stage1Tile(self, num_tokens):
        """Return the stage-1 tile flags ``(m64, w8)`` for a per-rank count."""
        C = self.Config
        return num_tokens >= C.kM64MinTokens, num_tokens >= C.kM64W8MinTokens

    def RegionKey(self, num_tokens):
        """This solution's key in Petit's region tables for a call of
        ``num_tokens`` rows a rank (the padded rows of a captured graph): its
        EP size and geometry (slots, top-k, hidden, padded intermediate)."""
        C = self.Config
        return RegionKey(
            platform="gfx950",
            model="any",
            layout=f"ep{C.kNumRanks}",
            rows=int(num_tokens),
            shape=(C.kNumExperts, C.kTopK, C.kHiddenSize, C.kInterDim),
        )

    def IsReplicatedFlash(self):
        C = self.Config
        return (
            C.kNumRanks,
            C.kNumExperts,
            C.kTopK,
            C.kHiddenSize,
            C.kInterDim,
            C.kMaxTokensPerRank,
        ) == (8, DSV41_FLASH_REPLICATED_SLOTS, 6, 5120, 2560, 32768)

    def SupportsSharedInput(self):
        return self.IsReplicatedFlash()

    def ShareInput(self):
        if not self.SupportsSharedInput():
            return False
        key = self.RegionKey(self.Config.kMaxTokensPerRank)
        return PETIT_SHARE_INPUT_REGIONS.resolve(key, kShareInputForced) != MAIN

    def PromptForRound(self, rows, width, reduce_routes, minimum, maximum, common):
        if not self.FusedPrompt(rows, width, reduce_routes):
            return False
        # One contiguous region. The common guard checks both ends without
        # changing any rank's return capability.
        return not common or (
            minimum is not None
            and maximum is not None
            and minimum <= rows <= maximum
            and self.FusedPrompt(minimum, width, reduce_routes)
            and self.FusedPrompt(maximum, width, reduce_routes)
        )

    def FusedPrompt(self, num_tokens, logical_inter_dim, reduce_routes):
        # Only the clamped, bias-free native MXFP4 solution is registered
        # for this shape. Force-on also exercises full-width and route output.
        if not (
            16384 <= num_tokens <= self.Config.kMaxTokensPerRank
            and self.IsReplicatedFlash()
            and self.Config.kProducerBlocks == 56
            and (kFusedPromptForced or (logical_inter_dim == 2304 and reduce_routes))
        ):
            return False
        return (
            PETIT_FUSED_PROMPT_REGIONS.resolve(
                self.RegionKey(num_tokens), kFusedPromptForced
            )
            != MAIN
            and self.PromptRouteI8(num_tokens)
            and not self.ShareInput()
            and not self.ReadyTiles(num_tokens)
            and not self.PromptEarlyStage2(num_tokens)
            and not self.PromptStage1M128(num_tokens)
            and not self.PromptLogicalWidth(num_tokens)
        )

    def ReadyTiles(self, num_tokens):
        if not kReadyTilesForced and not PETIT_READY_TILES_REGIONS.rows:
            return False
        # Only the replicated M64W8 path can use the paired W2 schedule.
        if not (self.IsReplicatedFlash() and self.Stage1Tile(num_tokens)[1]):
            return False
        if (
            PETIT_READY_TILES_REGIONS.resolve(
                self.RegionKey(num_tokens), kReadyTilesForced
            )
            == MAIN
        ):
            return False
        if (
            self.ShareInput()
            or self.PromptStage1M128(num_tokens)
            or self.PromptEarlyStage2(num_tokens)
            or self.DecodeCombine(num_tokens)
        ):
            return False
        return not self.FusedStage2(num_tokens) or self.ShareW2(num_tokens)

    def DecodeModes(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank runs Petit's decode
        modes (fused stage two, pipelined dispatch, the logical intermediate
        width, direct routes and fused quantization): where
        ``PETIT_DECODE_REGIONS`` or its forcing switch selects them, never
        for an empty call."""
        if num_tokens <= 0:
            return False
        key = self.RegionKey(num_tokens)
        return PETIT_DECODE_REGIONS.resolve(key, kDecodeModesForced) != MAIN

    def FusedStage2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank runs stage two inside
        the stage-1 launch (a decode mode)."""
        return self.DecodeModes(num_tokens)

    def SharedW2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank runs PR 6's shared
        W2 options on its fused stage two: where the decode modes run and
        ``PETIT_SHARE_W2_REGIONS`` or its forcing switch selects them."""
        if not self.DecodeModes(num_tokens):
            return False
        key = self.RegionKey(num_tokens)
        return PETIT_SHARE_W2_REGIONS.resolve(key, kShareW2Forced) != MAIN

    def ShareW2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank shares W2 across two
        blocks of an expert in its fused stage two: the shared W2 options and
        an eight-wave stage-1 tile (the fused tickets of two W2 tiles)."""
        return self.SharedW2(num_tokens) and self.Stage1Tile(num_tokens)[1]

    def WeightPolicy(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank picks each ticket's
        weight-load cache policy from its expert's block count: the shared
        W2 options (at every stage-1 tile)."""
        return self.SharedW2(num_tokens)

    def DecodeCombine(self, num_tokens, round_rows=None):
        """Whether a finalized call of ``num_tokens`` rows a rank runs the
        combine inside its fused stage-1 launch (Petit's decode combine):
        where the decode modes fuse stage two, ``PETIT_DECODE_COMBINE_REGIONS``
        or its forcing switch selects it, and the call's round does not build
        its stage twos to return 8-bit rows (``RoundRouteI8(round_rows)``;
        ``round_rows`` None: the call's own rows, as ``Invoke`` reads it), so
        its epilogue keeps main's stores. Every rank of a round agrees on that
        round's capability, so a capable round keeps the separate combine on
        every rank."""
        if round_rows is None:
            round_rows = num_tokens
        if not self.FusedStage2(num_tokens) or self.RoundRouteI8(round_rows):
            return False
        key = self.RegionKey(num_tokens)
        return PETIT_DECODE_COMBINE_REGIONS.resolve(key, kDecodeCombineForced) != MAIN

    def DecodeReturns(self, num_tokens, round_rows=None):
        """Whether a call of ``num_tokens`` rows a rank returns its fused
        stage two's rows with Petit's decode returns (destinations loaded
        before the K loop, 16-byte stores back to back): where the decode
        modes fuse stage two, ``PETIT_DECODE_RETURNS_REGIONS`` or its forcing
        switch selects it, and the call's round does not build its stage twos
        to return 8-bit rows (``RoundRouteI8(round_rows)``; ``round_rows``
        None: the call's own rows), whose epilogue is its own. A finalized
        call and a call that defers its routes alike."""
        if round_rows is None:
            round_rows = num_tokens
        if not self.FusedStage2(num_tokens) or self.RoundRouteI8(round_rows):
            return False
        key = self.RegionKey(num_tokens)
        return PETIT_DECODE_RETURNS_REGIONS.resolve(key, kDecodeReturnsForced) != MAIN

    def PipelinedDispatch(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank pushes its dispatch
        rows pipelined (a decode mode)."""
        return self.DecodeModes(num_tokens)

    def PromptLogicalWidth(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank that the decode modes
        do not cover computes only the logical intermediate width: where
        ``PETIT_PROMPT_LOGICAL_WIDTH_REGIONS`` or its forcing switch selects
        it, never for an empty call."""
        if num_tokens <= 0 or self.DecodeModes(num_tokens):
            return False
        key = self.RegionKey(num_tokens)
        return (
            PETIT_PROMPT_LOGICAL_WIDTH_REGIONS.resolve(key, kPromptLogicalWidthForced)
            != MAIN
        )

    def PromptStage2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank that the decode modes
        do not cover runs the prompt rows' stage two (batched route-output
        stores, resident grid): where ``PETIT_PROMPT_STAGE2_REGIONS`` or its
        forcing switch selects it, never for an empty call."""
        if num_tokens <= 0 or self.FusedStage2(num_tokens):
            return False
        key = self.RegionKey(num_tokens)
        return PETIT_PROMPT_STAGE2_REGIONS.resolve(key, kPromptStage2Forced) != MAIN

    def PromptStage1M128Supported(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank can run the 128-row
        stage-1 tile: a call the decode modes leave (stage two in its own
        launch) whose stage one runs the eight-wave tile, of a bias-free
        geometry whose stage-1 column tiles are whole 128-column tiles."""
        C = self.Config
        return (
            num_tokens > 0
            and not self.FusedStage2(num_tokens)
            and self.Stage1Tile(num_tokens)[1]
            and C.kSolution.bias_dtype == FusedMoEDataType.kNone
            and C.kInterDim % 128 == 0
        )

    def PromptStage1M128(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank runs the prompt rows'
        128-row stage-1 tile (with its claims by XCD and column tile): where
        ``PETIT_PROMPT_STAGE1_M128_REGIONS`` or its forcing switch selects
        it, for a call that can (``PromptStage1M128Supported``)."""
        if not self.PromptStage1M128Supported(num_tokens):
            return False
        key = self.RegionKey(num_tokens)
        return (
            PETIT_PROMPT_STAGE1_M128_REGIONS.resolve(key, kPromptStage1M128Forced)
            != MAIN
        )

    def PromptEarlyStage2Supported(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank can run the early
        stage two: a call the decode modes leave (stage two in its own
        launch) whose stage one runs the eight-wave tile, of a bias-free
        geometry whose W2 tiles pair (256-column tiles, an even count)."""
        C = self.Config
        return (
            num_tokens > 0
            and not self.FusedStage2(num_tokens)
            and self.Stage1Tile(num_tokens)[1]
            and C.kSolution.bias_dtype == FusedMoEDataType.kNone
            and C.kGroupN == 256
            and (C.kComputeHiddenSize // C.kGroupN) % 2 == 0
        )

    def PromptEarlyStage2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank runs the prompt rows'
        early stage two (stage-two tickets inside the stage-1 launch, the
        rest claimed by the stage-2 launch): where
        ``PETIT_PROMPT_EARLY_STAGE2_REGIONS`` or its forcing switch selects
        it, for a call that can (``PromptEarlyStage2Supported``)."""
        if not self.PromptEarlyStage2Supported(num_tokens):
            return False
        key = self.RegionKey(num_tokens)
        return (
            PETIT_PROMPT_EARLY_STAGE2_REGIONS.resolve(key, kPromptEarlyStage2Forced)
            != MAIN
        )

    def RouteI8Supported(self):
        """Whether this geometry can return 8-bit rows: its returned columns
        are its hidden columns (the scales follow them in the row), in whole
        256-column W2 tiles."""
        C = self.Config
        return C.kComputeHiddenSize == C.kHiddenSize and C.kHiddenSize % 256 == 0

    def RouteI8Capable(self):
        """Whether some round's stage twos of this process, fused or not, may
        return a flagged row in 8 bits: the forcing switch forces it on, or it
        is unset and some row of ``PETIT_PROMPT_ROUTE_I8_REGIONS`` covers this
        solution's platform, layout and geometry at some rows (every rank of
        the job reads the same table and switch, so every rank agrees). Which
        rounds: ``RoundRouteI8``."""
        if kPromptRouteI8Forced is False or not self.RouteI8Supported():
            return False
        if kPromptRouteI8Forced:
            return True
        key = self.RegionKey(0)
        return any(
            row.impl != MAIN and row.covers(replace(key, rows=row.rows.lo))
            for row in PETIT_PROMPT_ROUTE_I8_REGIONS.rows
        )

    def PromptRouteI8(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank that the decode modes
        do not cover gets its routes back in 8 bits (stage one flags its rows,
        the combine reads 8-bit rows): where ``PETIT_PROMPT_ROUTE_I8_REGIONS``
        or its forcing switch selects it, for a geometry that supports it,
        never for an empty call."""
        if (
            num_tokens <= 0
            or self.FusedStage2(num_tokens)
            or not self.RouteI8Supported()
        ):
            return False
        key = self.RegionKey(num_tokens)
        return PETIT_PROMPT_ROUTE_I8_REGIONS.resolve(key, kPromptRouteI8Forced) != MAIN

    def RouteI8RoundRows(self):
        """The fewest rows a round's busiest rank carries for its stage twos to
        be built to return 8-bit rows: 0 with the forcing switch's "1" (every
        round), -1 when no round's are (the switch's "0", an unsupported
        geometry, no row of the table at this geometry), else the fewest rows
        a rank whose call ``PromptRouteI8`` selects."""
        if not self.RouteI8Capable():
            return -1
        if kPromptRouteI8Forced:
            return 0
        key = (
            kDecodeModesForced,
            PETIT_DECODE_REGIONS.rows,
            PETIT_PROMPT_ROUTE_I8_REGIONS.rows,
        )
        cached = self._route_i8_round_rows.get(key)
        if cached is not None:
            return cached
        fewest = -1
        region = self.RegionKey(0)
        for row in PETIT_PROMPT_ROUTE_I8_REGIONS.rows:
            if row.impl == MAIN or not row.covers(replace(region, rows=row.rows.lo)):
                continue
            hi = self.Config.kMaxTokensPerRank
            if row.rows.hi is not None:
                hi = min(hi, row.rows.hi)
            # The decode modes keep a call's stage two fused below their
            # bound: the first selected call is the first past them.
            n = max(1, row.rows.lo)
            while n <= hi and not self.PromptRouteI8(n):
                n += 1
            if n <= hi and (fewest < 0 or n < fewest):
                fewest = n
        self._route_i8_round_rows[key] = fewest
        return fewest

    def RoundRouteI8(self, round_rows):
        """Whether a round whose busiest rank carries ``round_rows`` rows
        builds its stage twos (fused or not, on every rank) to return 8-bit
        rows: ``round_rows`` reaches ``RouteI8RoundRows`` (every round with
        the forcing switch's "1"; none with "0"). A negative ``round_rows``
        (unknown) is capable wherever some round may be (``RouteI8Capable``).
        Any rank whose call ``PromptRouteI8`` selects carries at least
        ``RouteI8RoundRows`` rows, so its round is capable on every rank."""
        fewest = self.RouteI8RoundRows()
        if fewest < 0:
            return False
        return round_rows < 0 or round_rows >= fewest

    @cache
    def PromptCombineKernel(self, reduce_routes, route_i8=False):
        """The prompt rows' combine kernel (MegaMoEPromptCombineKernel) for a
        call whose Kernels(...) combine it replaces: the same reduce_routes
        and 8-bit route rows (route_i8) as that combine."""
        return MegaMoEPromptCombineKernel(
            self.Config, reduce_routes, **({"kRouteI8": True} if route_i8 else {})
        )

    def PromptCombine(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank that the decode modes
        do not cover runs the prompt rows' combine (every CU, unrolled route
        reads): where ``PETIT_PROMPT_COMBINE_REGIONS`` or its forcing switch
        selects it, for a multi-rank solution, never for an empty call."""
        if num_tokens <= 0 or self.FusedStage2(num_tokens) or self.Config.kNumRanks < 2:
            return False
        key = self.RegionKey(num_tokens)
        return PETIT_PROMPT_COMBINE_REGIONS.resolve(key, kPromptCombineForced) != MAIN

    def ComputeInterDim(
        self, num_tokens, logical_inter_dim, *, input_bf16=False, reduce_routes=True
    ):
        """Return the intermediate columns to compute, or 0 for physical width.

        Decode and logical-width prompt modes round up to whole tiles.
        Fused prompts require prequantized input and exact Flash padding.
        """
        fused = not input_bf16 and self.FusedPrompt(
            num_tokens, logical_inter_dim, reduce_routes
        )
        return self._ComputeWidth(num_tokens, logical_inter_dim, fused)

    def _ComputeWidth(self, num_tokens, logical_inter_dim, fused_prompt):
        C = self.Config
        if fused_prompt:
            return 2304 if logical_inter_dim == 2304 else 0
        if logical_inter_dim <= 0 or not (
            self.DecodeModes(num_tokens) or self.PromptLogicalWidth(num_tokens)
        ):
            return 0
        compute = (logical_inter_dim + C.kGroupDim - 1) // C.kGroupDim * C.kGroupDim
        return compute if compute < C.kInterDim else 0

    def Invoke(self, params, compile_only):
        """Launch or compile the selected dispatch, projections and combine.

        Fused prompt uses one launch after input quantization, ready tiles
        four, ordinary decode two and ordinary prompt three.

        ``compile_only`` builds exactly the specializations a launch with the
        same params would (tile, producer geometry, rank, Triton's integer
        classes of ``num_tokens``) and launches nothing, so it is not a
        collective and may run on one rank alone.
        """
        C, p = self.Config, params
        n16 = p.inter_dim == p.logical_inter_dim == 2304 and C.kInterDim == 2560
        external_input_count = sum(
            x is not None
            for x in (p.input_tokens, p.input_topk_ids, p.input_topk_weights)
        )
        if (
            (p.num_tokens != 0 and p.out is None)
            or any(
                x is None for x in (p.w13, p.w2, p.scales_w13, p.scales_w2, p.workspace)
            )
            or p.hidden_size != C.kComputeHiddenSize
            or p.output_row_stride not in (C.kHiddenSize, C.kComputeHiddenSize)
            or (p.inter_dim != C.kInterDim and not n16)
            or not 0 <= p.logical_inter_dim <= C.kInterDim
            or external_input_count not in (0, 3)
            or (p.round_rows is not None and 0 <= p.round_rows < p.num_tokens)
        ):
            return kFusedMoEErrorInvalidArgument
        # Only a call a switch takes names its keyword, so off keeps the old
        # Kernels cache entries and kernels.
        stage2_kw = {}
        if self.ShareInput():
            stage2_kw["share_input"] = True
        fuse_stage2 = self.FusedStage2(p.num_tokens)
        round_rows = p.num_tokens if p.round_rows is None else p.round_rows
        # Only a call the decode combine covers names decode_combine, so off
        # keeps the old Kernels cache entries and kernels; a round whose stage
        # twos return 8-bit rows keeps the separate combine.
        decode_combine = (
            fuse_stage2
            and p.reduce_routes
            and self.DecodeCombine(p.num_tokens, round_rows)
        )
        if decode_combine:
            stage2_kw["decode_combine"] = True
        # Only a call Petit's decode returns cover names decode_returns, so
        # off keeps the old Kernels cache entries and kernels.
        if fuse_stage2 and self.DecodeReturns(p.num_tokens, round_rows):
            stage2_kw["decode_returns"] = True
        if fuse_stage2:
            stage2_kw["fuse_stage2"] = True
            # Only a call the switch covers names share_w2, so off keeps the
            # old Kernels cache entries and kernels.
            if self.ShareW2(p.num_tokens):
                stage2_kw["share_w2"] = True
            # Only a call the switch covers names weight_policy.
            if self.WeightPolicy(p.num_tokens):
                stage2_kw["weight_policy"] = True
        elif self.PromptStage2(p.num_tokens):
            # Only a call the switch covers names prompt_stage2, so off keeps
            # the old Kernels cache entries and kernels.
            stage2_kw["prompt_stage2"] = True
        # Only a call the table or switch covers names prompt_stage1_m128,
        # so off keeps the old Kernels cache entries and kernels.
        if not fuse_stage2 and self.PromptStage1M128(p.num_tokens):
            stage2_kw["prompt_stage1_m128"] = True
        # Only a call the table or switch covers names early_stage2, so off
        # keeps the old Kernels cache entries and kernels.
        early_stage2 = not fuse_stage2 and self.PromptEarlyStage2(p.num_tokens)
        if early_stage2:
            stage2_kw["early_stage2"] = kPromptEarlyStage2Set
        if self.PipelinedDispatch(p.num_tokens):
            stage2_kw["pipelined_dispatch"] = True
        # Only a round in which some rank's call may be selected names
        # route_i8_capable (every rank's launch, since a peer's call may flag
        # rows this rank's stage two returns), and only a call the table
        # selects names route_i8, so every other round keeps main's Kernels
        # cache entries and launches.
        if self.RoundRouteI8(round_rows):
            stage2_kw["route_i8_capable"] = True
            if self.PromptRouteI8(p.num_tokens):
                stage2_kw["route_i8"] = True
        packed_prompt = (
            not p.input_bf16
            and external_input_count == 3
            and p.w13_bias is None
            and p.w2_bias is None
        )
        common, prologue = joint_prompt.policy(p.num_tokens, kCommonPrompt)
        fused_prompt = packed_prompt and self.PromptForRound(
            p.num_tokens,
            p.logical_inter_dim,
            p.reduce_routes,
            p.min_round_rows,
            p.round_rows,
            common,
        )
        compute_inter = self._ComputeWidth(
            p.num_tokens, p.logical_inter_dim, fused_prompt
        )
        if n16:
            stage2_kw["n16"] = True
        elif compute_inter:
            stage2_kw["compute_inter"] = compute_inter
        if p.input_bf16:
            if external_input_count != 3:
                return kFusedMoEErrorInvalidArgument
            stage2_kw["input_bf16"] = True
        if fused_prompt:
            stage2_kw["fused_prompt"] = True
            if prologue and p.reduce_routes and p.logical_inter_dim == 2304:
                stage2_kw["prompt_prologue"] = True
        ready_tiles = self.ReadyTiles(p.num_tokens)
        if ready_tiles:
            stage2_kw["ready_tiles"] = True
        if (
            joint_decode.selected(p.num_tokens) in ("routed", "joint")
            and self.IsReplicatedFlash()
            and p.reduce_routes
            and external_input_count == 3
            and p.w13_bias is None
            and p.w2_bias is None
            and compute_inter == p.logical_inter_dim == 2304
            and fuse_stage2
            and not (fused_prompt or ready_tiles or self.ShareInput())
            and not stage2_kw.get("route_i8_capable")
            and (
                (compile_only and p.round_rows is None and p.min_round_rows is None)
                or p.min_round_rows == p.num_tokens == p.round_rows
            )
        ):
            decode_combine = True
            stage1 = stage2 = combine = self.JointKernel(compute_inter, p.input_bf16)
        else:
            stage1, stage2, combine = self.Kernels(
                external_input_count == 3,
                *self.Stage1Tile(p.num_tokens),
                p.reduce_routes,
                **stage2_kw,
            )
        # The prompt rows' combine replaces only the combine kernel (its own
        # cache entry), so off keeps main's Kernels entries and kernels.
        if not fused_prompt and self.PromptCombine(p.num_tokens):
            combine = self.PromptCombineKernel(
                p.reduce_routes, route_i8=stage2_kw.get("route_i8", False)
            )
        from lib.streams import native_stream

        def Launch(kernel, grid):
            return kernel.warmup if compile_only else kernel[grid]

        live_rows = MegaMoELiveRows(p.workspace.device)

        def Grid(blocks):
            # warmup() takes the grid as a keyword; a launch takes it above.
            return {"grid": blocks} if compile_only else {}

        with torch.cuda.stream(native_stream(p.stream, p.workspace.device)):
            if decode_combine or fused_prompt:
                # Decode zeroes filler rows here. Fused prompt keeps the
                # ordinary prompt caller's zeroing and writes live rows.
                Launch(MegaMoEStage12Combine, (C.kNumSMs,))(
                    p.w13,
                    p.scales_w13,
                    p.num_tokens,
                    p.w13_bias,
                    p.w2,
                    p.scales_w2,
                    p.w2_bias,
                    p.workspace,
                    p.rank,
                    p.input_tokens,
                    p.input_topk_ids,
                    p.input_topk_weights,
                    live_rows,
                    p.out,
                    p.output_row_stride,
                    stage1,
                    num_warps=stage1.kNumWarps,
                    enable_fp_fusion=False,
                    llvm_fn_attrs=raw_lds_attrs(stage1, stage2),
                    **Grid((C.kNumSMs,)),
                )
                return 0
            if ready_tiles:
                # No compute CTA may occupy a producer's place. Plan and
                # quantize first, then push in a grid with no local waits
                # on unscheduled peers. Only then admit the fused workers.
                for push, blocks in ((False, C.kNumSMs), (True, C.kProducerBlocks)):
                    Launch(MegaMoEStage1, (blocks,))(
                        p.w13,
                        p.scales_w13,
                        p.num_tokens,
                        p.w13_bias,
                        p.workspace,
                        p.rank,
                        p.input_tokens,
                        p.input_topk_ids,
                        p.input_topk_weights,
                        live_rows,
                        stage1,
                        PushOnly=push,
                        num_warps=stage1.kNumWarps,
                        enable_fp_fusion=False,
                        llvm_fn_attrs=raw_lds_attrs(stage1.TokenDispatch),
                        **Grid((blocks,)),
                    )
            if fuse_stage2 or ready_tiles:
                Launch(MegaMoEStage12, (stage1.kStage12GridBlocks,))(
                    p.w13,
                    p.scales_w13,
                    p.num_tokens,
                    p.w13_bias,
                    p.w2,
                    p.scales_w2,
                    p.w2_bias,
                    p.workspace,
                    p.rank,
                    p.input_tokens,
                    p.input_topk_ids,
                    p.input_topk_weights,
                    live_rows,
                    stage1,
                    num_warps=stage1.kNumWarps,
                    enable_fp_fusion=False,
                    # Stage one's code and stage two's tickets share the
                    # launch's LDS: reserve the larger of the two storages.
                    llvm_fn_attrs=raw_lds_attrs(stage1, stage2),
                    **Grid((stage1.kStage12GridBlocks,)),
                )
            elif early_stage2:
                # The early stage two: stage-two tickets inside the stage-1
                # launch, whose own LDS request covers their storage.
                Launch(MegaMoEStage1Early, (C.kNumSMs,))(
                    p.w13,
                    p.scales_w13,
                    p.num_tokens,
                    p.w13_bias,
                    p.w2,
                    p.scales_w2,
                    p.w2_bias,
                    p.workspace,
                    p.rank,
                    p.input_tokens,
                    p.input_topk_ids,
                    p.input_topk_weights,
                    live_rows,
                    stage1,
                    num_warps=stage1.kNumWarps,
                    enable_fp_fusion=False,
                    llvm_fn_attrs=raw_lds_attrs(stage1),
                    **Grid((C.kNumSMs,)),
                )
            else:
                Launch(MegaMoEStage1, (C.kNumSMs,))(
                    p.w13,
                    p.scales_w13,
                    p.num_tokens,
                    p.w13_bias,
                    p.workspace,
                    p.rank,
                    p.input_tokens,
                    p.input_topk_ids,
                    p.input_topk_weights,
                    live_rows,
                    stage1,
                    num_warps=stage1.kNumWarps,
                    enable_fp_fusion=False,
                    llvm_fn_attrs=raw_lds_attrs(stage1),
                    **Grid((C.kNumSMs,)),
                )
            if not (fuse_stage2 or ready_tiles):
                # With the early stage two, this launch claims the tickets
                # the stage-1 launch left (stage2.kStage2Claimed).
                Launch(MegaMoEStage2, (stage2.kStage2GridBlocks,))(
                    p.w2,
                    p.scales_w2,
                    p.w2_bias,
                    p.workspace,
                    p.rank,
                    stage2,
                    num_warps=stage2.kNumWarps,
                    enable_fp_fusion=False,
                    # The prompt rows' stage two asks for its waves an EU
                    # (stage2.kLaunchAttrs); main's adds nothing.
                    llvm_fn_attrs=raw_lds_attrs(stage2) + stage2.kLaunchAttrs,
                    **Grid((stage2.kStage2GridBlocks,)),
                )
            Launch(MegaMoECombine, (combine.kNumSMs,))(
                p.out,
                p.num_tokens,
                p.output_row_stride,
                p.workspace,
                p.rank,
                live_rows,
                combine,
                num_warps=combine.kNumWarps,
                enable_fp_fusion=False,
                **Grid((combine.kNumSMs,)),
            )
        return 0


@cache
def _MegaMoESolution(solution_id):
    """Return the adapter for a registered solution at its encoded token capacity.

    The registry holds solutions without a capacity. Returns None for an
    unregistered solution or one that encodes no capacity; raises
    MegaMoEWorkspaceTooLarge when an area the capacity's workspace addresses
    through one buffer resource reaches 2^32 bytes.
    """
    solution = FusedMoESolutionId.FromRepr(solution_id)
    registered = solution.WithMaxTokensPerRank(0).Repr() in _MegaMoESolutions()
    if not registered or solution.MaxTokensPerRank() == 0:
        return None
    return MegaMoESolutionAdapter(solution)


def MegaMoECompute(params, solution_id, compile_only):
    """Launch MegaMoE, or with ``compile_only`` compile its kernels only."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        return kFusedMoEErrorInvalidSolution
    if not IsGfx950(params.stream, params.workspace.device):
        return kFusedMoEErrorUnsupported
    return adapter.Invoke(params, compile_only)


def MegaMoEStage1Tile(
    solution_id, num_tokens, logical_inter_dim=2304, reduce_routes=True
):
    """Name the stage-1 tile one rank launches for ``num_tokens`` rows."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    if adapter.FusedPrompt(int(num_tokens), logical_inter_dim, reduce_routes):
        return "m128_w8_fused_prompt"
    m64, w8 = adapter.Stage1Tile(int(num_tokens))
    return "m64_w8" if w8 else "m64_w4" if m64 else "m32"


def MegaMoEStage2Tile(
    solution_id, num_tokens, logical_inter_dim=2304, reduce_routes=True
):
    """Name the stage-2 tile one rank launches for ``num_tokens`` rows:
    ``fused`` (both projections in one launch) or ``m32``."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    rows = int(num_tokens)
    if adapter.FusedPrompt(rows, logical_inter_dim, reduce_routes):
        return "fused"
    return "fused" if adapter.FusedStage2(rows) or adapter.ReadyTiles(rows) else "m32"


def MegaMoEFusedPrompt(
    solution_id, num_tokens, logical_inter_dim=2304, reduce_routes=True
):
    """Whether a packed Flash call uses one grid. Two arguments query the served profile."""
    return _MegaMoESolution(int(solution_id)).FusedPrompt(
        int(num_tokens), logical_inter_dim, reduce_routes
    )


def MegaMoEReadyTiles(solution_id, num_tokens):
    """Whether this rank runs both projections from completed M64 blocks."""
    return _MegaMoESolution(int(solution_id)).ReadyTiles(int(num_tokens))


def MegaMoEShareInput(solution_id):
    """Whether all calls on this workspace use one input row per destination."""
    return _MegaMoESolution(int(solution_id)).ShareInput()


def MegaMoEPromptStage2(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows runs the prompt rows'
    stage two (``MegaMoESolutionAdapter.PromptStage2``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PromptStage2(int(num_tokens))


def MegaMoEPromptCombine(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows runs the prompt rows'
    combine (``MegaMoESolutionAdapter.PromptCombine``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PromptCombine(int(num_tokens))


def MegaMoEPromptStage1M128(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows runs the prompt rows'
    128-row stage-1 tile (``MegaMoESolutionAdapter.PromptStage1M128``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PromptStage1M128(int(num_tokens))


def MegaMoEPromptEarlyStage2(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows runs the prompt rows'
    early stage two (``MegaMoESolutionAdapter.PromptEarlyStage2``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PromptEarlyStage2(int(num_tokens))


def MegaMoEPromptRouteI8(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows gets its routes back in
    8 bits (``MegaMoESolutionAdapter.PromptRouteI8``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PromptRouteI8(int(num_tokens))


def MegaMoERouteI8Capable(solution_id):
    """Whether this process's stage twos return flagged rows in 8 bits
    (``MegaMoESolutionAdapter.RouteI8Capable``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.RouteI8Capable()


def MegaMoERouteI8RoundRows(solution_id):
    """The fewest rows a round's busiest rank carries for its stage twos to
    return flagged rows in 8 bits: 0 every round, -1 none
    (``MegaMoESolutionAdapter.RouteI8RoundRows``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.RouteI8RoundRows()


def MegaMoERoundRouteI8(solution_id, round_rows):
    """Whether a round whose busiest rank carries ``round_rows`` rows builds
    its stage twos to return flagged rows in 8 bits
    (``MegaMoESolutionAdapter.RoundRouteI8``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.RoundRouteI8(int(round_rows))


def MegaMoEDecodeModes(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows runs Petit's decode
    modes (``MegaMoESolutionAdapter.DecodeModes``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.DecodeModes(int(num_tokens))


def MegaMoEDecodeCombine(solution_id, num_tokens, round_rows=None):
    """Whether a finalized call of ``num_tokens`` rows a rank, in a round whose
    busiest rank carries ``round_rows`` rows (None: the call's own), runs
    Petit's decode combine (the combine and the filler rows' zeros inside its
    fused stage-1 launch; ``MegaMoESolutionAdapter.DecodeCombine``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.DecodeCombine(
        int(num_tokens), None if round_rows is None else int(round_rows)
    )


def MegaMoEDecodeReturns(solution_id, num_tokens, round_rows=None):
    """Whether a call of ``num_tokens`` rows a rank, in a round whose busiest
    rank carries ``round_rows`` rows (None: the call's own), returns its fused
    stage two's rows with Petit's decode returns
    (``MegaMoESolutionAdapter.DecodeReturns``)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.DecodeReturns(
        int(num_tokens), None if round_rows is None else int(round_rows)
    )


def MegaMoEStage2ShareW2(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows shares W2 across two
    blocks of an expert in its fused stage two (PR 6's shared W2)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.ShareW2(int(num_tokens)) or adapter.ReadyTiles(int(num_tokens))


def MegaMoEWeightPolicy(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows picks each ticket's
    weight-load cache policy from its expert's block count
    (PR 6's weight policy)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.WeightPolicy(int(num_tokens))


def MegaMoEPipelinedDispatch(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows pushes its dispatch rows
    pipelined (a decode mode)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PipelinedDispatch(int(num_tokens))


def MegaMoEComputeInterDim(
    solution_id, num_tokens, logical_inter_dim, reduce_routes=True
):
    """The intermediate columns one rank's call of ``num_tokens`` rows
    computes with weights of logical width ``logical_inter_dim`` (a decode
    mode), or 0 when it computes all of them."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.ComputeInterDim(
        int(num_tokens), int(logical_inter_dim), reduce_routes=reduce_routes
    )


def GetMegaMoEWorkspaceInfo(rank, solution_id):
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.GetWorkspaceInfo(rank)


@g.jit
def MegaMoEQuantizeMxFp4Kernel(input, output, groups_per_row, input_row_stride):
    groups_per_row = (l.full((), 0, l.uint32) + groups_per_row).to(l.uint32)
    input_row_stride = (l.full((), 0, l.uint32) + input_row_stride).to(l.uint32)
    # Each lane owns one 32-element quantization group, as in the original
    # thread implementation. The trailing dimension stays in lane registers.
    layout: l.constexpr = l.BlockedLayout([1, 4], [64, 1], [1, 1], [1, 0])
    lane = l.arange(0, 64, layout=l.SliceLayout(1, layout))
    word = l.arange(0, 4, layout=l.SliceLayout(0, layout))
    group_col = l.program_id(0) * 64 + lane
    row = l.program_id(1)
    scale_row_stride = (groups_per_row + 15) & 0xFFFFFFF0
    value_row_bytes = groups_per_row * 16
    row_output = output + row * (value_row_bytes + scale_row_stride)
    row_input = (input + row * input_row_stride).to(l.pointer_type(l.uint32))
    valid = group_col < groups_per_row
    values = ()
    for chunk in l.static_range(4):
        packed = l.load(
            row_input + group_col[:, None] * 16 + chunk * 4 + word[None, :],
            mask=valid[:, None],
            other=0,
        )
        even, odd = l.split(packed.reshape([64, 2, 2]))
        x, z = l.split(even)
        y, w = l.split(odd)
        words = (
            l.convert_layout(x, l.SliceLayout(1, layout)),
            l.convert_layout(y, l.SliceLayout(1, layout)),
            l.convert_layout(z, l.SliceLayout(1, layout)),
            l.convert_layout(w, l.SliceLayout(1, layout)),
        )
        pairs = ()
        for i in l.static_range(4):
            pairs += (
                (
                    (words[i] << 16).to(l.float32, bitcast=True),
                    (words[i] & 0xFFFF0000).to(l.float32, bitcast=True),
                ),
            )
        values += (
            (pairs[0][0], pairs[0][1], pairs[1][0], pairs[1][1]),
            (pairs[2][0], pairs[2][1], pairs[3][0], pairs[3][1]),
        )
    max_abs = l.full([64], 0.0, l.float32, l.SliceLayout(1, layout))
    for vector in l.static_range(8):
        max_abs = l.maximum(max_abs, NativeMxFp4Quantization.MaximumAbs(values[vector]))
    required_bits = (max_abs * (1.0 / 6.0)).to(l.uint32, bitcast=True)
    scale_byte = (required_bits >> 23) & 0xFF
    scale_byte += ((scale_byte < 0xFF) & ((required_bits & 0x7FFFFF) != 0)).to(l.uint32)
    scale_byte = l.where(max_abs == 0, 0, scale_byte)
    # A unit scale avoids division by zero for empty groups; their packed
    # representation and scale byte are explicitly zeroed below.
    scale_bits = l.where(max_abs == 0, 127, scale_byte) << 23
    scale = MxFp4Scale(scale_byte, scale_bits.to(l.float32, bitcast=True))
    packed = NativeMxFp4Quantization.Pack(values, scale, 8)
    result = l.join(l.join(packed[0], packed[2]), l.join(packed[1], packed[3]))
    result = l.convert_layout(result.reshape([64, 4]), layout)
    result = l.where((max_abs != 0)[:, None], result, 0)
    l.store(
        row_output.to(l.pointer_type(l.uint32))
        + group_col[:, None] * 4
        + word[None, :],
        result,
        mask=valid[:, None],
    )
    l.store(
        row_output + value_row_bytes + group_col,
        scale_byte,
        mask=group_col < scale_row_stride,
    )


def MegaMoEQuantizeMxFp4(input, output, rows, cols, input_row_stride, stream=None):
    if (
        cols == 0
        or cols % 32
        or input_row_stride < cols
        or input_row_stride % 8
        or (rows and (input is None or output is None))
    ):
        return kFusedMoEErrorInvalidArgument
    if rows == 0:
        return 0
    if not IsGfx950(stream, input.device):
        return kFusedMoEErrorUnsupported
    import torch
    from lib.streams import native_stream

    with torch.cuda.stream(native_stream(stream, input.device)):
        MegaMoEQuantizeMxFp4Kernel[((cols // 32 + 63) // 64, rows)](
            input,
            output,
            cols // 32,
            input_row_stride,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return 0
