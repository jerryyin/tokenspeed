"""Native MegaMoE solution registry, launch validation, and input quantizer."""

import os
from dataclasses import dataclass
from functools import cache

import torch
from lib.moe.rocm.fused_moe import (
    FusedMoESolutionId,
    IsGfx950,
    MegaMoEProducerGeometry,
    MegaMoETileShape,
    kFusedMoEErrorInvalidArgument,
    kFusedMoEErrorInvalidSolution,
    kFusedMoEErrorUnsupported,
)
from lib.moe.rocm.mega_moe.mega_moe_two_stage_kernel import (
    MegaMoECombine,
    MegaMoECombineKernel,
    MegaMoEStage1,
    MegaMoEStage2,
    MegaMoEStage12,
    MegaMoEStage12Combine,
    MegaMoETracePing,
    MegaMoETracePingKernel,
    MegaMoETwoStageCommComputeKernel,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.mega_moe_config_selector import (
    MegaMoEComputeInterConfig,
    MegaMoEConfigSelector,
    MegaMoEStage1M64W4Config,
    MegaMoEStage1M64W8Config,
    MegaMoEStage2M64Config,
    kMegaMoETwoStageMxFp4ClampedSiluSolutionId,
    kMegaMoETwoStageMxFp4KimiSituSolutionId,
    kMegaMoETwoStageMxFp4SiluSolutionId,
    kMegaMoETwoStageMxFp4SolutionId,
)
from lib.moe.rocm.quantization import MxFp4Scale, NativeMxFp4Quantization
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g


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
    # into the workspace's input rows (TOKENSPEED_PETIT_FUSED_QUANT) instead
    # of MXFP4-packed rows; it needs external top-k ids and weights.
    input_bf16: bool = False
    # The model's logical intermediate width when the weights are padded to
    # inter_dim (0: inter_dim); TOKENSPEED_PETIT_LOGICAL_INTER computes only
    # it (rounded up to 256 columns) on the calls it covers.
    logical_inter_dim: int = 0


def _stage2_m64_max_tokens() -> int:
    """``TOKENSPEED_PETIT_STAGE2_M64=N`` (read once at import): calls of at
    most N rows a rank launch stage 2 pairing each expert's adjacent 32-row
    blocks (``MegaMoEStage2M64Config``), so a W2 tile is streamed once per 64
    rows of an expert instead of once per 32. Stage 1 and the combine keep
    their configs; the outputs are bit-identical. Unset or 0 (the default)
    launches exactly the old kernels on every call."""
    value = int(os.environ.get("TOKENSPEED_PETIT_STAGE2_M64", "0") or 0)
    if value < 0:
        raise ValueError(f"TOKENSPEED_PETIT_STAGE2_M64 must be >= 0; got {value}")
    return value


kStage2M64MaxTokens = _stage2_m64_max_tokens()


# Petit's decode modes (TOKENSPEED_PETIT_FUSED_STAGE2,
# TOKENSPEED_PETIT_PIPELINED_DISPATCH and TOKENSPEED_PETIT_LOGICAL_INTER here;
# TOKENSPEED_PETIT_DIRECT_ROUTES and
# TOKENSPEED_PETIT_FUSED_QUANT in the TokenSpeed caller) are on together by
# default for calls of up to this many rows a rank where they were benched
# and served: DeepSeek V4.1 Flash's experts (5,120 hidden, the intermediate
# padded to 2,560; the target's 384 experts top 6 and its DSpark draft's 128
# top 3) at 8 ranks. Each is bit-exact against the old kernels. Every other
# model and rank count keeps the old kernels unless its variable is set.
# TOKENSPEED_PETIT_STAGE2_SHARE_W2 and TOKENSPEED_PETIT_WEIGHT_POLICY (row
# bounds of the fused stage two) take the same default, and
# TOKENSPEED_PETIT_COMBINE_ZERO_FILLER is on by default for the same
# configurations (``CombineZeroFillerOn``): served together with the decode
# modes for an hour without a hang, each bit-exact, the two row bounds
# benched lower; 0 restores each old path.
kDecodeModesDefaultRows = 1024

# DeepSeek V4.1 Flash's target experts with 32 redundant slots (EP8 only):
# 384 routed experts + 32 replicas.
DSV41_FLASH_REPLICATED_SLOTS = 416


def DecodeModesDefault(num_ranks, hidden_size, inter_dim) -> bool:
    """Whether a Petit configuration of ``num_ranks`` ranks, ``hidden_size``
    and padded ``inter_dim`` takes the decode modes by default."""
    return (num_ranks, hidden_size, inter_dim) == (8, 5120, 2560)


def DecodeModesDefaultRows(config) -> int:
    """Rows a rank up to which an unset decode-mode switch is on for an
    adapter's ``config`` (``kDecodeModesDefaultRows`` where
    ``DecodeModesDefault``, else 0)."""
    if DecodeModesDefault(config.kNumRanks, config.kHiddenSize, config.kInterDim):
        return kDecodeModesDefaultRows
    return 0


def _decode_mode_rows(name: str) -> int | None:
    """A decode-mode row bound read once at import: None when ``name`` is
    unset (the configuration's default), else its value (empty: 0)."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = int(raw or 0)
    if value < 0:
        raise ValueError(f"{name} must be >= 0; got {value}")
    return value


def _decode_mode_bound(value, config) -> int:
    """A decode-mode switch's row bound for ``config``: its value, or unset
    (None) the configuration's default."""
    return DecodeModesDefaultRows(config) if value is None else value


def _fused_stage2_max_tokens() -> int | None:
    """``TOKENSPEED_PETIT_FUSED_STAGE2=N`` (read once at import): calls of at
    most N rows a rank run stage two inside the stage-1 launch
    (``MegaMoEStage12``): after a CTA's last stage-1 ticket it takes stage
    two's tickets block-major, each waiting only for its own block's
    stage-1 tiles, so a layer launches one kernel fewer and W2 tiles and
    their returns run beside the last stage-1 tiles. With an eight-wave
    stage-1 tile a ticket is one 32-row block by two W2 tiles. Outputs are
    bit-identical; it takes precedence over TOKENSPEED_PETIT_STAGE2_M64.
    Unset, the decode modes' default (``DecodeModesDefaultRows``); 0 launches
    exactly the old kernels."""
    return _decode_mode_rows("TOKENSPEED_PETIT_FUSED_STAGE2")


kFusedStage2MaxTokens = _fused_stage2_max_tokens()


def _fused_combine() -> bool:
    """``TOKENSPEED_PETIT_FUSED_COMBINE=1`` (read once at import): a call that
    TOKENSPEED_PETIT_FUSED_STAGE2 fuses also runs the combine in that launch
    (``MegaMoEStage12Combine``): after its last stage-2 ticket every CTA
    joins the cross-rank handoff, waits for the slowest rank there and sums
    its tokens' routes, so a layer is one launch. Outputs are bit-identical.
    ``=2`` fuses it too, with vLLM's finish handoff (``_finish_combine``).
    Off (the default) keeps the combine's own launch."""
    return os.environ.get("TOKENSPEED_PETIT_FUSED_COMBINE", "0") in ("1", "2")


kFusedCombine = _fused_combine()


def _finish_combine() -> bool:
    """``TOKENSPEED_PETIT_FUSED_COMBINE=2`` (read once at import): the fused
    combine of ``=1`` ends the launch as vLLM's fused EP MoE kernel does
    (amd-kernels ``fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``): stage two's
    epilogues return their rows with system-scope write-through stores
    (sc0 sc1) instead of non-temporal ones, each CTA that runs out of stage-2
    tickets drains its own stores (``s_waitcnt vmcnt(0)``) and counts itself
    on the rank's finish counter with an agent-scope atomic, and the rank's
    last CTA alone stores the call's epoch into every rank's finish signal.
    No CTA issues a system-scope release (no L2 write-back while others still
    stream W2) and none waits for the others of its rank at a grid barrier;
    every CTA then waits for all ranks' finish signals and sums its tokens'
    routes as the combine does. Outputs are bit-identical."""
    return os.environ.get("TOKENSPEED_PETIT_FUSED_COMBINE", "0") == "2"


kFinishCombine = _finish_combine()


def _combine_zero_filler() -> bool | None:
    """``TOKENSPEED_PETIT_COMBINE_ZERO_FILLER=1`` (read once at import): the
    combine that sums each token's routes (``MegaMoECombine``, or the fused
    combine of TOKENSPEED_PETIT_FUSED_COMBINE) also stores zeros into the
    output's filler rows, ``num_tokens * live // padded`` to ``num_tokens``,
    of a padded graph replay, in its own grid before it waits for the peers,
    so TokenSpeed no longer launches ``_zero_padded_moe_rows_kernel`` before
    each finalized Petit call (``MegaMoECombineZeroFiller``). The live rows
    and the zeros are bit-identical to that kernel's. Any other value
    (``0``) launches exactly the old kernels; unset (None), the decode
    modes' configurations take it (``CombineZeroFillerOn``)."""
    value = os.environ.get("TOKENSPEED_PETIT_COMBINE_ZERO_FILLER")
    return None if value is None else value == "1"


kCombineZeroFiller = _combine_zero_filler()


def CombineZeroFillerOn(value, num_ranks, hidden_size, inter_dim) -> bool:
    """TOKENSPEED_PETIT_COMBINE_ZERO_FILLER for a configuration of
    ``num_ranks`` ranks, ``hidden_size`` and padded ``inter_dim``: its value,
    or unset (None) whether the configuration takes the decode modes by
    default (``DecodeModesDefault``). It is not bounded by rows: it changes
    no variant key, and a call without a padded replay's filler rows (an
    eager call, at (1, 1)) zeroes none."""
    if value is None:
        return DecodeModesDefault(num_ranks, hidden_size, inter_dim)
    return bool(value)


def _combine_reducers() -> int:
    """``TOKENSPEED_PETIT_COMBINE_REDUCERS=R`` (read once at import): the
    fused combine of ``TOKENSPEED_PETIT_FUSED_COMBINE=2`` waits for every
    rank and sums the routes in CTAs 0..R-1 only; every other CTA leaves the
    launch once its stage-two tickets are counted on the rank's finish
    count (and, were it the rank's last, after its epoch store), so its CU
    is free for the auxiliary stream's work (the shared expert's tail)
    while the reducers wait for the slowest rank. R is a multiple of 8 up
    to the launch's 256 CTAs. Outputs are bit-identical (each token's
    routes are summed in slot order by one wave either way). Unset or 0
    (the default) launches exactly the old kernels; without ``=2`` it does
    nothing."""
    value = int(os.environ.get("TOKENSPEED_PETIT_COMBINE_REDUCERS", "0") or 0)
    if value < 0 or value % 8:
        raise ValueError(
            "TOKENSPEED_PETIT_COMBINE_REDUCERS must be 0 or a positive "
            f"multiple of 8; got {value}"
        )
    return value


kCombineReducers = _combine_reducers()


def _pipelined_dispatch_max_tokens() -> int | None:
    """``TOKENSPEED_PETIT_PIPELINED_DISPATCH=N`` (read once at import): calls of
    at most N rows a rank launch a stage-1 kernel (any of MegaMoEStage1,
    MegaMoEStage12, MegaMoEStage12Combine) whose dispatch producer blocks
    copy one payload row a wave and load each row whole one row ahead (its
    route two rows ahead) of the previous row's stores, so no wave waits for
    a store to a peer to complete before its next load, and split an expert
    of 64 rows or more over the destination's producers at every producer
    count; and whose owner block loads its route experts four a thread and
    every source rank's counts at once before counting, planning and listing
    them, instead of one load and its wait at a time. Outputs are
    bit-identical (the same bytes to the same pool rows' sets, the same
    arrival bits). Unset, the decode modes' default
    (``DecodeModesDefaultRows``); 0 launches exactly the old kernels."""
    return _decode_mode_rows("TOKENSPEED_PETIT_PIPELINED_DISPATCH")


kPipelinedDispatchMaxTokens = _pipelined_dispatch_max_tokens()


def _logical_inter_max_tokens() -> int | None:
    """``TOKENSPEED_PETIT_LOGICAL_INTER=N`` (read once at import): calls of at
    most N rows a rank whose weights are padded past the model's logical
    intermediate width (``MegaMoEParams.logical_inter_dim``; DeepSeek V4.1
    Flash: 2,304 of 2,560) compute only that width rounded up to 256 columns
    (``MegaMoEComputeInterConfig``): 9 stage-1 tiles a block instead of 10 and
    9 stage-2 K steps instead of 10, so the zero padding of W13 and W2 is no
    longer streamed or multiplied. The weights, scales and workspace keep
    their padded layout (prefill's calls share them). Outputs are
    bit-identical (the padded columns contributed exact zeros, added last).
    It applies to whichever stage-1, stage-2 or fused launch the call makes.
    Unset, the decode modes' default (``DecodeModesDefaultRows``); 0 launches
    exactly the old kernels."""
    return _decode_mode_rows("TOKENSPEED_PETIT_LOGICAL_INTER")


kLogicalInterMaxTokens = _logical_inter_max_tokens()


def _stage2_share_w2_max_tokens() -> int | None:
    """``TOKENSPEED_PETIT_STAGE2_SHARE_W2=N`` (read once at import): calls of
    at most N rows a rank whose stage two TOKENSPEED_PETIT_FUSED_STAGE2 fuses
    into an eight-wave stage-1 launch take two adjacent 32-row blocks of one
    expert (one 64-row stage-1 tile's rows) by two W2 tiles a ticket and load
    each W2 K stage once for both blocks, so an expert's W2 tiles are
    streamed once per 64 of its rows instead of once per 32, as vLLM's fused
    EP kernel's 64- and 128-row GEMM2 blocks stream them once per block. An
    expert's last single block runs the one-block ticket. Outputs are
    bit-identical. Unset, the decode modes' default
    (``DecodeModesDefaultRows``); 0 launches exactly the old kernels."""
    return _decode_mode_rows("TOKENSPEED_PETIT_STAGE2_SHARE_W2")


kStage2ShareW2MaxTokens = _stage2_share_w2_max_tokens()


def _push_lists_ahead_max_tokens() -> int:
    """``TOKENSPEED_PETIT_PUSH_LISTS_AHEAD=N`` (read once at import): calls of
    at most N rows a rank whose dispatch TOKENSPEED_PETIT_PIPELINED_DISPATCH
    pipelines push each producer's (destination, expert) lists back to back:
    the next list's first routes load as the current list's rows start and
    its first row before the current list's stores drain, so a list's drain
    and arrival bits overlap the next list's first loads instead of
    preceding them (r5-petit2 section 8 item 4). A list that gives the
    producer no rows is skipped (it stored nothing and its arrival bits were
    0). Outputs are bit-identical (the same bytes to the same pool rows, the
    same arrival bits). Unset or 0 (the default) launches exactly the old
    kernels."""
    value = int(os.environ.get("TOKENSPEED_PETIT_PUSH_LISTS_AHEAD", "0") or 0)
    if value < 0:
        raise ValueError(
            f"TOKENSPEED_PETIT_PUSH_LISTS_AHEAD must be >= 0; got {value}"
        )
    return value


kPushListsAheadMaxTokens = _push_lists_ahead_max_tokens()


def _weight_policy_max_tokens() -> int | None:
    """``TOKENSPEED_PETIT_WEIGHT_POLICY=N`` (read once at import): calls of at
    most N rows a rank whose stage two TOKENSPEED_PETIT_FUSED_STAGE2 fuses
    into the stage-1 launch pick each ticket's weight-load cache policy
    from its expert's block count, as vLLM's fused EP kernel does for its
    hot experts (amd-kernels ``fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``,
    ``kernel.py`` 528-533 and 716-727): a stage-1 ticket of an expert with
    more rows than one stage-1 tile, and a stage-2 ticket of an expert with
    more rows than one ticket (64 with TOKENSPEED_PETIT_STAGE2_SHARE_W2's
    pairs, else 32), loads its W13 or W2 tiles through the cache, so the
    concurrent blocks of a hot expert share them in L2; a lone block streams
    them non-temporally, so it does not evict them. Outputs are
    bit-identical (only the loads' cache bits differ). Unset, the decode
    modes' default (``DecodeModesDefaultRows``); 0 launches exactly the old
    kernels."""
    return _decode_mode_rows("TOKENSPEED_PETIT_WEIGHT_POLICY")


kWeightPolicyMaxTokens = _weight_policy_max_tokens()


def _petit_trace() -> bool:
    """Per-hop instrumentation: ``TOKENSPEED_PETIT_TRACE=1`` (read once at
    import) stamps ``s_memrealtime`` at fixed sites of stage 1 (and of a fused
    stage two), stage 2 and the combine into an 8-call ring in each rank's
    local workspace (``MegaMoEWorkspace.TraceOffset``;
    ``MegaMoEWorkspaceInfo.trace_offset`` and ``trace_bytes`` locate it) and
    enables ``MegaMoETracePingRun``. Off (the default) leaves keys, workspace
    bytes and kernels unchanged."""
    return os.environ.get("TOKENSPEED_PETIT_TRACE", "0") == "1"


kPetitTrace = _petit_trace()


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
    # TOKENSPEED_PETIT_TRACE: byte offset of the trace region in the rank's
    # heap and its size (0, 0 when off); layout in MegaMoEWorkspace.TraceOffset.
    trace_offset: int = 0
    trace_bytes: int = 0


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


class MegaMoESolutionAdapter:
    def __init__(self, solution):
        self.Config = (
            MegaMoEConfigSelector(solution, kTrace=True)
            if kPetitTrace
            else MegaMoEConfigSelector(solution)
        )
        self.Workspace = MegaMoEWorkspace(self.Config)

    @cache
    def Kernels(
        self,
        external,
        m64,
        w8,
        reduce_routes,
        stage2_m64=False,
        input_bf16=False,
        fuse_stage2=False,
        fuse_combine=False,
        pipelined_dispatch=False,
        compute_inter=0,
        finish_combine=False,
        zero_filler=False,
        share_w2=False,
        lists_ahead=False,
        weight_policy=False,
        combine_reducers=0,
    ):
        # weight_policy (TOKENSPEED_PETIT_WEIGHT_POLICY, with fuse_stage2):
        # each ticket's weight loads cached or streamed by its expert's blocks.
        # combine_reducers (TOKENSPEED_PETIT_COMBINE_REDUCERS, with
        # finish_combine): only that many CTAs wait and reduce.
        # lists_ahead (TOKENSPEED_PETIT_PUSH_LISTS_AHEAD, with
        # pipelined_dispatch): the producers push their lists back to back.
        # share_w2 (TOKENSPEED_PETIT_STAGE2_SHARE_W2, with fuse_stage2 and w8):
        # the fused stage two's tickets share W2 across two blocks.
        # compute_inter (TOKENSPEED_PETIT_LOGICAL_INTER): stage one and two
        # compute that many intermediate columns; the combine is unchanged.
        # finish_combine (TOKENSPEED_PETIT_FUSED_COMBINE=2, with fuse_combine):
        # the fused combine ends with vLLM's finish handoff.
        # zero_filler (TOKENSPEED_PETIT_COMBINE_ZERO_FILLER, reduced routes
        # only): the combine, fused or not, zeroes a padded replay's filler rows.
        Config = (
            self.ComputeInterConfig(compute_inter) if compute_inter else self.Config
        )
        SelectedStage1 = (
            MegaMoEStage1M64W8Config(Config)
            if w8
            else MegaMoEStage1M64W4Config(Config) if m64 else Config
        )
        Stage2 = MegaMoEStage2M64Config(Config) if stage2_m64 else Config
        stage1_kw = {"kInputBf16": True} if input_bf16 else {}
        if fuse_stage2:
            # The stage-1 kernel runs stage two too (MegaMoEStage12); the
            # stage-2 kernel returned is not launched.
            stage1_kw["kFuseStage2"] = True
            if share_w2:
                stage1_kw["kShareW2"] = True
            if weight_policy:
                stage1_kw["kWeightPolicy"] = True
        if fuse_combine:
            # ... and the combine (MegaMoEStage12Combine); the combine kernel
            # returned is not launched either.
            stage1_kw.update(kFuseCombine=True, kReduceRoutes=reduce_routes)
            if finish_combine:
                stage1_kw["kFinishCombine"] = True
                if combine_reducers:
                    stage1_kw["kCombineReducers"] = combine_reducers
        if pipelined_dispatch:
            # The stage-1 kernel's dispatch pushes pipelined rows.
            stage1_kw["kPipelinedDispatch"] = True
            if lists_ahead:
                stage1_kw["kListsAhead"] = True
        combine_kw = {}
        if zero_filler and reduce_routes:
            combine_kw["kZeroFiller"] = True
            if fuse_combine:
                stage1_kw["kZeroFiller"] = True
        return (
            MegaMoETwoStageCommComputeKernel(SelectedStage1, external, **stage1_kw),
            MegaMoETwoStageCommComputeKernel(Stage2, external),
            MegaMoECombineKernel(self.Config, reduce_routes, **combine_kw),
        )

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
            *(
                (W.kLocalOffsetBase + W.TraceOffset(0, 0, 0, 0), W.kTraceBytes)
                if W.kTrace
                else ()
            ),
        )

    def Stage1Tile(self, num_tokens):
        """Return the stage-1 tile flags ``(m64, w8)`` for a per-rank count."""
        C = self.Config
        return num_tokens >= C.kM64MinTokens, num_tokens >= C.kM64W8MinTokens

    def Stage2M64(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank pairs stage 2's blocks:
        ``TOKENSPEED_PETIT_STAGE2_M64`` set to at least that count (decode),
        unless TOKENSPEED_PETIT_FUSED_STAGE2 fuses the call's stage two."""
        return 0 < num_tokens <= kStage2M64MaxTokens and not self.FusedStage2(
            num_tokens
        )

    def FusedStage2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank runs stage two inside
        the stage-1 launch: ``TOKENSPEED_PETIT_FUSED_STAGE2`` set to at least
        that count (decode), or unset the decode modes' default."""
        return 0 < num_tokens <= _decode_mode_bound(kFusedStage2MaxTokens, self.Config)

    def ShareW2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank shares W2 across two
        blocks of an expert in its fused stage two:
        ``TOKENSPEED_PETIT_STAGE2_SHARE_W2`` set to at least that count (unset,
        the decode modes' default), a stage two TOKENSPEED_PETIT_FUSED_STAGE2
        fuses, and an eight-wave stage-1 tile (the fused tickets of two W2
        tiles)."""
        return (
            0 < num_tokens <= _decode_mode_bound(kStage2ShareW2MaxTokens, self.Config)
            and self.FusedStage2(num_tokens)
            and self.Stage1Tile(num_tokens)[1]
        )

    def WeightPolicy(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank picks each ticket's
        weight-load cache policy from its expert's block count:
        ``TOKENSPEED_PETIT_WEIGHT_POLICY`` set to at least that count (unset,
        the decode modes' default) and a stage two
        TOKENSPEED_PETIT_FUSED_STAGE2 fuses."""
        bound = _decode_mode_bound(kWeightPolicyMaxTokens, self.Config)
        return 0 < num_tokens <= bound and self.FusedStage2(num_tokens)

    def FusedCombine(self, num_tokens):
        """Whether such a call runs the combine in that launch too
        (``TOKENSPEED_PETIT_FUSED_COMBINE=1``)."""
        return kFusedCombine and self.FusedStage2(num_tokens)

    def FinishCombine(self, num_tokens):
        """Whether such a call's fused combine ends with vLLM's finish handoff
        (``TOKENSPEED_PETIT_FUSED_COMBINE=2``)."""
        return kFinishCombine and self.FusedCombine(num_tokens)

    def CombineReducers(self, num_tokens):
        """The CTAs that wait and reduce in such a call's finish handoff
        (``TOKENSPEED_PETIT_COMBINE_REDUCERS``), or 0: all of them."""
        return kCombineReducers if self.FinishCombine(num_tokens) else 0

    def CombineZeroFiller(self, num_tokens, reduce_routes):
        """Whether a call's combine zeroes a padded replay's filler rows
        (``TOKENSPEED_PETIT_COMBINE_ZERO_FILLER=1``, or unset the decode
        modes' configurations, ``CombineZeroFillerOn``): every call that sums
        its tokens' routes, fused or not, at any row count (eager calls run
        at (1, 1), where there are none)."""
        C = self.Config
        on = CombineZeroFillerOn(
            kCombineZeroFiller, C.kNumRanks, C.kHiddenSize, C.kInterDim
        )
        return on and bool(reduce_routes)

    def PipelinedDispatch(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank pushes its dispatch
        rows pipelined: ``TOKENSPEED_PETIT_PIPELINED_DISPATCH`` set to at least
        that count, or unset the decode modes' default."""
        bound = _decode_mode_bound(kPipelinedDispatchMaxTokens, self.Config)
        return 0 < num_tokens <= bound

    def PushListsAhead(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank pushes each producer's
        lists back to back: ``TOKENSPEED_PETIT_PUSH_LISTS_AHEAD`` set to at
        least that count, a pipelined dispatch, and fewer than 64 experts a
        rank (a producer's lists are one 64-bit mask)."""
        C = self.Config
        return (
            0 < num_tokens <= kPushListsAheadMaxTokens
            and self.PipelinedDispatch(num_tokens)
            and C.kNumExperts // C.kNumRanks < 64
        )

    def ComputeInterDim(self, num_tokens, logical_inter_dim):
        """The intermediate columns a call of ``num_tokens`` rows a rank
        computes when narrower than ``kInterDim``, else 0 (all of them):
        ``TOKENSPEED_PETIT_LOGICAL_INTER`` set to at least that count (unset,
        the decode modes' default) and the
        weights' logical width ``logical_inter_dim`` (rounded up to the
        256-column tile) below ``kInterDim``."""
        C = self.Config
        bound = _decode_mode_bound(kLogicalInterMaxTokens, C)
        if not (0 < num_tokens <= bound) or logical_inter_dim <= 0:
            return 0
        compute = (logical_inter_dim + C.kGroupDim - 1) // C.kGroupDim * C.kGroupDim
        return compute if compute < C.kInterDim else 0

    def Invoke(self, params, compile_only):
        """Launch the three kernels (two with TOKENSPEED_PETIT_FUSED_STAGE2's
        fused stage two), or with ``compile_only`` only compile them.

        ``compile_only`` builds exactly the specializations a launch with the
        same params would (tile, producer geometry, rank, Triton's integer
        classes of ``num_tokens``) and launches nothing, so it is not a
        collective and may run on one rank alone.
        """
        C, p = self.Config, params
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
            or p.inter_dim != C.kInterDim
            or not 0 <= p.logical_inter_dim <= C.kInterDim
            or external_input_count not in (0, 3)
        ):
            return kFusedMoEErrorInvalidArgument
        # Only a call the switch pairs names stage2_m64, so off keeps the old
        # Kernels cache entries and kernels.
        stage2_kw = {"stage2_m64": True} if self.Stage2M64(p.num_tokens) else {}
        fuse_stage2 = self.FusedStage2(p.num_tokens)
        fuse_combine = self.FusedCombine(p.num_tokens)
        if fuse_stage2:
            stage2_kw["fuse_stage2"] = True
            # Only a call the switch covers names share_w2, so off keeps the
            # old Kernels cache entries and kernels.
            if self.ShareW2(p.num_tokens):
                stage2_kw["share_w2"] = True
            # Only a call the switch covers names weight_policy.
            if self.WeightPolicy(p.num_tokens):
                stage2_kw["weight_policy"] = True
        if fuse_combine:
            stage2_kw["fuse_combine"] = True
            if self.FinishCombine(p.num_tokens):
                stage2_kw["finish_combine"] = True
                # Only a call the switch covers names combine_reducers.
                if self.CombineReducers(p.num_tokens):
                    stage2_kw["combine_reducers"] = self.CombineReducers(
                        p.num_tokens
                    )
        zero_filler = self.CombineZeroFiller(p.num_tokens, p.reduce_routes)
        if zero_filler:
            stage2_kw["zero_filler"] = True
        if self.PipelinedDispatch(p.num_tokens):
            stage2_kw["pipelined_dispatch"] = True
            # Only a call the switch covers names lists_ahead.
            if self.PushListsAhead(p.num_tokens):
                stage2_kw["lists_ahead"] = True
        compute_inter = self.ComputeInterDim(p.num_tokens, p.logical_inter_dim)
        if compute_inter:
            stage2_kw["compute_inter"] = compute_inter
        if p.input_bf16:
            if external_input_count != 3:
                return kFusedMoEErrorInvalidArgument
            stage2_kw["input_bf16"] = True
        stage1, stage2, combine = self.Kernels(
            external_input_count == 3,
            *self.Stage1Tile(p.num_tokens),
            p.reduce_routes,
            **stage2_kw,
        )
        from lib.streams import native_stream

        def Launch(kernel, grid):
            return kernel.warmup if compile_only else kernel[grid]

        live_rows = MegaMoELiveRows(p.workspace.device)

        def Grid(blocks):
            # warmup() takes the grid as a keyword; a launch takes it above.
            return {"grid": blocks} if compile_only else {}

        with torch.cuda.stream(native_stream(p.stream, p.workspace.device)):
            if fuse_combine:
                Launch(MegaMoEStage12Combine, (C.kNumSMs,))(
                    p.w13,
                    p.scales_w13,
                    p.num_tokens,
                    p.w13_bias,
                    p.w2,
                    p.scales_w2,
                    p.w2_bias,
                    p.out,
                    p.output_row_stride,
                    p.workspace,
                    p.rank,
                    p.input_tokens,
                    p.input_topk_ids,
                    p.input_topk_weights,
                    live_rows,
                    stage1,
                    num_warps=stage1.kNumWarps,
                    enable_fp_fusion=False,
                    **Grid((C.kNumSMs,)),
                )
                return 0
            if fuse_stage2:
                Launch(MegaMoEStage12, (C.kNumSMs,))(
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
                    **Grid((C.kNumSMs,)),
                )
                Launch(MegaMoEStage2, (stage2.kStage2GridBlocks,))(
                    p.w2,
                    p.scales_w2,
                    p.w2_bias,
                    p.workspace,
                    p.rank,
                    stage2,
                    num_warps=stage2.kNumWarps,
                    enable_fp_fusion=False,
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


def MegaMoETracePingRun(solution_id, workspace, rank, phase, seq_base, stream=None):
    """Clock alignment for TOKENSPEED_PETIT_TRACE (a collective: launch on
    every rank). Rank 0 and each peer r exchange ``kTracePingIters`` store /
    poll round trips with the protocol's system-scope stores and polls; rank 0
    stamps each send and each reply seen, rank r each ping seen and each reply
    sent, into the trace region's ping block ``phase`` (0 before, 1 after a
    traced replay). ``seq_base`` must grow by at least ``kTracePingIters`` per
    call on the same workspace (the words are never reset). Returns 0, or an
    error when the switch is off."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        return kFusedMoEErrorInvalidSolution
    if not adapter.Workspace.kTrace or phase not in (0, 1):
        return kFusedMoEErrorInvalidArgument
    from lib.streams import native_stream

    kernel = MegaMoETracePingKernel(adapter.Config)
    with torch.cuda.stream(native_stream(stream, workspace.device)):
        MegaMoETracePing[(1,)](workspace, rank, phase, seq_base, kernel, num_warps=1)
    return 0


def MegaMoEStage1Tile(solution_id, num_tokens):
    """Name the stage-1 tile one rank launches for ``num_tokens`` rows."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    m64, w8 = adapter.Stage1Tile(int(num_tokens))
    return "m64_w8" if w8 else "m64_w4" if m64 else "m32"


def MegaMoEStage2Tile(solution_id, num_tokens):
    """Name the stage-2 tile one rank launches for ``num_tokens`` rows:
    ``fused`` (stage two inside the stage-1 launch,
    TOKENSPEED_PETIT_FUSED_STAGE2), ``fused_combine`` (the combine too,
    TOKENSPEED_PETIT_FUSED_COMBINE=1), ``fused_finish`` (the combine too, with
    vLLM's finish handoff, TOKENSPEED_PETIT_FUSED_COMBINE=2), ``m64`` (an expert's adjacent 32-row
    blocks paired, TOKENSPEED_PETIT_STAGE2_M64) or ``m32``."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    if adapter.FinishCombine(int(num_tokens)):
        return "fused_finish"
    if adapter.FusedCombine(int(num_tokens)):
        return "fused_combine"
    if adapter.FusedStage2(int(num_tokens)):
        return "fused"
    return "m64" if adapter.Stage2M64(int(num_tokens)) else "m32"


def MegaMoEStage2ShareW2(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows shares W2 across two
    blocks of an expert in its fused stage two
    (TOKENSPEED_PETIT_STAGE2_SHARE_W2)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.ShareW2(int(num_tokens))


def MegaMoEWeightPolicy(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows picks each ticket's
    weight-load cache policy from its expert's block count
    (TOKENSPEED_PETIT_WEIGHT_POLICY)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.WeightPolicy(int(num_tokens))


def MegaMoEPushListsAhead(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows pushes each producer's
    lists back to back (TOKENSPEED_PETIT_PUSH_LISTS_AHEAD)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PushListsAhead(int(num_tokens))


def MegaMoECombineZeroFiller(num_ranks=None, hidden_size=None, inter_dim=None):
    """Whether the combine of every finalized (reduced) call of a
    configuration of ``num_ranks`` ranks, ``hidden_size`` and padded
    ``inter_dim`` zeroes a padded replay's filler rows itself
    (TOKENSPEED_PETIT_COMBINE_ZERO_FILLER, or unset ``CombineZeroFillerOn``'s
    default), so the caller need not. A set value needs no configuration."""
    if kCombineZeroFiller is None and None in (num_ranks, hidden_size, inter_dim):
        raise ValueError(
            "TOKENSPEED_PETIT_COMBINE_ZERO_FILLER is unset: name the configuration"
        )
    return CombineZeroFillerOn(kCombineZeroFiller, num_ranks, hidden_size, inter_dim)


def MegaMoEPipelinedDispatch(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows pushes its dispatch rows
    pipelined (TOKENSPEED_PETIT_PIPELINED_DISPATCH)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.PipelinedDispatch(int(num_tokens))


def MegaMoEComputeInterDim(solution_id, num_tokens, logical_inter_dim):
    """The intermediate columns one rank's call of ``num_tokens`` rows
    computes with weights of logical width ``logical_inter_dim``
    (TOKENSPEED_PETIT_LOGICAL_INTER), or 0 when it computes all of them."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.ComputeInterDim(int(num_tokens), int(logical_inter_dim))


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
