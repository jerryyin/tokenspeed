"""Native MegaMoE solution registry, launch validation, and input quantizer."""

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
    MegaMoEStage1,
    MegaMoEStage2,
    MegaMoEStage12,
    combine_kernel,
    raw_lds_attrs,
    stage1_kernel,
    stage2_kernel,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.mega_moe_config_selector import (
    MegaMoEConfigSelector,
    kMegaMoETwoStageMxFp4ClampedSiluSolutionId,
    kMegaMoETwoStageMxFp4KimiSituSolutionId,
    kMegaMoETwoStageMxFp4SiluSolutionId,
    kMegaMoETwoStageMxFp4SolutionId,
)
from lib.moe.rocm.mem.bias import NoopBiasLayout
from lib.moe.rocm.quantization import MxFp4Scale, NativeMxFp4Quantization
from lib.tal.device import source_key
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
    # The model's intermediate width when the weights are zero-padded past it
    # (0: inter_dim); a call with rows computes only it, rounded up to 256
    # columns (ComputeInterDim).
    logical_inter_dim: int = 0


@dataclass(frozen=True)
class DecodeModeRegion:
    """Rows a rank, ``first``..``last`` inclusive, where a decode mode runs for
    one Petit geometry: the solution's ranks, experts, top-k, hidden size and
    padded intermediate width. ``evidence`` names the measurement that placed
    the rows."""

    num_ranks: int
    num_experts: int
    top_k: int
    hidden_size: int
    inter_dim: int
    first: int
    last: int
    evidence: str


# Decode modes forced for tests and tools: mode name -> row bound, the mode on
# for calls of 1..N rows a rank and off with 0; a mode not named here follows
# its region table. Empty by default and never read from the environment; set
# it before the first Petit call (and before the startup warm-up).
kDecodeModesForced: dict[str, int] = {}


def _decode_mode_on(regions, mode, config, num_tokens) -> bool:
    """Whether decode mode ``mode`` runs for a call of ``num_tokens`` rows a
    rank of the adapter's ``config``: kDecodeModesForced's bound when it names
    the mode, else a row of ``regions`` for the geometry that holds the count.
    Never for an empty call."""
    if num_tokens <= 0:
        return False
    forced = kDecodeModesForced.get(mode)
    if forced is not None:
        return num_tokens <= forced
    geometry = (
        config.kNumRanks,
        config.kNumExperts,
        config.kTopK,
        config.kHiddenSize,
        config.kInterDim,
    )
    return any(
        geometry
        == (
            region.num_ranks,
            region.num_experts,
            region.top_k,
            region.hidden_size,
            region.inter_dim,
        )
        and region.first <= num_tokens <= region.last
        for region in regions
    )


# Stage two inside the stage-1 launch (MegaMoEStage12): after a CTA's last
# stage-1 ticket it takes stage two's tickets block-major, each waiting only
# for its own block's stage-1 tiles, so a layer launches one kernel fewer and
# W2 tiles and their returns run beside the last stage-1 tiles. Bit-identical
# to the two launches, and faster only in a row region: a row is on where the
# mean of the test, skew 0.5 and uniform routings' pooled fused on/off ratios
# (one MoE layer, the toolkit's petit_layer.py) is below 1 beyond the lease's
# identical-kernel floor; an unmeasured row is on only between two measured
# rows that are, and so is a measured row whose mean is even (within the
# floor) between two, since one interval is the simpler table. Each row's
# evidence names its measurement.
kFusedStage2Regions = (
    DecodeModeRegion(
        4,
        384,
        6,
        5120,
        2560,
        128,
        1536,
        evidence=(
            "dsv41-mi355-petit-decode-modes r2-ep8b block (4b), DeepSeek V4.1 "
            "Flash at EP4, fused on/off in the stack, mean over routings "
            "(floor 0.3 %): 128 0.9635, 256 0.9619, 384 0.9274, 466 0.9003, "
            "1164 0.9518, 1536 0.9739 lower; 2048 1.0257 higher; nothing "
            "measured below 128"
        ),
    ),
    DecodeModeRegion(
        4,
        128,
        3,
        5120,
        2560,
        80,
        1024,
        evidence=(
            "dsv41-mi355-petit-decode-modes r2-ep8b block (5), DeepSeek V4.1 "
            "Flash DSpark at EP4, fused on/off in the stack, mean over routings "
            "(floor 0.3 %): 5 1.0560 higher; 80 0.9371, 466 0.7868, 1024 "
            "0.9210 lower; nothing measured above 1024"
        ),
    ),
    DecodeModeRegion(
        8,
        384,
        6,
        5120,
        2560,
        8,
        1024,
        evidence=(
            "dsv41-mi355-petit-decode-modes r3-ep8 block (4), DeepSeek V4.1 "
            "Flash at EP8, fused on/off in the stack (N-pdlif/N-pdli), mean "
            "over routings (floor 0.3 %): 1 1.0230 higher; 8 0.9366, 16 "
            "0.9390, 32 0.9476, 128 0.9785, 768 0.9730 lower; 896 0.9984 even, "
            "joined; 1024 0.9853 lower; 1536 1.0150, 2048 1.0117 higher"
        ),
    ),
    DecodeModeRegion(
        8,
        128,
        3,
        5120,
        2560,
        255,
        1024,
        evidence=(
            "dsv41-mi355-petit-decode-modes r3-ep8 block (4), DeepSeek V4.1 "
            "Flash DSpark at EP8, fused on/off in the stack (N-pdlif/N-pdli), "
            "mean over routings (floor 0.5 %): 5 1.0376, 16 1.0670, 80 "
            "1.0403, 128 1.0339 higher; 255 0.9056, 256 0.9668, 466 0.8160, "
            "1024 0.9696 lower; nothing measured above 1024"
        ),
    ),
)


# The dispatch's hot-expert split at 192 producers: an expert's list of 64
# rows or more from this rank goes from all of its destination's producer
# blocks, an even slice each, as the 56-producer geometry always does, instead
# of from one block while the destination's other producers idle. Bit-identical
# to the old assignment, and faster only under concentrated routing: a row is
# on where the skew 1.0 or 1.5 routing's pooled split on/off ratio (one MoE
# layer, the toolkit's petit_layer.py, inside the stack) is below 1 beyond the
# lease's identical-kernel floor and no routing of test, uniform and skew 0.5,
# 1.0 and 1.5 is above it beyond the floor; an unmeasured row is on only
# between two measured rows that are, and so is a measured row whose mean over
# the five routings is even (within the floor) between two. The rows lie in
# 64..511 rows a rank: below 64 no list can be split, and from 512 rows a rank
# DeepSeek V4.1 Flash at EP8 runs 56 producers, which always split.
kSplitHotExpertsRegions = (
    DecodeModeRegion(
        8,
        384,
        6,
        5120,
        2560,
        160,
        511,
        evidence=(
            "dsv41-mi355-petit-decode-modes r3-split block (A), DeepSeek V4.1 "
            "Flash at EP8, split on/off in the stack (N-shpdlif/N-pdlif) under "
            "test, skew 0.5, uniform, skew 1.0, skew 1.5 (floor 0.3 %): 32, "
            "64, 96 higher under skew 0.5 or 1.0 or 1.5; 128 even under all "
            "five; 160 lower under skew 1.0 (0.9884) and 1.5 (0.9541), even "
            "under the rest; 192 to 511 on, 224 joined (mean 0.9980, even; "
            "skew 0.5 1.0055 and skew 1.5 1.0106 higher); 511 the top of the "
            "192-producer range. A gain only under concentrated routing "
            "(skew 1.0 and 1.5): which regime decode serves is not recorded"
        ),
    ),
)


# The logical intermediate width (ComputeInterDim): a call computes only the
# weights' logical columns rounded up to the 256-column K step, not their zero
# padding. Bit-identical to every column, and faster only in a row region: a
# row is on where the logical width against every column (one MoE layer, the
# toolkit's petit_layer.py; alone, or inside the stack over the pipelined
# dispatch) is above 1 beyond the lease's identical-kernel floor under none of
# the test, skew 0.5 and uniform routings and their mean is below 1 beyond it,
# and an unmeasured row only between two measured rows that are on. Above the
# region (prefill sizes) the narrower K loop is slower.
kLogicalInterRegions = (
    DecodeModeRegion(
        8,
        384,
        6,
        5120,
        2560,
        1,
        2560,
        evidence=(
            "dsv41-mi355-petit-decode-modes r2-ep8, DeepSeek V4.1 Flash at EP8, "
            "logical width alone against every column (N-li/N-off): 1, 32, "
            "128, 255, 256, 466, 582, 768, 1024, 2048 rows lower under test, "
            "skew 0.5 and uniform (30 of 30, 0.8637-0.9892); r3-split block "
            "(B), inside the stack (N-pdli/N-pd), mean over routings (floor "
            "0.3 %): 2048 0.9616, 2560 0.9877 lower; 3072 1.0070, 4096 1.0214 "
            "higher; r3-ep8 (N-li/N-off): 3072 1.0040 higher, 8192 and 32768 "
            "1.0359-1.0525 higher"
        ),
    ),
    DecodeModeRegion(
        4,
        384,
        6,
        5120,
        2560,
        128,
        2048,
        evidence=(
            "dsv41-mi355-petit-decode-modes r2-ep4, DeepSeek V4.1 Flash at EP4, "
            "logical width alone against every column (N-li/N-off): 128, 466, "
            "582, 932, 1164, 2048 rows lower under test, skew 0.5 and uniform "
            "(18 of 18, 0.9365-0.9737); nothing measured outside 128-2048"
        ),
    ),
    DecodeModeRegion(
        8,
        128,
        3,
        5120,
        2560,
        5,
        1024,
        evidence=(
            "dsv41-mi355-petit-decode-modes r2-ep8, DeepSeek V4.1 Flash DSpark "
            "at EP8, logical width alone against every column (N-li/N-off): "
            "5, 80, 466, 1024 rows, 11 of 12 cells under test, skew 0.5 and "
            "uniform lower (0.9026-0.9776), skew 0.5 at 5 rows even (0.9446); "
            "nothing measured outside 5-1024"
        ),
    ),
    DecodeModeRegion(
        4,
        128,
        3,
        5120,
        2560,
        5,
        1024,
        evidence=(
            "dsv41-mi355-petit-decode-modes r2-ep8b block (5), DeepSeek V4.1 "
            "Flash DSpark at EP4, logical width alone against every column "
            "(N-li/N-off), mean over routings (floor 0.3 %): 5 0.9139, 80 "
            "0.9629, 466 0.9758, 1024 0.9795 lower, no cell higher; nothing "
            "measured outside 5-1024"
        ),
    ),
)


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
    return frozenset(entries)


class MegaMoESolutionAdapter:
    def __init__(self, solution):
        self.solution_id = solution.Repr()
        self.Config = MegaMoEConfigSelector(solution)
        self.Workspace = MegaMoEWorkspace(self.Config)

    @cache
    def Kernels(
        self,
        external,
        m64,
        w8,
        reduce_routes,
        *,
        fuse_stage2=False,
        split_hot_experts=False,
        compute_inter=0,
    ):
        # compute_inter (0: every column): the intermediate columns stages one
        # and two compute; the combine is unchanged.
        return (
            stage1_kernel(
                self.solution_id,
                external,
                m64,
                w8,
                fuse_stage2,
                split_hot_experts,
                compute_inter,
            ),
            stage2_kernel(self.solution_id, external, compute_inter),
            combine_kernel(self.solution_id, reduce_routes),
        )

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

    def FusedStage2(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank runs stage two inside
        the stage-1 launch: its geometry's kFusedStage2Regions row holds the
        count (or kDecodeModesForced["fused_stage2"] does); never with an
        eight-wave stage-1 tile when stage two has a bias, which the two-tile
        tickets' epilogue (MegaMoETwoStage2WideEpilogue) does not apply."""
        if not _decode_mode_on(
            kFusedStage2Regions, "fused_stage2", self.Config, num_tokens
        ):
            return False
        _, w8 = self.Stage1Tile(num_tokens)
        return not w8 or isinstance(self.Config.Stage2Bias, NoopBiasLayout)

    def SplitHotExperts(self, num_tokens):
        """Whether a call of ``num_tokens`` rows a rank splits an expert's list
        of 64 rows or more over its destination's producers: its geometry's
        kSplitHotExpertsRegions row holds the count (or
        kDecodeModesForced["split_hot_experts"] does). Never below 64 rows a
        rank, where no list reaches 64 rows, nor with 56 producers, whose
        dispatch always splits."""
        if num_tokens < 64 or self.Config.kProducerBlocks == 56:
            return False
        return _decode_mode_on(
            kSplitHotExpertsRegions, "split_hot_experts", self.Config, num_tokens
        )

    def ComputeInterDim(self, num_tokens, logical_inter_dim):
        """The intermediate columns a call of ``num_tokens`` rows a rank
        computes, or 0 for all ``kInterDim`` of them: the weights' logical
        width ``logical_inter_dim`` rounded up to the 256-column K step
        (``MegaMoEComputeInterConfig``) when that is narrower than
        ``kInterDim`` and at least two K steps, for the calls its geometry's
        kLogicalInterRegions row holds (or kDecodeModesForced["logical_inter"]
        does). The weights, scales and workspace keep their padded layout,
        and the padded columns contributed exact zeros, added last, so outputs
        are bit-identical; the padding is no longer streamed or multiplied."""
        C = self.Config
        if num_tokens <= 0 or logical_inter_dim <= 0:
            return 0
        compute = (logical_inter_dim + C.kGroupDim - 1) // C.kGroupDim * C.kGroupDim
        if not 2 * C.kGroupDim <= compute < C.kInterDim:
            return 0
        if not _decode_mode_on(kLogicalInterRegions, "logical_inter", C, num_tokens):
            return 0
        return compute

    def Invoke(self, params, compile_only):
        """Launch the three kernels (two when FusedStage2 fuses stage two into
        the stage-1 launch), or with ``compile_only`` only compile them.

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
        external = external_input_count == 3
        m64, w8 = self.Stage1Tile(p.num_tokens)
        fuse_stage2 = self.FusedStage2(p.num_tokens)
        split_hot_experts = self.SplitHotExperts(p.num_tokens)
        compute_inter = self.ComputeInterDim(p.num_tokens, p.logical_inter_dim)
        stage1, stage2, combine = self.Kernels(
            external,
            m64,
            w8,
            p.reduce_routes,
            fuse_stage2=fuse_stage2,
            split_hot_experts=split_hot_experts,
            compute_inter=compute_inter,
        )
        # Include the plain Python device helpers that Triton's JIT does not hash.
        sources = source_key()
        import torch
        from lib.streams import native_stream

        def Launch(kernel, grid):
            return kernel.warmup if compile_only else kernel[grid]

        live_rows = MegaMoELiveRows(p.workspace.device)

        def Grid(blocks):
            # warmup() takes the grid as a keyword; a launch takes it above.
            return {"grid": blocks} if compile_only else {}

        with torch.cuda.stream(native_stream(p.stream, p.workspace.device)):
            if fuse_stage2:
                # Stage one and stage two in one launch (FusedStage2).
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
                    SOLUTION_ID=self.solution_id,
                    SOURCES=sources,
                    EXTERNAL=external,
                    M64=m64,
                    W8=w8,
                    SPLIT_HOT_EXPERTS=split_hot_experts,
                    COMPUTE_INTER=compute_inter,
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
                    SOLUTION_ID=self.solution_id,
                    SOURCES=sources,
                    EXTERNAL=external,
                    M64=m64,
                    W8=w8,
                    SPLIT_HOT_EXPERTS=split_hot_experts,
                    COMPUTE_INTER=compute_inter,
                    num_warps=stage1.kNumWarps,
                    enable_fp_fusion=False,
                    llvm_fn_attrs=raw_lds_attrs(stage1),
                    **Grid((C.kNumSMs,)),
                )
                Launch(MegaMoEStage2, (stage2.kStage2GridBlocks,))(
                    p.w2,
                    p.scales_w2,
                    p.w2_bias,
                    p.workspace,
                    p.rank,
                    SOLUTION_ID=self.solution_id,
                    SOURCES=sources,
                    EXTERNAL=external,
                    COMPUTE_INTER=compute_inter,
                    num_warps=stage2.kNumWarps,
                    enable_fp_fusion=False,
                    llvm_fn_attrs=raw_lds_attrs(stage2),
                    **Grid((stage2.kStage2GridBlocks,)),
                )
            Launch(MegaMoECombine, (combine.kNumSMs,))(
                p.out,
                p.num_tokens,
                p.output_row_stride,
                p.workspace,
                p.rank,
                live_rows,
                SOLUTION_ID=self.solution_id,
                SOURCES=sources,
                REDUCE_ROUTES=p.reduce_routes,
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


def MegaMoEStage1Tile(solution_id, num_tokens):
    """Name the stage-1 tile one rank launches for ``num_tokens`` rows."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    m64, w8 = adapter.Stage1Tile(int(num_tokens))
    return "m64_w8" if w8 else "m64_w4" if m64 else "m32"


def MegaMoEStage2Tile(solution_id, num_tokens):
    """Name the stage-2 tile one rank launches for ``num_tokens`` rows:
    ``fused`` (stage two inside the stage-1 launch, FusedStage2) or ``m32``."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return "fused" if adapter.FusedStage2(int(num_tokens)) else "m32"


def MegaMoESplitHotExperts(solution_id, num_tokens):
    """Whether one rank's call of ``num_tokens`` rows splits hot experts'
    lists over their destination's producers (SplitHotExperts)."""
    adapter = _MegaMoESolution(int(solution_id))
    if adapter is None:
        raise ValueError("unsupported MegaMoE solution_id")
    return adapter.SplitHotExperts(int(num_tokens))


def MegaMoEComputeInterDim(solution_id, num_tokens, logical_inter_dim):
    """The intermediate columns one rank's call of ``num_tokens`` rows
    computes with weights of logical width ``logical_inter_dim``, or 0 when it
    computes all of them (ComputeInterDim)."""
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
