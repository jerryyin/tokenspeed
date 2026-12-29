"""Native three-launch MegaMoE: dispatch/stage one, stage two, and combine."""

import copy

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _native_call,
    _resource_content,
    amdgcn_readfirstlane,
    amdgcn_s_waitcnt,
    lds_load,
    lds_store,
    lds_store_masked,
)
from lib.moe.rocm.comm.barrier import (
    compiler_memory_barrier,
    complete_scoped_vmem,
    system_fence_acquire,
    system_fence_release,
    tensor_grid_sync,
    wait_tensor_signal,
    wave_barrier,
)
from lib.moe.rocm.fused_moe import ClearMat
from lib.moe.rocm.mega_moe.scheduler import (
    MegaMoETwoStageScheduler,
    SchedulerState,
    Work,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.mega_moe_config_selector import MegaMoEStreamWeightsConfig
from lib.moe.rocm.mem.bias import NoopBiasLayout
from lib.moe.rocm.memory_ops import MakeBufferResource
from lib.moe.rocm.ops.mega_moe.decode_combine import (
    MegaMoEDecodeCombine,
    kDecodeCombineRouteStoreAux,
    kTicketsBlockTile,
    kTicketsBlockTilePair,
    kTicketsPairTilePair,
)
from lib.moe.rocm.ops.mega_moe.route_output import (
    Context,
    MegaMoETwoStage2BatchedEpilogue,
    MegaMoETwoStage2Epilogue,
    MegaMoETwoStage2ReturnsEpilogue,
    MegaMoETwoStage2RouteI8Epilogue,
    MegaMoETwoStage2WideEpilogue,
    MegaMoETwoStage2WideReturnsEpilogue,
    MegaMoETwoStage2WideRouteI8Epilogue,
    SourceRouteReducer,
)
from lib.moe.rocm.ops.mega_moe.token_shuffle_direct_push import DirectPushTokenShuffle
from lib.moe.rocm.ops.mxfp4_activation import MxFp4ActivationQuantizer, MxFp4Stage2Input
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.tensor_ops import (
    atomic_add,
    atomic_or,
    is_first_thread,
    load_words,
    prevent_loop_unroll,
    store_words,
    wave_id,
)
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g
from tokenspeed_kernel._triton import tl

# The prompt rows' stage-2 launch (kPromptStage2): CTAs a CU holds at once.
# MegaMoEStage2 takes 132 VGPRs (3 four-wave CTAs a CU) and 32,784 bytes of
# LDS (4); the launch asks the compiler for 4 waves an EU (128 VGPRs, no
# spill at the DeepSeek V4.1 Flash geometry) and launches exactly that many
# CTAs, so every CTA's statically strided tickets run in one round.
kPromptStage2CtasPerCu = 4
kPromptStage2LaunchAttrs = (("amdgpu-waves-per-eu", "4,4"),)

# The prompt rows' early stage two (kEarlyStage2; P6f-4,
# PETIT_PROMPT_EARLY_STAGE2_REGIONS): the 32-bit word of the rank's local
# area that counts the stage-1 tickets the stage-1 launch has finished, at
# this offset from the second work-head set's first head (the head's 64-byte
# line holds the head in its first word only; the dispatch clears that word,
# and the claimed stage-two launch resets this one).
kEarlyStage2DoneWordOffset = 32
# The early stage two's shared queue counts stage-two tickets of one 32-row
# block by one W2 tile (the separate launch's), four a pair ticket: a pair
# of an expert's blocks (2p, 2p + 1; GetStage2WidePairWork) by a pair of W2
# tiles. The stage-1 launch claims a pair ticket (four), the claimed stage-2
# launch one ticket at a time.
kEarlyStage2PairTickets = 4


class MegaMoETwoStageCommComputeKernel(DeviceTemplate):
    """Dispatch tokens and compute both expert projections in separate launches.

    Config defines expert layouts, compute tiles, and workspace geometry.
    kExternalInputs selects caller-provided packed tokens and routing tensors;
    otherwise dispatch reads inputs from the symmetric workspace.
    Stage one publishes activated MXFP4 intermediates; stage two writes weighted
    contributions to source ranks. Launch both stages, then MegaMoECombine, on
    the same stream and workspace on every rank, including ranks with no tokens.
    """

    def __init__(
        self,
        Config,
        kExternalInputs,
        kInputBf16=False,
        kFuseStage2=False,
        kPipelinedDispatch=False,
        kShareW2=False,
        kWeightPolicy=False,
        kPromptStage2=False,
        kRouteI8=False,
        kRouteI8Capable=False,
        kDecodeCombine=0,
        kDecodeReturns=False,
        kPromptStage1M128=False,
        kEarlyStage2=(),
        kStage2Claimed=False,
        kShareInput=False,
        kReadyTiles=False,
    ):
        # kInputBf16 (opt-in): the external token rows are BF16 and the
        # producer blocks quantize them (DirectPushTokenShuffle).
        # kFuseStage2 (opt-in): the stage-1 launch (MegaMoEStage12) runs
        # stage two's tickets too, each behind its own block's stage-1 tiles.
        # kPipelinedDispatch (opt-in): the dispatch's producer blocks push one
        # row a wave, each row loaded ahead of the previous row's stores, and
        # its owner block loads routes and counts ahead of their use.
        # kShareW2 (opt-in, with kFuseStage2 and an eight-wave stage-1 tile;
        # PR 6's shared W2 options): a fused stage-two ticket takes
        # two adjacent 32-row blocks of one expert by two W2 tiles and loads
        # each W2 K stage once for both blocks (RunStage2FusedPair).
        assert kFuseStage2 or not kShareW2
        # kWeightPolicy (opt-in, with kFuseStage2;
        # PR 6's shared W2 options): each stage-1 and fused stage-2
        # ticket picks its weight loads' cache policy from its expert's
        # block count: cached for an expert with several blocks of the
        # ticket's rows, non-temporal for a lone one (``Streamed``).
        assert kFuseStage2 or not kWeightPolicy
        # kPromptStage2 (opt-in, the separate stage-2 launch of a prompt-row
        # call; PETIT_PROMPT_STAGE2_REGIONS): the stage-2 epilogue issues its
        # route-output stores back to back (MegaMoETwoStage2BatchedEpilogue)
        # and the launch runs kPromptStage2CtasPerCu CTAs a CU at 4 waves an
        # EU (kLaunchAttrs), all resident, instead of 5 a CU of which 3 fit.
        assert not (kPromptStage2 and kFuseStage2) or kReadyTiles
        # Petit's 8-bit route returns (PETIT_PROMPT_ROUTE_I8_REGIONS):
        # kRouteI8 (opt-in, a stage-1 launch of a call in the table): the
        # dispatch flags every pool row it pushes (kRouteI8Flag), asking for
        # the row back in 8 bits. kRouteI8Capable (opt-in, every stage-two
        # launch, fused or not, of a process whose table can select a call):
        # the stage-2 epilogue returns a flagged row in 8 bits
        # (MegaMoETwoStage2RouteI8Epilogue / ...WideRouteI8Epilogue) and every
        # other row with main's stores.
        # kDecodeCombine (opt-in, with kFuseStage2; Petit's decode combine,
        # PETIT_DECODE_COMBINE_REGIONS): the reducer CTAs of the combine run
        # inside the launch (MegaMoEStage12Combine, decode_combine.py), 0 for
        # none. Its stage two returns its rows with write-through stores.
        assert kFuseStage2 or not kDecodeCombine
        assert not (kDecodeCombine and kRouteI8Capable)
        # kDecodeReturns (opt-in, with kFuseStage2; Petit's decode returns,
        # PETIT_DECODE_RETURNS_REGIONS): the fused stage two loads its rows'
        # destinations before its K loop and returns each row as 16-byte
        # stores with no memory wait between rows
        # (route_output._DecodeReturnsWriteBack). Not in a round whose stage
        # twos return 8-bit rows (kRouteI8Capable keeps its own epilogue).
        assert kFuseStage2 or not kDecodeReturns
        assert not (kDecodeReturns and kRouteI8Capable)
        # kPromptStage1M128 (opt-in, the separate stage-2 launch of a call
        # whose stage one runs MegaMoEStage1M128W8Config's 128-column tiles;
        # PETIT_PROMPT_STAGE1_M128_REGIONS): a block's arrival mask holds a
        # bit a 128-column stage-1 tile, so stage two waits for all of them
        # (20 at 2,560 columns, 18 at 2,304) instead of 10 / 9.
        assert not (kPromptStage1M128 and kFuseStage2)
        # kEarlyStage2 = (K, P) (opt-in, the stage-1 launch of a prompt-row
        # call; P6f-4, PETIT_PROMPT_EARLY_STAGE2_REGIONS): the stage-1 launch
        # (MegaMoEStage1Early) runs stage two's tickets too, as eight-wave
        # pair tickets of up to two 32-row blocks of one expert by two W2
        # tiles (RunStage2FusedPair / RunStage2Fused, each half of the CTA
        # the four-wave ticket's waves), each behind its own blocks' stage-1
        # tiles, claimed from the shared stage-two heads while the rank's
        # stage one runs: one CTA in K of each claim shard leaves
        # stage one after a ticket claimed past P/16 of the stage-1 tickets
        # (the reference's g2_early), every other CTA when its shard's
        # stage-1 queue is empty; no CTA claims a stage-two ticket once every
        # stage-1 ticket has finished. K >= 2 keeps CTAs that drain every
        # shard's stage-1 queue (so every ticket a stage-two ticket waits for
        # is finished by a resident CTA).
        # kStage2Claimed (opt-in, the stage-2 launch after such a stage one):
        # stage two claims the tickets the stage-1 launch left from the same
        # heads (one four-wave ticket, RunStage2, a claim), at its own tile
        # and occupancy, and resets the done count.
        assert not kEarlyStage2 or (
            len(kEarlyStage2) == 2
            and kEarlyStage2[0] >= 2
            and 1 <= kEarlyStage2[1] <= 16
            and not kFuseStage2
            and not kPromptStage2
            and not kWeightPolicy
            and not kDecodeReturns
            and Config.kNumWarps == 8
        )
        assert not kStage2Claimed or not (kFuseStage2 or kEarlyStage2)
        self._key = (
            (Config.cache_key, kExternalInputs)
            + (("input_bf16",) if kInputBf16 else ())
            + (("fuse_stage2",) if kFuseStage2 else ())
            + (("pipelined_dispatch",) if kPipelinedDispatch else ())
            + (("share_w2",) if kShareW2 else ())
            + (("weight_policy",) if kWeightPolicy else ())
            + (("prompt_stage2",) if kPromptStage2 else ())
            + (("route_i8",) if kRouteI8 else ())
            + (("route_i8_capable",) if kRouteI8Capable else ())
            + (("decode_combine", kDecodeCombine) if kDecodeCombine else ())
            + (("decode_returns",) if kDecodeReturns else ())
            + (("prompt_stage1_m128",) if kPromptStage1M128 else ())
            + (("early_stage2",) + tuple(kEarlyStage2) if kEarlyStage2 else ())
            + (("stage2_claimed",) if kStage2Claimed else ())
            + (("share_input",) if kShareInput else ())
            + (("ready_tiles",) if kReadyTiles else ())
        )
        self.Config = Config
        for field in (
            "Input",
            "W13Weights",
            "W2Weights",
            "Bias",
            "Stage2Bias",
            "Stage1Tiles",
            "Stage1Op",
            "Stage2Tiles",
        ):
            setattr(self, field, getattr(Config, field))
        self.kPromptStage2 = kPromptStage2
        self.kRouteI8Capable = kRouteI8Capable
        if kRouteI8Capable:
            self.Stage2Epilogue = MegaMoETwoStage2RouteI8Epilogue(
                self.Stage2Tiles, kBatchedMetadata=kPromptStage2
            )
        else:
            self.Stage2Epilogue = (
                MegaMoETwoStage2BatchedEpilogue(self.Stage2Tiles)
                if kPromptStage2
                else MegaMoETwoStage2Epilogue(self.Stage2Tiles)
            )
        # LLVM function attributes the stage-2 launch adds to its LDS's.
        self.kLaunchAttrs = kPromptStage2LaunchAttrs if kPromptStage2 else ()
        self.ActivationQuantizer = MxFp4ActivationQuantizer(Config)
        self.Stage2Input = MxFp4Stage2Input(Config)
        self.Workspace, self.Scheduler = MegaMoEWorkspace(
            Config
        ), MegaMoETwoStageScheduler(Config)
        self.kReadyTiles = kReadyTiles
        if kReadyTiles:
            assert kFuseStage2 and kShareW2 and not (kShareInput or kDecodeCombine)
            assert Config.kGroupM == 64 and Config.kNumWarps == 8
            # The largest packed index and its 32-bit counter offset.
            assert self.Workspace.kMaxPoolBlocks <= 1 << 16
            assert self.Workspace.L2TokenBufferOffset(0) < 1 << 31
            assert self.Scheduler.kNumExpertsPerRank <= 64
        self.kShareInput = kShareInput
        self.TokenDispatch = DirectPushTokenShuffle(
            Config,
            kExternalInputs,
            kInputBf16,
            kPipelinedDispatch,
            **({"kRouteI8": True} if kRouteI8 else {}),
            **({"kShareInput": True} if kShareInput else {}),
        )
        for field in (
            "kNumWarps",
            "kThreads",
            "kNumSMs",
            "kTokenBatch",
            "kSortedTokenBlock",
            "kGroupDim",
            "kInterDim",
            "kComputeHiddenSize",
        ):
            setattr(self, field, getattr(Config, field))
        self.kRoutesPerBlock = Config.kGroupM
        # Stage two's blocks are the pool's 32-row blocks whatever stage
        # one's tile (kGroupM is 64 in the M64 configs a fused stage two
        # runs in).
        self.kStage2BlockRows = Config.kSortedTokenBlock
        # kInterDim is every layout's width (weights, pool rows, scales);
        # MegaMoEComputeInterConfig (a Petit decode mode) computes
        # only its first kComputeInterDim columns: fewer stage-1 tiles a
        # block and stage-2 K steps, the same strides.
        kComputeInterDim = getattr(Config, "kComputeInterDim", self.kInterDim)
        self.kK256Tiles = kComputeInterDim // self.kGroupDim
        self.kStage1TileCount = kComputeInterDim // Config.kStage1GroupN
        self.kPromptStage1M128 = kPromptStage1M128
        if kPromptStage1M128:
            self.kStage1TileCount = kComputeInterDim // 128
        # MegaMoEStage1M128W8Config's stage one (its kStage1MGroup): tickets
        # claimed by XCD and column tile (GetStage1GroupedWork), and the
        # activation stores' route slices one row a 32 lanes of the CTA.
        self.kStage1Grouped = getattr(Config, "kStage1MGroup", 0) > 0
        self.kQuantRouteStride = Config.kThreads // 32 if self.kStage1Grouped else 8
        self.kStage2GridBlocks, self.kWorkShards = (
            self.kNumSMs * (kPromptStage2CtasPerCu if kPromptStage2 else 5),
            8,
        )
        # Try a smaller grid to limit contention with concurrent shared work.
        # All shards still have workers, even if they run in separate waves.
        self.kStage12GridBlocks = self.kNumSMs
        if kReadyTiles:
            self.kStage12GridBlocks -= self.kNumSMs // 8
            assert self.kStage12GridBlocks % self.kWorkShards == 0
        self.kOverlapStage1WorkId = getattr(Config, "kOverlapStage1WorkId", False)
        # Fused stage 2 in an eight-wave stage-1 launch: a ticket is one
        # 32-row block by two adjacent W2 tiles, one per four waves.
        self.kFuseStage2 = kFuseStage2
        self.kEarlyStage2 = bool(kEarlyStage2)
        self.kEarlyStage2K, self.kEarlyStage2P = tuple(kEarlyStage2) or (0, 0)
        self.kStage2Claimed = kStage2Claimed
        self.kEarlyStage2PairTickets = kEarlyStage2PairTickets
        self.kEarlyStage2DoneOffset = (
            self.Workspace.DirectPushWorkHeadOffset(0, 1) + kEarlyStage2DoneWordOffset
        )
        self.kStage2Wide = (kFuseStage2 or bool(kEarlyStage2)) and Config.kNumWarps == 8
        if kFuseStage2 or kEarlyStage2 or kStage2Claimed:
            assert Config.kNumWarps in (4, 8)
            assert isinstance(Config.Stage2Bias, NoopBiasLayout) or not self.kStage2Wide
            assert self.Scheduler.kLinear2Tiles % 2 == 0 or not self.kStage2Wide
        self.kShareW2 = kShareW2
        assert self.kStage2Wide or not kShareW2
        if kEarlyStage2 or kStage2Claimed:
            # The tickets run as pairs of W2 tiles (GetStage2WidePairWork).
            assert self.Scheduler.kLinear2Tiles % 2 == 0
            assert isinstance(Config.Stage2Bias, NoopBiasLayout)
        if self.kStage2Wide:
            self.Stage2Epilogue = (
                MegaMoETwoStage2WideRouteI8Epilogue(
                    self.Stage2Tiles, kBatchedMetadata=kPromptStage2
                )
                if kRouteI8Capable
                else (
                    # The early stage two's returns: the rows' destinations
                    # loaded before the K loop and 16-byte stores back to
                    # back (main's non-temporal policy), as the prompt rows'
                    # batched four-wave epilogue issues its stores.
                    MegaMoETwoStage2WideReturnsEpilogue(self.Stage2Tiles)
                    if kEarlyStage2
                    else MegaMoETwoStage2WideEpilogue(self.Stage2Tiles)
                )
            )
        self.kDecodeReturns = kDecodeReturns
        # The fused stage two (one block or a pair) loads its rows'
        # destinations before its K loop (_DecodeReturnsWriteBack's
        # epilogues).
        self.kLoadedReturns = kDecodeReturns or (
            bool(kEarlyStage2) and not kRouteI8Capable
        )
        if kDecodeReturns:
            # Petit's decode returns: the fused stage two's epilogue (eight-
            # or four-wave) with its rows' destinations loaded ahead and
            # 16-byte route stores; the decode combine's copy below keeps it
            # with write-through stores.
            self.Stage2Epilogue = (
                MegaMoETwoStage2WideReturnsEpilogue(self.Stage2Tiles)
                if self.kStage2Wide
                else MegaMoETwoStage2ReturnsEpilogue(self.Stage2Tiles)
            )
        self.kJointDecode = False
        self.kDecodeCombine = kDecodeCombine
        if kDecodeCombine:
            # The decode combine: the fused stage two's epilogue returns its
            # rows with system-scope write-through stores, which a CTA's
            # drain completes before its tickets are counted (the same values
            # to the same bytes), and the combine's reducers finish the launch.
            epilogue = copy.copy(self.Stage2Epilogue)
            epilogue._key = (epilogue._key, "write_through")
            epilogue.kRouteStoreAux = kDecodeCombineRouteStoreAux
            self.Stage2Epilogue = epilogue
            self.DecodeCombine = MegaMoEDecodeCombine(
                Config,
                self.Scheduler,
                (
                    kTicketsPairTilePair
                    if kShareW2
                    else (
                        kTicketsBlockTilePair if self.kStage2Wide else kTicketsBlockTile
                    )
                ),
                self.kNumSMs,
                self.kThreads,
                kDecodeCombine,
            )
        self.kComputeWords = max(
            self.Stage1Op.kShmWords,
            self.ActivationQuantizer.kQuantizeShmWords,
            self.Stage2Epilogue.kShmWords,
            self.Stage2Input.kInputShmWords * (2 if kShareW2 or kEarlyStage2 else 1),
        )
        self.kUnionWords = max(self.kComputeWords, self.TokenDispatch.kShmWords, 1)
        self.kWorkIdWord = 0 if self.kOverlapStage1WorkId else self.kUnionWords
        self.kShmWords = self.kUnionWords + (0 if self.kOverlapStage1WorkId else 1)
        if kStage2Claimed:
            # The claimed stage two's expert metadata (a word a lane, receive
            # counts then first pool blocks, a 64-lane group each), read from
            # LDS each claim instead of held in registers through the ticket.
            self.kClaimMetadataWord = self.kShmWords
            self.kShmWords += 2 * 64 * self.Scheduler.kNumExpertsPerLane
        assert Config.kGroupN == 256 and Config.kStage1GroupN in (128, 256)
        assert self.kInterDim % 512 == 0 and self.kK256Tiles >= 2
        assert self.kNumSMs % self.kWorkShards == 0
        assert (
            self.Stage1Tiles.kAccumFragments == self.ActivationQuantizer.kInputFragments
        )
        self.kWeightPolicy = kWeightPolicy
        if kWeightPolicy:
            # This kernel with every weight tile streamed non-temporally: its
            # RunStage1, RunStage2Fused and RunStage2FusedPair run an
            # expert's lone block. Only the tile schedules (and the stage-1
            # op over them) differ; their configs keep their own fields.
            streamed = copy.copy(self)
            streamed._key = self._key + ("streamed",)
            stage1 = MegaMoEStreamWeightsConfig(self.Stage1Tiles.Config)
            stage2 = MegaMoEStreamWeightsConfig(self.Stage2Tiles.Config)
            streamed.Stage1Tiles = stage1.Stage1Tiles
            streamed.Stage1Op = stage1.Stage1Op
            streamed.Stage2Tiles = stage2.Stage2Tiles
            streamed.kWeightPolicy = False
            self.Streamed = streamed

    @device_method
    def WorkId(self, shm):
        return shm + self.kWorkIdWord

    @device_method
    def NextDynamicWork(self, workspace, shm, sm_id, tid, logical_id, set=0):
        # Recompute the ticket offset here so it does not occupy an SGPR
        # throughout the matrix loop. The tied operand emits no instruction.
        sm_id = l.inline_asm_elementwise(
            "", "=s,0", [sm_id], l.uint32, is_pure=False, pack=1
        )
        shard = sm_id & (self.kWorkShards - 1)
        leader = is_first_thread(tid)
        local_work = atomic_add(
            workspace.local_,
            self.Workspace.DirectPushWorkHeadOffset(shard, set),
            0,
            1,
            BufferResource.kAtomicScopeAgent,
            leader,
        ).to(l.uint32)
        lds_store_masked(
            self.WorkId(shm) + l.full(tid.shape, 0, l.uint32, tid.type.layout),
            shard + local_work * self.kWorkShards,
            leader,
        )
        l.barrier()
        return lds_load(self.WorkId(shm))

    @device_method
    def EarlyStage2DoneOffset(self):
        # The early stage two's finished stage-1 ticket count (kEarlyStage2).
        return self.kEarlyStage2DoneOffset

    @device_method
    def NextEarlyStage2Work(self, workspace, shm, sm_id, tid, stage1_tickets):
        """NextDynamicWork's stage-two claim (the second head set) of the
        early stage two, made only while the rank's stage one runs: the
        CTA's first thread reads the finished stage-1 ticket count and, below
        ``stage1_tickets``, claims the next pair ticket of its shard's head
        (kEarlyStage2PairTickets of the head's tickets; the head stays a
        multiple of them, as only this launch claims before the claimed
        stage-2 launch), returning the pair's id ``shard + 8 * pair``, else
        claims nothing and returns an id past every ticket. The CTA's waves
        read the one decision from LDS, so they agree."""
        sm_id = l.inline_asm_elementwise(
            "", "=s,0", [sm_id], l.uint32, is_pure=False, pack=1
        )
        shard = sm_id & (self.kWorkShards - 1)
        leader = is_first_thread(tid)
        done = load_words(
            workspace.local_,
            0,
            self.EarlyStage2DoneOffset(),
            1,
            BufferResource.kSC0Bit | BufferResource.kSC1Bit,
            leader,
        ).to(l.uint32)
        running = done < stage1_tickets
        local_work = atomic_add(
            workspace.local_,
            self.Workspace.DirectPushWorkHeadOffset(shard, 1),
            0,
            self.kEarlyStage2PairTickets,
            BufferResource.kAtomicScopeAgent,
            leader & running,
        ).to(l.uint32)
        pair = local_work // self.kEarlyStage2PairTickets
        lds_store_masked(
            self.WorkId(shm) + l.full(tid.shape, 0, l.uint32, tid.type.layout),
            l.where(running, shard + pair * self.kWorkShards, 0xFFFFFFFF).to(l.uint32),
            leader,
        )
        l.barrier()
        return lds_load(self.WorkId(shm))

    @device_method
    def WaitForPayloadBlocks(self, workspace, work, tid):
        arrival_masks = self.Workspace.L1PayloadArrivalMasks(
            workspace, workspace.rank_id_
        )
        subblocks = (work.work_m + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
        for subblock in range(subblocks):
            rows = l.minimum(
                self.kSortedTokenBlock,
                work.work_m - subblock * self.kSortedTokenBlock,
            )
            ready_mask = l.where(rows == 32, 0xFFFFFFFF, (1 << rows) - 1).to(l.uint32)
            observed = l.full((), 0, l.uint32)
            pending = l.full((), True, l.int1)
            while pending:
                observed = BufferResource.LoadU32(
                    arrival_masks,
                    (work.pool_block + subblock) * 4,
                    0,
                    BufferResource.kSC0Bit | BufferResource.kSC1Bit,
                )
                pending = (observed & ready_mask) != ready_mask
                if pending:
                    _native_call("s.sleep.1", "void", (), (), False)
        l.barrier()
        compiler_memory_barrier()
        l.barrier()

    @device_method
    def RunStage1(
        self,
        workspace,
        shm,
        dispatch,
        dispatch_epoch,
        w13,
        scales_w13,
        w13_bias,
        work,
        tid,
        wid,
        wtid,
    ):
        self.WaitForPayloadBlocks(workspace, work, tid)
        pool_base = work.pool_row
        if self.kShareInput:
            system_fence_acquire()
            route, source = load_words(
                self.Workspace.TokenMetadata(workspace, workspace.rank_id_),
                (pool_base + tid) * 8,
                0,
                2,
                BufferResource.kSC1Bit,
                tid < work.work_m,
            )
            # Borrow the first activation tile until PrepareScales finishes.
            row = self.Workspace.SharedInputRow(source, route)
            lds_store_masked(shm + tid, row, tid < self.Input.kGroupM)
            l.barrier()
            rows = self.Workspace.L1TokenRows(
                workspace,
                workspace.rank_id_,
                0,
                self.Workspace.kNumRanks * self.Workspace.kMaxTokensPerRank,
            )
            input_state = self.Input.InitializeShared(rows, work.work_m, shm, wid, wtid)
        else:
            input_state = self.Input.Initialize(
                self.Workspace.L1TokenRows(
                    workspace, workspace.rank_id_, pool_base, self.Input.kGroupM
                ),
                work.work_m,
            )
        self.Input.PrepareScales(input_state, shm, wid, wtid, self.Stage1Op.kStage)
        weights = self.W13Weights.Initialize(
            w13,
            scales_w13,
            work.expert_idx,
            work.tile,
            self.Config.kDim,
            self.Config.kInterDim,
        )
        tiles = self.Stage1Tiles.Construct(input_state, weights.w1_, ())
        tiles = self.Stage1Tiles.InitializeBias(
            tiles, w13_bias, work.expert_idx, work.tile
        )
        tokens = ()
        for i in l.static_range(self.kTokenBatch):
            tokens += (wid * self.kTokenBatch + i,)
        tiles, hidden = self.Stage1Op.Run(
            shm, tiles, tid, wid, wtid, tokens, work.work_m
        )
        l.barrier()
        quant_shm = shm.to(l.pointer_type(l.float32))
        self.ActivationQuantizer.StoreAccumulator(quant_shm, hidden, wid, wtid)
        l.barrier()
        # The separate stage-2 launch reads these rows after the kernel
        # boundary; a fused stage two reads them in this launch, possibly on
        # another XCD, whose L2 does not see this one's: store them through
        # to memory and publish them as the dispatch publishes payload rows.
        kStoreScope: l.constexpr = (
            BufferResource.kSC0Bit | BufferResource.kSC1Bit
            if self.kFuseStage2 or self.kEarlyStage2
            else BufferResource.kSC1Bit
        )
        kMaskScope: l.constexpr = (
            BufferResource.kAtomicScopeSystem
            if self.kFuseStage2 or self.kEarlyStage2
            else BufferResource.kAtomicScopeAgent
        )
        if self.kJointDecode:
            # Recompute the quantizer indices after the matrix loop. Holding
            # them through both branches spills the column offset to scratch.
            tid = l.inline_asm_elementwise(
                "", "=v,0", [tid], l.uint32, is_pure=False, pack=1
            )
        route_in_slice, col_lane = tid // 32, tid % 32
        # Skip slices containing no routed rows, as the original per-thread
        # predicate did. Keep the existing lane ownership and store masks.
        kRouteStride: l.constexpr = self.kQuantRouteStride
        for route_slice in tl.range(
            (work.work_m + kRouteStride - 1) // kRouteStride, loop_unroll_factor=1
        ):
            prevent_loop_unroll()
            route = route_slice * kRouteStride + route_in_slice
            for col_segment in l.static_range(self.Config.kStage1GroupN // 128):
                quant_col = col_segment * 32 + col_lane
                quantized = self.ActivationQuantizer.Quantize(
                    quant_shm, l.minimum(route, self.Config.kGroupM - 1), quant_col
                )
                self.ActivationQuantizer.Store(
                    workspace.local_,
                    self.Workspace.L2TokenBufferOffset(0),
                    self.Workspace.L2ScaleBufferOffset(),
                    pool_base + route,
                    pool_base + route,
                    work.tile,
                    quant_col,
                    self.kInterDim,
                    self.Workspace.kL2ScaleCols,
                    quantized,
                    kStoreScope,
                    route < work.work_m,
                )
        complete_scoped_vmem()
        l.barrier()
        if self.kReadyTiles:
            # All waves release both halves before the one arrival in
            # OfferReadyBlock, even for the non-temporal weight variant.
            system_fence_release()
            l.barrier()
        else:
            for subblock in tl.range((work.work_m + 31) // 32, loop_unroll_factor=1):
                prevent_loop_unroll()
                atomic_or(
                    workspace.local_,
                    self.Workspace.L2ArrivalMaskOffset(work.pool_block + subblock),
                    0,
                    1 << work.tile,
                    kMaskScope,
                    is_first_thread(tid),
                )
            if self.kEarlyStage2:
                # One more finished stage-1 ticket (after its masks): while the
                # count is below the rank's tickets, a CTA past stage one claims
                # stage-two tickets (NextEarlyStage2Work).
                atomic_add(
                    workspace.local_,
                    self.EarlyStage2DoneOffset(),
                    0,
                    1,
                    BufferResource.kAtomicScopeAgent,
                    is_first_thread(tid),
                )
            l.barrier()

    @device_method
    def WaitL2Block(self, workspace, pool_block, tid):
        kReadyMask: l.constexpr = (1 << self.kStage1TileCount) - 1
        observed = l.full((), 0, l.uint32)
        pending = l.full((), True, l.int1)
        while pending:
            observed = BufferResource.LoadU32(
                workspace.local_,
                self.Workspace.L2ArrivalMaskOffset(pool_block),
                0,
                BufferResource.kSC0Bit | BufferResource.kSC1Bit,
            )
            pending = (observed & kReadyMask) != kReadyMask
            if pending:
                _native_call("s.sleep.1", "void", (), (), False)
        l.barrier()

    @device_method
    def RunStage2(
        self,
        workspace,
        shm,
        w2,
        scales_w2,
        w2_bias,
        work,
        tid,
        wid,
        wtid,
    ):
        pool_base = work.pool_block * self.kStage2BlockRows
        weights = self.W2Weights.Initialize(
            w2, scales_w2, work.expert_idx, work.tile, 0
        )
        tiles = self.Stage2Tiles.Construct(weights.w2_, tid)
        tiles = self.Stage2Tiles.InitializeBias(
            tiles, w2_bias, work.expert_idx, work.tile
        )
        accum = ClearMat(tid, self.Stage2Tiles.kAccumFragments)
        self.WaitL2Block(workspace, work.pool_block, tid)
        row, vector = (
            tid // self.Stage2Input.kVectorsPerRow,
            tid % self.Stage2Input.kVectorsPerRow,
        )
        value_voffset = (pool_base + row) * (self.kInterDim // 2) + vector * 16
        value_soffset = self.Workspace.L2TokenBufferOffset(0)
        scale_voffset = pool_base * self.Stage2Input.kScaleCols
        scale_soffset = self.Workspace.L2ScaleBufferOffset()
        tile_col = work.tile * self.Config.kGroupN
        context = Context(workspace, pool_base, work.work_m)
        route_weights = self.Stage2Epilogue.LoadRouteWeights(context, wtid)
        bias = self.Stage2Epilogue.PrefetchBias(tiles, tile_col, tid)
        for tile_k in l.static_range(self.kK256Tiles):
            stage: l.constexpr
            stage = tile_k & 1
            prefetched = self.Stage2Input.LoadTile(
                workspace.local_,
                value_voffset,
                value_soffset,
                scale_voffset,
                scale_soffset,
                tile_k,
                True,
                wtid,
                BufferResource.kSC1Bit,
            )
            self.Stage2Input.StoreLds(shm, prefetched.value, stage, tid)
            tiles = self.Stage2Tiles.LoadKStage(tiles, stage, tid, wid, wtid)
            l.barrier()
            input_regs = self.Stage2Input.ReadLds(shm, stage, prefetched.scale, wtid)
            accum = self.Stage2Tiles.Matmul(tiles, accum, input_regs, stage, wtid)
        l.barrier()
        accum = self.Stage2Epilogue.Apply(accum, bias, route_weights)
        self.Stage2Epilogue.WriteShm(shm, accum, wid, wtid)
        l.barrier()
        self.Stage2Epilogue.WriteBack(context, shm, tile_col, wid, wtid)

    @device_method
    def RunStage2Fused(
        self,
        workspace,
        shm,
        w2,
        scales_w2,
        w2_bias,
        work,
        tid,
        wid,
        wtid,
    ):
        """A stage-two ticket of the fused launch: RunStage2's, with eight
        waves one 32-row block by W2 tiles ``work.tile`` and ``work.tile + 1``
        (waves 0-3 the first, 4-7 the second), and each input K stage loaded
        one stage ahead of its use.

        Every wave loads its own 64 W2 columns (wave ``w`` of tile ``t`` is
        wave ``w - 4`` of tile ``t + 1``) and runs the four-wave ticket's
        scaled MFMAs in the same K order on the same staged inputs, which
        waves 4-7 stage as duplicates of waves 0-3 (same bytes, same LDS
        words), and the epilogue per column is the four-wave one, so every
        output is bit-identical to RunStage2's.
        """
        kTiles: l.constexpr = self.kK256Tiles
        pool_base = work.pool_block * self.kStage2BlockRows
        weights = self.W2Weights.Initialize(
            w2, scales_w2, work.expert_idx, work.tile, 0
        )
        tiles = self.Stage2Tiles.Construct(weights.w2_, tid)
        tiles = self.Stage2Tiles.InitializeBias(
            tiles, w2_bias, work.expert_idx, work.tile
        )
        accum = ClearMat(tid, self.Stage2Tiles.kAccumFragments)
        if self.kJointDecode:
            # Only the weights are independent of the W13 publication.
            tiles = self.Stage2Tiles.LoadKStage(tiles, 0, tid, wid, wtid)
            compiler_memory_barrier()
        if not self.kReadyTiles:
            self.WaitL2Block(workspace, work.pool_block, tid)
        stage_tid = tid % (4 * 64)
        row, vector = (
            stage_tid // self.Stage2Input.kVectorsPerRow,
            stage_tid % self.Stage2Input.kVectorsPerRow,
        )
        value_voffset = (pool_base + row) * (self.kInterDim // 2) + vector * 16
        value_soffset = self.Workspace.L2TokenBufferOffset(0)
        scale_voffset = pool_base * self.Stage2Input.kScaleCols
        scale_soffset = self.Workspace.L2ScaleBufferOffset()
        tile_col = work.tile * self.Config.kGroupN
        context = Context(workspace, pool_base, work.work_m)
        route_weights = self.Stage2Epilogue.LoadRouteWeights(context, wtid)
        if self.kLoadedReturns:
            # The rows' destinations, loaded before the K loop.
            metadata = self.Stage2Epilogue.LoadRowMetadata(context, wid, wtid)
        bias = self.Stage2Epilogue.PrefetchBias(tiles, tile_col, tid)
        prefetched = self.Stage2Input.LoadTile(
            workspace.local_,
            value_voffset,
            value_soffset,
            scale_voffset,
            scale_soffset,
            0,
            True,
            wtid,
            BufferResource.kSC1Bit,
        )
        for tile_k in l.static_range(kTiles):
            stage: l.constexpr
            stage = tile_k & 1
            self.Stage2Input.StoreLds(shm, prefetched.value, stage, stage_tid)
            scale = prefetched.scale
            if tile_k + 1 < kTiles:
                prefetched = self.Stage2Input.LoadTile(
                    workspace.local_,
                    value_voffset,
                    value_soffset,
                    scale_voffset,
                    scale_soffset,
                    tile_k + 1,
                    True,
                    wtid,
                    BufferResource.kSC1Bit,
                )
            if not self.kJointDecode or tile_k != 0:
                tiles = self.Stage2Tiles.LoadKStage(tiles, stage, tid, wid, wtid)
            l.barrier()
            input_regs = self.Stage2Input.ReadLds(shm, stage, scale, wtid)
            accum = self.Stage2Tiles.Matmul(tiles, accum, input_regs, stage, wtid)
        l.barrier()
        accum = self.Stage2Epilogue.Apply(accum, bias, route_weights)
        self.Stage2Epilogue.WriteShm(shm, accum, wid, wtid)
        l.barrier()
        if self.kLoadedReturns:
            self.Stage2Epilogue.WriteBackLoaded(
                context, shm, tile_col, wid, wtid, metadata
            )
        else:
            self.Stage2Epilogue.WriteBack(context, shm, tile_col, wid, wtid)

    @device_method
    def RunStage2FusedPair(
        self,
        workspace,
        shm,
        w2,
        scales_w2,
        w2_bias,
        work,
        tid,
        wid,
        wtid,
    ):
        """RunStage2Fused for two adjacent 32-row blocks of one expert
        (33-64 rows, ``work.pool_block`` and the next; kShareW2): each wave
        loads its 64 W2 columns of a K stage once and multiplies them into
        both blocks' accumulators, as vLLM's fused EP kernel's 64- and
        128-row GEMM2 blocks read an expert's W2 once for all their rows.

        Waves 0-3 stage the first block's input K stage and waves 4-7 the
        second's, each into its own LDS area at the one-block ticket's offsets
        (the same bytes, one load a thread instead of a duplicate), one stage
        ahead of its use; every wave reads both blocks' scales. Each block's
        accumulators see the one-block ticket's scaled MFMAs on the same
        staged inputs and W2 values in the same K order, and its epilogue is
        that ticket's, so every output is bit-identical to RunStage2Fused's.
        """
        kTiles: l.constexpr = self.kK256Tiles
        kBlockRows: l.constexpr = self.kStage2BlockRows
        kBlockShmWords: l.constexpr = self.Stage2Input.kInputShmWords
        pool_base = work.pool_block * kBlockRows
        weights = self.W2Weights.Initialize(
            w2, scales_w2, work.expert_idx, work.tile, 0
        )
        tiles = self.Stage2Tiles.Construct(weights.w2_, tid)
        tiles = self.Stage2Tiles.InitializeBias(
            tiles, w2_bias, work.expert_idx, work.tile
        )
        accum0 = ClearMat(tid, self.Stage2Tiles.kAccumFragments)
        accum1 = ClearMat(tid, self.Stage2Tiles.kAccumFragments)
        if self.kJointDecode:
            # Only the weights are independent of the W13 publication.
            tiles = self.Stage2Tiles.LoadKStage(tiles, 0, tid, wid, wtid)
            compiler_memory_barrier()
        if not self.kReadyTiles:
            self.WaitL2Block(workspace, work.pool_block, tid)
            self.WaitL2Block(workspace, work.pool_block + 1, tid)
        stage_tid = tid % (4 * 64)
        half = tid // (4 * 64)
        row, vector = (
            stage_tid // self.Stage2Input.kVectorsPerRow,
            stage_tid % self.Stage2Input.kVectorsPerRow,
        )
        value_voffset = (pool_base + half * kBlockRows + row) * (
            self.kInterDim // 2
        ) + vector * 16
        value_soffset = self.Workspace.L2TokenBufferOffset(0)
        scale_voffset0 = pool_base * self.Stage2Input.kScaleCols
        scale_voffset1 = (pool_base + kBlockRows) * self.Stage2Input.kScaleCols
        scale_soffset = self.Workspace.L2ScaleBufferOffset()
        tile_col = work.tile * self.Config.kGroupN
        context0 = Context(workspace, pool_base, l.minimum(work.work_m, kBlockRows))
        context1 = Context(workspace, pool_base + kBlockRows, work.work_m - kBlockRows)
        route_weights0 = self.Stage2Epilogue.LoadRouteWeights(context0, wtid)
        route_weights1 = self.Stage2Epilogue.LoadRouteWeights(context1, wtid)
        if self.kLoadedReturns:
            # Both blocks' rows' destinations, loaded before the K loop.
            metadata0 = self.Stage2Epilogue.LoadRowMetadata(context0, wid, wtid)
            metadata1 = self.Stage2Epilogue.LoadRowMetadata(context1, wid, wtid)
        bias = self.Stage2Epilogue.PrefetchBias(tiles, tile_col, tid)
        stage_shm = shm + half * kBlockShmWords
        shm1 = shm + kBlockShmWords
        prefetched = self.Stage2Input.LoadTile(
            workspace.local_,
            value_voffset,
            value_soffset,
            scale_voffset0,
            scale_soffset,
            0,
            True,
            wtid,
            BufferResource.kSC1Bit,
        )
        prefetched_scale1 = self.Stage2Input.LoadScaleWord(
            workspace.local_,
            scale_voffset1,
            scale_soffset,
            0,
            wtid,
            BufferResource.kSC1Bit,
        )
        for tile_k in l.static_range(kTiles):
            stage: l.constexpr
            stage = tile_k & 1
            self.Stage2Input.StoreLds(stage_shm, prefetched.value, stage, stage_tid)
            scale0 = prefetched.scale
            scale1 = prefetched_scale1
            if tile_k + 1 < kTiles:
                prefetched = self.Stage2Input.LoadTile(
                    workspace.local_,
                    value_voffset,
                    value_soffset,
                    scale_voffset0,
                    scale_soffset,
                    tile_k + 1,
                    True,
                    wtid,
                    BufferResource.kSC1Bit,
                )
                prefetched_scale1 = self.Stage2Input.LoadScaleWord(
                    workspace.local_,
                    scale_voffset1,
                    scale_soffset,
                    tile_k + 1,
                    wtid,
                    BufferResource.kSC1Bit,
                )
            if not self.kJointDecode or tile_k != 0:
                tiles = self.Stage2Tiles.LoadKStage(tiles, stage, tid, wid, wtid)
            l.barrier()
            input_regs0 = self.Stage2Input.ReadLds(shm, stage, scale0, wtid)
            accum0 = self.Stage2Tiles.Matmul(tiles, accum0, input_regs0, stage, wtid)
            input_regs1 = self.Stage2Input.ReadLds(shm1, stage, scale1, wtid)
            accum1 = self.Stage2Tiles.Matmul(tiles, accum1, input_regs1, stage, wtid)
        l.barrier()
        accum0 = self.Stage2Epilogue.Apply(accum0, bias, route_weights0)
        self.Stage2Epilogue.WriteShm(shm, accum0, wid, wtid)
        l.barrier()
        if self.kLoadedReturns:
            self.Stage2Epilogue.WriteBackLoaded(
                context0, shm, tile_col, wid, wtid, metadata0
            )
        else:
            self.Stage2Epilogue.WriteBack(context0, shm, tile_col, wid, wtid)
        l.barrier()
        accum1 = self.Stage2Epilogue.Apply(accum1, bias, route_weights1)
        self.Stage2Epilogue.WriteShm(shm, accum1, wid, wtid)
        l.barrier()
        if self.kLoadedReturns:
            self.Stage2Epilogue.WriteBackLoaded(
                context1, shm, tile_col, wid, wtid, metadata1
            )
        else:
            self.Stage2Epilogue.WriteBack(context1, shm, tile_col, wid, wtid)

    @device_method
    def RunStage2FusedTicket(
        self, workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
    ):
        """One fused stage-two ticket as ComputeStage2Fused runs it: with
        kShareW2 a pair ticket (33-64 rows) by RunStage2FusedPair and an
        expert's last single block by RunStage2Fused, else RunStage2Fused
        (kWeightPolicy calls it on this kernel or on ``Streamed``)."""
        if self.kShareW2:
            if work.work_m > self.kStage2BlockRows:
                self.RunStage2FusedPair(
                    workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
                )
            else:
                self.RunStage2Fused(
                    workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
                )
        else:
            self.RunStage2Fused(
                workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
            )

    @device_method
    def ComputeStage2Fused(
        self,
        workspace,
        scheduler,
        shm,
        w2,
        scales_w2,
        w2_bias,
        sm_id,
        tid,
        wid,
        wtid,
    ):
        """Stage two's tickets in the stage-1 launch, after this CTA's last
        stage-1 ticket: block-major from the second dynamic work queue, each
        waiting only for its own block's stage-1 tiles (WaitL2Block).

        A CTA reaches this loop only after its shard's stage-1 queue ran
        out, so every stage-1 tile a ticket waits for is held by a running
        CTA (the launch's CTAs are all resident, as for the dispatch).
        """
        l.barrier()
        # The tickets this CTA runs (with kDecodeCombine: its finish count).
        done = l.full((), 0, l.uint32)
        valid = l.full((), True, l.int1)
        while valid:
            logical_id = self.NextDynamicWork(workspace, shm, sm_id, tid, 0, 1)
            if self.kShareW2:
                valid, work = self.Scheduler.GetStage2WidePairWork(
                    scheduler, wtid, logical_id
                )
            elif self.kStage2Wide:
                valid, work = self.Scheduler.GetStage2WideWork(
                    scheduler, wtid, logical_id
                )
            else:
                valid, work = self.Scheduler.GetStage2Work(scheduler, wtid, logical_id)
            if valid:
                if self.kDecodeCombine:
                    done += 1
                work = Work(
                    work.phase,
                    amdgcn_readfirstlane(work.expert_idx),
                    amdgcn_readfirstlane(work.pool_block),
                    amdgcn_readfirstlane(work.pool_row),
                    amdgcn_readfirstlane(work.work_m),
                    amdgcn_readfirstlane(work.tile),
                )
                if self.kWeightPolicy:
                    # An expert with several of the ticket's blocks (64 rows
                    # with kShareW2's pairs, else 32) reads its W2 tiles
                    # through the cache, so its concurrent tickets share them
                    # in L2; a lone block streams them non-temporally.
                    tokens = self.Scheduler.ExpertTokens(scheduler, work.expert_idx)
                    if tokens > self.kStage2BlockRows * (2 if self.kShareW2 else 1):
                        self.RunStage2FusedTicket(
                            workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
                        )
                    else:
                        self.Streamed.RunStage2FusedTicket(
                            workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
                        )
                elif self.kShareW2:
                    # A pair of blocks shares its W2 loads; an expert's
                    # last single block (1-32 rows) runs the one-block ticket.
                    if work.work_m > self.kStage2BlockRows:
                        self.RunStage2FusedPair(
                            workspace,
                            shm,
                            w2,
                            scales_w2,
                            w2_bias,
                            work,
                            tid,
                            wid,
                            wtid,
                        )
                    else:
                        self.RunStage2Fused(
                            workspace,
                            shm,
                            w2,
                            scales_w2,
                            w2_bias,
                            work,
                            tid,
                            wid,
                            wtid,
                        )
                else:
                    self.RunStage2Fused(
                        workspace,
                        shm,
                        w2,
                        scales_w2,
                        w2_bias,
                        work,
                        tid,
                        wid,
                        wtid,
                    )
        return done

    @device_method
    def ReadyIncrement(self, workspace, shm, tid, offset, delta):
        leader = is_first_thread(tid)
        old = atomic_add(
            workspace.local_,
            offset,
            0,
            delta,
            BufferResource.kAtomicScopeSystem,
            leader,
        )
        word = self.WorkId(shm)
        lds_store_masked(
            word + l.full(tid.shape, 0, l.uint32, tid.type.layout), old, leader
        )
        l.barrier()
        result = lds_load(word).to(l.uint32)
        l.barrier()
        return result

    @device_method
    def OfferReadyBlock(self, workspace, shm, tid, sm_id, work):
        # The same atomic sequence counts W13 arrivals first, then W2
        # claims. Only the last arrival publishes. Losing the hint to a
        # concurrent exchange cannot lose work: that producer drains it.
        hint = self.Workspace.ReadyHintOffset(sm_id % self.kWorkShards)
        previous = self.ReadyIncrement(
            workspace, shm, tid, self.Workspace.ReadyCounterOffset(work.pool_block), 1
        )
        owner = previous == self.kStage1TileCount - 1
        if owner:
            word = self.Scheduler.ReadyBlock(
                work.expert_idx, work.pool_block, work.work_m
            )
            _native_call(
                "when:llvm.amdgcn.raw.buffer.atomic.swap.i32",
                "i32",
                ("i32", "v4i32", "i32", "i32", "#i32", "i1"),
                (
                    word,
                    _resource_content(workspace.local_),
                    hint,
                    0,
                    BufferResource.kAtomicScopeSystem,
                    is_first_thread(tid),
                ),
                False,
            )
        else:
            word = self.ReadyIncrement(workspace, shm, tid, hint, 0)
        return owner, word

    @device_method
    def RunReadyTiles(
        self,
        workspace,
        scheduler,
        shm,
        w2,
        scales_w2,
        w2_bias,
        sm_id,
        tid,
        wid,
        wtid,
        produced,
    ):
        owner, word = self.OfferReadyBlock(workspace, shm, tid, sm_id, produced)
        block = self.Scheduler.ReadyPoolBlock(word)
        expert = self.Scheduler.ReadyExpert(word)
        rows = self.Scheduler.ReadyRows(word)
        active = word != 0
        while active:
            previous = self.ReadyIncrement(
                workspace, shm, tid, self.Workspace.ReadyCounterOffset(block), 1
            )
            tile = self.Scheduler.ReadyTile(previous)
            active = tile < self.Scheduler.kLinear2Tiles
            if active:
                system_fence_acquire()
                l.barrier()
                work = Work(
                    l.full((), 1, l.uint32), expert, block, block * 32, rows, tile
                )
                if (
                    self.kWeightPolicy
                    and self.Scheduler.ExpertTokens(scheduler, expert) <= 64
                ):
                    self.Streamed.RunStage2FusedTicket(
                        workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
                    )
                else:
                    self.RunStage2FusedTicket(
                        workspace, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
                    )
                l.barrier()
                # A helper takes only one pair. The owner stops after the
                # final pair or the first exhausted claim, whichever it sees.
                active = owner & (tile + 2 < self.Scheduler.kLinear2Tiles)

    @device_method
    def ComputeStage1Only(
        self,
        workspace,
        scheduler,
        shm,
        dispatch,
        dispatch_epoch,
        w13,
        scales_w13,
        w13_bias,
        sm_id,
        tid,
        wid,
        wtid,
        w2=None,
        scales_w2=None,
        w2_bias=None,
    ):
        valid = l.full((), True, l.int1)
        while valid:
            logical_id = self.NextDynamicWork(workspace, shm, sm_id, tid, 0)
            if self.kStage1Grouped:
                valid, work = self.Scheduler.GetStage1GroupedWork(
                    scheduler, wtid, logical_id, self.kWorkShards
                )
            else:
                valid, work = self.Scheduler.GetStage1Work(scheduler, wtid, logical_id)
            if valid:
                phase = amdgcn_readfirstlane(work.phase)
                valid = phase == 0
                if valid:
                    work = Work(
                        phase,
                        amdgcn_readfirstlane(work.expert_idx),
                        amdgcn_readfirstlane(work.pool_block),
                        amdgcn_readfirstlane(work.pool_row),
                        amdgcn_readfirstlane(work.work_m),
                        amdgcn_readfirstlane(work.tile),
                    )
                    if self.kWeightPolicy:
                        # An expert with several stage-1 blocks reads its
                        # W13 tiles through the cache, so its concurrent
                        # blocks share them in L2; a lone block streams
                        # them non-temporally.
                        tokens = self.Scheduler.ExpertTokens(scheduler, work.expert_idx)
                        if tokens > self.Config.kGroupM:
                            self.RunStage1(
                                workspace,
                                shm,
                                dispatch,
                                dispatch_epoch,
                                w13,
                                scales_w13,
                                w13_bias,
                                work,
                                tid,
                                wid,
                                wtid,
                            )
                        else:
                            self.Streamed.RunStage1(
                                workspace,
                                shm,
                                dispatch,
                                dispatch_epoch,
                                w13,
                                scales_w13,
                                w13_bias,
                                work,
                                tid,
                                wid,
                                wtid,
                            )
                    else:
                        self.RunStage1(
                            workspace,
                            shm,
                            dispatch,
                            dispatch_epoch,
                            w13,
                            scales_w13,
                            w13_bias,
                            work,
                            tid,
                            wid,
                            wtid,
                        )
                    if self.kReadyTiles:
                        self.RunReadyTiles(
                            workspace,
                            scheduler,
                            shm,
                            w2,
                            scales_w2,
                            w2_bias,
                            sm_id,
                            tid,
                            wid,
                            wtid,
                            work,
                        )
                    if self.kEarlyStage2:
                        # One CTA in K of each claim shard (sm_id // 8, its
                        # index in the shard; the hardware places CTA w on
                        # XCD w % 8) leaves stage one after a ticket claimed
                        # past P/16 of the rank's stage-1 tickets; the others
                        # drain their shard's queue. The limit is recomputed
                        # here, so no register holds it through the tile.
                        kEarlyK: l.constexpr = self.kEarlyStage2K
                        kEarlyP: l.constexpr = self.kEarlyStage2P
                        if ((sm_id // self.kWorkShards) % kEarlyK) == 0:
                            valid = (
                                logical_id.to(l.uint32)
                                < self.Scheduler.Stage1Tickets(scheduler, wtid)
                                * kEarlyP
                                // 16
                            )

    @device_method
    def ComputeStage2Early(
        self,
        workspace,
        scheduler,
        shm,
        w2,
        scales_w2,
        w2_bias,
        sm_id,
        tid,
        wid,
        wtid,
    ):
        """The early stage two (kEarlyStage2), after this CTA's stage one:
        while the rank's stage one runs, claim a pair ticket from the shared
        heads (up to two adjacent 32-row blocks of one expert by two adjacent
        W2 tiles, pair-major: GetStage2WidePairWork) and run it behind its
        own blocks' stage-1 tiles: two blocks by RunStage2FusedPair (each
        wave's W2 loads shared by both blocks' accumulators), an expert's
        last single block by RunStage2Fused, each half of the CTA the
        four-wave ticket's waves. A pair ticket keeps as many returned rows in
        flight a CU (8 waves by 8 rows) as the separate launch's 16 four-wave
        waves by 8 rows; the tickets left go to the claimed stage-2 launch.

        Every CTA of the launch is resident (each waits in the dispatch for
        every CTA's count before any computes), every stage-1 ticket is
        claimed by a CTA still in stage one (each shard keeps CTAs that drain
        its queue: K >= 2), and a claimed stage-1 ticket waits only for its
        dispatched rows, so every tile a ticket here waits for finishes.
        """
        l.barrier()
        stage1_tickets = self.Scheduler.Stage1Tickets(scheduler, wtid)
        valid = l.full((), True, l.int1)
        while valid:
            logical_id = self.NextEarlyStage2Work(
                workspace, shm, sm_id, tid, stage1_tickets
            )
            valid, work = self.Scheduler.GetStage2WidePairWork(
                scheduler, wtid, logical_id
            )
            if valid:
                work = Work(
                    work.phase,
                    amdgcn_readfirstlane(work.expert_idx),
                    amdgcn_readfirstlane(work.pool_block),
                    amdgcn_readfirstlane(work.pool_row),
                    amdgcn_readfirstlane(work.work_m),
                    amdgcn_readfirstlane(work.tile),
                )
                if work.work_m > self.kStage2BlockRows:
                    self.RunStage2FusedPair(
                        workspace,
                        shm,
                        w2,
                        scales_w2,
                        w2_bias,
                        work,
                        tid,
                        wid,
                        wtid,
                    )
                else:
                    self.RunStage2Fused(
                        workspace,
                        shm,
                        w2,
                        scales_w2,
                        w2_bias,
                        work,
                        tid,
                        wid,
                        wtid,
                    )

    @device_method
    def ComputeStage2Claimed(
        self,
        workspace,
        scheduler,
        shm,
        w2,
        scales_w2,
        w2_bias,
        sm_id,
        tid,
        wid,
        wtid,
    ):
        """The stage-2 launch after an early stage two (kStage2Claimed):
        claim the tickets the stage-1 launch left from the same heads, one
        32-row block by one W2 tile at a time, and run each as a four-wave
        ticket (RunStage2), at this launch's own tile and occupancy.

        Claim ``c`` of shard ``y`` is ticket ``c % 4`` of pair ticket
        ``y + 8 * (c // 4)`` (GetStage2WidePairWork): its block ``c % 4 // 2``
        of the pair, W2 tile ``c % 2`` of the pair's two; the second block
        of an expert's last single block is no ticket (claimed and skipped).
        """
        lane = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        metadata_shm = shm + self.kClaimMetadataWord
        for i in l.static_range(self.Scheduler.kNumExpertsPerLane):
            tokens, block_base = scheduler.expert_metadata_[i]
            # Every wave stores the same words.
            lds_store(metadata_shm + (2 * i) * 64 + lane, tokens)
            lds_store(metadata_shm + (2 * i + 1) * 64 + lane, block_base)
        l.barrier()
        valid = l.full((), True, l.int1)
        while valid:
            # Wave-uniform (one LDS word), in scalar registers.
            claim = amdgcn_readfirstlane(
                self.NextDynamicWork(workspace, shm, sm_id, tid, 0, 1)
            )
            shard = claim % self.kWorkShards
            local = claim // self.kWorkShards
            sub = local % self.kEarlyStage2PairTickets
            # The expert metadata from LDS each claim: held in registers
            # through the loop (with the pair prefix the mapping derives from
            # it) it would push the four-wave ticket past its 128 a lane.
            claim_lane = l.inline_asm_elementwise(
                "", "=v,0", [lane], l.uint32, is_pure=False, pack=1
            )
            metadata = ()
            for i in l.static_range(self.Scheduler.kNumExpertsPerLane):
                metadata += (
                    (
                        lds_load(metadata_shm + (2 * i) * 64 + claim_lane),
                        lds_load(metadata_shm + (2 * i + 1) * 64 + claim_lane),
                    ),
                )
            valid, work = self.Scheduler.GetStage2WidePairWorkAt(
                SchedulerState(scheduler.workspace_, metadata),
                claim_lane,
                shard + (local // self.kEarlyStage2PairTickets) * self.kWorkShards,
            )
            # An invalid pair is EmptyWork's (0 rows): no ticket either.
            half = sub // 2
            work_m = amdgcn_readfirstlane(work.work_m)
            if work_m > half * self.kStage2BlockRows:
                pool_block = amdgcn_readfirstlane(work.pool_block) + half
                self.RunStage2(
                    workspace,
                    shm,
                    w2,
                    scales_w2,
                    w2_bias,
                    Work(
                        work.phase,
                        amdgcn_readfirstlane(work.expert_idx),
                        pool_block,
                        pool_block * self.kStage2BlockRows,
                        l.minimum(
                            work_m - half * self.kStage2BlockRows,
                            self.kStage2BlockRows,
                        ),
                        amdgcn_readfirstlane(work.tile) + sub % 2,
                    ),
                    tid,
                    wid,
                    wtid,
                )

    @device_method
    def ComputeStage2Only(
        self,
        workspace,
        scheduler,
        shm,
        w2,
        scales_w2,
        w2_bias,
        sm_id,
        tid,
        wid,
        wtid,
    ):
        stage2_id = sm_id
        valid = l.full((), True, l.int1)
        while valid:
            valid, work = self.Scheduler.GetStage2Work(scheduler, wtid, stage2_id)
            if valid:
                work = Work(
                    work.phase,
                    amdgcn_readfirstlane(work.expert_idx),
                    amdgcn_readfirstlane(work.pool_block),
                    amdgcn_readfirstlane(work.pool_row),
                    amdgcn_readfirstlane(work.work_m),
                    amdgcn_readfirstlane(work.tile),
                )
                self.RunStage2(
                    workspace,
                    shm,
                    w2,
                    scales_w2,
                    w2_bias,
                    work,
                    tid,
                    wid,
                    wtid,
                )
                stage2_id += self.kStage2GridBlocks

    @device_method
    def RunStage1Kernel(
        self,
        w13,
        scales_w13,
        num_tokens,
        w13_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        sm_id,
        tid,
    ):
        """Dispatch this rank's inputs and execute local experts' first projection.

        All CTAs participate in dispatch admission, including empty ranks.
        Compute waits for routed payloads, then publishes activated MXFP4
        intermediates and readiness flags in the workspace for stage two.
        """
        wid, wtid = tid // 64, tid % 64
        workspace = self.Workspace.Initialize(base, rank)
        dispatch = self.TokenDispatch.Construct(
            num_tokens, workspace, shm, input_tokens, input_topk_ids, input_topk_weights
        )
        dispatch, dispatch_epoch = self.TokenDispatch.Run(
            dispatch, sm_id, tid, wid, wtid
        )
        self.TokenDispatch.WaitForLocalPlan(dispatch, dispatch_epoch, tid)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        self.ComputeStage1Only(
            workspace,
            scheduler,
            shm,
            dispatch,
            dispatch_epoch,
            w13,
            scales_w13,
            w13_bias,
            sm_id,
            tid,
            wid,
            wtid,
        )

    @device_method
    def RunStage12Kernel(
        self,
        w13,
        scales_w13,
        num_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        sm_id,
        tid,
    ):
        """RunStage1Kernel, then stage two's tickets in the same launch
        (kFuseStage2): RunStage2Kernel's work, each ticket behind its own
        block's stage-1 tiles instead of behind the whole stage-1 launch."""
        wid, wtid = tid // 64, tid % 64
        workspace = self.Workspace.Initialize(base, rank)
        if self.kReadyTiles:
            dispatch, dispatch_epoch = None, None
        else:
            dispatch = self.TokenDispatch.Construct(
                num_tokens,
                workspace,
                shm,
                input_tokens,
                input_topk_ids,
                input_topk_weights,
            )
            dispatch, dispatch_epoch = self.TokenDispatch.Run(
                dispatch, sm_id, tid, wid, wtid
            )
            self.TokenDispatch.WaitForLocalPlan(dispatch, dispatch_epoch, tid)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        self.ComputeStage1Only(
            workspace,
            scheduler,
            shm,
            dispatch,
            dispatch_epoch,
            w13,
            scales_w13,
            w13_bias,
            sm_id,
            tid,
            wid,
            wtid,
            w2,
            scales_w2,
            w2_bias,
        )
        if not self.kReadyTiles:
            self.ComputeStage2Fused(
                workspace,
                scheduler,
                shm,
                w2,
                scales_w2,
                w2_bias,
                sm_id,
                tid,
                wid,
                wtid,
            )

    @device_method
    def RunStage1EarlyKernel(
        self,
        w13,
        scales_w13,
        num_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        sm_id,
        tid,
    ):
        """RunStage1Kernel, then the early stage two (kEarlyStage2): early
        CTAs leave stage one past their limit, and every CTA past stage one
        runs stage-two tickets while the rank's stage one runs."""
        wid, wtid = tid // 64, tid % 64
        workspace = self.Workspace.Initialize(base, rank)
        dispatch = self.TokenDispatch.Construct(
            num_tokens, workspace, shm, input_tokens, input_topk_ids, input_topk_weights
        )
        dispatch, dispatch_epoch = self.TokenDispatch.Run(
            dispatch, sm_id, tid, wid, wtid
        )
        self.TokenDispatch.WaitForLocalPlan(dispatch, dispatch_epoch, tid)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        self.ComputeStage1Only(
            workspace,
            scheduler,
            shm,
            dispatch,
            dispatch_epoch,
            w13,
            scales_w13,
            w13_bias,
            sm_id,
            tid,
            wid,
            wtid,
        )
        # The expert counts again (final since the dispatch), so stage one's
        # loop keeps no register for what only stage two reads.
        scheduler = self.Scheduler.FetchRecvSumPerExpert(
            self.Scheduler.Construct(workspace), wtid
        )
        self.ComputeStage2Early(
            workspace,
            scheduler,
            shm,
            w2,
            scales_w2,
            w2_bias,
            sm_id,
            tid,
            wid,
            wtid,
        )

    @device_method
    def RunStage12CombineKernel(
        self,
        w13,
        scales_w13,
        num_tokens,
        padded_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        out,
        output_row_stride,
        shm,
        sm_id,
        tid,
    ):
        """RunStage12Kernel, then the combine in the same launch
        (kDecodeCombine, decode_combine.py): each CTA, after its last
        stage-two ticket, counts its tickets on the rank's finish count (the
        rank's last signals every rank) and leaves, or, as one of the last
        kDecodeCombine arrivals, zeroes its share of the filler rows
        ``num_tokens`` to ``padded_tokens`` of ``out``, waits for every rank
        and sums its share of the tokens' routes into ``out``."""
        wid, wtid = tid // 64, tid % 64
        workspace = self.Workspace.Initialize(base, rank)
        dispatch = self.TokenDispatch.Construct(
            num_tokens, workspace, shm, input_tokens, input_topk_ids, input_topk_weights
        )
        dispatch, dispatch_epoch = self.TokenDispatch.Run(
            dispatch, sm_id, tid, wid, wtid
        )
        self.TokenDispatch.WaitForLocalPlan(dispatch, dispatch_epoch, tid)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        self.ComputeStage1Only(
            workspace,
            scheduler,
            shm,
            dispatch,
            dispatch_epoch,
            w13,
            scales_w13,
            w13_bias,
            sm_id,
            tid,
            wid,
            wtid,
        )
        done = self.ComputeStage2Fused(
            workspace,
            scheduler,
            shm,
            w2,
            scales_w2,
            w2_bias,
            sm_id,
            tid,
            wid,
            wtid,
        )
        self.DecodeCombine.Finish(
            workspace,
            scheduler,
            self.WorkId(shm),
            out,
            num_tokens,
            padded_tokens,
            output_row_stride,
            dispatch_epoch,
            done,
            sm_id,
            tid,
            wid,
            wtid,
        )

    @device_method
    def RunStage2Kernel(
        self,
        out,
        w2,
        scales_w2,
        num_tokens,
        w2_bias,
        base,
        rank,
        shm,
        sm_id,
        tid,
    ):
        """Consume ready intermediates and publish weighted expert contributions.

        Stage one must precede this launch on the same stream. Contributions
        are written to source-rank workspace slots; combine produces the output.
        """
        wid, wtid = tid // 64, tid % 64
        workspace = self.Workspace.Initialize(base, rank)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        if self.kStage2Claimed:
            # The early stage two's done count back to 0 for the next
            # stage-1 launch (nothing reads it in this launch).
            store_words(
                workspace.local_,
                0,
                self.EarlyStage2DoneOffset(),
                0,
                1,
                BufferResource.kSC1Bit,
                is_first_thread(tid) & (sm_id == 0),
            )
            self.ComputeStage2Claimed(
                workspace,
                scheduler,
                shm,
                w2,
                scales_w2,
                w2_bias,
                sm_id,
                tid,
                wid,
                wtid,
            )
        else:
            self.ComputeStage2Only(
                workspace,
                scheduler,
                shm,
                w2,
                scales_w2,
                w2_bias,
                sm_id,
                tid,
                wid,
                wtid,
            )


class MegaMoECombineKernel(DeviceTemplate):
    kNumSMs, kNumWarps, kThreads, kOutputHandoffGridSyncIndex = 128, 8, 512, 4

    def __init__(self, Config, kReduceRoutes, kRouteI8=False):
        # kRouteI8 (opt-in, a call in PETIT_PROMPT_ROUTE_I8_REGIONS, whose
        # stage one flagged its rows): the route rows hold 8-bit returns.
        self._key = (Config.cache_key, kReduceRoutes) + (
            ("route_i8",) if kRouteI8 else ()
        )
        self.Config, self.Workspace = Config, MegaMoEWorkspace(Config)
        self.Reducer = SourceRouteReducer(
            Config,
            self.kNumSMs,
            self.kThreads,
            kReduceRoutes,
            **({"kRouteI8": True} if kRouteI8 else {}),
        )

    @device_method
    def Run(self, out, num_tokens, output_row_stride, base, rank, sm_id, tid):
        """Synchronize stage-two writes across ranks and read local token routes.

        Every rank participates in the epoch handoff, even with zero tokens.
        The reducer writes BF16 rows to out, using output_row_stride elements:
        one summed row per token, or one row per route without reduction.
        """
        wid, wtid = tid // 64, tid % 64
        workspace = self.Workspace.Initialize(base, rank)
        dispatch_epoch = BufferResource.LoadU32(
            workspace.control_,
            self.Workspace.DirectPushEpochGateOffset(workspace.rank_id_),
            0,
            BufferResource.kSC0Bit | BufferResource.kSC1Bit,
        )
        tensor_grid_sync(
            self.Workspace,
            workspace,
            sm_id,
            self.kNumSMs,
            self.kOutputHandoffGridSyncIndex,
            False,
            True,
        )
        if wave_id() == 0:
            if sm_id == 0:
                system_fence_acquire()
                system_fence_release()
                store_words(
                    workspace.control_,
                    self.Workspace.XGpuEpochSignalOffset(tid, workspace.rank_id_),
                    0,
                    dispatch_epoch,
                    1,
                    BufferResource.kSC0Bit | BufferResource.kSC1Bit,
                    tid < self.Config.kNumRanks,
                )
            wave_barrier()
            if sm_id == 0:
                amdgcn_s_waitcnt(0, -1, 0)
            peer = l.arange(
                0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
            ).to(l.uint32)
            wait_tensor_signal(
                workspace.control_,
                self.Workspace.XGpuEpochSignalOffset(workspace.rank_id_, peer),
                dispatch_epoch,
                peer < self.Config.kNumRanks,
                True,
            )
            wave_barrier()
        l.barrier()
        self.Reducer.Run(
            workspace, out, num_tokens, output_row_stride, sm_id, wid, wtid
        )


@g.jit
def _live_rows(num_tokens, live_rows):
    """Rows to route: num_tokens * live // padded of the int32 pair at live_rows.

    A padded graph replay writes its (live, padded) counts there, so its
    filler rows reach no expert; (1, 1) routes every row. The product is
    64-bit: a narrowed DP prefill-graph replay writes token counts, and
    num_tokens * live passes 2**32 once both reach 2**16.
    """
    pair = MakeBufferResource(live_rows, 8)
    live = BufferResource.LoadU32(pair, 0, 0, 0).to(l.int64)
    padded = BufferResource.LoadU32(pair, 4, 0, 0).to(l.int64)
    rows = (l.full((), 0, l.int64) + num_tokens).to(l.int64)
    return (rows * live // padded).to(l.int32)


@g.jit
def _stage1(
    Kernel: l.constexpr,
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    shm,
    sm_id,
    tid,
):
    Kernel.RunStage1Kernel(
        w13,
        scales_w13,
        num_tokens,
        w13_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        sm_id,
        tid,
    )


@g.jit
def _stage12(
    Kernel: l.constexpr,
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    shm,
    sm_id,
    tid,
):
    Kernel.RunStage12Kernel(
        w13,
        scales_w13,
        num_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        sm_id,
        tid,
    )


@g.jit
def _stage1_early(
    Kernel: l.constexpr,
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    shm,
    sm_id,
    tid,
):
    Kernel.RunStage1EarlyKernel(
        w13,
        scales_w13,
        num_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        sm_id,
        tid,
    )


@g.jit
def _stage12_combine(
    Kernel: l.constexpr,
    w13,
    scales_w13,
    num_tokens,
    padded_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    out,
    output_row_stride,
    shm,
    sm_id,
    tid,
):
    Kernel.RunStage12CombineKernel(
        w13,
        scales_w13,
        num_tokens,
        padded_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        out,
        output_row_stride,
        shm,
        sm_id,
        tid,
    )


@g.jit
def _stage2(Kernel: l.constexpr, w2, scales_w2, w2_bias, base, rank, shm, sm_id, tid):
    Kernel.RunStage2Kernel(None, w2, scales_w2, 0, w2_bias, base, rank, shm, sm_id, tid)


@g.jit
def _combine(
    Kernel: l.constexpr,
    out,
    num_tokens,
    output_row_stride,
    base,
    rank,
    sm_id,
    tid,
):
    Kernel.Run(out, num_tokens, output_row_stride, base, rank, sm_id, tid)


def raw_lds_attrs(Kernel, *Kernels):
    """LLVM function attributes reserving a stage's LDS from address 0.

    The stages address their LDS through raw byte addresses, which never
    reference Triton's shared-memory global. The AMD backend allocates LDS
    statically from that global, and LLVM drops the global when nothing
    references it, so a stage would launch without LDS. Request the storage's
    bytes as the kernel's minimum LDS size instead. A launch that runs several
    stages' code (MegaMoEStage12: stage one's, then stage two's tickets) passes
    each stage's Kernel and reserves the largest of their storages.
    """
    words = max(K.kShmWords for K in (Kernel, *Kernels))
    return (("amdgpu-lds-size", str((words + 3) // 4 * 16)),)


@g.jit
def MegaMoEStage1(
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    live_rows,
    Kernel: l.constexpr,
    PushOnly: l.constexpr = False,
):
    """Dispatch inputs, apply W13 and activation, and publish MXFP4 intermediates.

    Weights, scales and optional bias must match Kernel's packed expert layout.
    The three input pointers supply packed local tokens, expert IDs and routing
    weights when external inputs are enabled; otherwise inputs reside in base.
    The caller supplies initialized symmetric workspace in base and launches
    Kernel.kNumSMs CTAs on every rank, including ranks with num_tokens == 0.
    Results remain in the workspace; stage two must follow on the same stream.
    Only the first num_tokens * live // padded rows are dispatched, with
    (live, padded) the int32 pair at live_rows.

    With kReadyTiles, this entry runs twice for dispatch only. First
    launch kNumSMs blocks to plan and quantize, then kProducerBlocks with
    PushOnly to send the rows. MegaMoEStage12 runs both projections.
    """
    tid = l.arange(
        0, Kernel.kThreads, layout=l.BlockedLayout([1], [64], [Kernel.kNumWarps], [0])
    ).to(l.uint32)
    words: l.constexpr = (
        Kernel.TokenDispatch.kShmWords if Kernel.kReadyTiles else Kernel.kShmWords
    )
    storage = l.allocate_shared_memory(
        l.uint32,
        [(words + 3) // 4, 4],
        l.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    shm = l.full((), 0, l.uint64).to(l.pointer_type(l.uint32))
    if Kernel.kReadyTiles:
        dispatch = Kernel.TokenDispatch.Construct(
            _live_rows(num_tokens, live_rows),
            Kernel.Workspace.Initialize(base, rank),
            shm,
            input_tokens,
            input_topk_ids,
            input_topk_weights,
        )
        block = l.program_id(0).to(l.uint32)
        if PushOnly:
            Kernel.TokenDispatch.PushAfterPlan(
                dispatch, block, tid, tid // 64, tid % 64
            )
        else:
            Kernel.TokenDispatch.Run(dispatch, block, tid, tid // 64, tid % 64, True)
    else:
        _stage1(
            Kernel,
            w13,
            scales_w13,
            _live_rows(num_tokens, live_rows),
            w13_bias,
            base,
            rank,
            input_tokens,
            input_topk_ids,
            input_topk_weights,
            shm,
            l.program_id(0).to(l.uint32),
            tid,
        )
    storage._keep_alive()


@g.jit
def MegaMoEStage12(
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    live_rows,
    Kernel: l.constexpr,
):
    """MegaMoEStage1 and MegaMoEStage2 in one launch (opt-in, Kernel built
    with kFuseStage2): dispatch, W13 and activation, then stage two's tickets,
    each waiting only for its own block's stage-1 tiles, so W2 tiles and
    their returns to the source ranks run beside the last stage-1 tiles.

    Arguments are MegaMoEStage1's with MegaMoEStage2's weights; launch
    Kernel.kStage12GridBlocks CTAs per rank, then MegaMoECombine.
    With kReadyTiles, dispatch must already have run on the same stream.
    """
    tid = l.arange(
        0, Kernel.kThreads, layout=l.BlockedLayout([1], [64], [Kernel.kNumWarps], [0])
    ).to(l.uint32)
    storage = l.allocate_shared_memory(
        l.uint32,
        [(Kernel.kShmWords + 3) // 4, 4],
        l.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    shm = l.full((), 0, l.uint64).to(l.pointer_type(l.uint32))
    _stage12(
        Kernel,
        w13,
        scales_w13,
        _live_rows(num_tokens, live_rows),
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        l.program_id(0).to(l.uint32),
        tid,
    )
    storage._keep_alive()


@g.jit
def MegaMoEStage1Early(
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    live_rows,
    Kernel: l.constexpr,
):
    """MegaMoEStage1 with the early stage two (opt-in, Kernel built with
    kEarlyStage2; P6f-4, PETIT_PROMPT_EARLY_STAGE2_REGIONS): dispatch, W13
    and activation, with stage-two tickets of the blocks whose stage-1 tiles
    finished run by CTAs past stage one while the rank's stage one runs.

    Arguments are MegaMoEStage12's; launch Kernel.kNumSMs CTAs on every rank,
    then MegaMoEStage2 with the stage-2 Kernel built kStage2Claimed (it runs
    the tickets this launch left), then MegaMoECombine.
    """
    tid = l.arange(
        0, Kernel.kThreads, layout=l.BlockedLayout([1], [64], [Kernel.kNumWarps], [0])
    ).to(l.uint32)
    storage = l.allocate_shared_memory(
        l.uint32,
        [(Kernel.kShmWords + 3) // 4, 4],
        l.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    shm = l.full((), 0, l.uint64).to(l.pointer_type(l.uint32))
    _stage1_early(
        Kernel,
        w13,
        scales_w13,
        _live_rows(num_tokens, live_rows),
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        shm,
        l.program_id(0).to(l.uint32),
        tid,
    )
    storage._keep_alive()


@g.jit
def MegaMoEStage12Combine(
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    live_rows,
    out,
    output_row_stride,
    Kernel: l.constexpr,
):
    """Both projections and combine in one launch. FusedPrompt routes the
    live prefix and leaves filler zeroing to the ordinary prompt caller.

    Decode (opt-in, Kernel built
    with kFuseStage2 and kDecodeCombine; Petit's decode combine,
    decode_combine.py): MegaMoEStage12's arguments, then MegaMoECombine's
    ``out`` (``num_tokens`` BF16 rows of ``output_row_stride`` elements) and
    stride. The first ``num_tokens * live // padded`` rows (the int32 pair at
    ``live_rows``) get their routes' FP32 sums and the rest BF16 +0.0, so the
    filler rows need no zeroing launch. Launch Kernel.kNumSMs CTAs on every
    rank, including ranks with no tokens; no MegaMoECombine follows.
    """
    tid = l.arange(
        0, Kernel.kThreads, layout=l.BlockedLayout([1], [64], [Kernel.kNumWarps], [0])
    ).to(l.uint32)
    storage = l.allocate_shared_memory(
        l.uint32,
        [(Kernel.kShmWords + 3) // 4, 4],
        l.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    shm = l.full((), 0, l.uint64).to(l.pointer_type(l.uint32))
    _stage12_combine(
        Kernel,
        w13,
        scales_w13,
        _live_rows(num_tokens, live_rows),
        num_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        out,
        output_row_stride,
        shm,
        l.program_id(0).to(l.uint32),
        tid,
    )
    storage._keep_alive()


@g.jit
def MegaMoEStage2(w2, scales_w2, w2_bias, base, rank, Kernel: l.constexpr):
    """Project stage-one intermediates through W2 and return weighted routes.

    Weights, scales and optional bias must match Kernel's packed expert layout.
    Launch Kernel.kStage2GridBlocks CTAs after stage one on the same stream,
    with the same symmetric workspace and rank. Every rank participates,
    including empty ranks. Results go to source-rank workspace slots for combine.
    """
    tid = l.arange(
        0, Kernel.kThreads, layout=l.BlockedLayout([1], [64], [Kernel.kNumWarps], [0])
    ).to(l.uint32)
    storage = l.allocate_shared_memory(
        l.uint32,
        [(Kernel.kShmWords + 3) // 4, 4],
        l.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    shm = l.full((), 0, l.uint64).to(l.pointer_type(l.uint32))
    _stage2(
        Kernel,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        shm,
        l.program_id(0).to(l.uint32),
        tid,
    )
    storage._keep_alive()


@g.jit
def MegaMoECombine(
    out, num_tokens, output_row_stride, base, rank, live_rows, Kernel: l.constexpr
):
    """Sum peer contributions in FP32 into num_tokens rank-local BF16 rows.

    Only the rows stage one dispatched (num_tokens * live // padded, with
    (live, padded) the int32 pair at live_rows) are written.

    Launch Kernel.kNumSMs CTAs after stage two on the same stream and workspace.
    All ranks join the completion handshake, including ranks with no tokens.
    Writes out in place with output_row_stride measured in BF16 elements.
    Empty ranks write no output. There is no returned value.
    """
    tid = l.arange(
        0, Kernel.kThreads, layout=l.BlockedLayout([1], [64], [Kernel.kNumWarps], [0])
    ).to(l.uint32)
    _combine(
        Kernel,
        out,
        _live_rows(num_tokens, live_rows),
        output_row_stride,
        base,
        rank,
        l.program_id(0).to(l.uint32),
        tid,
    )
