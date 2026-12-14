"""Native three-launch MegaMoE: dispatch/stage one, stage two, and combine."""

import copy

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _native_call,
    amdgcn_readfirstlane,
    amdgcn_s_waitcnt,
    lds_load,
    lds_store_masked,
)
from lib.moe.rocm.comm.barrier import (
    compiler_memory_barrier,
    complete_scoped_vmem,
    system_fence_acquire,
    system_fence_release,
    tensor_grid_sync,
    wait_tensor_signal,
    wait_xgpu_signal_relaxed,
    wave_barrier,
)
from lib.moe.rocm.fused_moe import ClearMat
from lib.moe.rocm.mega_moe.scheduler import MegaMoETwoStageScheduler, Work
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace, TraceNow
from lib.moe.rocm.mega_moe_config_selector import MegaMoEStreamWeightsConfig
from lib.moe.rocm.mem.bias import NoopBiasLayout
from lib.moe.rocm.memory_ops import MakeBufferResource
from lib.moe.rocm.ops.mega_moe.route_output import (
    Context,
    MegaMoETwoStage2Epilogue,
    MegaMoETwoStage2WideEpilogue,
    SourceRouteReducer,
)
from lib.moe.rocm.ops.mega_moe.token_shuffle_direct_push import DirectPushTokenShuffle
from lib.moe.rocm.ops.mxfp4_activation import MxFp4ActivationQuantizer, MxFp4Stage2Input
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.tensor_ops import (
    atomic_add,
    atomic_or,
    is_first_thread,
    prevent_loop_unroll,
    store_words,
    wave_id,
)
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import gluon as g
from tokenspeed_kernel._triton import tl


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
        kFuseCombine=False,
        kReduceRoutes=True,
        kPipelinedDispatch=False,
        kFinishCombine=False,
        kZeroFiller=False,
        kShareW2=False,
        kListsAhead=False,
        kWeightPolicy=False,
        kCombineReducers=0,
    ):
        # kInputBf16 (opt-in): the external token rows are BF16 and the
        # producer blocks quantize them (DirectPushTokenShuffle).
        # kFuseStage2 (opt-in): the stage-1 launch (MegaMoEStage12) runs
        # stage two's tickets too, each behind its own block's stage-1 tiles.
        # kFuseCombine (opt-in, with kFuseStage2): that launch
        # (MegaMoEStage12Combine) also runs the combine's cross-rank handoff
        # and reduction (kReduceRoutes as MegaMoECombineKernel's).
        # kPipelinedDispatch (opt-in): the dispatch's producer blocks push one
        # row a wave, each row loaded ahead of the previous row's stores, and
        # its owner block loads routes and counts ahead of their use.
        # kFinishCombine (opt-in, with kFuseCombine): that combine starts as
        # vLLM's fused EP kernel's (CombineFinish): write-through returns, a
        # finish counter the rank's last CTA signals from, no grid barrier.
        assert kFuseStage2 or not kFuseCombine
        # kZeroFiller (opt-in, with kFuseCombine and kReduceRoutes): that
        # combine stores zeros into a padded replay's filler rows of ``out``
        # (TOKENSPEED_PETIT_COMBINE_ZERO_FILLER).
        assert kFuseCombine or not kFinishCombine
        assert kFuseCombine and kReduceRoutes or not kZeroFiller
        # kShareW2 (opt-in, with kFuseStage2 and an eight-wave stage-1 tile;
        # TOKENSPEED_PETIT_STAGE2_SHARE_W2): a fused stage-two ticket takes
        # two adjacent 32-row blocks of one expert by two W2 tiles and loads
        # each W2 K stage once for both blocks (RunStage2FusedPair).
        assert kFuseStage2 or not kShareW2
        # kWeightPolicy (opt-in, with kFuseStage2;
        # TOKENSPEED_PETIT_WEIGHT_POLICY): each stage-1 and fused stage-2
        # ticket picks its weight loads' cache policy from its expert's
        # block count: cached for an expert with several blocks of the
        # ticket's rows, non-temporal for a lone one (``Streamed``).
        assert kFuseStage2 or not kWeightPolicy
        # kCombineReducers (opt-in, with kFinishCombine;
        # TOKENSPEED_PETIT_COMBINE_REDUCERS): only CTAs 0..kCombineReducers-1
        # wait for every rank's finish signal and reduce; the others leave
        # the launch once their stage-two tickets are counted, so their CUs
        # take other queues' work (the auxiliary stream's shared expert)
        # during the wait for the slowest rank. 0 (the default): every CTA
        # waits and reduces.
        assert kFinishCombine or not kCombineReducers
        assert (
            0 <= kCombineReducers <= Config.kNumSMs and kCombineReducers % 8 == 0
        ), kCombineReducers
        self._key = (
            (Config.cache_key, kExternalInputs)
            + (("input_bf16",) if kInputBf16 else ())
            + (("fuse_stage2",) if kFuseStage2 else ())
            + (("fuse_combine", kReduceRoutes) if kFuseCombine else ())
            + (("pipelined_dispatch",) if kPipelinedDispatch else ())
            + (("finish_combine",) if kFinishCombine else ())
            + (("zero_filler",) if kZeroFiller else ())
            + (("share_w2",) if kShareW2 else ())
            + (("lists_ahead",) if kListsAhead else ())
            + (("weight_policy",) if kWeightPolicy else ())
            + (("combine_reducers", kCombineReducers) if kCombineReducers else ())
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
        self.Stage2Epilogue = MegaMoETwoStage2Epilogue(self.Stage2Tiles)
        self.ActivationQuantizer = MxFp4ActivationQuantizer(Config)
        self.Stage2Input = MxFp4Stage2Input(Config)
        self.Workspace, self.Scheduler = MegaMoEWorkspace(
            Config
        ), MegaMoETwoStageScheduler(Config)
        # kListsAhead (opt-in, with kPipelinedDispatch;
        # TOKENSPEED_PETIT_PUSH_LISTS_AHEAD): the producers push their lists
        # back to back (DirectPushTokenShuffle.PushListsAhead).
        self.TokenDispatch = (
            DirectPushTokenShuffle(
                Config, kExternalInputs, kInputBf16, kPipelinedDispatch, True
            )
            if kListsAhead
            else DirectPushTokenShuffle(
                Config, kExternalInputs, kInputBf16, kPipelinedDispatch
            )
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
        # MegaMoEComputeInterConfig (TOKENSPEED_PETIT_LOGICAL_INTER) computes
        # only its first kComputeInterDim columns: fewer stage-1 tiles a
        # block and stage-2 K steps, the same strides.
        kComputeInterDim = getattr(Config, "kComputeInterDim", self.kInterDim)
        self.kK256Tiles = kComputeInterDim // self.kGroupDim
        self.kStage1TileCount = kComputeInterDim // Config.kStage1GroupN
        self.kStage2GridBlocks, self.kWorkShards = self.kNumSMs * 5, 8
        # The fused combine's grid-sync slot (MegaMoECombineKernel takes 4).
        self.kFusedCombineGridSyncIndex = 3
        # The finish handoff's (kFinishCombine) count of the rank's finished
        # stage-two tickets: a grid-sync slot no kernel syncs on (=1's grid
        # barrier keeps slot 3, MegaMoECombineKernel's handoff slot 4).
        self.kFinishTicketSlot = 2
        self.kOverlapStage1WorkId = getattr(Config, "kOverlapStage1WorkId", False)
        # Stage 2 pairing an expert's adjacent 32-row blocks (opt-in): a pair
        # ticket stages both blocks' inputs, one block's after the other's.
        self.kStage2PairBlocks = getattr(Config, "kStage2PairBlocks", False)
        # Fused stage 2 in an eight-wave stage-1 launch: a ticket is one
        # 32-row block by two adjacent W2 tiles, one per four waves.
        self.kFuseStage2 = kFuseStage2
        self.kStage2Wide = kFuseStage2 and Config.kNumWarps == 8
        # W2 tiles a fused stage-two ticket runs (RunStage2Fused's pair, or one).
        self.kStage2TicketTiles = 2 if self.kStage2Wide else 1
        if kFuseStage2:
            assert Config.kNumWarps in (4, 8) and not self.kStage2PairBlocks
            assert isinstance(Config.Stage2Bias, NoopBiasLayout) or not self.kStage2Wide
            assert self.Scheduler.kLinear2Tiles % 2 == 0 or not self.kStage2Wide
        self.kFinishCombine = kFinishCombine
        self.kCombineReducers = kCombineReducers
        self.kZeroFiller = kZeroFiller
        self.kShareW2 = kShareW2
        assert self.kStage2Wide or not kShareW2
        if self.kStage2Wide:
            self.Stage2Epilogue = MegaMoETwoStage2WideEpilogue(
                self.Stage2Tiles, kFinishCombine
            )
        elif kFinishCombine:
            self.Stage2Epilogue = MegaMoETwoStage2Epilogue(self.Stage2Tiles, True)
        self.kFuseCombine = kFuseCombine
        if kFuseCombine:
            # The reducer's grid: the CTAs that reduce (kCombineReducers), or
            # all of the launch's.
            self.Reducer = SourceRouteReducer(
                Config, kCombineReducers or Config.kNumSMs, Config.kThreads, kReduceRoutes
            )
        self.kComputeWords = max(
            self.Stage1Op.kShmWords,
            self.ActivationQuantizer.kQuantizeShmWords,
            self.Stage2Epilogue.kShmWords,
            self.Stage2Input.kInputShmWords
            * (2 if self.kStage2PairBlocks or kShareW2 else 1),
        )
        self.kUnionWords = max(self.kComputeWords, self.TokenDispatch.kShmWords, 1)
        self.kWorkIdWord = 0 if self.kOverlapStage1WorkId else self.kUnionWords
        self.kShmWords = self.kUnionWords + (0 if self.kOverlapStage1WorkId else 1)
        assert Config.kGroupN == 256 and Config.kStage1GroupN in (128, 256)
        assert self.kInterDim % 512 == 0 and self.kK256Tiles >= 2
        assert self.kNumSMs % self.kWorkShards == 0
        assert kCombineReducers % self.kWorkShards == 0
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
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 8, tid)
        self.WaitForPayloadBlocks(workspace, work, tid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 9, tid)
        pool_base = work.pool_row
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
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 10, tid)
        quant_shm = shm.to(l.pointer_type(l.float32))
        self.ActivationQuantizer.StoreAccumulator(quant_shm, hidden, wid, wtid)
        l.barrier()
        # The separate stage-2 launch reads these rows after the kernel
        # boundary; a fused stage two reads them in this launch, possibly on
        # another XCD, whose L2 does not see this one's: store them through
        # to memory and publish them as the dispatch publishes payload rows.
        kStoreScope: l.constexpr = (
            BufferResource.kSC0Bit | BufferResource.kSC1Bit
            if self.kFuseStage2
            else BufferResource.kSC1Bit
        )
        kMaskScope: l.constexpr = (
            BufferResource.kAtomicScopeSystem
            if self.kFuseStage2
            else BufferResource.kAtomicScopeAgent
        )
        route_in_slice, col_lane = tid // 32, tid % 32
        # Skip slices containing no routed rows, as the original per-thread
        # predicate did. Keep the existing lane ownership and store masks.
        for route_slice in tl.range((work.work_m + 7) // 8, loop_unroll_factor=1):
            prevent_loop_unroll()
            route = route_slice * 8 + route_in_slice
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
        l.barrier()
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 11, tid)
            # Aux word: the last tile's expert (low half) and rows (high half).
            self.Workspace.TraceStore(
                workspace,
                dispatch_epoch,
                0,
                13,
                work.expert_idx.to(l.uint64) | (work.work_m.to(l.uint64) << 32),
                tid,
            )

    @device_method
    def TraceEpoch(self, workspace):
        """The call's epoch (stage 1's local EpochGate), for trace slots."""
        return BufferResource.LoadU32(
            workspace.control_,
            self.Workspace.DirectPushEpochGateOffset(workspace.rank_id_),
            0,
            BufferResource.kSC0Bit | BufferResource.kSC1Bit,
        )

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
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 2, tid
            )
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
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 3, tid
            )
        accum = self.Stage2Epilogue.Apply(accum, bias, route_weights)
        self.Stage2Epilogue.WriteShm(shm, accum, wid, wtid)
        l.barrier()
        self.Stage2Epilogue.WriteBack(context, shm, tile_col, wid, wtid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 4, tid
            )

    @device_method
    def RunStage2Pair(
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
        """RunStage2 for two adjacent 32-row blocks of one expert (33-64 rows).

        Each W2 K-stage is loaded once and multiplied into both blocks'
        accumulators; each block's accumulators see the same scaled MFMAs in
        the same order as its own RunStage2 ticket, and its epilogue is that
        ticket's, so every row's output is bit-identical to the 32-row path.
        """
        kBlockRows: l.constexpr = self.kRoutesPerBlock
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
        self.WaitL2Block(workspace, work.pool_block, tid)
        self.WaitL2Block(workspace, work.pool_block + 1, tid)
        row, vector = (
            tid // self.Stage2Input.kVectorsPerRow,
            tid % self.Stage2Input.kVectorsPerRow,
        )
        value_voffset = (pool_base + row) * (self.kInterDim // 2) + vector * 16
        value_voffset1 = value_voffset + kBlockRows * (self.kInterDim // 2)
        value_soffset = self.Workspace.L2TokenBufferOffset(0)
        scale_voffset = pool_base * self.Stage2Input.kScaleCols
        scale_voffset1 = scale_voffset + kBlockRows * self.Stage2Input.kScaleCols
        scale_soffset = self.Workspace.L2ScaleBufferOffset()
        tile_col = work.tile * self.Config.kGroupN
        context0 = Context(workspace, pool_base, l.minimum(work.work_m, kBlockRows))
        context1 = Context(workspace, pool_base + kBlockRows, work.work_m - kBlockRows)
        route_weights0 = self.Stage2Epilogue.LoadRouteWeights(context0, wtid)
        route_weights1 = self.Stage2Epilogue.LoadRouteWeights(context1, wtid)
        bias = self.Stage2Epilogue.PrefetchBias(tiles, tile_col, tid)
        shm1 = shm + kBlockShmWords
        for tile_k in l.static_range(self.kK256Tiles):
            stage: l.constexpr
            stage = tile_k & 1
            prefetched0 = self.Stage2Input.LoadTile(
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
            prefetched1 = self.Stage2Input.LoadTile(
                workspace.local_,
                value_voffset1,
                value_soffset,
                scale_voffset1,
                scale_soffset,
                tile_k,
                True,
                wtid,
                BufferResource.kSC1Bit,
            )
            self.Stage2Input.StoreLds(shm, prefetched0.value, stage, tid)
            self.Stage2Input.StoreLds(shm1, prefetched1.value, stage, tid)
            tiles = self.Stage2Tiles.LoadKStage(tiles, stage, tid, wid, wtid)
            l.barrier()
            input_regs0 = self.Stage2Input.ReadLds(shm, stage, prefetched0.scale, wtid)
            accum0 = self.Stage2Tiles.Matmul(tiles, accum0, input_regs0, stage, wtid)
            input_regs1 = self.Stage2Input.ReadLds(
                shm1, stage, prefetched1.scale, wtid
            )
            accum1 = self.Stage2Tiles.Matmul(tiles, accum1, input_regs1, stage, wtid)
        l.barrier()
        accum0 = self.Stage2Epilogue.Apply(accum0, bias, route_weights0)
        self.Stage2Epilogue.WriteShm(shm, accum0, wid, wtid)
        l.barrier()
        self.Stage2Epilogue.WriteBack(context0, shm, tile_col, wid, wtid)
        l.barrier()
        accum1 = self.Stage2Epilogue.Apply(accum1, bias, route_weights1)
        self.Stage2Epilogue.WriteShm(shm, accum1, wid, wtid)
        l.barrier()
        self.Stage2Epilogue.WriteBack(context1, shm, tile_col, wid, wtid)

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
        self.WaitL2Block(workspace, work.pool_block, tid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 2, tid
            )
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
            tiles = self.Stage2Tiles.LoadKStage(tiles, stage, tid, wid, wtid)
            l.barrier()
            input_regs = self.Stage2Input.ReadLds(shm, stage, scale, wtid)
            accum = self.Stage2Tiles.Matmul(tiles, accum, input_regs, stage, wtid)
        l.barrier()
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 3, tid
            )
        accum = self.Stage2Epilogue.Apply(accum, bias, route_weights)
        self.Stage2Epilogue.WriteShm(shm, accum, wid, wtid)
        l.barrier()
        self.Stage2Epilogue.WriteBack(context, shm, tile_col, wid, wtid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 4, tid
            )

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
        self.WaitL2Block(workspace, work.pool_block, tid)
        self.WaitL2Block(workspace, work.pool_block + 1, tid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 2, tid
            )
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
            tiles = self.Stage2Tiles.LoadKStage(tiles, stage, tid, wid, wtid)
            l.barrier()
            input_regs0 = self.Stage2Input.ReadLds(shm, stage, scale0, wtid)
            accum0 = self.Stage2Tiles.Matmul(tiles, accum0, input_regs0, stage, wtid)
            input_regs1 = self.Stage2Input.ReadLds(shm1, stage, scale1, wtid)
            accum1 = self.Stage2Tiles.Matmul(tiles, accum1, input_regs1, stage, wtid)
        l.barrier()
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 3, tid
            )
        accum0 = self.Stage2Epilogue.Apply(accum0, bias, route_weights0)
        self.Stage2Epilogue.WriteShm(shm, accum0, wid, wtid)
        l.barrier()
        self.Stage2Epilogue.WriteBack(context0, shm, tile_col, wid, wtid)
        l.barrier()
        accum1 = self.Stage2Epilogue.Apply(accum1, bias, route_weights1)
        self.Stage2Epilogue.WriteShm(shm, accum1, wid, wtid)
        l.barrier()
        self.Stage2Epilogue.WriteBack(context1, shm, tile_col, wid, wtid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(
                workspace, self.TraceEpoch(workspace), 1, 4, tid
            )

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

        Returns the number of tickets this CTA ran (CombineFinish counts
        them; the other combines ignore it), a kShareW2 pair ticket of two
        blocks counting as two.
        """
        l.barrier()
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
                if self.kFinishCombine:
                    if self.kShareW2:
                        # A pair ticket (33-64 rows) finishes two blocks by
                        # its tile pair: it counts two, so the CTAs' counts
                        # sum to Stage2Tickets' blocks by tile pairs.
                        done += (work.work_m > self.kStage2BlockRows).to(l.uint32) + 1
                    else:
                        done += 1
        return done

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
    ):
        valid = l.full((), True, l.int1)
        while valid:
            logical_id = self.NextDynamicWork(workspace, shm, sm_id, tid, 0)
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
                        tokens = self.Scheduler.ExpertTokens(
                            scheduler, work.expert_idx
                        )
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
        if self.kStage2PairBlocks:
            while valid:
                valid, work = self.Scheduler.GetStage2PairWork(
                    scheduler, wtid, stage2_id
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
                    if work.work_m > self.kRoutesPerBlock:
                        self.RunStage2Pair(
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
        else:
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
        if self.Workspace.kTrace:
            # Site 0 (entry) and site 14 (an immediate second stamp: the
            # per-stamp cost), stored once the epoch is known.
            trace_entry = TraceNow()
            trace_again = TraceNow()
        dispatch = self.TokenDispatch.Construct(
            num_tokens, workspace, shm, input_tokens, input_topk_ids, input_topk_weights
        )
        dispatch, dispatch_epoch = self.TokenDispatch.Run(
            dispatch, sm_id, tid, wid, wtid
        )
        if self.Workspace.kTrace:
            self.Workspace.TraceStore(workspace, dispatch_epoch, 0, 0, trace_entry, tid)
            self.Workspace.TraceStore(workspace, dispatch_epoch, 0, 14, trace_again, tid)
        self.TokenDispatch.WaitForLocalPlan(dispatch, dispatch_epoch, tid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 6, tid)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 7, tid)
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
        if self.Workspace.kTrace:
            l.barrier()
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 12, tid)

    @device_method
    def CombineFused(
        self, workspace, out, num_tokens, output_row_stride, sm_id, tid, wid, wtid
    ):
        """MegaMoECombineKernel.Run at the end of the fused launch, over all of
        its CTAs: every wave waits for its stage-2 returns to complete (the
        combine's own launch found them complete at the stage-2 kernel's
        end) and the grid sync's system release then writes back each CTA's
        L2, the CTAs join, each rank's epoch signal goes to every peer, every
        CTA waits for all peers' (the slowest rank's imbalance is waited out
        here, in the launch), and the reducer sums each token's returned
        routes."""
        if self.Workspace.kTrace:
            trace_entry = TraceNow()
        complete_scoped_vmem()
        l.barrier()
        dispatch_epoch = BufferResource.LoadU32(
            workspace.control_,
            self.Workspace.DirectPushEpochGateOffset(workspace.rank_id_),
            0,
            BufferResource.kSC0Bit | BufferResource.kSC1Bit,
        )
        if self.Workspace.kTrace:
            self.Workspace.TraceStore(workspace, dispatch_epoch, 2, 0, trace_entry, tid)
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 1, tid)
        tensor_grid_sync(
            self.Workspace,
            workspace,
            sm_id,
            self.kNumSMs,
            self.kFusedCombineGridSyncIndex,
            False,
            True,
        )
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 2, tid)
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
                if self.Workspace.kTrace:
                    self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 3, tid)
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
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 4, tid)
        self.Reducer.Run(
            workspace, out, num_tokens, output_row_stride, sm_id, wid, wtid
        )
        if self.Workspace.kTrace:
            l.barrier()
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 5, tid)

    @device_method
    def CombineFinish(
        self,
        workspace,
        scheduler,
        shm,
        out,
        num_tokens,
        output_row_stride,
        done,
        sm_id,
        tid,
        wid,
        wtid,
    ):
        """The fused combine as vLLM's fused EP MoE kernel ends its launch
        (amd-kernels ``fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``,
        ``kernel.py`` lines 1086-1097 and ``_retire_fin_for``): this CTA's
        stage-2 returns were write-through (sc0 sc1) stores, so it drains
        them (``s_waitcnt vmcnt(0)``, every wave) and adds the ``done``
        stage-two tickets it ran to the rank's finish count with one
        agent-scope atomic, without a release fence and without waiting for
        the rank's other CTAs. The CTA whose add completes the call's
        tickets (Scheduler.Stage2Tickets; every other ticket's returns are
        then complete) returns the count to zero and stores the call's epoch
        into every rank's finish signal; with no ticket at all, CTA 0 does.
        Every CTA waits for all ranks' signals and the reducer then sums
        each token's returned routes, as CombineFused's does.

        The finish counts tickets, not CTAs, as vLLM's counts GEMM2 blocks:
        a CTA that is not resident (its CU held by a kernel of another
        queue, such as a stream-K GEMM whose own workgroups spin on each
        other) is not waited for. Counting CTAs, the rank's finish needed
        all of the launch's CTAs resident at once, the launch's CTAs fill
        every CU, and the waits of the two kernels then held each other on
        that rank and the collective on every rank (r6-petit2).

        The call's epoch comes from this CTA's own dispatch entry count (the
        value its TokenDispatch.Run took the epoch from), not from the rank's
        epoch gate: the owner CTA stores the gate after the plan-ready word
        that releases the other CTAs, so a CTA with no tickets can reach
        this point before the gate's store is visible and read the previous
        call's epoch; were that CTA the rank's last, it would publish the
        previous epoch and its peers would wait for this one forever.

        With kCombineReducers (TOKENSPEED_PETIT_COMBINE_REDUCERS) a CTA at or
        above it leaves after its add (and, were it the rank's last, its
        epoch store): only the reducers wait and sum, over their own grid.
        No CTA waits for another CTA of its rank, so a CTA that left is never
        waited for; the launch still ends with its last reducer, so stream
        order keeps the next call (and the next call's returns into this
        rank's route rows) behind every read of this call's routes."""
        if self.Workspace.kTrace:
            trace_entry = TraceNow()
        complete_scoped_vmem()
        l.barrier()
        dispatch_epoch = BufferResource.LoadU32(
            workspace.control_,
            self.Workspace.DirectPushEntryCountOffset(workspace.rank_id_, sm_id),
            0,
            BufferResource.kSC0Bit | BufferResource.kSC1Bit,
        )
        if self.Workspace.kTrace:
            self.Workspace.TraceStore(workspace, dispatch_epoch, 2, 0, trace_entry, tid)
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 1, tid)
        count_offset = (
            self.Workspace.GridSyncBarrierOffset() + self.kFinishTicketSlot * 4
        )
        total = self.Scheduler.Stage2Tickets(scheduler, self.kStage2TicketTiles).to(l.uint32)
        done = (l.full((), 0, l.uint32) + done).to(l.uint32)
        leader = is_first_thread(tid)
        old = atomic_add(
            workspace.local_,
            count_offset,
            0,
            done,
            BufferResource.kAtomicScopeAgent,
            leader & (done > 0),
        ).to(l.uint32)
        # The add that reaches the call's tickets is the rank's last; with no
        # ticket in the call, CTA 0 signals.
        last = ((done > 0) & (old + done == total)) | (
            (total == 0) & (sm_id.to(l.uint32) == 0)
        )
        # The last add returns the count to zero for the next call, whose
        # adds run in the next launch.
        atomic_add(
            workspace.local_,
            count_offset,
            0,
            l.full((), 0, l.uint32) - total,
            BufferResource.kAtomicScopeAgent,
            leader & last & (total > 0),
        )
        last = last.to(l.uint32)
        lds_store_masked(
            self.WorkId(shm) + l.full(tid.shape, 0, l.uint32, tid.type.layout),
            last,
            leader,
        )
        l.barrier()
        is_last = lds_load(self.WorkId(shm)) != 0
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 2, tid)
        if self.kCombineReducers:
            # Every CTA's tickets are counted; the rank's last stores the
            # epoch (it may be a CTA that then leaves). Only the reducers
            # (CTAs 0..kCombineReducers-1, CTA 0 among them) wait for all
            # ranks and sum the routes; the launch ends with its last
            # reducer, as before with its last CTA. Stamp 2,2 is a leaving
            # CTA's last.
            if wave_id() == 0:
                if is_last:
                    store_words(
                        workspace.control_,
                        self.Workspace.XGpuEpochSignalOffset(tid, workspace.rank_id_),
                        0,
                        dispatch_epoch,
                        1,
                        BufferResource.kSC0Bit | BufferResource.kSC1Bit,
                        tid < self.Config.kNumRanks,
                    )
                    if self.Workspace.kTrace:
                        amdgcn_s_waitcnt(0, -1, 0)
                        self.Workspace.TraceStamp(
                            workspace, dispatch_epoch, 2, 3, tid
                        )
                wave_barrier()
            if sm_id < self.kCombineReducers:
                self.FinishWaitReduce(
                    workspace,
                    out,
                    num_tokens,
                    output_row_stride,
                    dispatch_epoch,
                    sm_id,
                    tid,
                    wid,
                    wtid,
                )
        else:
            if wave_id() == 0:
                if is_last:
                    store_words(
                        workspace.control_,
                        self.Workspace.XGpuEpochSignalOffset(tid, workspace.rank_id_),
                        0,
                        dispatch_epoch,
                        1,
                        BufferResource.kSC0Bit | BufferResource.kSC1Bit,
                        tid < self.Config.kNumRanks,
                    )
                    if self.Workspace.kTrace:
                        amdgcn_s_waitcnt(0, -1, 0)
                        self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 3, tid)
                wave_barrier()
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
            if self.Workspace.kTrace:
                self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 4, tid)
            self.Reducer.Run(
                workspace, out, num_tokens, output_row_stride, sm_id, wid, wtid
            )
            if self.Workspace.kTrace:
                l.barrier()
                self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 5, tid)

    @device_method
    def FinishWaitReduce(
        self,
        workspace,
        out,
        num_tokens,
        output_row_stride,
        dispatch_epoch,
        sm_id,
        tid,
        wid,
        wtid,
    ):
        """A reducer's part of CombineFinish with kCombineReducers: wait for
        every rank's finish signal, then sum this CTA's share of the tokens'
        routes over the reducers' grid."""
        if wave_id() == 0:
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
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 4, tid)
        self.Reducer.Run(
            workspace, out, num_tokens, output_row_stride, sm_id, wid, wtid
        )
        if self.Workspace.kTrace:
            l.barrier()
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 5, tid)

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
        out=None,
        output_row_stride=0,
        padded_tokens=0,
    ):
        """RunStage1Kernel, then stage two's tickets in the same launch
        (kFuseStage2): RunStage2Kernel's work, each ticket behind its own
        block's stage-1 tiles instead of behind the whole stage-1 launch;
        with kFuseCombine then the combine into ``out`` (CombineFused, or
        CombineFinish with kFinishCombine). With kZeroFiller the CTAs first
        store zeros into rows ``num_tokens`` (the rows dispatched) to
        ``padded_tokens`` of ``out``."""
        wid, wtid = tid // 64, tid % 64
        workspace = self.Workspace.Initialize(base, rank)
        if self.Workspace.kTrace:
            # Site 0 (entry) and site 14 (an immediate second stamp: the
            # per-stamp cost), stored once the epoch is known.
            trace_entry = TraceNow()
            trace_again = TraceNow()
        dispatch = self.TokenDispatch.Construct(
            num_tokens, workspace, shm, input_tokens, input_topk_ids, input_topk_weights
        )
        dispatch, dispatch_epoch = self.TokenDispatch.Run(
            dispatch, sm_id, tid, wid, wtid
        )
        if self.Workspace.kTrace:
            self.Workspace.TraceStore(workspace, dispatch_epoch, 0, 0, trace_entry, tid)
            self.Workspace.TraceStore(workspace, dispatch_epoch, 0, 14, trace_again, tid)
        self.TokenDispatch.WaitForLocalPlan(dispatch, dispatch_epoch, tid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 6, tid)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 7, tid)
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
        if self.Workspace.kTrace:
            l.barrier()
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 0, 12, tid)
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
        if self.Workspace.kTrace:
            l.barrier()
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 1, 5, tid)
        if self.kZeroFiller:
            if self.kCombineReducers:
                # The filler rows are partitioned over the reducers' grid.
                if sm_id < self.kCombineReducers:
                    self.Reducer.ZeroRows(
                        out,
                        num_tokens,
                        padded_tokens,
                        output_row_stride,
                        sm_id,
                        wid,
                        wtid,
                    )
            else:
                self.Reducer.ZeroRows(
                    out, num_tokens, padded_tokens, output_row_stride, sm_id, wid, wtid
                )
        if self.kFinishCombine:
            self.CombineFinish(
                workspace,
                scheduler,
                shm,
                out,
                num_tokens,
                output_row_stride,
                done,
                sm_id,
                tid,
                wid,
                wtid,
            )
        elif self.kFuseCombine:
            self.CombineFused(
                workspace, out, num_tokens, output_row_stride, sm_id, tid, wid, wtid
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
        if self.Workspace.kTrace:
            trace_entry = TraceNow()
            trace_epoch = self.TraceEpoch(workspace)
            self.Workspace.TraceStore(workspace, trace_epoch, 1, 0, trace_entry, tid)
        scheduler = self.Scheduler.Construct(workspace)
        scheduler = self.Scheduler.FetchRecvSumPerExpert(scheduler, wtid)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, trace_epoch, 1, 1, tid)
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
        if self.Workspace.kTrace:
            l.barrier()
            self.Workspace.TraceStamp(workspace, trace_epoch, 1, 5, tid)


class MegaMoECombineKernel(DeviceTemplate):
    kNumSMs, kNumWarps, kThreads, kOutputHandoffGridSyncIndex = 128, 8, 512, 4

    def __init__(self, Config, kReduceRoutes, kZeroFiller=False):
        # kZeroFiller (opt-in, TOKENSPEED_PETIT_COMBINE_ZERO_FILLER): the
        # launch also stores zeros into a padded replay's filler rows
        # (ZeroFiller, before Run's handoff), MegaMoECombine calling both.
        assert kReduceRoutes or not kZeroFiller
        self._key = (Config.cache_key, kReduceRoutes) + (
            ("zero_filler",) if kZeroFiller else ()
        )
        self.kZeroFiller = kZeroFiller
        self.Config, self.Workspace = Config, MegaMoEWorkspace(Config)
        self.Reducer = SourceRouteReducer(
            Config, self.kNumSMs, self.kThreads, kReduceRoutes
        )

    @device_method
    def ZeroFiller(self, out, num_tokens, padded_tokens, output_row_stride, sm_id, tid):
        """Store zeros into rows ``num_tokens`` (the rows stage one
        dispatched) to ``padded_tokens`` of ``out``: a padded graph replay's
        filler rows, which Run does not write. They need no peer, so the
        stores go out before Run's grid sync and handoff."""
        wid, wtid = tid // 64, tid % 64
        self.Reducer.ZeroRows(
            out, num_tokens, padded_tokens, output_row_stride, sm_id, wid, wtid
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
        if self.Workspace.kTrace:
            trace_entry = TraceNow()
        dispatch_epoch = BufferResource.LoadU32(
            workspace.control_,
            self.Workspace.DirectPushEpochGateOffset(workspace.rank_id_),
            0,
            BufferResource.kSC0Bit | BufferResource.kSC1Bit,
        )
        if self.Workspace.kTrace:
            self.Workspace.TraceStore(workspace, dispatch_epoch, 2, 0, trace_entry, tid)
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 1, tid)
        tensor_grid_sync(
            self.Workspace,
            workspace,
            sm_id,
            self.kNumSMs,
            self.kOutputHandoffGridSyncIndex,
            False,
            True,
        )
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 2, tid)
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
                if self.Workspace.kTrace:
                    self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 3, tid)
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
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 4, tid)
        self.Reducer.Run(
            workspace, out, num_tokens, output_row_stride, sm_id, wid, wtid
        )
        if self.Workspace.kTrace:
            l.barrier()
            self.Workspace.TraceStamp(workspace, dispatch_epoch, 2, 5, tid)


@g.jit
def _live_rows(num_tokens, live_rows):
    """Rows to route: num_tokens * live // padded of the int32 pair at live_rows.

    A padded graph replay writes its (live, padded) counts there, so its
    filler rows reach no expert; (1, 1) routes every row.
    """
    pair = MakeBufferResource(live_rows, 8)
    live = BufferResource.LoadU32(pair, 0, 0, 0).to(l.uint32)
    padded = BufferResource.LoadU32(pair, 4, 0, 0).to(l.uint32)
    rows = (l.full((), 0, l.uint32) + num_tokens).to(l.uint32)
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
def _stage12_combine(
    Kernel: l.constexpr,
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    out,
    output_row_stride,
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
        out,
        output_row_stride,
    )


@g.jit
def _stage12_combine_zero(
    Kernel: l.constexpr,
    w13,
    scales_w13,
    num_tokens,
    padded_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    out,
    output_row_stride,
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
        out,
        output_row_stride,
        padded_tokens,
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


@g.jit
def _combine_zero(
    Kernel: l.constexpr,
    out,
    num_tokens,
    padded_tokens,
    output_row_stride,
    base,
    rank,
    sm_id,
    tid,
):
    Kernel.ZeroFiller(out, num_tokens, padded_tokens, output_row_stride, sm_id, tid)
    Kernel.Run(out, num_tokens, output_row_stride, base, rank, sm_id, tid)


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
    Kernel.kNumSMs CTAs on every rank, then MegaMoECombine as after stage two.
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
def MegaMoEStage12Combine(
    w13,
    scales_w13,
    num_tokens,
    w13_bias,
    w2,
    scales_w2,
    w2_bias,
    out,
    output_row_stride,
    base,
    rank,
    input_tokens,
    input_topk_ids,
    input_topk_weights,
    live_rows,
    Kernel: l.constexpr,
):
    """MegaMoEStage12 with MegaMoECombine in the same launch (opt-in, Kernel
    built with kFuseStage2 and kFuseCombine): one launch a layer. ``out`` and
    ``output_row_stride`` are MegaMoECombine's; only the first
    num_tokens * live // padded rows are written (with Kernel.kZeroFiller the
    rest are zeroed). Launch Kernel.kNumSMs CTAs on every rank, including
    ranks with no tokens; no combine follows.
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
    if Kernel.kZeroFiller:
        _stage12_combine_zero(
            Kernel,
            w13,
            scales_w13,
            _live_rows(num_tokens, live_rows),
            num_tokens,
            w13_bias,
            w2,
            scales_w2,
            w2_bias,
            out,
            output_row_stride,
            base,
            rank,
            input_tokens,
            input_topk_ids,
            input_topk_weights,
            shm,
            l.program_id(0).to(l.uint32),
            tid,
        )
    else:
        _stage12_combine(
            Kernel,
            w13,
            scales_w13,
            _live_rows(num_tokens, live_rows),
            w13_bias,
            w2,
            scales_w2,
            w2_bias,
            out,
            output_row_stride,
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
    (live, padded) the int32 pair at live_rows) are written; with
    Kernel.kZeroFiller the others (a padded replay's filler rows) are zeroed.

    Launch Kernel.kNumSMs CTAs after stage two on the same stream and workspace.
    All ranks join the completion handshake, including ranks with no tokens.
    Writes out in place with output_row_stride measured in BF16 elements.
    Empty ranks write no output. There is no returned value.
    """
    tid = l.arange(
        0, Kernel.kThreads, layout=l.BlockedLayout([1], [64], [Kernel.kNumWarps], [0])
    ).to(l.uint32)
    if Kernel.kZeroFiller:
        _combine_zero(
            Kernel,
            out,
            _live_rows(num_tokens, live_rows),
            num_tokens,
            output_row_stride,
            base,
            rank,
            l.program_id(0).to(l.uint32),
            tid,
        )
    else:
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


class MegaMoETracePingKernel(DeviceTemplate):
    """Clock alignment for TOKENSPEED_PETIT_TRACE: rank 0 and each peer r
    exchange kTracePingIters store/poll round trips with the protocol's
    system-scope stores and SC0|SC1 polls (one wave, one CTA per rank)."""

    def __init__(self, Config):
        self._key = Config.cache_key
        self.Config, self.Workspace = Config, MegaMoEWorkspace(Config)
        self.kNumRanks = Config.kNumRanks
        assert self.Workspace.kTrace

    @device_method
    def Run(self, base, rank, phase, seq_base, tid):
        workspace = self.Workspace.Initialize(base, rank)
        me = workspace.rank_id_
        kSystem: l.constexpr = BufferResource.kSC0Bit | BufferResource.kSC1Bit
        for peer in range(1, self.kNumRanks):
            for it in range(self.Workspace.kTracePingIters):
                seq = (seq_base + it + 1).to(l.uint32)
                if me == 0:
                    sent = TraceNow()
                    store_words(
                        workspace.control_,
                        self.Workspace.TracePingWordOffset(peer, 0, peer) + tid * 0,
                        0,
                        seq,
                        1,
                        kSystem,
                        tid == 0,
                    )
                    wait_xgpu_signal_relaxed(
                        workspace.control_,
                        self.Workspace.TracePingWordOffset(0, 1, peer),
                        seq.to(l.int32),
                    )
                    seen = TraceNow()
                    self.StorePair(workspace, phase, peer, it, sent, seen, tid)
                elif me == peer:
                    wait_xgpu_signal_relaxed(
                        workspace.control_,
                        self.Workspace.TracePingWordOffset(peer, 0, peer),
                        seq.to(l.int32),
                    )
                    seen = TraceNow()
                    store_words(
                        workspace.control_,
                        self.Workspace.TracePingWordOffset(0, 1, peer) + tid * 0,
                        0,
                        seq,
                        1,
                        kSystem,
                        tid == 0,
                    )
                    sent = TraceNow()
                    self.StorePair(workspace, phase, peer, it, seen, sent, tid)
        amdgcn_s_waitcnt(0, -1, 0)

    @device_method
    def StorePair(self, workspace, phase, peer, it, first_stamp, second_stamp, tid):
        first_stamp = first_stamp.to(l.uint64)
        second_stamp = second_stamp.to(l.uint64)
        # Unsigned: the trace region lies past 2^31 bytes into the local area
        # at large capacities.
        offset = (
            self.Workspace.TracePingStampOffset(
                (l.full((), 0, l.uint32) + phase).to(l.uint32),
                (l.full((), 0, l.uint32) + peer).to(l.uint32),
                (l.full((), 0, l.uint32) + it).to(l.uint32),
                0,
            )
            + tid * 0
        )
        words = (
            first_stamp.to(l.uint32),
            (first_stamp >> 32).to(l.uint32),
            second_stamp.to(l.uint32),
            (second_stamp >> 32).to(l.uint32),
        )
        for word in l.static_range(4):
            store_words(
                workspace.local_,
                offset + word * 4,
                0,
                words[word],
                1,
                BufferResource.kNone,
                tid == 0,
            )


@g.jit
def MegaMoETracePing(base, rank, phase, seq_base, Kernel: l.constexpr):
    """TOKENSPEED_PETIT_TRACE clock alignment; one CTA of one wave per rank,
    launched on every rank (MegaMoETracePingRun)."""
    tid = l.arange(0, 64, layout=l.BlockedLayout([1], [64], [1], [0])).to(l.uint32)
    Kernel.Run(base, rank, phase, seq_base, tid)
