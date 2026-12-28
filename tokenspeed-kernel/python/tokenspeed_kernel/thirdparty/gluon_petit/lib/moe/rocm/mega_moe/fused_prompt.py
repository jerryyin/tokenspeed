# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted for Gluon and Petit's peer heap by TokenSpeed. See THIRDPARTYNOTICES.
"""Experiment: large-prompt dispatch, both projections and combine in one grid.

Based on aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py
(SHA-256 9bc95e8b2389f9ea9e5cc81dfdf16d084c58cb02b98a7d16d00a152a9338aeb2).
Roles go to running workgroups. The last histogram worker plans, every
worker can send, and the first worker past dispatch drains all W13 shards
before taking W2. Close on completed W2 work, never grid occupancy.
"""

from lib.gemm.rocm.cdna4_ops import scaled_mfma_tile
from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _native_call,
    amdgcn_s_waitcnt_barrier,
    lds_load,
    lds_load_masked,
    lds_store,
    lds_store_masked,
)
from lib.moe.rocm.comm.barrier import (
    agent_fence_acquire,
    agent_fence_release,
    complete_scoped_vmem,
    system_fence_acquire,
    system_fence_release,
    wait_tensor_signal,
    wait_xgpu_signal_relaxed,
)
from lib.moe.rocm.fused_moe import ClearMat
from lib.moe.rocm.mega_moe.mega_moe_two_stage_kernel import (
    MegaMoETwoStageCommComputeKernel,
)
from lib.moe.rocm.mega_moe.prompt_combine import SourceRouteReducerUnrolled
from lib.moe.rocm.mega_moe.scheduler import Work
from lib.moe.rocm.mega_moe_config_selector import (
    MegaMoEStage1M64W8Config,
    MegaMoEStage1M128W8Config,
)
from lib.moe.rocm.memory_ops import _load_vector4
from lib.moe.rocm.ops.mega_moe.route_output import (
    Context,
    MegaMoETwoStage2RouteI8Epilogue,
)
from lib.tal.device import device_method
from lib.tal.host_device import host_device
from lib.tal.tensor_ops import (
    atomic_add,
    atomic_or,
    first,
    group_gather,
    load_words,
    prevent_loop_unroll,
    store_words,
    wave_id,
    wave_inclusive_sum,
)
from tokenspeed_kernel._triton import gl as l
from tokenspeed_kernel._triton import tl


class FusedPrompt(MegaMoETwoStageCommComputeKernel):
    # Upper half of the local grid-sync line. Entry is monotonic, Init tags
    # the cleared counters by fused launch number, independent of decode.
    kEntry, kInit, kHist, kHistDone, kPush, kTiles, kReturned = range(64, 92, 4)
    kArrivalBits = 9
    kRoutesPerLane = 4
    kSenders = 96
    kSystem = BufferResource.kSC0Bit | BufferResource.kSC1Bit

    def __init__(self, base, external, reduce_routes):
        # One 32-column stripe per wave in both projections. Reuse the
        # M64 tile's weight addressing and quantize each half separately.
        config = MegaMoEStage1M64W8Config(base)
        self.PromptInput = MegaMoEStage1M128W8Config(base).Input
        super().__init__(
            config,
            external,
            kFuseStage2=True,
            kPipelinedDispatch=True,
            kRouteI8=True,
            kRouteI8Capable=True,
        )
        self._key += (reduce_routes,)
        self.TokenDispatch._key += ("prompt_buckets",)
        self.TokenDispatch.kPeerCoherent = self.kSystem
        self.Stage2Epilogue = MegaMoETwoStage2RouteI8Epilogue(
            self.Stage2Tiles, kBatchedMetadata=True
        )
        self.Stage2Epilogue._key += ("prompt_n32",)
        self.Stage2Epilogue.kNumWarps = self.kNumWarps
        self.Stage2Epilogue.kAccumFragments = 4
        self.Stage2Epilogue.kRouteStoreAux = self.kSystem
        # Keep the ordinary prompt combine's wave count. Earlier arrivals
        # release their CUs to the shared expert on the other stream.
        self.kReducers = self.kNumSMs // 2
        self.Reducer = SourceRouteReducerUnrolled(
            config, self.kReducers, self.kThreads, reduce_routes, kRouteI8=True
        )
        self.kRanks = config.kNumRanks
        self.kSlots = config.kNumExperts // self.kRanks
        self.kColumns = self.Scheduler.kLinear2Tiles
        self.kGroup = 16
        self.kChunk = 32
        self.kBatchRoutes = self.kRoutesPerLane * self.kThreads
        W = self.Workspace
        assert self.kWorkShards == 8 and W.kDirectWorkShards == self.kWorkShards
        assert self.kSlots <= 64 and self.kRanks == self.kNumWarps == 8
        assert self.kNumSMs == 256 and self.kThreads == 512
        assert self.kStage1TileCount == 10 and self.kColumns == 20
        assert self.PromptInput.kGroupM == 128 and self.kGroupDim == 256
        assert self.kSenders % self.kRanks == 0
        assert self.kK256Tiles % 2 == 0
        assert (
            W.kMaxGridSyncSlots * 4 <= self.kEntry
            and self.kReturned + 4 <= W.kCacheLineBytes
        )
        # One packed (block, slot, length) per M128 tile fits even if
        # rounding each slot separately. Every route can target this rank.
        assert W.kMaxPoolBlocks <= 1 << 16
        assert 4 * W.kMaxPoolBlocks <= W.kRouteOutputReadyBytes
        assert self.kNumSMs < 1 << self.kArrivalBits
        assert W.kMaxPoolBlocks * self.kColumns < 1 << (32 - self.kArrivalBits)
        assert W.kL2TokenBufferBytes < 1 << 31 and W.kL2ScaleBufferBytes < 1 << 31
        assert self.kWorkIdWord >= 2 * self.PromptInput.kShmStageWords
        assert self.kWorkIdWord >= 2 * 4096 + 128 * W.kL2ScaleCols // 4
        assert W.L2TokenBufferOffset(0) < 1 << 31
        assert W.kNumExperts <= self.kThreads

    @device_method
    def Descriptors(self, ws):
        return self.Workspace.RankSlotResource(
            ws,
            ws.rank_id_,
            self.Workspace.kRouteOutputReadySlotOffset,
            self.Workspace.kRouteOutputReadyBytes,
        )

    @device_method
    def Enter(self, ws, shm, block, tid):
        # Keep every block's ordinary dispatch epoch in step across mixed
        # rounds. The separate entry ticket assigns roles in arrival order.
        epoch = atomic_add(
            ws.control_,
            self.Workspace.DirectPushEntryCountOffset(ws.rank_id_, block),
            0,
            1,
            BufferResource.kAtomicScopeAgent,
            tid == 0,
        )
        lds_store_masked(shm + tid, epoch, tid == 0)
        l.barrier()
        epoch = lds_load(shm).to(l.uint32) + 1
        ticket = self.ReadyIncrement(ws, shm, tid, self.kEntry, 1)
        generation = ticket // self.kNumSMs + 1
        if ticket % self.kNumSMs == 0:
            store_words(
                ws.local_,
                self.Workspace.SendCounterOffset(tid),
                (epoch & 1) * 4,
                0,
                1,
                self.kSystem,
                tid < self.Workspace.kNumExperts,
            )
            store_words(
                ws.local_,
                self.kHist + tid * 4,
                0,
                0,
                1,
                self.kSystem,
                tid <= (self.kReturned - self.kHist) // 4,
            )
            store_words(
                ws.local_,
                self.Workspace.DirectPushWorkHeadOffset(tid),
                0,
                0,
                1,
                self.kSystem,
                tid < 2 * self.kWorkShards,
            )
            system_fence_release()
            l.barrier()
            store_words(ws.local_, self.kInit, 0, generation, 1, self.kSystem, tid == 0)
        wait_xgpu_signal_relaxed(ws.local_, self.kInit, generation.to(l.int32))
        system_fence_acquire()
        l.barrier()
        return epoch

    @device_method
    def Histogram(self, state, tid, parity, start):
        # Reserve a contiguous range per expert and batch, then fill its
        # bucket with original route IDs. No second pass over the input IDs.
        counts = state.shm_.expert_count
        self.TokenDispatch.Common.ClearExpertCounts(counts, tid)
        entries = ()
        for i in l.static_range(self.kRoutesPerLane):
            route = start + i * self.kThreads + tid
            active = route < state.num_tokens_ * self.Workspace.kTopK
            expert = self.TokenDispatch.LoadInputExpert(
                state, l.where(active, route, 0)
            ).to(l.uint32)
            valid = active & (expert < self.Workspace.kNumExperts)
            expert = l.where(valid, expert, 0)
            ordinal = _native_call(
                "when:memory.atomic.add.i32",
                "i32",
                ("p3", "i32", "i1"),
                (counts + expert, 1, valid),
                False,
            )
            entries += ((route, expert, ordinal, valid),)
        l.barrier()
        active = tid < self.Workspace.kNumExperts
        count = lds_load_masked(counts + tid, active)
        offset = atomic_add(
            state.workspace_.local_,
            self.Workspace.SendCounterOffset(tid),
            parity * 4,
            count,
            BufferResource.kAtomicScopeSystem,
            active & (count != 0),
        )
        lds_store_masked(counts + tid, offset, active)
        l.barrier()
        for i in l.static_range(self.kRoutesPerLane):
            route, expert, ordinal, valid = entries[i]
            base = lds_load_masked(counts + expert, valid)
            self.TokenDispatch.StoreRouteIndex(
                state, route, expert, base + ordinal, valid
            )
        system_fence_release()
        l.barrier()

    @device_method
    def Plan(self, state, tid, epoch, parity, expected):
        ws = state.workspace_
        self.TokenDispatch.AdmitLaunch(state, tid, epoch)
        system_fence_acquire()
        # One wave per peer. The reverse exchange below sends the base
        # after all lower source ranks, in the same 32-row pool as decode.
        peer = wave_id()
        slot = tid % 64
        valid = slot < self.kSlots
        count = load_words(
            ws.local_,
            self.Workspace.SendCounterOffset(peer * self.kSlots + slot),
            parity * 4,
            1,
            self.kSystem,
            valid,
        )
        store_words(
            self.Workspace.RecvCounters(ws, peer),
            self.Workspace.RecvCounterOffset(ws.rank_id_, slot),
            parity * 4,
            count,
            1,
            self.kSystem,
            valid,
        )
        system_fence_release()
        l.barrier()
        store_words(
            ws.control_,
            self.Workspace.DirectPushCountDoneOffset(tid, parity, ws.rank_id_),
            0,
            expected,
            1,
            self.kSystem,
            tid < self.kRanks,
        )
        lane = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        if peer == 0:
            wait_tensor_signal(
                ws.control_,
                self.Workspace.DirectPushCountDoneOffset(ws.rank_id_, parity, lane),
                expected,
                lane < self.kRanks,
                False,
            )
        l.barrier()
        system_fence_acquire()
        recv = self.Workspace.RecvCounters(ws, ws.rank_id_)
        counts = ()
        for src in l.static_range(self.kRanks):
            counts += (
                load_words(
                    recv,
                    self.Workspace.RecvCounterOffset(src, lane),
                    parity * 4,
                    1,
                    self.kSystem,
                    lane < self.kSlots,
                ),
            )
        total = l.full(lane.shape, 0, l.uint32, lane.type.layout)
        preceding = total
        for src in l.static_range(self.kRanks):
            total += counts[src]
            preceding += l.where(src < peer, counts[src], 0)
        total = l.where(lane < self.kSlots, total, 0)
        blocks = (total + 31) // 32
        tiles = (total + 127) // 128
        block_ends = wave_inclusive_sum(blocks)
        tile_ends = wave_inclusive_sum(tiles)
        nblocks = first(group_gather(block_ends, 63, 64))
        ntiles = first(group_gather(tile_ends, 63, 64))
        first_block = block_ends - blocks
        store_words(
            ws.control_,
            self.Workspace.DirectPushPlanBaseOffset(peer, ws.rank_id_, lane),
            parity * 4,
            first_block * 32 + preceding,
            1,
            self.kSystem,
            lane < self.kSlots,
        )
        # Spread long experts over all waves, short ones across lanes.
        desc = self.Descriptors(ws)
        longest = l.max(tiles, 0)
        for i in range(peer, longest, self.kNumWarps):
            rows = l.minimum(128, total - i * 128)
            packed = self.Scheduler.ReadyBlock(lane, first_block + i * 4, rows)
            store_words(
                desc, (tile_ends - tiles + i) * 4, 0, packed, 1, self.kSystem, i < tiles
            )
        masks = self.Workspace.L1PayloadArrivalMasks(ws, ws.rank_id_)
        for base in range(0, nblocks, self.kThreads):
            block = base + tid
            store_words(masks, block * 4, 0, 0, 1, self.kSystem, block < nblocks)
            store_words(
                ws.local_,
                self.Workspace.L2ArrivalMaskOffset(block),
                0,
                0,
                1,
                self.kSystem,
                block < nblocks,
            )
        store_words(ws.local_, self.kTiles, 0, ntiles, 1, self.kSystem, tid == 0)
        system_fence_release()
        l.barrier()
        store_words(
            ws.control_,
            self.Workspace.DirectPushPlanReadyOffset(tid, parity, ws.rank_id_),
            0,
            expected,
            1,
            self.kSystem,
            tid < self.kRanks,
        )
        store_words(
            ws.control_,
            self.Workspace.DirectPushEpochGateOffset(ws.rank_id_),
            0,
            epoch,
            1,
            self.kSystem,
            tid == 0,
        )
        l.barrier()

    @device_method
    def Dispatch(self, state, shm, epoch, tid, wid, wtid):
        ws = state.workspace_
        parity, expected = epoch & 1, self.TokenDispatch.Expected(epoch)
        batches = l.maximum(
            1,
            (state.num_tokens_ * self.Workspace.kTopK + self.kBatchRoutes - 1)
            // self.kBatchRoutes,
        )
        batch = self.ReadyIncrement(ws, shm, tid, self.kHist, 1)
        while batch < batches:
            self.Histogram(state, tid, parity, batch * self.kBatchRoutes)
            done = self.ReadyIncrement(ws, shm, tid, self.kHistDone, 1)
            if done + 1 == batches:
                self.Plan(state, tid, epoch, parity, expected)
            batch = self.ReadyIncrement(ws, shm, tid, self.kHist, 1)
        self.TokenDispatch.WaitForOwnerAdmission(state, epoch, tid)
        system_fence_acquire()
        slot = self.ReadyIncrement(ws, shm, tid, self.kPush, 1)
        while slot < self.kSenders:
            self.TokenDispatch.PushPayload(
                state, slot, tid, wid, wtid, parity, expected, self.kSenders, 128
            )
            l.barrier()
            slot = self.ReadyIncrement(ws, shm, tid, self.kPush, 1)
        return slot - self.kSenders

    @host_device
    def UpTicket(self, shard, claim, tiles):
        # Each shard owns a column of eight adjacent M tiles. For the
        # remaining columns each shard takes one row of that group.
        columns: l.constexpr = self.kStage1TileCount
        linear = claim * self.kWorkShards + shard
        if linear >= tiles // 8 * 8 * columns:
            return linear
        rem = claim % columns
        group = claim // columns * 8
        if rem < 8:
            return (group + rem) * columns + shard
        return (group + shard) * columns + rem

    @host_device
    def DownIndex(self, shard, claim):
        return (
            claim // self.kChunk * self.kWorkShards + shard
        ) * self.kChunk + claim % self.kChunk

    @host_device
    def DownTicket(self, index, tiles):
        # Iterate columns over 16 M tiles, then move on. Keep the last
        # partial group in row order so the last shard ends at the bound.
        group_size: l.constexpr = self.kGroup * self.kColumns
        if index >= tiles // self.kGroup * group_size:
            return index
        within = index % group_size
        return (
            index
            - within
            + within % self.kGroup * self.kColumns
            + within // self.kGroup
        )

    @device_method
    def WorkAt(self, ws, ticket, columns: l.constexpr):
        index = ticket // columns
        packed = BufferResource.LoadU32(
            self.Descriptors(ws), index * 4, 0, BufferResource.kSC1Bit
        )
        block = self.Scheduler.ReadyPoolBlock(packed)
        return Work(
            l.full((), 0, l.uint32),
            self.Scheduler.ReadyExpert(packed),
            block,
            block * 32,
            self.Scheduler.ReadyRows(packed),
            ticket % columns,
        )

    @device_method
    def Up(self, ws, shm, w13, scales, work, tid):
        self.WaitForPayloadBlocks(ws, work, tid)
        system_fence_acquire()
        wid, wtid = tid // 64, tid % 64
        rows = self.Workspace.L1TokenRows(ws, ws.rank_id_, work.pool_row, work.work_m)
        inp = self.PromptInput.Initialize(rows, work.work_m)
        self.PromptInput.PrepareScales(inp, shm, wid, wtid, 2)
        weights = self.W13Weights.Initialize(
            w13, scales, work.expert_idx, work.tile, self.Config.kDim, self.kInterDim
        )
        weight = weights.w1_
        gate = (ClearMat(tid, 4),) * 4
        up = gate
        self.LoadA(rows, shm, 0, work.work_m, 0, self.PromptInput.kRowStride, 0, tid)
        for k in tl.range(self.Config.kDim // 256, loop_unroll_factor=1):
            prevent_loop_unroll()
            stage = shm + (k % 2) * self.PromptInput.kShmStageWords
            amdgcn_s_waitcnt_barrier(0)
            state = self.Stage1Tiles.LoadInitial(
                self.Stage1Tiles.Construct(inp, weight, ()), tid, wid, wtid
            )
            weight = state.w1
            if k + 1 < self.Config.kDim // 256:
                other = shm + (1 - k % 2) * self.PromptInput.kShmStageWords
                self.LoadA(
                    rows,
                    other,
                    0,
                    work.work_m,
                    k + 1,
                    self.PromptInput.kRowStride,
                    0,
                    tid,
                )
            for m in l.static_range(4):
                scale = lds_load(
                    stage + self.PromptInput.kShmActWords + (k // 2 * 4 + m) * 64 + wtid
                )
                a = self.ReadA(stage + m * 1024, wtid)
                g = self.Dot(gate[m], state.w1_tile, a, scale)
                u = self.Dot(up[m], state.w3_tile, a, scale)
                gate = gate[:m] + (g,) + gate[m + 1 :]
                up = up[:m] + (u,) + up[m + 1 :]
        # Reuse the two A buffers for one 64 x 256 activation at a time.
        quant = shm.to(l.pointer_type(l.float32))
        for half in l.static_range(2):
            hidden = ()
            for n in l.static_range(2):
                for m in l.static_range(2):
                    for r in l.static_range(2):
                        idx: l.constexpr
                        idx = n * 2 + r
                        hidden += (
                            self.Config.ActivationOp.Apply(
                                gate[half * 2 + m][idx], up[half * 2 + m][idx]
                            ),
                        )
            l.barrier()
            self.ActivationQuantizer.StoreAccumulator(quant, hidden, wid, wtid)
            l.barrier()
            for row in range(0, 64, 8):
                local = row + wid
                pool = work.pool_row + half * 64 + local
                value = self.ActivationQuantizer.Quantize(quant, local, wtid)
                self.ActivationQuantizer.Store(
                    ws.local_,
                    self.Workspace.L2TokenBufferOffset(0),
                    self.Workspace.L2ScaleBufferOffset(),
                    pool,
                    pool,
                    work.tile,
                    wtid,
                    self.kInterDim,
                    self.Workspace.kL2ScaleCols,
                    value,
                    BufferResource.kSC1Bit,
                    half * 64 + local < work.work_m,
                )
        agent_fence_release()
        l.barrier()
        atomic_or(
            ws.local_,
            self.Workspace.L2ArrivalMaskOffset(work.pool_block),
            0,
            1 << work.tile,
            BufferResource.kAtomicScopeAgent,
            tid == 0,
        )
        l.barrier()

    @device_method
    def Project(self, ws, shm, w13, scales, tiles, worker, block, home, tid):
        # Worker zero never leaves early. Even alone it can drain every
        # shard. W13 only waits for already assigned senders.
        early = (worker != 0) & ((block // 8) % 2 == 0)
        total = tiles * self.kStage1TileCount
        distance = l.full((), 0, l.uint32)
        while distance < self.kWorkShards:
            shard = (home + distance) % self.kWorkShards
            head = self.Workspace.DirectPushWorkHeadOffset(shard)
            claim = self.ReadyIncrement(ws, shm, tid, head, 1)
            while claim * self.kWorkShards + shard < total:
                ticket = self.UpTicket(shard, claim, tiles)
                work = self.WorkAt(ws, ticket, self.kStage1TileCount)
                self.Up(ws, shm, w13, scales, work, tid)
                if early and (claim + 1) * self.kWorkShards * 16 >= total * 7:
                    distance = l.full((), self.kWorkShards, l.uint32)
                    claim = total.to(l.uint32)
                else:
                    claim = self.ReadyIncrement(ws, shm, tid, head, 1)
            distance += 1

    @device_method
    def LoadA(
        self,
        resource,
        stage,
        first_row,
        rows,
        k,
        stride: l.constexpr,
        base: l.constexpr,
        tid,
    ):
        # Two 16-byte copies per lane. XOR within the eight vectors of
        # each row so the MFMA's column reads spread over LDS banks.
        for i in l.static_range(2):
            row = tid // 8 + i * 64
            vec = (tid % 8) ^ (row % 8)
            offset = (first_row + row) * stride + k * 128 + vec * 16
            BufferResource.LoadLds(
                resource,
                stage + i * 2048 + wave_id() * 256,
                l.where(row < rows, offset, 0xFFFFFFFF),
                base,
                BufferResource.kSC1Bit,
                16,
                0,
            )

    @device_method
    def ReadA(self, stage, wtid):
        values = ()
        for m in l.static_range(2):
            row = wtid % 16 + m * 16
            for half in l.static_range(2):
                vec = (wtid // 16 + half * 4) ^ (row % 8)
                values += (_load_vector4(stage + (row * 8 + vec) * 4),)
        return values

    @device_method
    def Dot(self, acc, weight, a, scale):
        return scaled_mfma_tile(acc, weight.value, a, (scale,), weight.scale, 2, 2)

    @device_method
    def Down(self, ws, shm, w2, scales, work, tid):
        self.WaitL2Block(ws, work.pool_block, tid)
        agent_fence_acquire()
        # Recompute the W2 lane offsets here instead of spilling them
        # across W13. The tied operand emits no instruction.
        wid = tid // 64
        wtid = l.inline_asm_elementwise(
            "", "=v,0", [tid % 64], l.uint32, is_pure=False, pack=1
        )
        weight = self.W2Weights.Initialize(
            w2, scales, work.expert_idx, work.tile, 0
        ).w2_
        accum = (ClearMat(tid, 4),) * 4
        # Each wave prepares one 32-row scale group for half the K steps.
        # Redirect unused groups into the first (allocated) block.
        start = wave_id() % 4 * 32
        base = work.pool_row + l.where(work.work_m > start, start, 0)
        scale_lds = shm + 8192
        b = self.Stage1Tiles.TileOps.Load(weight, tid, wid, wtid)
        self.LoadA(
            ws.local_,
            shm,
            work.pool_row,
            work.work_m,
            0,
            self.kInterDim // 2,
            self.Workspace.L2TokenBufferOffset(0),
            tid,
        )
        for i in l.static_range(self.kK256Tiles // 2):
            step = i * 2 + wave_id() // 4
            scale = self.Stage2Input.LoadScaleWord(
                ws.local_,
                base * self.Stage2Input.kScaleCols,
                self.Workspace.L2ScaleBufferOffset(),
                step,
                wtid,
                BufferResource.kSC1Bit,
            )
            lds_store(scale_lds + i * self.kThreads + tid, scale)
        for k in tl.range(self.kK256Tiles, loop_unroll_factor=1):
            prevent_loop_unroll()
            # W2 uses the same 32-column weight stripes and K order as W13.
            amdgcn_s_waitcnt_barrier(0)
            tile = b
            if k + 1 < self.kK256Tiles:
                weight = self.Config.W2.AdvanceStep(weight, 0, 2)
                b = self.Stage1Tiles.TileOps.Load(weight, tid, wid, wtid)
                self.LoadA(
                    ws.local_,
                    shm + (1 - k % 2) * 4096,
                    work.pool_row,
                    work.work_m,
                    k + 1,
                    self.kInterDim // 2,
                    self.Workspace.L2TokenBufferOffset(0),
                    tid,
                )
            for m in l.static_range(4):
                a = self.ReadA(shm + k % 2 * 4096 + m * 1024, wtid)
                scale = lds_load(scale_lds + (k * 4 + m) * 64 + wtid)
                result = self.Dot(accum[m], tile, a, scale)
                accum = accum[:m] + (result,) + accum[m + 1 :]
        for m in l.static_range(4):
            rows = l.minimum(32, l.maximum(work.work_m, m * 32) - m * 32)
            context = Context(ws, work.pool_row + l.where(rows > 0, m * 32, 0), rows)
            route_weights = self.Stage2Epilogue.LoadRouteWeights(context, wtid)
            result = self.Stage2Epilogue.Apply(accum[m], (), route_weights)
            l.barrier()
            self.Stage2Epilogue.WriteShm(shm, result, wid, wtid)
            l.barrier()
            self.Stage2Epilogue.WriteBack(context, shm, work.tile * 256, wid, wtid)
        l.barrier()

    @device_method
    def ReturnRows(self, ws, shm, w2, scales, tiles, home, tid):
        finished = l.full((), 0, l.uint32)
        for distance in range(self.kWorkShards):
            shard = (home + distance) % self.kWorkShards
            head = self.Workspace.DirectPushWorkHeadOffset(shard, 1)
            claim = self.ReadyIncrement(ws, shm, tid, head, 1)
            index = self.DownIndex(shard, claim)
            while index < tiles * self.kColumns:
                ticket = self.DownTicket(index, tiles)
                self.Down(
                    ws, shm, w2, scales, self.WorkAt(ws, ticket, self.kColumns), tid
                )
                finished += 1
                claim = self.ReadyIncrement(ws, shm, tid, head, 1)
                index = self.DownIndex(shard, claim)
        return finished

    @host_device
    def ReturnDelta(self, finished):
        # Low bits count arrivals, high bits count completed W2 tiles.
        return (finished << self.kArrivalBits) | 1

    @host_device
    def Publishes(self, previous, finished, total):
        done = (previous >> self.kArrivalBits) + finished
        return ((finished > 0) & (done == total)) | ((total == 0) & (previous == 0))

    @device_method
    def Close(self, ws, shm, epoch, finished, total, tid):
        # Every writing wave releases its stores before a single arrival
        # covering this worker's actual tickets, including the peer writes.
        complete_scoped_vmem()
        system_fence_release()
        l.barrier()
        delta = self.ReturnDelta(finished)
        previous = self.ReadyIncrement(ws, shm, tid, self.kReturned, delta)
        arrival = previous & ((1 << self.kArrivalBits) - 1)
        if self.Publishes(previous, finished, total):
            system_fence_acquire()
            system_fence_release()
            store_words(
                ws.control_,
                self.Workspace.XGpuEpochSignalOffset(tid, ws.rank_id_),
                0,
                epoch,
                1,
                self.kSystem,
                tid < self.kRanks,
            )
            complete_scoped_vmem()
        return arrival

    @device_method
    def Combine(self, ws, epoch, out, num_tokens, output_row_stride, reducer, tid):
        if wave_id() == 0:
            peer = l.arange(
                0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
            ).to(l.uint32)
            wait_tensor_signal(
                ws.control_,
                self.Workspace.XGpuEpochSignalOffset(ws.rank_id_, peer),
                epoch,
                peer < self.kRanks,
                True,
            )
        l.barrier()
        system_fence_acquire()
        self.Reducer.Run(
            ws, out, num_tokens, output_row_stride, reducer, tid // 64, tid % 64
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
        ws = self.Workspace.Initialize(base, rank)
        epoch = self.Enter(ws, shm, sm_id, tid)
        state = self.TokenDispatch.Construct(
            num_tokens, ws, shm, input_tokens, input_topk_ids, input_topk_weights
        )
        worker = self.Dispatch(state, shm, epoch, tid, tid // 64, tid % 64)
        tiles = BufferResource.LoadU32(ws.local_, self.kTiles, 0, self.kSystem)
        home = (
            l.inline_asm_elementwise(
                "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)",
                "=s,s",
                [sm_id],
                l.uint32,
                is_pure=False,
                pack=1,
            )
            & 7
        )
        self.Project(ws, shm, w13, scales_w13, tiles, worker, sm_id, home, tid)
        finished = self.ReturnRows(ws, shm, w2, scales_w2, tiles, home, tid)
        arrival = self.Close(ws, shm, epoch, finished, tiles * self.kColumns, tid)
        skip: l.constexpr = self.kNumSMs - self.kReducers
        if arrival >= skip:
            self.Combine(
                ws, epoch, out, num_tokens, output_row_stride, arrival - skip, tid
            )
