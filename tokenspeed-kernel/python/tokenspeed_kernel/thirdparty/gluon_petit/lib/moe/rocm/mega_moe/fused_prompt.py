# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Copyright (C) 2025-2026 FlyDSL Project Contributors
# Adapted for Gluon and Petit's peer heap by TokenSpeed. See THIRDPARTYNOTICES.
"""Experiment: large-prompt dispatch, both projections and combine in one grid.

Based on aiter/ops/flydsl/kernels/mega_moe/mega_moe_large_m.py
(SHA-256 9bc95e8b2389f9ea9e5cc81dfdf16d084c58cb02b98a7d16d00a152a9338aeb2).
The gemm1.py and gemm2.py pipelines use Petit's MXFP4 operands and
packed weights here. The mega_moe_stage2.py eight-value scatter keeps
Petit's BF16 rounding and packs scales within each wave.
Roles go to running workgroups. The last histogram worker plans, every
worker can send, and the first worker past dispatch drains all W13 shards
before taking W2. Close on completed W2 work, never grid occupancy.
"""

from lib.gemm.rocm.cdna4_ops import scaled_mfma_tile
from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _native_call,
    amdgcn_readfirstlane,
    amdgcn_s_waitcnt_barrier,
    amdgcn_sched_barrier,
    lds_load,
    lds_load_masked,
    lds_store,
    lds_store_masked,
)
from lib.moe.rocm.comm.barrier import (
    agent_fence_acquire,
    agent_fence_release,
    compiler_memory_barrier,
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
    MegaMoETwoStage2WideReturnsEpilogue,
    RouteI8Scale,
    _dpp,
    _kRouteI8Flag,
    _kRouteI8RankMask,
    _ldexp,
    _readlane,
    _round_even,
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


class PromptReturns(MegaMoETwoStage2WideReturnsEpilogue):
    """One wave returns 512 weighted BF16 columns or their route-i8 encoding."""

    @device_method
    def Pack(self, words, wtid):
        # Four adjacent lanes share a scale. Measure the rounded BF16
        # magnitudes as bits, exactly as in RouteI8Quantize.
        peak = l.full_like(words[0], 0, dtype=l.uint32)
        for i in l.static_range(4):
            word = words[i]
            peak = l.maximum(
                peak, l.maximum(word & 0x7FFF0000, (word << 16) & 0x7FFF0000)
            )
        peak = l.maximum(peak, _dpp(peak, 0xB1))
        peak = l.maximum(peak, _dpp(peak, 0x4E))
        scale = RouteI8Scale(peak)
        shift = 127 - scale.to(l.int32)
        payload = ()
        for i in l.static_range(2):
            packed = l.full_like(scale, 0)
            for j in l.static_range(4):
                bits = (words[2 * i + j // 2] << (16 - 16 * (j % 2))) & 0xFFFF0000
                value = _round_even(_ldexp(bits.to(l.float32, bitcast=True), shift))
                packed |= ((value.to(l.int32) + 128).to(l.uint32) & 255) << (j * 8)
            payload += (packed,)
        # Give each quad its own byte, then OR all four quads within
        # each 16-lane row before gathering one word from each row.
        byte = scale << ((wtid // 4 % 4) * 8)
        pair = byte | _dpp(byte, 0x124)
        four = pair | _dpp(pair, 0x128)
        exponents = ()
        for i in l.static_range(4):
            exponents += (_readlane(four, 16 * i),)
        return payload, exponents

    @device_method
    def WriteBackLoaded(self, context, shm, tile_col, wid, wtid, metadata):
        for i in l.static_range(self.kTileRows // self.kNumWarps):
            row = wid + i * self.kNumWarps
            valid = row < context.work_m
            rank = _readlane(metadata[1], i)
            route = _readlane(metadata[0], i)
            dst = self.Workspace.RouteOutputRows(
                context.workspace, rank & _kRouteI8RankMask, route, 1
            )
            words = _load_vector4(shm + row * 256 + wtid * 4)
            col = tile_col + wtid * 8
            flagged = (rank & _kRouteI8Flag) != 0
            payload, scales = self.Pack(words, wtid)
            store_words(dst, col, 0, payload, 2, self.kRouteStoreAux, valid & flagged)
            store_words(
                dst,
                self.Config.kHiddenSize + tile_col // 32,
                0,
                scales,
                4,
                self.kRouteStoreAux,
                valid & flagged & (wtid == 0),
            )
            store_words(
                dst, col * 2, 0, words, 4, self.kRouteStoreAux, valid & ~flagged
            )


class FusedPrompt(MegaMoETwoStageCommComputeKernel):
    # Upper half of the local grid-sync line. Entry is monotonic, Init tags
    # the cleared counters by fused launch number, independent of decode.
    kEntry, kInit, kHist, kHistDone, kPush, kTiles, kReturned = range(64, 92, 4)
    kArrivalBits = 9
    kRoutesPerLane = 4
    kSenders = 96
    kSystem = BufferResource.kSC0Bit | BufferResource.kSC1Bit

    def __init__(self, base, external, reduce_routes):
        # A wave computes two 32-column stripes, gate/up or adjacent W2
        # columns. Both use the M64 tile's native weight addressing.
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
        self.Stage2Epilogue = PromptReturns(self.Stage2Tiles)
        self.Stage2Epilogue.kRouteStoreAux = self.kSystem
        # Keep the ordinary prompt combine's wave count. Earlier arrivals
        # release their CUs to the shared expert on the other stream.
        self.kReducers = self.kNumSMs // 2
        self.Reducer = SourceRouteReducerUnrolled(
            config, self.kReducers, self.kThreads, reduce_routes, kRouteI8=True
        )
        self.kRanks = config.kNumRanks
        self.kSlots = config.kNumExperts // self.kRanks
        self.kColumns = self.Scheduler.kLinear2Tiles // 2
        self.kGroup = 16
        self.kChunk = 32
        self.kBatchRoutes = self.kRoutesPerLane * self.kThreads
        W = self.Workspace
        assert self.kWorkShards == 8 and W.kDirectWorkShards == self.kWorkShards
        assert self.kSlots <= 64 and self.kRanks == self.kNumWarps == 8
        assert self.kNumSMs == 256 and self.kThreads == 512
        assert self.kStage1TileCount == self.kK256Tiles in (9, 10)
        assert self.kColumns * self.Stage2Epilogue.kTileCols == self.kComputeHiddenSize
        assert self.Config.W13.kLoadGlobal == 2 and self.Config.W13.kLayout == 3
        assert self.PromptInput.kGroupM == 128 and self.kGroupDim == 256
        assert self.kSenders % self.kRanks == 0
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
        packed = amdgcn_readfirstlane(packed)
        return self.DecodeWork(packed, ticket, columns)

    @device_method
    def DecodeWork(self, packed, ticket, columns: l.constexpr):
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
    def LocalId(self, tid):
        # Recompute lane addresses at their use rather than spilling them
        # across both matrix loops. This tied operand emits no instruction.
        return l.inline_asm_elementwise(
            "", "=v,0", [tid], l.uint32, is_pure=False, pack=1
        )

    @device_method
    def Up(self, ws, shm, w13, scales, work, tid):
        self.WaitForPayloadBlocks(ws, work, tid)
        system_fence_acquire()
        tid = self.LocalId(tid)
        wid, wtid = tid // 64, tid % 64
        rows = self.Workspace.L1TokenRows(ws, ws.rank_id_, work.pool_row, work.work_m)
        inp = self.PromptInput.Initialize(rows, work.work_m)
        weights = self.W13Weights.Initialize(
            w13, scales, work.expert_idx, work.tile, self.Config.kDim, self.kInterDim
        )
        self.PromptInput.LoadScalesAsync(inp, shm, wid, wtid)
        self.LoadA(rows, shm, 0, work.work_m, 0, self.PromptInput.kRowStride, 0, tid)
        amdgcn_sched_barrier(0)
        first_b = self.LoadB(weights.w1_, wid, wtid, True)
        amdgcn_sched_barrier(0)
        # Both stripes may still be in flight while repacking A scales.
        amdgcn_s_waitcnt_barrier(10)
        self.PromptInput.RepackScales(shm, self.LocalId(tid))
        gate, up = self.Pipeline(
            shm, rows, 0, work.work_m, weights.w1_, first_b, tid, True, 4
        )
        self.FinishUp(ws, shm, work, tid, gate, up)

    @device_method
    def FinishUp(self, ws, shm, work, tid, gate, up):
        # Reuse the two A buffers for one 64 x 256 activation at a time.
        tid = self.LocalId(tid)
        wid, wtid = tid // 64, tid % 64
        quant = shm.to(l.pointer_type(l.float32))
        groups: l.constexpr = len(gate)
        for half in l.static_range((groups + 1) // 2):
            hidden = ()
            for n in l.static_range(2):
                for m in l.static_range(2):
                    for r in l.static_range(2):
                        idx: l.constexpr
                        idx = n * 2 + r
                        if half * 2 + m < groups:
                            hidden += (
                                self.Config.ActivationOp.Apply(
                                    gate[half * 2 + m][idx], up[half * 2 + m][idx]
                                ),
                            )
                        else:
                            # The M64 store expects two fragments, but only
                            # the first one is read for an odd group count.
                            hidden += (hidden[-1],)
            l.barrier()
            self.ActivationQuantizer.StoreAccumulator(quant, hidden, wid, wtid)
            l.barrier()
            for row in range(0, 32 if half * 2 + 1 == groups else 64, 8):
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
        row = wtid % 16
        for half in l.static_range(2):
            vec = (wtid // 16 + half * 4) ^ (row % 8)
            values += (_load_vector4(stage + (row * 8 + vec) * 4),)
        return values

    @device_method
    def LoadStripe(self, weight, wid, wtid, up: l.constexpr, i: l.constexpr):
        # W13's second stripe is the corresponding column of the up
        # projection. W2's two stripes are consecutive within a wave.
        stripe = wid if up else 2 * wid + i
        vo: l.constexpr = (
            i
            * self.Config.W13.ValueProjectionOffsetBytes(
                self.Config.kDim, self.kInterDim
            )
            if up
            else 0
        )
        so: l.constexpr = (
            i
            * self.Config.W13.ScaleProjectionOffsetBytes(
                self.Config.kDim, self.kInterDim
            )
            if up
            else 0
        )
        scale = self.Config.W13.LoadScale(weight, stripe, wtid, 0, so)
        lo = self.Config.W13.LoadTile(weight, 0, stripe, wtid, vo, BufferResource.kNone)
        hi = self.Config.W13.LoadTile(weight, 1, stripe, wtid, vo, BufferResource.kNone)
        return (lo, hi), (scale,)

    @device_method
    def LoadB(self, weight, wid, wtid, up: l.constexpr):
        return self.LoadStripe(weight, wid, wtid, up, 0), self.LoadStripe(
            weight, wid, wtid, up, 1
        )

    @device_method
    def Step(self, acc, b, stage, scales, weight, tid, up: l.constexpr, copy):
        groups: l.constexpr = len(acc[0])
        last: l.constexpr = len(copy) == 0
        tid = self.LocalId(tid)
        wid, wtid = tid // 64, tid % 64
        pending = ()
        a = self.ReadA(stage, wtid)
        if not last:
            pending = (self.LoadStripe(weight, wid, wtid, up, 0),)
            amdgcn_sched_barrier(0)
        for m in l.static_range(groups):
            current = a + self.ReadA(stage + m * 1024 + 512, wtid)
            scale = lds_load(scales + m * 64 + wtid)
            if m < groups - 1:
                a = self.ReadA(stage + (m + 1) * 1024, wtid)
            amdgcn_sched_barrier(0)
            if not last and m == groups - 1:
                # Issue the DMA after the final LDS read. The compiler
                # otherwise drains it before reading the disjoint stage.
                rows, dst, first_row, count, k = copy
                stride: l.constexpr = (
                    self.PromptInput.kRowStride if up else self.kInterDim // 2
                )
                base: l.constexpr = 0 if up else self.Workspace.L2TokenBufferOffset(0)
                self.LoadA(rows, dst, first_row, count, k, stride, base, tid)
                amdgcn_sched_barrier(0)
            for i in l.static_range(2):
                if not last and m == groups - 1 and i == 1:
                    pending += (self.LoadStripe(weight, wid, wtid, up, 1),)
                values, exponents = b[i]
                result = scaled_mfma_tile(
                    acc[i][m], values, current, (scale,), exponents, 2, 2
                )
                if last:
                    # Keep the last MFMA here. Sinking it into the epilogue
                    # would retain both A and B across reuse of their LDS.
                    for f in l.static_range(4):
                        l.inline_asm_elementwise(
                            "",
                            "=v,0,v,v,v",
                            [result[f][0], result[f][1], result[f][2], result[f][3]],
                            l.float32,
                            is_pure=False,
                            pack=1,
                        )
                stripe = acc[i][:m] + (result,) + acc[i][m + 1 :]
                acc = acc[:i] + (stripe,) + acc[i + 1 :]
            # Limit live A fragments to this row group and its lookahead.
            amdgcn_sched_barrier(0)
        return acc, pending

    @device_method
    def Pipeline(
        self,
        shm,
        rows,
        first_row,
        count,
        weight,
        b,
        tid,
        up: l.constexpr,
        groups: l.constexpr,
    ):
        steps: l.constexpr = self.Config.kDim // 256 if up else self.kK256Tiles
        size: l.constexpr = self.PromptInput.kShmStageWords if up else 4096
        acc = ((ClearMat(tid, 4),) * groups,) * 2
        # Alternate B register sets so a loop backedge need not move
        # in-flight loads to the preceding iteration's registers.
        for pair in tl.range((steps - 1) // 2, loop_unroll_factor=1):
            prevent_loop_unroll()
            for side in l.static_range(2):
                k = pair * 2 + side
                stage = shm + side * size
                scales = stage + 4096 + pair * 256 if up else shm + 8192 + k * 256
                copy = (rows, shm + (1 - side) * size, first_row, count, k + 1)
                weight = self.Config.W13.AdvanceStep(weight, 0, 2)
                acc, b = self.Step(acc, b, stage, scales, weight, tid, up, copy)
                # Two LDS copies precede four vector loads and one scale.
                amdgcn_s_waitcnt_barrier(5)
        if steps % 2 == 0:
            scales = (
                shm + 4096 + (steps - 2) // 2 * 256
                if up
                else shm + 8192 + (steps - 2) * 256
            )
            copy = (rows, shm + size, first_row, count, steps - 1)
            weight = self.Config.W13.AdvanceStep(weight, 0, 2)
            acc, b = self.Step(acc, b, shm, scales, weight, tid, up, copy)
            amdgcn_s_waitcnt_barrier(5)
        stage = shm + ((steps - 1) % 2) * size
        scales = (
            stage + 4096 + (steps - 1) // 2 * 256
            if up
            else shm + 8192 + (steps - 1) * 256
        )
        return self.Step(acc, b, stage, scales, weight, tid, up, ())[0]

    @device_method
    def Down(self, ws, shm, w2, scales, work, tid):
        self.WaitL2Block(ws, work.pool_block, tid)
        agent_fence_acquire()
        tid = self.LocalId(tid)
        wid, wtid = tid // 64, tid % 64
        weight = self.W2Weights.Initialize(
            w2, scales, work.expert_idx, work.tile * 2, 0
        ).w2_
        start = wave_id() % 4 * 32
        base = work.pool_row + l.where(work.work_m > start, start, 0)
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
        b = self.LoadB(weight, wid, wtid, False)
        for i in l.static_range((self.kK256Tiles + 1) // 2):
            step = i * 2 + wave_id() // 4
            if step < self.kK256Tiles:
                scale = self.Stage2Input.LoadScaleWord(
                    ws.local_,
                    base * self.Stage2Input.kScaleCols,
                    self.Workspace.L2ScaleBufferOffset(),
                    step,
                    wtid,
                    BufferResource.kSC1Bit,
                )
                lds_store(shm + 8192 + i * self.kThreads + tid, scale)
        amdgcn_s_waitcnt_barrier(0)
        left, right = self.Pipeline(
            shm, ws.local_, work.pool_row, work.work_m, weight, b, tid, False, 4
        )
        tid = self.LocalId(tid)
        wid, wtid = tid // 64, tid % 64
        # Fetch all metadata before peer stores enter the same VM counter.
        returns = ()
        for m in l.static_range(4):
            rows = l.minimum(32, l.maximum(work.work_m, m * 32) - m * 32)
            context = Context(ws, work.pool_row + l.where(rows > 0, m * 32, 0), rows)
            meta = self.Stage2Epilogue.LoadRowMetadata(context, wid, wtid)
            route_weights = self.Stage2Epilogue.LoadRouteWeights(context, wtid)
            returns += ((context, meta, route_weights),)
        for m in l.static_range(4):
            context, meta, route_weights = returns[m]
            result = self.Stage2Epilogue.Apply(left[m] + right[m], (), route_weights)
            l.barrier()
            self.Stage2Epilogue.WriteShm(shm, result, wid, wtid)
            if m == 0:
                # Finish all route loads before the first store. A later
                # weight wait would also drain the preceding peer writes.
                amdgcn_s_waitcnt_barrier(0)
            else:
                l.barrier()
            self.Stage2Epilogue.WriteBackLoaded(
                context, shm, work.tile * 512, wid, wtid, meta
            )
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
        tiles = amdgcn_readfirstlane(
            BufferResource.LoadU32(ws.local_, self.kTiles, 0, self.kSystem)
        )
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


class JointPrompt(FusedPrompt):
    """EXPERIMENT. Adapt FlyDSL's large EP8 prologue to the packed Petit pool."""

    kClaimBatch = 2

    @host_device
    def HasSecond(self, shard, claim, total):
        return (claim + 1) * self.kWorkShards + shard < total

    @device_method
    def PlanWords(self, ws):
        # The immutable plan and live arrival masks are consecutive.
        l.static_assert(
            self.Workspace.kL1PayloadArrivalMaskSlotOffset
            == self.Workspace.kRouteOutputReadySlotOffset
            + self.Workspace.kRouteOutputReadyBytes
        )
        rank = l.inline_asm_elementwise(
            "", "=s,0", [ws.rank_id_], l.uint32, is_pure=False, pack=1
        )
        return self.Workspace.RankSlotResource(
            ws,
            rank,
            self.Workspace.kRouteOutputReadySlotOffset,
            self.Workspace.kRouteOutputReadyBytes
            + self.Workspace.kL1PayloadArrivalMaskBytes,
        )

    @device_method
    def WaitForPayloadBlocks(self, ws, work, tid):
        # The last incomplete block belongs to just this expert. Its mask
        # starts at zero and senders set only the low work_m % 32 bits.
        if wave_id() == 0:
            lane = l.arange(
                0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
            ).to(l.uint32)
            lane = self.LocalId(lane)
            start = lane * 32
            count = l.minimum(32, l.maximum(work.work_m, start + 1) - start)
            expected = l.full_like(lane, 0xFFFFFFFF) >> (32 - count)
            wait_tensor_signal(
                self.PlanWords(ws),
                self.Workspace.kRouteOutputReadyBytes + (work.pool_block + lane) * 4,
                expected,
                start < work.work_m,
                False,
            )
        l.barrier()
        compiler_memory_barrier()
        l.barrier()

    @device_method
    def Project(self, ws, shm, w13, scales, tiles, worker, block, home, tid):
        early = (worker != 0) & ((block // 8) % 2 == 0)
        columns: l.constexpr = self.kStage1TileCount
        total = tiles * columns
        distance = l.full((), 0, l.uint32)
        while distance < self.kWorkShards:
            shard = (home + distance) % self.kWorkShards
            head = self.Workspace.DirectPushWorkHeadOffset(shard)
            claim = self.ReadyIncrement(ws, shm, tid, head, self.kClaimBatch)
            while claim * self.kWorkShards + shard < total:
                second = self.HasSecond(shard, claim, total)
                first_ticket = self.UpTicket(shard, claim, tiles)
                next_ticket = self.UpTicket(shard, claim + second.to(l.uint32), tiles)
                # Both descriptors are immutable after plan admission. Keep the
                # second packed across the first projection, even at a shard tail.
                desc = self.PlanWords(ws)
                a = BufferResource.LoadU32(
                    desc, first_ticket // columns * 4, 0, BufferResource.kSC1Bit
                )
                b = BufferResource.LoadU32(
                    desc, next_ticket // columns * 4, 0, BufferResource.kSC1Bit
                )
                packed = amdgcn_readfirstlane(a)
                following = amdgcn_readfirstlane(b)
                ticket = first_ticket
                remaining = 1 + second.to(l.uint32)
                while remaining > 0:
                    work = self.DecodeWork(packed, ticket, columns)
                    self.Up(ws, shm, w13, scales, work, tid)
                    packed = following
                    ticket = next_ticket
                    remaining -= 1
                # Never relinquish a reserved second ticket at the early exit.
                if (
                    early
                    and (claim + self.kClaimBatch) * self.kWorkShards * 16 >= total * 7
                ):
                    distance = l.full((), self.kWorkShards, l.uint32)
                    claim = total.to(l.uint32)
                else:
                    claim = self.ReadyIncrement(ws, shm, tid, head, self.kClaimBatch)
            distance += 1

    @device_method
    def LoadFirstPair(self, rows, count, shm, tid):
        # Each half of the group copies the scales for 64 rows. Pair its
        # first two scale vectors with the two A row addresses. No dependent
        # address reads are needed in Petit's contiguous (not deduped) pool.
        l.static_assert(
            self.PromptInput.kScaleVectorsPerStage == 640
            and self.PromptInput.kRowStride == 2720
        )
        stage = tid // 256
        scale_dst = (
            shm
            + stage * self.PromptInput.kShmStageWords
            + self.PromptInput.kShmActWords
        )
        for i in l.static_range(3):
            vector = tid % 256 + i * 256
            start = stage * 640 + vector
            scale = (
                self.PromptInput.kValueBytes
                + (start // 10) * self.PromptInput.kRowStride
                + start % 10 * 16
            )
            if i < 2:
                row = tid // 8 + i * 64
                vec = (tid % 8) ^ (row % 8)
                offset = row * self.PromptInput.kRowStride + vec * 16
                BufferResource.LoadLds(
                    rows,
                    shm + i * 2048 + wave_id() * 256,
                    l.where(row < count, offset, 0xFFFFFFFF),
                    0,
                    BufferResource.kSC1Bit,
                    16,
                    0,
                )
            BufferResource.LoadLds(
                rows,
                scale_dst + vector * 4,
                scale,
                0,
                self.PromptInput.kPayloadLoadAux,
                16,
                0,
                predicate=vector < 640,
            )

    @device_method
    def Up(self, ws, shm, w13, scales, work, tid):
        weights = self.W13Weights.Initialize(
            w13, scales, work.expert_idx, work.tile, self.Config.kDim, self.kInterDim
        )
        lane = self.LocalId(tid)
        first_b = self.LoadB(weights.w1_, lane // 64, lane % 64, True)
        amdgcn_sched_barrier(0)
        self.WaitForPayloadBlocks(ws, work, tid)
        system_fence_acquire()
        rows = self.Workspace.L1TokenRows(ws, ws.rank_id_, work.pool_row, work.work_m)
        self.LoadFirstPair(rows, work.work_m, shm, self.LocalId(tid))
        amdgcn_s_waitcnt_barrier(0)
        self.PromptInput.RepackScales(shm, self.LocalId(tid))
        # Each body reads and multiplies only live 32-row groups. Keep the
        # same publication unit for W2, including a one-row expert tail.
        if work.work_m > 96:
            self.ProjectGroups(ws, shm, work, rows, weights.w1_, first_b, tid, 4)
        elif work.work_m > 64:
            self.ProjectGroups(ws, shm, work, rows, weights.w1_, first_b, tid, 3)
        elif work.work_m > 32:
            self.ProjectGroups(ws, shm, work, rows, weights.w1_, first_b, tid, 2)
        else:
            self.ProjectGroups(ws, shm, work, rows, weights.w1_, first_b, tid, 1)

    @device_method
    def ProjectGroups(
        self, ws, shm, work, rows, weight, first_b, tid, groups: l.constexpr
    ):
        gate, up = self.Pipeline(
            shm, rows, 0, work.work_m, weight, first_b, tid, True, groups
        )
        self.FinishUp(ws, shm, work, tid, gate, up)
