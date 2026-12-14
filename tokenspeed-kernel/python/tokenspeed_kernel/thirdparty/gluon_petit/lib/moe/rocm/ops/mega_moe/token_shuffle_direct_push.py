"""Native compact planner and source-push dispatch with fixed CTA roles."""

from typing import NamedTuple

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _native_call,
    _resource_content,
    amdgcn_ballot,
    amdgcn_ctz64,
    lds_load,
    lds_load_masked,
    lds_store_masked,
)
from lib.moe.rocm.comm.barrier import (
    compiler_memory_barrier,
    complete_scoped_vmem,
    system_fence_acquire,
    wait_tensor_signal,
    wait_xgpu_signal_relaxed,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.memory_ops import MakeBufferResource
from lib.moe.rocm.ops.mega_moe.token_shuffle_common import TokenShuffleCommon
from lib.moe.rocm.quantization import MxFp4Scale, NativeMxFp4Quantization
from lib.tal.device import DeviceTemplate, device_method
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
from tokenspeed_kernel._triton import gluon as g
from tokenspeed_kernel._triton import tl


@g.jit
def _store_words_in_range(resource, voffset, values, width: l.constexpr, aux: l.constexpr, mask):
    """store_words without a branch: a lane outside ``mask`` stores at offset
    0xFFFFFFFF, past the resource's range, which the buffer store drops. No
    exec-masked block, so the compiler's wait counts stay exact across it."""
    offset = l.where(mask, (l.full((), 0, l.uint32) + voffset).to(l.uint32), 0xFFFFFFFF)
    if width == 4:
        _native_call(
            "llvm.amdgcn.raw.buffer.store.v4i32",
            "void",
            ("v4i32", "v4i32", "i32", "i32", "#i32"),
            (values, _resource_content(resource), offset, 0, aux),
            False,
        )
    elif width == 2:
        _native_call(
            "llvm.amdgcn.raw.buffer.store.v2i32",
            "void",
            ("v2i32", "v4i32", "i32", "i32", "#i32"),
            (values, _resource_content(resource), offset, 0, aux),
            False,
        )
    else:
        _native_call(
            "llvm.amdgcn.raw.buffer.store.i32",
            "void",
            ("i32", "v4i32", "i32", "i32", "#i32"),
            (values, _resource_content(resource), offset, 0, aux),
            False,
        )


class Shm(NamedTuple):
    expert_count: object
    source_count: object
    generation: object
    payload_plan: object


class DirectPushState(NamedTuple):
    num_tokens_: object
    workspace_: object
    shm_: object
    current_epoch_: object
    input_tokens_: object
    input_topk_ids_: object
    input_topk_weights_: object


class DirectPushTokenShuffle(DeviceTemplate):
    """Dispatch: count routes, plan destination pools and push payload rows.

    kInputBf16 (with kExternalInputs, opt-in) takes the caller's BF16 token
    rows: while they wait for the owner's plan, the producer blocks quantize
    them into the workspace's input rows exactly as MegaMoEQuantizeMxFp4Kernel
    does (QuantizeLocalRows), publish a flag each, and push those rows once
    every producer's flag is up, so the pushed rows are the bytes the separate
    quantize launch would have written. The flags take the first words of the
    workspace's top-k id rows, which this mode leaves to the caller's ids.
    """

    def __init__(
        self,
        Config,
        kExternalInputs,
        kInputBf16=False,
        kPipelinedDispatch=False,
        kListsAhead=False,
    ):
        # kPipelinedDispatch (opt-in): CopyPayloadRows copies one row a wave in
        # every case and loads each row whole, one row ahead (its route two
        # ahead), before storing the previous one (PushRowsPipelined); the
        # owner block's route count, plan and route lists load ahead too
        # (CountRoutesPipelined, IndexRoutesPipelined, the plan's counts).
        self._key = (
            (Config.cache_key, kExternalInputs)
            + (("input_bf16",) if kInputBf16 else ())
            + (("pipelined_dispatch",) if kPipelinedDispatch else ())
            + (("lists_ahead",) if kListsAhead else ())
        )
        self.kPipelinedDispatch = kPipelinedDispatch
        # kListsAhead (opt-in, with kPipelinedDispatch;
        # TOKENSPEED_PETIT_PUSH_LISTS_AHEAD): a producer pushes its lists back
        # to back (PushListsAhead): the next list's routes load as the current
        # list's rows start and its first row before the current list's
        # stores drain, so a list's drain and arrival bits overlap the next
        # list's first loads instead of preceding them.
        assert kPipelinedDispatch or not kListsAhead
        self.kListsAhead = kListsAhead
        self.Workspace, self.Common = MegaMoEWorkspace(Config), TokenShuffleCommon(
            Config
        )
        self.kExternalInputs = kExternalInputs
        self.kInputBf16 = kInputBf16
        self.kHiddenSize = Config.kHiddenSize
        if kInputBf16:
            # Only rows whose scale bytes need no padding: the packed row is
            # then exactly values and scales (DeepSeek V4.1: 2,560 + 160).
            assert kExternalInputs and Config.kHiddenSize % 512 == 0
            assert (
                Config.kInputTokenBytes
                == Config.kHiddenSize // 2 + Config.kHiddenSize // 32
            )
        self.kNumSMs, self.kThreads, self.kTopK = (
            Config.kNumSMs,
            Config.kThreads,
            Config.kTopK,
        )
        self.kNumExperts, self.kNumRanks = Config.kNumExperts, Config.kNumRanks
        self.kExpertsPerRank = self.kNumExperts // self.kNumRanks
        self.kExpertsPerLane = (self.kExpertsPerRank + 63) // 64
        # kListsAhead keeps a producer's lists as one 64-bit mask.
        assert self.kExpertsPerRank < 64 or not kListsAhead
        self.kMaxTokens, self.kSortedTokenBlock = Config.kMaxTokensPerRank, 32
        self.kInputTokenBytes = Config.kInputTokenBytes
        self.kRowVecs, self.kWorkShards, self.kProducerBlocks = (
            self.kInputTokenBytes // 16,
            8,
            Config.kProducerBlocks,
        )
        self.kRowPasses = (self.kRowVecs + 63) // 64
        # kPipelinedDispatch: routes a thread loads ahead in the owner's loops.
        self.kRouteLoadsAhead = 4
        self.kPeerCoherent = self.kDeviceStore = BufferResource.kSC1Bit
        self.kSystemStore = BufferResource.kSC0Bit | BufferResource.kSC1Bit
        self.kShmWords = self.kNumExperts * 2 + 4
        assert 0 < self.kTopK <= 64 and self.kNumRanks in (2, 4, 8)
        assert self.kNumExperts % self.kNumRanks == 0 and self.kThreads % 64 == 0
        assert (
            self.kProducerBlocks % self.kNumRanks == 0
            and self.kInputTokenBytes % 16 == 0
        )
        assert self.kNumSMs > self.kProducerBlocks

    @device_method
    def Construct(
        self,
        num_tokens,
        workspace,
        shm,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
    ):
        null = l.full((), 0, l.uint64).to(l.pointer_type(l.uint8))
        tokens = MakeBufferResource(null, 0)
        ids = MakeBufferResource(null, 0)
        weights = MakeBufferResource(null, 0)
        if self.kExternalInputs:
            # kInputBf16: BF16 rows of kHiddenSize values, quantized when pushed.
            tokens = MakeBufferResource(
                input_tokens,
                num_tokens
                * (self.kHiddenSize * 2 if self.kInputBf16 else self.kInputTokenBytes),
            )
            ids = MakeBufferResource(input_topk_ids, num_tokens * self.kTopK * 4)
            weights = MakeBufferResource(
                input_topk_weights, num_tokens * self.kTopK * 4
            )
        return DirectPushState(
            num_tokens,
            workspace,
            Shm(
                shm,
                shm + self.kNumExperts,
                shm + 2 * self.kNumExperts,
                shm + 2 * self.kNumExperts + 2,
            ),
            l.full((), 0, l.uint32),
            tokens,
            ids,
            weights,
        )

    @device_method
    def Run(self, state, block, tid, wid, wtid):
        generation = atomic_add(
            state.workspace_.control_,
            self.Workspace.DirectPushEntryCountOffset(state.workspace_.rank_id_, block),
            0,
            1,
            BufferResource.kAtomicScopeAgent,
            tid == 0,
        )
        lds_store_masked(
            state.shm_.generation + l.full(tid.shape, 0, l.uint32, tid.type.layout),
            generation,
            tid == 0,
        )
        l.barrier()
        epoch = lds_load(state.shm_.generation) + 1
        state = DirectPushState(
            state.num_tokens_,
            state.workspace_,
            state.shm_,
            epoch,
            state.input_tokens_,
            state.input_topk_ids_,
            state.input_topk_weights_,
        )
        parity, expected = epoch & 1, self.Expected(epoch)
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(state.workspace_, epoch, 0, 1, tid)
        owner = block == 0
        if owner:
            self.AdmitLaunch(state, tid, epoch)
            if self.Workspace.kTrace:
                self.Workspace.TraceStamp(state.workspace_, epoch, 0, 2, tid)
            self.PopulateSendCounters(state, tid, parity, expected)
            if self.Workspace.kTrace:
                self.Workspace.TraceStamp(state.workspace_, epoch, 0, 3, tid)
            self.BuildDestinationPlan(state, tid, wid, wtid, parity, expected)
            if self.Workspace.kTrace:
                self.Workspace.TraceStamp(state.workspace_, epoch, 0, 5, tid)
        elif block <= self.kProducerBlocks:
            if self.kInputBf16:
                self.QuantizeLocalRows(state, block - 1, tid)
            self.WaitForOwnerAdmission(state, epoch, tid)
            if self.Workspace.kTrace:
                self.Workspace.TraceStamp(state.workspace_, epoch, 0, 2, tid)
            self.PushPayload(
                state,
                block - 1,
                tid,
                wid,
                wtid,
                parity,
                expected,
                self.kProducerBlocks,
            )
        return state, epoch

    @device_method
    def LoadLocalNumTokens(self, state, lane):
        routes = l.full((), 0, l.uint32)
        parity = state.current_epoch_ & 1
        for expert in range(lane, self.kNumExperts, 64):
            routes += BufferResource.LoadU32(
                state.workspace_.local_,
                self.Workspace.SendCounterOffset(expert) + parity * 4,
                0,
                BufferResource.kNone,
            )
        # HIP __reduce_add_sync on a full wave uses the same shuffle reduction.
        for step in l.static_range(6):
            routes += group_gather(routes, lane ^ (1 << step), 64)
        return routes // self.kTopK

    @device_method
    def ResetRoutingCounters(self, state, sm_id, tid):
        self.Common.ResetRoutingCounters(state.workspace_, sm_id, tid)

    @device_method
    def WaitForExpertPayload(self, state, local_expert, epoch, tid):
        if tid == 0:
            pool_block = l.full((), 0, l.uint32)
            for expert in range(local_expert + 1):
                rows = BufferResource.LoadU32(
                    state.workspace_.local_,
                    self.Workspace.RecvSumCounterOffset(expert),
                    0,
                    BufferResource.kSC1Bit,
                )
                if expert == local_expert:
                    self.WaitForPayloadBlocks(state, pool_block, rows)
                pool_block += (
                    rows + self.kSortedTokenBlock - 1
                ) // self.kSortedTokenBlock
        l.barrier()
        system_fence_acquire()
        l.barrier()

    @device_method
    def WaitForLocalPlan(self, state, epoch, tid):
        wait_xgpu_signal_relaxed(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanReadyOffset(
                state.workspace_.rank_id_, epoch & 1, state.workspace_.rank_id_
            ),
            self.Expected(epoch).to(l.int32),
        )
        l.barrier()

    @device_method
    def WaitForAllPayloads(self, state, epoch, tid):
        if tid == 0:
            pool_block = l.full((), 0, l.uint32)
            for expert in range(self.kExpertsPerRank):
                rows = BufferResource.LoadU32(
                    state.workspace_.local_,
                    self.Workspace.RecvSumCounterOffset(expert),
                    0,
                    BufferResource.kSC1Bit,
                )
                self.WaitForPayloadBlocks(state, pool_block, rows)
                pool_block += (
                    rows + self.kSortedTokenBlock - 1
                ) // self.kSortedTokenBlock
        l.barrier()
        system_fence_acquire()

    @device_method
    def WaitForPayloadBlocks(self, state, pool_block, rows):
        arrival_masks = self.Workspace.L1PayloadArrivalMasks(
            state.workspace_, state.workspace_.rank_id_
        )
        blocks = (rows + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
        for block in range(blocks):
            block_rows = l.minimum(
                self.kSortedTokenBlock, rows - block * self.kSortedTokenBlock
            )
            ready_mask = l.where(
                block_rows == 32, 0xFFFFFFFF, (1 << block_rows) - 1
            ).to(l.uint32)
            observed = l.full((), 0, l.uint32)
            pending = l.full((), True, l.int1)
            while pending:
                observed = BufferResource.LoadU32(
                    arrival_masks,
                    (pool_block + block) * 4,
                    0,
                    BufferResource.kSC0Bit | BufferResource.kSC1Bit,
                )
                pending = (observed & ready_mask) != ready_mask
                if pending:
                    _native_call("s.sleep.1", "void", (), (), False)

    @device_method
    def Expected(self, epoch):
        return ((epoch + 1) // 2) * self.kNumRanks

    @device_method
    def StoreParityValue(
        self, resource, offset, parity, value, kStoreScope: l.constexpr
    ):
        BufferResource.StoreU32(resource, offset, parity * 4, value, kStoreScope)

    @device_method
    def LoadParityValue(self, resource, offset, parity):
        return BufferResource.LoadU32(resource, offset, parity * 4, self.kPeerCoherent)

    @device_method
    def AdmitLaunch(self, state, tid, epoch):
        peer = (state.workspace_.rank_id_ + tid) % self.kNumRanks
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushLaunchReadyOffset(peer, state.workspace_.rank_id_),
            0,
            epoch,
            1,
            self.kSystemStore,
            tid < self.kNumRanks,
        )
        if wave_id() == 0:
            lane = l.arange(
                0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
            ).to(l.uint32)
            poll_peer = (state.workspace_.rank_id_ + lane) % self.kNumRanks
            wait_tensor_signal(
                state.workspace_.control_,
                self.Workspace.DirectPushLaunchReadyOffset(
                    state.workspace_.rank_id_, poll_peer
                ),
                epoch,
                lane < self.kNumRanks,
                True,
            )
        l.barrier()

    @device_method
    def WaitForOwnerAdmission(self, state, epoch, tid):
        wait_xgpu_signal_relaxed(
            state.workspace_.control_,
            self.Workspace.DirectPushEpochGateOffset(state.workspace_.rank_id_),
            epoch.to(l.int32),
        )
        l.barrier()

    @device_method
    def CopyPayloadRow(
        self, state, destination, pool_index, route, vec_lane, vec_stride, header_owner
    ):
        """Copy one route's token row, weight and metadata to ``destination``.

        ``destination`` and ``pool_index`` are wave-uniform (one row per wave,
        or per CTA, at a time), so the destination row takes its own buffer
        resource with a 64-bit base, as aiter's MegaMoE dispatch does; lanes
        copy its 16-byte pieces with 32-bit offsets inside the row.
        """
        source_token = route // self.kTopK
        source_row = (
            self.Workspace.InputTokensOffset() + source_token * self.kInputTokenBytes
        )
        destination_row = self.Workspace.L1TokenRows(
            state.workspace_, destination, pool_index, 1
        )
        for vec_base in range(0, self.kRowVecs, vec_stride):
            vec = vec_base + vec_lane
            valid = vec < self.kRowVecs
            if self.kInputBf16:
                # Rows other producer blocks quantized in this launch.
                value = load_words(
                    state.workspace_.local_,
                    source_row + vec * 16,
                    0,
                    4,
                    self.kPeerCoherent,
                    valid,
                )
            elif self.kExternalInputs:
                value = load_words(
                    state.input_tokens_,
                    source_token * self.kInputTokenBytes + vec * 16,
                    0,
                    4,
                    BufferResource.kNone,
                    valid,
                )
            else:
                value = load_words(
                    state.workspace_.local_,
                    source_row + vec * 16,
                    0,
                    4,
                    BufferResource.kNone,
                    valid,
                )
            store_words(
                destination_row,
                vec * 16,
                0,
                value,
                4,
                self.kSystemStore,
                valid,
            )
        if self.kExternalInputs:
            weight = load_words(
                state.input_topk_weights_,
                route * 4,
                0,
                1,
                BufferResource.kNone,
                header_owner,
            )
        else:
            weight = load_words(
                state.workspace_.local_,
                self.Workspace.InputTokenTopKExpertWeightOffset() + route * 4,
                0,
                1,
                BufferResource.kNone,
                header_owner,
            )
        store_words(
            self.Workspace.L1TokenWeights(state.workspace_, destination),
            pool_index * 4,
            0,
            weight,
            1,
            self.kSystemStore,
            header_owner,
        )
        store_words(
            self.Workspace.TokenMetadata(state.workspace_, destination),
            pool_index * 8,
            0,
            (route, state.workspace_.rank_id_),
            2,
            self.kSystemStore,
            header_owner,
        )

    @device_method
    def QuantizeLocalRows(self, state, producer_slot, tid):
        """Quantize this producer block's share of the BF16 rows into the
        workspace's MXFP4 input rows, then publish the block's flag.

        Each lane takes one 32-value group (rows x groups flattened), with
        MegaMoEQuantizeMxFp4Kernel's loads, maximum, scale encoding and
        packing in the same order: 16 value bytes at ``group * 16`` of the
        row and the scale byte at ``kHiddenSize / 2 + group``, four lanes'
        scale bytes a word.
        """
        kGroups: l.constexpr = self.kHiddenSize // 32
        kValueBytes: l.constexpr = self.kHiddenSize // 2
        kSourceRowBytes: l.constexpr = self.kHiddenSize * 2
        rows = (l.full((), 0, l.uint32) + state.num_tokens_).to(l.uint32)
        first_row = rows * producer_slot // self.kProducerBlocks
        end_row = rows * (producer_slot + 1) // self.kProducerBlocks
        end_item = end_row * kGroups
        input_rows = self.Workspace.InputTokensOffset()
        for item_base in range(first_row * kGroups, end_item, self.kThreads):
            item = item_base + tid
            valid = item < end_item
            row, group = item // kGroups, item % kGroups
            values = ()
            for chunk in l.static_range(4):
                words = load_words(
                    state.input_tokens_,
                    row * kSourceRowBytes + group * 64 + chunk * 16,
                    0,
                    4,
                    BufferResource.kNone,
                    valid,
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
            max_abs = l.full(item.shape, 0.0, l.float32, item.type.layout)
            for vector in l.static_range(8):
                max_abs = l.maximum(
                    max_abs, NativeMxFp4Quantization.MaximumAbs(values[vector])
                )
            required_bits = (max_abs * (1.0 / 6.0)).to(l.uint32, bitcast=True)
            scale_byte = (required_bits >> 23) & 0xFF
            scale_byte += (
                (scale_byte < 0xFF) & ((required_bits & 0x7FFFFF) != 0)
            ).to(l.uint32)
            scale_byte = l.where(max_abs == 0, 0, scale_byte)
            scale_bits = l.where(max_abs == 0, 127, scale_byte) << 23
            scale = MxFp4Scale(scale_byte, scale_bits.to(l.float32, bitcast=True))
            packed = NativeMxFp4Quantization.Pack(values, scale, 8)
            nonzero = max_abs != 0
            row_offset = input_rows + row * self.kInputTokenBytes
            store_words(
                state.workspace_.local_,
                row_offset + group * 16,
                0,
                (
                    l.where(nonzero, packed[0], 0),
                    l.where(nonzero, packed[1], 0),
                    l.where(nonzero, packed[2], 0),
                    l.where(nonzero, packed[3], 0),
                ),
                4,
                self.kDeviceStore,
                valid,
            )
            # Groups run four to a quad of lanes within one row (kGroups and
            # kThreads are multiples of 4).
            scale_word = (
                group_gather(scale_byte, 0, 4)
                | (group_gather(scale_byte, 1, 4) << 8)
                | (group_gather(scale_byte, 2, 4) << 16)
                | (group_gather(scale_byte, 3, 4) << 24)
            )
            store_words(
                state.workspace_.local_,
                row_offset + kValueBytes + group,
                0,
                scale_word,
                1,
                self.kDeviceStore,
                valid & ((group & 3) == 0),
            )
        complete_scoped_vmem()
        l.barrier()
        store_words(
            state.workspace_.local_,
            self.Workspace.InputTokenTopKExpertIDOffset() + producer_slot * 4,
            0,
            state.current_epoch_ | 0x80000000,
            1,
            self.kDeviceStore,
            tid == 0,
        )

    @device_method
    def WaitForQuantizedRows(self, state):
        """Wait until every producer block published this launch's flag."""
        lane = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        target = state.current_epoch_ | 0x80000000
        for i in l.static_range((self.kProducerBlocks + 63) // 64):
            slot = i * 64 + lane
            active = slot < self.kProducerBlocks
            pending = active
            while first(amdgcn_ballot(pending)) != 0:
                # Every active lane reloads its flag: a masked load reads 0.
                flag = load_words(
                    state.workspace_.local_,
                    self.Workspace.InputTokenTopKExpertIDOffset() + slot * 4,
                    0,
                    1,
                    self.kPeerCoherent,
                    active,
                )
                pending = active & (flag != target)
                if first(amdgcn_ballot(pending)) != 0:
                    _native_call("s.sleep.1", "void", (), (), False)
        l.barrier()

    @device_method
    def PopulateSendCounters(self, state, tid, parity, expected):
        self.Common.ClearExpertCounts(state.shm_.expert_count, tid)
        route_count = state.num_tokens_ * self.kTopK
        if self.kPipelinedDispatch:
            self.CountRoutesPipelined(state, tid, route_count)
        else:
            for route_base in range(0, route_count, self.kThreads):
                route = route_base + tid
                expert = self.LoadInputExpert(state, route)
                _native_call(
                    "when:memory.atomic.add.i32",
                    "i32",
                    ("p3", "i32", "i1"),
                    (
                        state.shm_.expert_count + expert,
                        1,
                        (route < route_count) & (expert < self.kNumExperts),
                    ),
                    False,
                )
        l.barrier()
        for i in l.static_range(
            (self.kNumExperts + self.kThreads - 1) // self.kThreads
        ):
            expert = tid + i * self.kThreads
            valid = expert < self.kNumExperts
            count = lds_load_masked(state.shm_.expert_count + expert, valid)
            store_words(
                state.workspace_.local_,
                self.Workspace.SendCounterOffset(expert),
                parity * 4,
                count,
                1,
                self.kDeviceStore,
                valid,
            )
            # Each lane's expert belongs to its own destination rank, but a
            # buffer resource is wave-uniform: store once for each destination
            # among this wave's 64 consecutive experts.
            wave_first = i * self.kThreads + wave_id() * 64
            wave_last = l.minimum(wave_first + 63, self.kNumExperts - 1)
            for destination in range(
                wave_first // self.kExpertsPerRank,
                wave_last // self.kExpertsPerRank + 1,
            ):
                store_words(
                    self.Workspace.RecvCounters(state.workspace_, destination),
                    self.Workspace.RecvCounterOffset(
                        state.workspace_.rank_id_, expert % self.kExpertsPerRank
                    ),
                    parity * 4,
                    count,
                    1,
                    self.kSystemStore,
                    valid & (expert // self.kExpertsPerRank == destination),
                )
            lds_store_masked(state.shm_.expert_count + expert, 0, valid)
        complete_scoped_vmem()
        l.barrier()
        destination = (state.workspace_.rank_id_ + tid) % self.kNumRanks
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushCountDoneOffset(
                destination, parity, state.workspace_.rank_id_
            ),
            0,
            expected,
            1,
            self.kSystemStore,
            tid < self.kNumRanks,
        )

    @device_method
    def BuildDestinationPlan(self, state, tid, wid, wtid, parity, expected):
        work_head_base = self.Workspace.DirectPushWorkHeadOffset(0, 0)
        work_head_stride = (
            self.Workspace.DirectPushWorkHeadOffset(1, 0) - work_head_base
        )
        work_heads = BufferResource.WithOffset(state.workspace_.local_, work_head_base)
        work_heads = BufferResource.WithRange(
            work_heads, 2 * self.kWorkShards * work_head_stride
        )
        BufferResource.StoreU32(
            work_heads, tid * work_head_stride, 0, 0, self.kDeviceStore
        )
        if wave_id() == 0:
            plan_lane = l.arange(
                0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
            ).to(l.uint32)
            wait_tensor_signal(
                state.workspace_.control_,
                self.Workspace.DirectPushCountDoneOffset(
                    state.workspace_.rank_id_, parity, plan_lane
                ),
                expected.to(l.int32),
                plan_lane < self.kNumRanks,
                False,
            )
            compiler_memory_barrier()
            if self.Workspace.kTrace:
                # Site 4 (CountDone all seen): wave 0's lane 0 stores it.
                self.Workspace.TraceStamp(
                    state.workspace_, state.current_epoch_, 0, 4, plan_lane
                )
            recv_counters = self.Workspace.RecvCounters(
                state.workspace_, state.workspace_.rank_id_
            )
            pool_rows = l.full((), 0, l.uint32)
            for i in l.static_range(self.kExpertsPerLane):
                plan_expert = i * 64 + plan_lane
                plan_valid = plan_expert < self.kExpertsPerRank
                total = l.full(plan_lane.shape, 0, l.uint32, plan_lane.type.layout)
                if self.kPipelinedDispatch:
                    # Every source's count in flight at once (one wait, not
                    # one a source), kept in registers for the prefix below.
                    source_counts = ()
                    for source in l.static_range(self.kNumRanks):
                        source_counts += (
                            load_words(
                                recv_counters,
                                self.Workspace.RecvCounterOffset(source, plan_expert),
                                parity * 4,
                                1,
                                self.kPeerCoherent,
                                plan_valid,
                            ),
                        )
                    for source in l.static_range(self.kNumRanks):
                        total += source_counts[source]
                else:
                    for source in range(self.kNumRanks):
                        count = load_words(
                            recv_counters,
                            self.Workspace.RecvCounterOffset(source, plan_expert),
                            parity * 4,
                            1,
                            self.kPeerCoherent,
                            plan_valid,
                        )
                        lds_store_masked(
                            state.shm_.source_count
                            + source * self.kExpertsPerRank
                            + plan_expert,
                            count,
                            plan_valid,
                        )
                        total += count
                padded = l.where(plan_valid, (total + 31) // 32 * 32, 0)
                inclusive = wave_inclusive_sum(padded)
                pool_base = pool_rows + inclusive - padded
                store_words(
                    state.workspace_.local_,
                    self.Workspace.RecvSumCounterOffset(plan_expert),
                    0,
                    (total, self.kNumSMs * self.kNumRanks),
                    2,
                    self.kDeviceStore,
                    plan_valid,
                )
                source_prefix = l.full(
                    plan_lane.shape, 0, l.uint32, plan_lane.type.layout
                )
                if self.kPipelinedDispatch:
                    for source in l.static_range(self.kNumRanks):
                        store_words(
                            state.workspace_.control_,
                            self.Workspace.DirectPushPlanBaseOffset(
                                source, state.workspace_.rank_id_, plan_expert
                            ),
                            parity * 4,
                            pool_base + source_prefix,
                            1,
                            self.kSystemStore,
                            plan_valid,
                        )
                        source_prefix += l.where(plan_valid, source_counts[source], 0)
                else:
                    for source in range(self.kNumRanks):
                        store_words(
                            state.workspace_.control_,
                            self.Workspace.DirectPushPlanBaseOffset(
                                source, state.workspace_.rank_id_, plan_expert
                            ),
                            parity * 4,
                            pool_base + source_prefix,
                            1,
                            self.kSystemStore,
                            plan_valid,
                        )
                        source_prefix += lds_load_masked(
                            state.shm_.source_count
                            + source * self.kExpertsPerRank
                            + plan_expert,
                            plan_valid,
                        )
                pool_rows += group_gather(inclusive, 63, 64)
            pool_rows = first(pool_rows)
            arrival_masks = self.Workspace.L1PayloadArrivalMasks(
                state.workspace_, state.workspace_.rank_id_
            )
            for block_base in range(0, pool_rows // self.kSortedTokenBlock, 64):
                block = block_base + plan_lane
                plan_valid = block < pool_rows // self.kSortedTokenBlock
                store_words(
                    arrival_masks,
                    block * 4,
                    0,
                    0,
                    1,
                    self.kDeviceStore,
                    plan_valid,
                )
                store_words(
                    state.workspace_.local_,
                    self.Workspace.L2ArrivalMaskOffset(block),
                    0,
                    0,
                    1,
                    self.kDeviceStore,
                    plan_valid,
                )
        else:
            group_tid = (wid - 1) * 64 + wtid
            group_threads = (self.kThreads // 64 - 1) * 64
            route_count = state.num_tokens_ * self.kTopK
            if self.kPipelinedDispatch:
                self.IndexRoutesPipelined(state, group_tid, group_threads, route_count)
            else:
                for route_base in range(0, route_count, group_threads):
                    route = route_base + group_tid
                    expert = self.LoadInputExpert(state, route)
                    valid = (route < route_count) & (expert < self.kNumExperts)
                    ordinal = _native_call(
                        "when:memory.atomic.add.i32",
                        "i32",
                        ("p3", "i32", "i1"),
                        (state.shm_.expert_count + expert, 1, valid),
                        False,
                    )
                    store_words(
                        state.workspace_.local_,
                        self.Workspace.RouteIndexOffset(
                            expert // self.kExpertsPerRank,
                            expert % self.kExpertsPerRank,
                            ordinal,
                        ),
                        0,
                        route,
                        1,
                        self.kDeviceStore,
                        valid,
                    )
        complete_scoped_vmem()
        l.barrier()
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanReadyOffset(
                tid, parity, state.workspace_.rank_id_
            ),
            0,
            expected,
            1,
            self.kSystemStore,
            tid < self.kNumRanks,
        )
        store_words(
            state.workspace_.control_,
            self.Workspace.DirectPushEpochGateOffset(state.workspace_.rank_id_),
            0,
            state.current_epoch_,
            1,
            self.kSystemStore,
            tid == 0,
        )
        l.barrier()

    @device_method
    def PushPayload(
        self,
        state,
        producer_slot,
        tid,
        wid,
        wtid,
        parity,
        expected,
        kDispatchBlocks: l.constexpr,
    ):
        destination = producer_slot % self.kNumRanks
        wait_xgpu_signal_relaxed(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanReadyOffset(
                state.workspace_.rank_id_, parity, destination
            ),
            expected.to(l.int32),
        )
        l.barrier()
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(state.workspace_, state.current_epoch_, 0, 3, tid)
        if self.kInputBf16:
            self.WaitForQuantizedRows(state)
        # kPipelinedDispatch: every producer geometry splits an expert of 64
        # rows or more over its destination's producers, as 56 producers do
        # (with 192 producers at EP8 a hot expert's rows otherwise go from
        # one block).
        if (
            kDispatchBlocks == 56 or self.kPipelinedDispatch
        ) and kDispatchBlocks >= self.kNumRanks:
            kProducersPerDestination: l.constexpr = kDispatchBlocks // self.kNumRanks
            destination_producer = producer_slot // self.kNumRanks
            if wave_id() == 0:
                for i in l.static_range(self.kExpertsPerLane):
                    local_expert = i * 64 + wtid
                    valid = local_expert < self.kExpertsPerRank
                    expert = destination * self.kExpertsPerRank + local_expert
                    count = load_words(
                        state.workspace_.local_,
                        self.Workspace.SendCounterOffset(expert),
                        parity * 4,
                        1,
                        self.kPeerCoherent,
                        valid,
                    )
                    base = load_words(
                        state.workspace_.control_,
                        self.Workspace.DirectPushPlanBaseOffset(
                            state.workspace_.rank_id_, destination, local_expert
                        ),
                        parity * 4,
                        1,
                        self.kPeerCoherent,
                        valid,
                    )
                    lds_store_masked(
                        state.shm_.expert_count + local_expert, count, valid
                    )
                    lds_store_masked(
                        state.shm_.source_count + local_expert, base, valid
                    )
            l.barrier()
            if self.kListsAhead:
                self.PushListsAhead(
                    state,
                    destination,
                    destination_producer,
                    kProducersPerDestination,
                    tid,
                    wtid,
                )
                return
            for local_expert in range(self.kExpertsPerRank):
                plan = (
                    lds_load(state.shm_.expert_count + local_expert),
                    lds_load(state.shm_.source_count + local_expert),
                )
                workers = l.where(plan[0] >= 64, kProducersPerDestination, 1).to(
                    l.uint32
                )
                primary = local_expert % kProducersPerDestination
                active = l.where(
                    workers == 1,
                    destination_producer == primary,
                    destination_producer < workers,
                )
                if active:
                    worker = l.where(workers == 1, 0, destination_producer)
                    begin, end = (
                        plan[0] * worker // workers,
                        plan[0] * (worker + 1) // workers,
                    )
                    self.CopyPayloadRows(
                        state,
                        destination,
                        local_expert,
                        plan[1],
                        begin,
                        end,
                        tid,
                        wid,
                        wtid,
                    )
            return

        for task_index in range(producer_slot, self.kNumExperts, kDispatchBlocks):
            fallback_local_expert = task_index // self.kNumRanks
            plan = self.LoadPayloadPlan(
                state, destination, fallback_local_expert, parity, tid
            )
            self.CopyPayloadRows(
                state,
                destination,
                fallback_local_expert,
                plan[1],
                0,
                plan[0],
                tid,
                wid,
                wtid,
            )

    @device_method
    def LoadPayloadPlan(self, state, destination, local_expert, parity, tid):
        expert = destination * self.kExpertsPerRank + local_expert
        plan0 = self.LoadParityValue(
            state.workspace_.local_, self.Workspace.SendCounterOffset(expert), parity
        )
        plan1 = self.LoadParityValue(
            state.workspace_.control_,
            self.Workspace.DirectPushPlanBaseOffset(
                state.workspace_.rank_id_, destination, local_expert
            ),
            parity,
        )
        return plan0, plan1

    @device_method
    def CopyPayloadRows(
        self,
        state,
        destination,
        local_expert,
        pool_base,
        ordinal_begin,
        ordinal_end,
        tid,
        wid,
        wtid,
    ):
        rows = ordinal_end - ordinal_begin
        if self.kPipelinedDispatch:
            self.PushRowsPipelined(
                state, destination, local_expert, pool_base, ordinal_begin,
                ordinal_end, wtid,
            )
        elif rows >= self.kThreads // 64 * 2:
            for ordinal in range(
                ordinal_begin + wave_id(), ordinal_end, self.kThreads // 64
            ):
                route = BufferResource.LoadU32(
                    state.workspace_.local_,
                    self.Workspace.RouteIndexOffset(destination, local_expert, ordinal),
                    0,
                    self.kPeerCoherent,
                )
                self.CopyPayloadRow(
                    state, destination, pool_base + ordinal, route, wtid, 64, wtid == 0
                )
        else:
            for ordinal in range(ordinal_begin, ordinal_end):
                route = BufferResource.LoadU32(
                    state.workspace_.local_,
                    self.Workspace.RouteIndexOffset(destination, local_expert, ordinal),
                    0,
                    self.kPeerCoherent,
                )
                self.CopyPayloadRow(
                    state,
                    destination,
                    pool_base + ordinal,
                    route,
                    tid,
                    self.kThreads,
                    tid == 0,
                )
        complete_scoped_vmem()
        l.barrier()
        if self.Workspace.kTrace:
            # Sites 4/5 of a producer: its last list with rows (stores
            # complete, arrival bits sent).
            if rows > 0:
                self.Workspace.TraceStamp(
                    state.workspace_, state.current_epoch_, 0, 4, tid
                )
        first, end = pool_base + ordinal_begin, pool_base + ordinal_end
        arrival_masks = self.Workspace.L1PayloadArrivalMasks(
            state.workspace_, destination
        )
        for pool_block in tl.range(
            first // self.kSortedTokenBlock,
            (end + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock,
            loop_unroll_factor=1,
        ):
            prevent_loop_unroll()
            block_first = pool_block * self.kSortedTokenBlock
            lo = l.where(first > block_first, first - block_first, 0)
            block_end = block_first + self.kSortedTokenBlock
            hi = l.where(end < block_end, end - block_first, self.kSortedTokenBlock)
            high_mask = l.where(hi == 32, 0xFFFFFFFF, (1 << hi) - 1).to(l.uint32)
            low_mask = l.where(lo == 0, 0, (1 << lo) - 1).to(l.uint32)
            atomic_or(
                arrival_masks,
                pool_block * 4,
                0,
                high_mask & ~low_mask,
                BufferResource.kAtomicScopeSystem,
                tid == 0,
            )
        l.barrier()
        if self.Workspace.kTrace:
            if rows > 0:
                self.Workspace.TraceStamp(
                    state.workspace_, state.current_epoch_, 0, 5, tid
                )

    @device_method
    def CountRoutesPipelined(self, state, tid, route_count):
        """PopulateSendCounters' route count (kPipelinedDispatch): each
        thread's kRouteLoadsAhead routes' experts are loaded at once, then
        counted, instead of one load and its wait a route. The counts are
        the same."""
        for route_base in range(
            0, route_count, self.kThreads * self.kRouteLoadsAhead
        ):
            experts = ()
            for u in l.static_range(self.kRouteLoadsAhead):
                experts += (
                    self.LoadInputExpert(state, route_base + u * self.kThreads + tid),
                )
            for u in l.static_range(self.kRouteLoadsAhead):
                route = route_base + u * self.kThreads + tid
                _native_call(
                    "when:memory.atomic.add.i32",
                    "i32",
                    ("p3", "i32", "i1"),
                    (
                        state.shm_.expert_count + experts[u],
                        1,
                        (route < route_count) & (experts[u] < self.kNumExperts),
                    ),
                    False,
                )

    @device_method
    def IndexRoutesPipelined(self, state, group_tid, group_threads, route_count):
        """BuildDestinationPlan's route ordinals (kPipelinedDispatch): each
        thread's kRouteLoadsAhead routes' experts are loaded at once, then
        each claims its ordinal in its expert's list and stores its route
        there. Which ordinal a route gets may differ (it already depends on
        the waves' timing); every route is listed once, as before."""
        for route_base in range(
            0, route_count, group_threads * self.kRouteLoadsAhead
        ):
            experts = ()
            for u in l.static_range(self.kRouteLoadsAhead):
                experts += (
                    self.LoadInputExpert(
                        state, route_base + u * group_threads + group_tid
                    ),
                )
            for u in l.static_range(self.kRouteLoadsAhead):
                route = route_base + u * group_threads + group_tid
                expert = experts[u]
                valid = (route < route_count) & (expert < self.kNumExperts)
                ordinal = _native_call(
                    "when:memory.atomic.add.i32",
                    "i32",
                    ("p3", "i32", "i1"),
                    (state.shm_.expert_count + expert, 1, valid),
                    False,
                )
                store_words(
                    state.workspace_.local_,
                    self.Workspace.RouteIndexOffset(
                        expert // self.kExpertsPerRank,
                        expert % self.kExpertsPerRank,
                        ordinal,
                    ),
                    0,
                    route,
                    1,
                    self.kDeviceStore,
                    valid,
                )

    @device_method
    def LoadRouteIndex(self, state, destination, local_expert, ordinal, valid):
        """The route of ``destination``'s ``local_expert`` at ``ordinal`` (the
        owner's plan), in every lane of the wave; 0 where not ``valid``."""
        return load_words(
            state.workspace_.local_,
            self.Workspace.RouteIndexOffset(destination, local_expert, ordinal),
            0,
            1,
            self.kPeerCoherent,
            valid,
        )

    @device_method
    def LoadPayloadRow(self, state, route, vec_lane, valid):
        """``route``'s token row as CopyPayloadRow reads it, whole: lane
        ``vec_lane`` holds pieces ``vec_lane + 64 p`` (kRowPasses of them),
        lane 0 also the route weight. Nothing is read where not ``valid``."""
        source_token = route // self.kTopK
        source_row = (
            self.Workspace.InputTokensOffset() + source_token * self.kInputTokenBytes
        )
        pieces = ()
        for p in l.static_range(self.kRowPasses):
            vec = p * 64 + vec_lane
            piece_valid = valid & (vec < self.kRowVecs)
            if self.kInputBf16:
                value = load_words(
                    state.workspace_.local_,
                    source_row + vec * 16,
                    0,
                    4,
                    self.kPeerCoherent,
                    piece_valid,
                )
            elif self.kExternalInputs:
                value = load_words(
                    state.input_tokens_,
                    source_token * self.kInputTokenBytes + vec * 16,
                    0,
                    4,
                    BufferResource.kNone,
                    piece_valid,
                )
            else:
                value = load_words(
                    state.workspace_.local_,
                    source_row + vec * 16,
                    0,
                    4,
                    BufferResource.kNone,
                    piece_valid,
                )
            pieces += (value,)
        header_valid = valid & (vec_lane == 0)
        if self.kExternalInputs:
            weight = load_words(
                state.input_topk_weights_,
                route * 4,
                0,
                1,
                BufferResource.kNone,
                header_valid,
            )
        else:
            weight = load_words(
                state.workspace_.local_,
                self.Workspace.InputTokenTopKExpertWeightOffset() + route * 4,
                0,
                1,
                BufferResource.kNone,
                header_valid,
            )
        return pieces, weight

    @device_method
    def StorePayloadRow(self, state, destination, pool_index, route, row, vec_lane):
        """Store a LoadPayloadRow row, its weight and metadata at
        ``destination``'s pool row ``pool_index`` (wave-uniform): the bytes
        and scopes of CopyPayloadRow's stores, issued without branches."""
        pieces, weight = row
        destination_row = self.Workspace.L1TokenRows(
            state.workspace_, destination, pool_index, 1
        )
        for p in l.static_range(self.kRowPasses):
            vec = p * 64 + vec_lane
            _store_words_in_range(
                destination_row,
                vec * 16,
                pieces[p],
                4,
                self.kSystemStore,
                vec < self.kRowVecs,
            )
        header_owner = vec_lane == 0
        _store_words_in_range(
            self.Workspace.L1TokenWeights(state.workspace_, destination),
            pool_index * 4,
            weight,
            1,
            self.kSystemStore,
            header_owner,
        )
        _store_words_in_range(
            self.Workspace.TokenMetadata(state.workspace_, destination),
            pool_index * 8,
            (route, state.workspace_.rank_id_ + route * 0),
            2,
            self.kSystemStore,
            header_owner,
        )

    @device_method
    def PushRowsPipelined(
        self,
        state,
        destination,
        local_expert,
        pool_base,
        ordinal_begin,
        ordinal_end,
        wtid,
    ):
        """CopyPayloadRows' copies (kPipelinedDispatch), one row a wave: wave w
        copies ordinals ordinal_begin + w, + kThreads / 64, ... Each row is
        loaded whole one row ahead and its route two rows ahead, before the
        previous row's stores issue, so the wait that retires a row's stores
        to the peer (vmcnt counts loads and stores in order) comes after the
        next row's loads are in flight, once a row instead of before every
        16-byte piece: vLLM's fused EP dispatch holds the next token's row
        in registers while it stores the current one. The same bytes go to
        the same rows; the caller's completion wait and arrival bits follow.
        """
        kWaves: l.constexpr = self.kThreads // 64
        lanes = wtid < 64
        first_ordinal = ordinal_begin + wave_id()
        route = self.LoadRouteIndex(
            state, destination, local_expert, first_ordinal,
            lanes & (first_ordinal < ordinal_end),
        )
        next_route = self.LoadRouteIndex(
            state, destination, local_expert, first_ordinal + kWaves,
            lanes & (first_ordinal + kWaves < ordinal_end),
        )
        row = self.LoadPayloadRow(
            state, route, wtid, lanes & (first_ordinal < ordinal_end)
        )
        for ordinal in range(first_ordinal, ordinal_end, kWaves):
            later_route = self.LoadRouteIndex(
                state, destination, local_expert, ordinal + 2 * kWaves,
                lanes & (ordinal + 2 * kWaves < ordinal_end),
            )
            next_row = self.LoadPayloadRow(
                state, next_route, wtid, lanes & (ordinal + kWaves < ordinal_end)
            )
            self.StorePayloadRow(
                state, destination, pool_base + ordinal, route, row, wtid
            )
            route, next_route, row = next_route, later_route, next_row

    @device_method
    def ListShare(
        self,
        state,
        local_expert,
        destination_producer,
        kProducersPerDestination: l.constexpr,
    ):
        """PushPayload's split of ``local_expert``'s list (its plan in LDS):
        ``(active, pool_base, begin, end)`` of this producer's ordinals."""
        plan = (
            lds_load(state.shm_.expert_count + local_expert),
            lds_load(state.shm_.source_count + local_expert),
        )
        workers = l.where(plan[0] >= 64, kProducersPerDestination, 1).to(l.uint32)
        primary = local_expert % kProducersPerDestination
        active = l.where(
            workers == 1,
            destination_producer == primary,
            destination_producer < workers,
        )
        worker = l.where(workers == 1, 0, destination_producer)
        return (
            active,
            plan[1],
            plan[0] * worker // workers,
            plan[0] * (worker + 1) // workers,
        )

    @device_method
    def ListsWithRows(
        self,
        state,
        destination_producer,
        kProducersPerDestination: l.constexpr,
    ):
        """The local experts whose list gives this producer rows (ListShare's
        split, one expert a lane), as a wave-uniform 64-bit mask."""
        lane = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        local_expert = l.minimum(lane, self.kExpertsPerRank - 1)
        count = lds_load(state.shm_.expert_count + local_expert)
        workers = l.where(count >= 64, kProducersPerDestination, 1).to(l.uint32)
        primary = local_expert % kProducersPerDestination
        active = l.where(
            workers == 1,
            destination_producer == primary,
            destination_producer < workers,
        )
        worker = l.where(workers == 1, 0, destination_producer)
        rows = count * (worker + 1) // workers - count * worker // workers
        return first(amdgcn_ballot((lane < self.kExpertsPerRank) & active & (rows > 0)))

    @device_method
    def NextListIn(self, lists, start):
        """The first local expert of ``lists`` (ListsWithRows) from ``start``
        (at most kExpertsPerRank), or kExpertsPerRank when none is."""
        below = (l.full((), 1, l.uint64) << start.to(l.uint64)) - 1
        rest = lists & ~below
        return l.where(rest == 0, self.kExpertsPerRank, amdgcn_ctz64(rest)).to(
            l.uint32
        )

    @device_method
    def ListFirstRoutes(
        self,
        state,
        destination,
        local_expert,
        destination_producer,
        kProducersPerDestination: l.constexpr,
        wtid,
    ):
        """This wave's first two routes of ``local_expert``'s list share (none
        loaded where ``local_expert`` is kExpertsPerRank) and its range:
        ``(pool_base, begin, end, first, route, next_route, valid)``."""
        kWaves: l.constexpr = self.kThreads // 64
        lanes = wtid < 64
        valid = local_expert < self.kExpertsPerRank
        listed = l.minimum(local_expert, self.kExpertsPerRank - 1)
        _, pool_base, begin, end = self.ListShare(
            state, listed, destination_producer, kProducersPerDestination
        )
        first = begin + wave_id()
        route = self.LoadRouteIndex(
            state, destination, listed, first, lanes & valid & (first < end)
        )
        next_route = self.LoadRouteIndex(
            state,
            destination,
            listed,
            first + kWaves,
            lanes & valid & (first + kWaves < end),
        )
        return pool_base, begin, end, first, route, next_route, valid

    @device_method
    def PushListsAhead(
        self,
        state,
        destination,
        destination_producer,
        kProducersPerDestination: l.constexpr,
        tid,
        wtid,
    ):
        """PushPayload's lists with kListsAhead: the lists that give this
        producer rows, in local-expert order, each pushed as
        PushRowsPipelined pushes it and finished as CopyPayloadRows finishes
        it (its stores drained, then its blocks' arrival bits), with the next
        list's first row and the list after it's first two routes loaded
        before the current list's rows. vmcnt counts loads and stores in
        order: those routes were loaded before the previous drain and that row
        completes under the current list's stores, so a list starts with its
        first row in registers and pays no load round trip after the previous
        list's drain. A list that gives this producer no rows is skipped:
        CopyPayloadRows stored nothing for it and its arrival bits are 0. The
        same bytes go to the same rows and the same bits to the same blocks.
        """
        kWaves: l.constexpr = self.kThreads // 64
        lanes = wtid < 64
        lists = self.ListsWithRows(
            state, destination_producer, kProducersPerDestination
        )
        local_expert = self.NextListIn(lists, l.full((), 0, l.uint32))
        pool_base, begin, end, first, route, next_route, valid = self.ListFirstRoutes(
            state,
            destination,
            local_expert,
            destination_producer,
            kProducersPerDestination,
            wtid,
        )
        row = self.LoadPayloadRow(state, route, wtid, lanes & valid & (first < end))
        next_expert = self.NextListIn(
            lists, l.minimum(local_expert, self.kExpertsPerRank - 1) + 1
        )
        (
            ahead_base,
            ahead_begin,
            ahead_end,
            ahead_first,
            ahead_route,
            ahead_next_route,
            ahead_valid,
        ) = self.ListFirstRoutes(
            state,
            destination,
            next_expert,
            destination_producer,
            kProducersPerDestination,
            wtid,
        )
        while local_expert < self.kExpertsPerRank:
            # The list after next: its first two routes.
            later_expert = self.NextListIn(
                lists, l.minimum(next_expert, self.kExpertsPerRank - 1) + 1
            )
            (
                later_base,
                later_begin,
                later_end,
                later_first,
                later_list_route,
                later_list_next_route,
                later_valid,
            ) = self.ListFirstRoutes(
                state,
                destination,
                later_expert,
                destination_producer,
                kProducersPerDestination,
                wtid,
            )
            # The next list's first row, from routes loaded a list earlier.
            ahead_row = self.LoadPayloadRow(
                state,
                ahead_route,
                wtid,
                lanes & ahead_valid & (ahead_first < ahead_end),
            )
            # PushRowsPipelined's loop from its preloaded first row.
            for ordinal in range(first, end, kWaves):
                later_route = self.LoadRouteIndex(
                    state,
                    destination,
                    local_expert,
                    ordinal + 2 * kWaves,
                    lanes & (ordinal + 2 * kWaves < end),
                )
                next_row = self.LoadPayloadRow(
                    state, next_route, wtid, lanes & (ordinal + kWaves < end)
                )
                self.StorePayloadRow(
                    state, destination, pool_base + ordinal, route, row, wtid
                )
                route, next_route, row = next_route, later_route, next_row
            self.FinishList(state, destination, pool_base, begin, end, tid)
            local_expert, next_expert = next_expert, later_expert
            pool_base, begin, end, first = ahead_base, ahead_begin, ahead_end, ahead_first
            route, next_route, row = ahead_route, ahead_next_route, ahead_row
            ahead_base, ahead_begin, ahead_end, ahead_first = (
                later_base,
                later_begin,
                later_end,
                later_first,
            )
            ahead_route, ahead_next_route, ahead_valid = (
                later_list_route,
                later_list_next_route,
                later_valid,
            )

    @device_method
    def FinishList(self, state, destination, pool_base, ordinal_begin, ordinal_end, tid):
        """CopyPayloadRows' end for a list with rows (PushListsAhead): this
        wave's stores drained, then the list's blocks' arrival bits, exactly
        as CopyPayloadRows sends them."""
        complete_scoped_vmem()
        l.barrier()
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(state.workspace_, state.current_epoch_, 0, 4, tid)
        first, end = pool_base + ordinal_begin, pool_base + ordinal_end
        arrival_masks = self.Workspace.L1PayloadArrivalMasks(
            state.workspace_, destination
        )
        for pool_block in tl.range(
            first // self.kSortedTokenBlock,
            (end + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock,
            loop_unroll_factor=1,
        ):
            prevent_loop_unroll()
            block_first = pool_block * self.kSortedTokenBlock
            lo = l.where(first > block_first, first - block_first, 0)
            block_end = block_first + self.kSortedTokenBlock
            hi = l.where(end < block_end, end - block_first, self.kSortedTokenBlock)
            high_mask = l.where(hi == 32, 0xFFFFFFFF, (1 << hi) - 1).to(l.uint32)
            low_mask = l.where(lo == 0, 0, (1 << lo) - 1).to(l.uint32)
            atomic_or(
                arrival_masks,
                pool_block * 4,
                0,
                high_mask & ~low_mask,
                BufferResource.kAtomicScopeSystem,
                tid == 0,
            )
        l.barrier()
        if self.Workspace.kTrace:
            self.Workspace.TraceStamp(state.workspace_, state.current_epoch_, 0, 5, tid)

    @device_method
    def LoadInputExpert(self, state, route):
        if self.kExternalInputs:
            return BufferResource.LoadU32(
                state.input_topk_ids_, route * 4, 0, BufferResource.kNone
            )
        else:
            return BufferResource.LoadU32(
                state.workspace_.local_,
                self.Workspace.InputTokenTopKExpertIDOffset() + route * 4,
                0,
                BufferResource.kNone,
            )
