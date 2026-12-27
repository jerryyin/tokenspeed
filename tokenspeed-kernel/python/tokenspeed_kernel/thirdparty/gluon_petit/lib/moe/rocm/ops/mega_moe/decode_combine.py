"""Petit's decode combine: the combine inside the fused stage 1 + stage 2 launch.

A decode call the decode modes cover (``mega_moe.PETIT_DECODE_REGIONS``) runs
dispatch, stage one and stage two in one launch, ``MegaMoEStage12``, and then
``MegaMoECombine`` (128 CTAs: a grid sync, the cross-rank epoch handoff, the
FP32 sum of each token's returned routes), after ``gluon.py``'s
``_zero_padded_moe_rows_kernel`` has cleared a padded replay's filler rows.
``PETIT_DECODE_COMBINE_REGIONS`` (``mega_moe.py``) runs both of those inside
the stage-1 launch instead (``MegaMoEStage12Combine``), as vLLM's fused EP MoE
ends its one launch, without holding the CUs to the end of the launch:

1. Each stage-two ticket returns its rows with system-scope write-through
   stores (``kRouteStoreAux = kSC0Bit | kSC1Bit``: the same values to the same
   bytes as main's non-temporal ones). After its last ticket every wave of a
   CTA drains its own stores (``s_waitcnt vmcnt(0)``), so they are complete at
   the source ranks before the CTA is counted.
2. The CTA adds the tickets it ran to the rank's finish count with one
   agent-scope atomic (local grid-sync slot ``kFinishTicketSlot``). The add
   that reaches the call's tickets (``Stage2Tickets``, from the per-expert
   counts every CTA cached) is the rank's last: it returns the count to zero
   and stores the call's epoch into every rank's finish signal (the
   ``XGpuEpochSignal`` words ``MegaMoECombine`` uses, so a rank whose call takes
   the separate combine pairs with it); a call without tickets is signalled by
   CTA 0. The count is of work, not of CTAs, so no CTA ever waits for another
   CTA of its rank to become resident (the top3 campaign's ``r6-petit2``: a
   count of CTAs held the rank's signal behind a CU another queue's spinning
   workgroup kept).
3. The CTA takes its arrival index from a second count (slot
   ``kArrivalSlot``, returned to zero by the launch's last arrival). The first
   ``kGridBlocks - kReducers`` CTAs to arrive leave the launch at once, so
   their CUs take the other queues' work (the forked shared expert's split-K
   reduce, SwiGLU and down GEMM) from the moment their last ticket is done, as
   they do beside today's separate combine. The last ``kReducers`` arrivals
   are the reducers, indices 0..kReducers-1 in arrival order: each zeroes its
   share of the padded replay's filler rows (rows ``num_tokens`` to
   ``padded_tokens``, BF16 +0.0 as the zeroing launch stores them), waits for
   every rank's finish signal and sums its share of the tokens' routes with
   ``SourceRouteReducer`` over a grid of ``kReducers`` CTAs. With
   ``kReducers`` = 128, the separate combine's grid, the reducers hold the
   CUs the separate combine's CTAs held, for the same wait (the slowest rank's
   stage two); the top3 campaign's fused combine (``TOKENSPEED_PETIT_FUSED_COMBINE=2``)
   kept all 256 CTAs to the end and exposed the shared expert's tail
   (``r7-sx``: +33.8 us a layer).

No CTA waits for another CTA of its rank: a reducer waits only for the ranks'
signals, which each rank's last ticket sends, and every ticket is held by a
resident CTA (stage two's tickets are taken dynamically). The launch ends with
its last reducer, so stream order keeps the next call (and its returns into
this rank's route rows) behind every read of this call's routes, as
``MegaMoECombine``'s end does. The counts return to zero inside the launch
(the workspace's local area starts zeroed), so a captured graph replays them
from zero every time. Outputs equal the separate combine's bit for bit: each
token's routes are summed in route order by one wave whatever the grid, and
the filler rows hold +0.0.
"""

from lib.gemm.rocm.intrinsics import BufferResource, lds_load, lds_store_masked
from lib.moe.rocm.comm.barrier import (
    complete_scoped_vmem,
    system_fence_release,
    wait_tensor_signal,
    wave_barrier,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.ops.mega_moe.route_output import SourceRouteReducer
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.tensor_ops import (
    atomic_add,
    first,
    group_gather,
    is_first_thread,
    store_vector4,
    store_words,
    wave_id,
    wave_inclusive_sum,
)
from tokenspeed_kernel._triton import gl as l

# The route-output stores of a launch that runs the decode combine.
kDecodeCombineRouteStoreAux = BufferResource.kSC0Bit | BufferResource.kSC1Bit

# Stage two's ticket kinds (MegaMoETwoStageCommComputeKernel.ComputeStage2Fused):
# a 32-row block by one W2 tile (four-wave stage-1 tiles), a block by two W2
# tiles (eight-wave), and an expert's pair of blocks by two W2 tiles (eight-wave
# with PR 6's shared W2).
kTicketsBlockTile, kTicketsBlockTilePair, kTicketsPairTilePair = 0, 1, 2


class MegaMoEDecodeCombine(DeviceTemplate):
    # Grid-sync slots of the rank's local area no kernel syncs on
    # (MegaMoECombineKernel's grid sync takes slot 4).
    kFinishTicketSlot, kArrivalSlot = 2, 3

    def __init__(
        self, Config, Scheduler, kTicketKind, kGridBlocks, kBlockThreads, kReducers
    ):
        self._key = (
            Config.cache_key,
            Scheduler.cache_key,
            kTicketKind,
            kGridBlocks,
            kBlockThreads,
            kReducers,
        )
        self.Config, self.Scheduler = Config, Scheduler
        self.Workspace = MegaMoEWorkspace(Config)
        assert kTicketKind in (
            kTicketsBlockTile,
            kTicketsBlockTilePair,
            kTicketsPairTilePair,
        )
        assert 0 < kReducers <= kGridBlocks and kBlockThreads % 64 == 0
        assert self.kArrivalSlot < self.Workspace.kMaxGridSyncSlots
        assert 4 not in (self.kFinishTicketSlot, self.kArrivalSlot)
        self.kTicketKind = kTicketKind
        self.kPairTickets = kTicketKind == kTicketsPairTilePair
        self.kTilePairTickets = kTicketKind == kTicketsBlockTilePair
        self.kGridBlocks, self.kReducers = kGridBlocks, kReducers
        self.kThreads, self.kNumRanks = kBlockThreads, Config.kNumRanks
        # The separate combine's reducer, over the reducers' grid: one wave
        # sums a token's routes in route order whatever the grid.
        self.Reducer = SourceRouteReducer(Config, kReducers, kBlockThreads, True)
        self.kElementsPerVec = 8

    @device_method
    def Stage2Tickets(self, state):
        """The call's stage-two tickets on this rank, as ComputeStage2Fused's
        queue hands them out (every CTA computes the same count from the
        per-expert counts the scheduler cached)."""
        kBlockRows: l.constexpr = self.Scheduler.kSortedTokenBlock
        kTiles: l.constexpr = self.Scheduler.kLinear2Tiles
        if self.kPairTickets:
            wtid = l.arange(
                0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
            ).to(l.uint32)
            kPairRows: l.constexpr = 2 * kBlockRows
            pairs = l.full((), 0, l.uint32)
            for i in l.static_range(self.Scheduler.kNumExpertsPerLane):
                lane_tokens, lane_base = state.expert_metadata_[i]
                active = i * 64 + wtid < self.Scheduler.kNumExpertsPerRank
                lane_pairs = l.where(
                    active, (lane_tokens + kPairRows - 1) // kPairRows, 0
                )
                inclusive = wave_inclusive_sum(lane_pairs)
                pairs += first(group_gather(inclusive, 63, 64))
            total = pairs * (kTiles // 2)
        else:
            last_tokens, last_base = self.Scheduler.ExpertMetadata(
                state, self.Scheduler.kNumExpertsPerRank - 1
            )
            blocks = last_base + (last_tokens + kBlockRows - 1) // kBlockRows
            if self.kTilePairTickets:
                total = blocks * (kTiles // 2)
            else:
                total = blocks * kTiles
        return total.to(l.uint32)

    @device_method
    def ZeroRows(
        self, output, first_row, end_row, output_row_stride, reducer, wid, wtid
    ):
        """Store BF16 +0.0 into rows ``first_row`` to ``end_row`` (not
        included) of ``output`` (rows of ``output_row_stride`` elements, every
        element of the row as ``_zero_padded_moe_rows_kernel`` clears it), 16
        bytes a thread over the reducers' grid."""
        first_row = (l.full((), 0, l.uint32) + first_row).to(l.uint32)
        end_row = (l.full((), 0, l.uint32) + end_row).to(l.uint32)
        output_row_stride = (l.full((), 0, l.uint32) + output_row_stride).to(l.uint32)
        kWarpsPerBlock: l.constexpr = self.kThreads // 64
        kGridThreads: l.constexpr = self.kReducers * self.kThreads
        row_vecs = output_row_stride // self.kElementsPerVec
        vecs = (end_row - l.minimum(first_row, end_row)) * row_vecs
        thread = (reducer * kWarpsPerBlock + wid) * 64 + wtid
        zero = wtid * 0
        for vec_base in range(0, vecs, kGridThreads):
            index = vec_base + thread
            row = first_row + index // row_vecs
            vec_col = index % row_vecs
            store_vector4(
                output.to(l.pointer_type(l.uint32)) + (row * row_vecs + vec_col) * 4,
                (zero, zero, zero, zero),
                index < vecs,
            )

    @device_method
    def Finish(
        self,
        workspace,
        state,
        word,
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
    ):
        """End a CTA's part of the launch after its last stage-two ticket
        (``done`` tickets run): drain, count, signal (the rank's last), then
        leave or, as one of the last ``kReducers`` arrivals, zero the filler
        rows, wait for every rank and reduce. ``word`` is one LDS word the
        CTA's stage-two loop no longer uses; ``dispatch_epoch`` the call's
        epoch from this CTA's own dispatch (TokenDispatch.Run's register, so a
        CTA without tickets never publishes the previous call's)."""
        complete_scoped_vmem()
        l.barrier()
        total = self.Stage2Tickets(state)
        done = (l.full((), 0, l.uint32) + done).to(l.uint32)
        leader = is_first_thread(tid)
        count_offset = (
            self.Workspace.GridSyncBarrierOffset() + self.kFinishTicketSlot * 4
        )
        arrival_offset = self.Workspace.GridSyncBarrierOffset() + self.kArrivalSlot * 4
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
        arrival = atomic_add(
            workspace.local_,
            arrival_offset,
            0,
            1,
            BufferResource.kAtomicScopeAgent,
            leader,
        ).to(l.uint32)
        # The launch's last arrival returns the arrival count to zero.
        atomic_add(
            workspace.local_,
            arrival_offset,
            0,
            l.full((), 0, l.uint32) - self.kGridBlocks,
            BufferResource.kAtomicScopeAgent,
            leader & (arrival == self.kGridBlocks - 1),
        )
        lds_store_masked(
            word + l.full(tid.shape, 0, l.uint32, tid.type.layout),
            (arrival << 1) | last.to(l.uint32),
            leader,
        )
        l.barrier()
        packed = lds_load(word)
        is_last = (packed & 1) != 0
        arrival = packed >> 1
        if wave_id() == 0:
            if is_last:
                system_fence_release()
                store_words(
                    workspace.control_,
                    self.Workspace.XGpuEpochSignalOffset(tid, workspace.rank_id_),
                    0,
                    dispatch_epoch,
                    1,
                    BufferResource.kSC0Bit | BufferResource.kSC1Bit,
                    tid < self.kNumRanks,
                )
            wave_barrier()
        if arrival >= self.kGridBlocks - self.kReducers:
            reducer = arrival - (self.kGridBlocks - self.kReducers)
            self.ZeroRows(
                out, num_tokens, padded_tokens, output_row_stride, reducer, wid, wtid
            )
            if wave_id() == 0:
                peer = l.arange(
                    0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
                ).to(l.uint32)
                wait_tensor_signal(
                    workspace.control_,
                    self.Workspace.XGpuEpochSignalOffset(workspace.rank_id_, peer),
                    dispatch_epoch,
                    peer < self.kNumRanks,
                    True,
                )
                wave_barrier()
            l.barrier()
            self.Reducer.Run(
                workspace, out, num_tokens, output_row_stride, reducer, wid, wtid
            )
