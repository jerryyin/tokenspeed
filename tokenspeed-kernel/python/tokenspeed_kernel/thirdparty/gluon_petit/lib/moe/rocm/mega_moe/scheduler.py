"""Assign rank-local expert work after dispatch publishes per-expert counts.

Each wave polls its expert counts, prefix-sums the required token blocks, then
maps a logical ticket to an expert, token block, and projection tile. Stage one
produces quantized intermediates; stage two consumes the same block ordering.
The M64 helpers pair adjacent blocks without crossing an expert boundary;
GetStage2WidePairWork does the same for the fused launch's eight-wave tickets
that share W2.
"""

from enum import IntEnum
from typing import NamedTuple

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    amdgcn_ballot,
    amdgcn_ctz64,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.host_device import host_device
from lib.tal.tensor_ops import first, group_gather, load_words, wave_inclusive_sum
from tokenspeed_kernel._triton import gl as l


class MegaMoEBlockPhase(IntEnum):
    kLinear1 = 0
    kLinear2 = 1


class Work(NamedTuple):
    phase: object
    expert_idx: object
    pool_block: object
    pool_row: object
    work_m: object
    tile: object


class SchedulerState(NamedTuple):
    workspace_: object
    expert_metadata_: object


class MegaMoETwoStageScheduler(DeviceTemplate):
    def __init__(self, Config):
        self._key = Config.cache_key
        self.Workspace = MegaMoEWorkspace(Config)
        self.kSortedTokenBlock = Config.kSortedTokenBlock
        self.kNumSMs, self.kNumRanks = Config.kNumSMs, Config.kNumRanks
        self.kNumExpertsPerRank = Config.kNumExperts // Config.kNumRanks
        self.kNumExpertsPerLane = (self.kNumExpertsPerRank + 63) // 64
        assert self.kNumExpertsPerLane <= 2
        # Stage-1 tiles a block: MegaMoEComputeInterConfig's computed columns
        # (a Petit decode mode), else every column.
        self.kLinear1Tiles = (
            getattr(Config, "kComputeInterDim", Config.kInterDim)
            // Config.kStage1GroupN
        )
        self.kLinear2Tiles = Config.kComputeHiddenSize // Config.kGroupN
        self.kStage1M = Config.kGroupM
        # MegaMoEStage1M128W8Config's claims by XCD and column tile
        # (GetStage1GroupedWork): 128-row blocks a group; 0 elsewhere.
        self.kStage1MGroup = getattr(Config, "kStage1MGroup", 0)
        if self.kStage1MGroup:
            # Its constants for 8 claim shards (one an XCD): column tiles
            # 8a + b, a group's G blocks, g = G / 8 a shard's own blocks.
            assert self.kStage1MGroup % 8 == 0
            self.kGroupedSlabs = self.kLinear1Tiles // 8
            self.kGroupedRest = self.kLinear1Tiles % 8
            self.kGroupedRestDiv = max(self.kGroupedRest, 1)
            self.kGroupedOwnBlocks = self.kStage1MGroup // 8
            self.kGroupedSlabClaims = self.kGroupedSlabs * self.kStage1MGroup
            self.kGroupedClaims = (
                self.kGroupedSlabClaims + self.kGroupedRest * self.kGroupedOwnBlocks
            )
        # Each expert's receive count and first pool block are two words, so
        # the count is bounded by the pool the capacity sizes, not a bit field:
        # every token of every rank may route to one expert.
        self.kExpertLaneMask = (1 << min(64, self.kNumExpertsPerRank)) - 1

    # One atomic word advertises a ready 64-row W13 block to helpers.
    # Live rows are nonzero, so even block zero of expert zero is distinct
    # from the cleared word. The owner retains its own copy until drained.
    @host_device
    def ReadyBlock(self, expert, pool_block, rows):
        return pool_block | (expert << 16) | (rows << 22)

    @host_device
    def ReadyPoolBlock(self, word):
        return word & 65535

    @host_device
    def ReadyExpert(self, word):
        return (word >> 16) & 63

    @host_device
    def ReadyRows(self, word):
        return word >> 22

    @host_device
    def ReadyTile(self, previous):
        return (previous - self.kLinear1Tiles) * 2

    @device_method
    def Construct(self, workspace):
        return SchedulerState(workspace, ())

    @device_method
    def FetchRecvSumPerExpert(self, state, wtid):
        """Wait for all dispatch producers and cache expert counts/block offsets.

        Each lane of ``expert_metadata_[i]`` holds expert ``i * 64 + lane``'s
        ``(receive count, first pool block)``.
        """
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        preceding_blocks = l.full((), 0, l.uint32)
        expert_metadata = ()
        for i in l.static_range(self.kNumExpertsPerLane):
            expert = i * 64 + wtid
            active = expert < self.kNumExpertsPerRank
            pending = active
            value = (
                l.full([64], 0, l.uint32, wtid.type.layout),
                l.full([64], 0, l.uint32, wtid.type.layout),
            )
            while first(amdgcn_ballot(pending)) != 0:
                current = load_words(
                    state.workspace_.local_,
                    expert * 8,
                    self.Workspace.RecvSumCounterOffset(0),
                    2,
                    BufferResource.kSC1Bit,
                    pending,
                )
                value = (
                    l.where(pending, current[0], value[0]),
                    l.where(pending, current[1], value[1]),
                )
                pending = active & (value[1] != self.kNumSMs * self.kNumRanks)
            blocks = (value[0] + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
            inclusive = wave_inclusive_sum(blocks)
            block_base = preceding_blocks + inclusive - blocks
            preceding_blocks += group_gather(inclusive, 63, 64)
            expert_metadata += ((value[0], block_base),)
        return SchedulerState(state.workspace_, expert_metadata)

    @device_method
    def ExpertMetadata(self, state, expert: l.constexpr):
        """Expert ``expert``'s ``(receive count, first pool block)``, wave-uniform."""
        tokens, block_base = state.expert_metadata_[expert // 64]
        return (
            first(group_gather(tokens, expert % 64, 64)),
            first(group_gather(block_base, expert % 64, 64)),
        )

    @device_method
    def ExpertTokens(self, state, expert):
        """Expert ``expert``'s receive count (a runtime, wave-uniform expert
        index; ExpertMetadata's count for a constexpr one), as
        GetStage1Work's M64 loop reads it."""
        lane_tokens = state.expert_metadata_[0][0]
        if self.kNumExpertsPerLane == 2:
            lane_tokens = l.where(
                expert < 64,
                state.expert_metadata_[0][0],
                state.expert_metadata_[1][0],
            )
        return first(group_gather(lane_tokens, expert % 64, 64))

    @device_method
    def Stage1Tickets(self, state, wtid):
        """The rank's stage-1 tickets: its experts' stage-1 blocks
        (``kStage1M`` rows each) by ``kLinear1Tiles`` column tiles, the
        tickets GetStage1Work / GetStage1GroupedWork map (wave-uniform)."""
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        total_blocks = l.full((), 0, l.uint32)
        for i in l.static_range(self.kNumExpertsPerLane):
            lane_tokens = state.expert_metadata_[i][0]
            lane_blocks = l.where(
                i * 64 + wtid < self.kNumExpertsPerRank,
                (lane_tokens + self.kStage1M - 1) // self.kStage1M,
                0,
            )
            total_blocks += first(group_gather(wave_inclusive_sum(lane_blocks), 63, 64))
        return total_blocks * self.kLinear1Tiles

    @device_method
    def EmptyWork(self):
        zero = l.full((), 0, l.uint32)
        return Work(zero, zero, zero, zero, zero, zero)

    @device_method
    def GetWork(self, state, wtid, logical_id):
        """Map a projection ticket to Work, returning false after the last tile."""
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        last_tokens, last_base = self.ExpertMetadata(state, self.kNumExpertsPerRank - 1)
        total_blocks = (
            last_base
            + (last_tokens + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
        )
        linear1_work = total_blocks * self.kLinear1Tiles
        if logical_id < linear1_work:
            phase = l.full((), 0, l.uint32)
            phase_id = logical_id
            tiles_per_block = l.full((), self.kLinear1Tiles, l.uint32)
            target_block = phase_id // tiles_per_block
        else:
            phase = l.full((), 1, l.uint32)
            phase_id = logical_id - linear1_work
            tiles_per_block = l.full((), self.kLinear2Tiles, l.uint32)
            target_block = phase_id // tiles_per_block
            if phase_id >= total_blocks * tiles_per_block:
                return False, self.EmptyWork()
        for i in l.static_range(self.kNumExpertsPerLane):
            lane_tokens, lane_base = state.expert_metadata_[i]
            lane_blocks = (
                lane_tokens + self.kSortedTokenBlock - 1
            ) // self.kSortedTokenBlock
            matches = (
                amdgcn_ballot(
                    (i * 64 + wtid < self.kNumExpertsPerRank)
                    & (lane_base <= target_block)
                    & (target_block < lane_base + lane_blocks)
                )
                & self.kExpertLaneMask
            )
            matches = first(matches)
            if matches != 0:
                expert = amdgcn_ctz64(matches)
                tokens = first(group_gather(lane_tokens, expert, 64))
                block_base = first(group_gather(lane_base, expert, 64))
                block_in_expert = target_block - block_base
                work = Work(
                    phase,
                    i * 64 + expert,
                    target_block,
                    target_block * self.kSortedTokenBlock,
                    l.minimum(
                        self.kSortedTokenBlock,
                        tokens - block_in_expert * self.kSortedTokenBlock,
                    ),
                    phase_id - target_block * tiles_per_block,
                )
                return True, work
        return False, self.EmptyWork()

    @device_method
    def GetStage1Work(self, state, wtid, logical_id):
        l.static_assert(
            self.kStage1M == 32 or self.kStage1M == 64 or self.kStage1M == 128
        )
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        target_stage1_block = logical_id // self.kLinear1Tiles
        tile = logical_id % self.kLinear1Tiles
        if self.kStage1M == self.kSortedTokenBlock:
            for i in l.static_range(self.kNumExpertsPerLane):
                lane_tokens, lane_base = state.expert_metadata_[i]
                lane_blocks = (
                    lane_tokens + self.kSortedTokenBlock - 1
                ) // self.kSortedTokenBlock
                matches = (
                    amdgcn_ballot(
                        (i * 64 + wtid < self.kNumExpertsPerRank)
                        & (lane_base <= target_stage1_block)
                        & (target_stage1_block < lane_base + lane_blocks)
                    )
                    & self.kExpertLaneMask
                )
                matches = first(matches)
                if matches != 0:
                    expert = amdgcn_ctz64(matches)
                    tokens = first(group_gather(lane_tokens, expert, 64))
                    block_base = first(group_gather(lane_base, expert, 64))
                    block_in_expert = target_stage1_block - block_base
                    return True, Work(
                        l.full((), 0, l.uint32),
                        i * 64 + expert,
                        target_stage1_block,
                        target_stage1_block * self.kSortedTokenBlock,
                        l.minimum(
                            self.kStage1M, tokens - block_in_expert * self.kStage1M
                        ),
                        tile,
                    )
            return False, self.EmptyWork()
        stage1_block_base = l.full((), 0, l.uint32)
        physical_block_base = l.full((), 0, l.uint32)
        expert = l.full((), 0, l.uint32)
        found = l.full((), False, l.int1)
        work = self.EmptyWork()
        while expert < self.kNumExpertsPerRank and not found:
            lane_tokens = state.expert_metadata_[0][0]
            if self.kNumExpertsPerLane == 2:
                lane_tokens = l.where(
                    expert < 64,
                    state.expert_metadata_[0][0],
                    state.expert_metadata_[1][0],
                )
            tokens = first(group_gather(lane_tokens, expert % 64, 64))
            stage1_blocks = (tokens + self.kStage1M - 1) // self.kStage1M
            physical_blocks = (
                tokens + self.kSortedTokenBlock - 1
            ) // self.kSortedTokenBlock
            if (
                stage1_block_base <= target_stage1_block
                and target_stage1_block < stage1_block_base + stage1_blocks
            ):
                block_in_expert = target_stage1_block - stage1_block_base
                pool_block = physical_block_base + block_in_expert * (
                    self.kStage1M // self.kSortedTokenBlock
                )
                found = l.full((), True, l.int1)
                work = Work(
                    l.full((), 0, l.uint32),
                    expert.to(l.uint32),
                    pool_block,
                    pool_block * self.kSortedTokenBlock,
                    l.minimum(self.kStage1M, tokens - block_in_expert * self.kStage1M),
                    tile,
                )
            stage1_block_base += stage1_blocks
            physical_block_base += physical_blocks
            expert += 1
        return found, work

    @device_method
    def GetStage1GroupedWork(self, state, wtid, logical_id, kShards: l.constexpr):
        """Map a stage-1 ticket of the 128-row tile (MegaMoEStage1M128W8Config)
        to Work, claimed by XCD and column tile; returns false after the last.

        ``logical_id`` is NextDynamicWork's ``shard + k * kShards``: claim k
        of shard (XCD) ``shard``, each shard's CTAs claiming from their own
        head. With N column tiles a block, N = 8a + b, the blocks run in
        groups of G = kStage1MGroup (g = G / 8 a shard): in each group, shard
        y takes column tiles y, y + 8, ..., y + 8(a - 1) of all G blocks
        (n-major, so the G blocks sharing one W13 tile run together on one
        XCD and its L2 fetches the tile once), then the last b tiles of its
        own g blocks (G y / 8 on); aG + bg claims a shard a group. The
        blocks past the last full group run in main's order, ticket
        ``shard + 8 u`` the u-th claim past a shard's grouped ones. Every
        (block, tile) is one claim of one shard (the CPU model,
        test_petit_prompt_stage1_m128_claims_cover_every_ticket_once), and
        each ticket's Work is GetStage1Work's for its block and tile.
        """
        l.static_assert(kShards == 8 and self.kStage1MGroup % kShards == 0)
        l.static_assert(self.kStage1M == 128)
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        kTiles: l.constexpr = self.kLinear1Tiles
        kSlabs: l.constexpr = self.kGroupedSlabs
        kRestDiv: l.constexpr = self.kGroupedRestDiv
        kGroup: l.constexpr = self.kStage1MGroup
        kOwnBlocks: l.constexpr = self.kGroupedOwnBlocks
        kSlabClaims: l.constexpr = self.kGroupedSlabClaims
        kGroupClaims: l.constexpr = self.kGroupedClaims
        total_blocks = l.full((), 0, l.uint32)
        for i in l.static_range(self.kNumExpertsPerLane):
            lane_tokens = state.expert_metadata_[i][0]
            lane_blocks = l.where(
                i * 64 + wtid < self.kNumExpertsPerRank,
                (lane_tokens + self.kStage1M - 1) // self.kStage1M,
                0,
            )
            total_blocks += first(group_gather(wave_inclusive_sum(lane_blocks), 63, 64))
        logical_id = logical_id.to(l.uint32)
        shard = logical_id % kShards
        claim = logical_id // kShards
        full_groups = total_blocks // kGroup
        grouped_claims = full_groups * kGroupClaims
        if claim < grouped_claims:
            group = claim // kGroupClaims
            in_group = claim - group * kGroupClaims
            if in_group < kSlabClaims:
                target_stage1_block = group * kGroup + in_group % kGroup
                tile = shard + kShards * (in_group // kGroup)
            else:
                rest = in_group - kSlabClaims
                target_stage1_block = (
                    group * kGroup + shard * kOwnBlocks + rest // kRestDiv
                )
                tile = kSlabs * kShards + rest % kRestDiv
        else:
            tail = shard + kShards * (claim - grouped_claims)
            target_stage1_block = full_groups * kGroup + tail // kTiles
            tile = tail % kTiles
        stage1_block_base = l.full((), 0, l.uint32)
        physical_block_base = l.full((), 0, l.uint32)
        expert = l.full((), 0, l.uint32)
        found = l.full((), False, l.int1)
        work = self.EmptyWork()
        while expert < self.kNumExpertsPerRank and not found:
            lane_tokens = state.expert_metadata_[0][0]
            if self.kNumExpertsPerLane == 2:
                lane_tokens = l.where(
                    expert < 64,
                    state.expert_metadata_[0][0],
                    state.expert_metadata_[1][0],
                )
            tokens = first(group_gather(lane_tokens, expert % 64, 64))
            stage1_blocks = (tokens + self.kStage1M - 1) // self.kStage1M
            physical_blocks = (
                tokens + self.kSortedTokenBlock - 1
            ) // self.kSortedTokenBlock
            if (
                stage1_block_base <= target_stage1_block
                and target_stage1_block < stage1_block_base + stage1_blocks
            ):
                block_in_expert = target_stage1_block - stage1_block_base
                pool_block = physical_block_base + block_in_expert * (
                    self.kStage1M // self.kSortedTokenBlock
                )
                found = l.full((), True, l.int1)
                work = Work(
                    l.full((), 0, l.uint32),
                    expert.to(l.uint32),
                    pool_block,
                    pool_block * self.kSortedTokenBlock,
                    l.minimum(self.kStage1M, tokens - block_in_expert * self.kStage1M),
                    tile,
                )
            stage1_block_base += stage1_blocks
            physical_block_base += physical_blocks
            expert += 1
        return found, work

    @device_method
    def GetStage2Work(self, state, wtid, stage2_id):
        last_tokens, last_base = self.ExpertMetadata(state, self.kNumExpertsPerRank - 1)
        total_blocks = (
            last_base
            + (last_tokens + self.kSortedTokenBlock - 1) // self.kSortedTokenBlock
        )
        return self.GetWork(state, wtid, total_blocks * self.kLinear1Tiles + stage2_id)

    @device_method
    def GetStage2WideWork(self, state, wtid, stage2_id):
        """Map a stage-two ticket of the eight-wave fused launch to one 32-row
        block and two adjacent W2 column tiles (``tile`` the first, even).

        Tickets run block-major as GetStage2Work's, one per tile pair;
        returns false after the last block's last pair.
        """
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        kTilePairs: l.constexpr = self.kLinear2Tiles // 2
        target_block = stage2_id // kTilePairs
        tile = (stage2_id % kTilePairs) * 2
        for i in l.static_range(self.kNumExpertsPerLane):
            lane_tokens, lane_base = state.expert_metadata_[i]
            lane_blocks = (
                lane_tokens + self.kSortedTokenBlock - 1
            ) // self.kSortedTokenBlock
            matches = (
                amdgcn_ballot(
                    (i * 64 + wtid < self.kNumExpertsPerRank)
                    & (lane_base <= target_block)
                    & (target_block < lane_base + lane_blocks)
                )
                & self.kExpertLaneMask
            )
            matches = first(matches)
            if matches != 0:
                expert = amdgcn_ctz64(matches)
                tokens = first(group_gather(lane_tokens, expert, 64))
                block_base = first(group_gather(lane_base, expert, 64))
                block_in_expert = target_block - block_base
                return True, Work(
                    l.full((), 1, l.uint32),
                    i * 64 + expert,
                    target_block,
                    target_block * self.kSortedTokenBlock,
                    l.minimum(
                        self.kSortedTokenBlock,
                        tokens - block_in_expert * self.kSortedTokenBlock,
                    ),
                    tile,
                )
        return False, self.EmptyWork()

    @device_method
    def GetStage2WidePairWork(self, state, wtid, stage2_id):
        """Map a stage-two ticket of the eight-wave fused launch that shares
        W2 across an expert's blocks (PR 6's shared W2 options) to up
        to two adjacent 32-row blocks of one expert by two adjacent W2 column
        tiles (``tile`` the first, even).

        Tickets run pair-major: ``stage2_id // (kLinear2Tiles // 2)`` is the
        pair of blocks (an expert's blocks 2p and 2p + 1, never crossing an
        expert: the rows of one 64-row stage-1 tile), the remainder the tile
        pair. ``work_m`` is the pair's rows, up to 64; returns false after the
        last pair's last tile pair.
        """
        wtid = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        return self.GetStage2WidePairWorkAt(state, wtid, stage2_id)

    @device_method
    def GetStage2WidePairWorkAt(self, state, wtid, stage2_id):
        """GetStage2WidePairWork with the wave's lane index ``wtid`` given
        (a 64-lane tensor of GetStage2WidePairWork's layout): the prompt
        rows' claimed stage two passes one its loop cannot hoist."""
        kPairRows: l.constexpr = 2 * self.kSortedTokenBlock
        kTilePairs: l.constexpr = self.kLinear2Tiles // 2
        target_pair = stage2_id // kTilePairs
        tile = (stage2_id % kTilePairs) * 2
        preceding_pairs = l.full((), 0, l.uint32)
        for i in l.static_range(self.kNumExpertsPerLane):
            lane_tokens, lane_base = state.expert_metadata_[i]
            active = i * 64 + wtid < self.kNumExpertsPerRank
            lane_pairs = l.where(active, (lane_tokens + kPairRows - 1) // kPairRows, 0)
            inclusive = wave_inclusive_sum(lane_pairs)
            pair_base = preceding_pairs + inclusive - lane_pairs
            matches = (
                amdgcn_ballot(
                    active
                    & (pair_base <= target_pair)
                    & (target_pair < pair_base + lane_pairs)
                )
                & self.kExpertLaneMask
            )
            matches = first(matches)
            if matches != 0:
                expert = amdgcn_ctz64(matches)
                tokens = first(group_gather(lane_tokens, expert, 64))
                block_base = first(group_gather(lane_base, expert, 64))
                pair_in_expert = target_pair - first(
                    group_gather(pair_base, expert, 64)
                )
                pool_block = block_base + 2 * pair_in_expert
                return True, Work(
                    l.full((), 1, l.uint32),
                    i * 64 + expert,
                    pool_block,
                    pool_block * self.kSortedTokenBlock,
                    l.minimum(kPairRows, tokens - pair_in_expert * kPairRows),
                    tile,
                )
            preceding_pairs += first(group_gather(inclusive, 63, 64))
        return False, self.EmptyWork()

    @host_device
    def JointStart(self, blocks, die):
        return blocks * die // 8

    @host_device
    def JointLength(self, blocks, die, multi):
        if multi:
            count = self.JointStart(blocks, die + 1) - self.JointStart(blocks, die)
            return count * (self.kLinear1Tiles + self.kLinear2Tiles // 2)
        prefix = blocks * self.kLinear1Tiles
        if prefix > self.kNumSMs:
            return (self.kNumSMs + 7 - die) // 8
        return (prefix + 7 - die) // 8

    @host_device
    def JointIndex(self, blocks, die, slot, multi):
        # Translate to one phase-major index over the rank. The short-list
        # prefix consists entirely of independent W13 work.
        if not multi:
            return slot * 8 + die
        start = self.JointStart(blocks, die)
        first = (self.JointStart(blocks, die + 1) - start) * self.kLinear1Tiles
        if slot < first:
            return start * self.kLinear1Tiles + slot
        return (
            blocks * self.kLinear1Tiles
            + start * (self.kLinear2Tiles // 2)
            + slot
            - first
        )

    @device_method
    def JointBlocks(self, state):
        tokens = state.expert_metadata_[0][0]
        counts = (tokens + 63) // 64
        blocks = first(group_gather(wave_inclusive_sum(counts), 63, 64))
        return blocks, first(amdgcn_ballot(tokens > 64)) != 0

    @device_method
    def JointWork(self, state, wtid, index, blocks):
        # The two projections use exactly the same 64-row pairs. Reuse
        # the wave prefix scan and ballot even for W13.
        first = blocks * self.kLinear1Tiles
        down = index >= first
        cols = l.where(down, self.kLinear2Tiles // 2, self.kLinear1Tiles).to(l.uint32)
        offset = l.where(down, index - first, index)
        block = offset // cols
        tile = offset % cols
        valid, pair = self.GetStage2WidePairWork(
            state, wtid, block * (self.kLinear2Tiles // 2)
        )
        return Work(
            down.to(l.uint32),
            pair.expert_idx,
            pair.pool_block,
            pair.pool_row,
            pair.work_m,
            l.where(down, tile * 2, tile),
        )
