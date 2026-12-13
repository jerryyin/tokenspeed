"""Native destination route writeback and source-rank FP32 combine."""

from typing import NamedTuple

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    amdgcn_cvt_pk_bf16_f32,
    amdgcn_pk_add_f32,
    amdgcn_readfirstlane,
    lds_load,
    lds_load_vector,
)
from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
from lib.moe.rocm.ops.op_stages import TwoStageStage2Epilogue
from lib.tal.device import DeviceTemplate, device_method
from lib.tal.tensor_ops import load_words, store_vector4, store_words
from tokenspeed_kernel._triton import gl as l


class Context(NamedTuple):
    workspace: object
    pool_base: object
    work_m: object


class MegaMoETwoStage2Epilogue(TwoStageStage2Epilogue):
    def __init__(self, TileSchedule, kWriteThrough=False):
        super().__init__(TileSchedule)
        self.Workspace = MegaMoEWorkspace(self.Config)
        self.kPayloadLoadAux = (
            BufferResource.kSC1Bit
            if self.Config.kNumRanks > 1
            else BufferResource.kNone
        )
        # kWriteThrough (TOKENSPEED_PETIT_FUSED_COMBINE=2): the returned rows
        # are system-scope write-through stores (sc0 sc1) of 16 bytes a lane,
        # as vLLM's fused EP kernel's GEMM2 epilogue stores them
        # (WriteBackWriteThrough), so a drain of the CTA's own stores, not an
        # L2 write-back, completes them for the peers.
        self.kWriteThrough = kWriteThrough
        self.kReturnStoreAux = (
            BufferResource.kSC0Bit | BufferResource.kSC1Bit
            if kWriteThrough
            else BufferResource.kNTBit
        )
        if kWriteThrough:
            self._key = (self._key, "write_through")

    @device_method
    def LoadRouteWeights(self, context, wtid):
        weights = self.Workspace.L1TokenWeights(
            context.workspace, context.workspace.rank_id_
        )
        offset = context.pool_base * 4
        lane = wtid % 16
        packed = (
            BufferResource.LoadU32(weights, lane * 4, offset, self.kPayloadLoadAux),
            BufferResource.LoadU32(
                weights, (lane + 16) * 4, offset, self.kPayloadLoadAux
            ),
        )
        return packed[0].to(l.float32, bitcast=True), packed[1].to(
            l.float32, bitcast=True
        )

    @device_method
    def WriteBackWriteThrough(self, context, shm, tile_col, wid, wtid):
        """WriteBack's rows as 16-byte write-through stores (kWriteThrough):
        lane ``i`` of the row's wave stores the row's BF16 columns
        ``8 i`` to ``8 i + 7`` of the tile (an LDS read of 16 bytes), the
        same bytes to the same addresses as WriteBack's 4-byte stores."""
        output = shm.to(l.pointer_type(l.uint32))
        row_bytes: l.constexpr = self.Config.kHiddenSize * 2
        kLanes: l.constexpr = self.kTileCols // 8
        l.static_assert(kLanes <= 64)
        token_metadata = self.Workspace.TokenMetadata(
            context.workspace, context.workspace.rank_id_
        )
        lane = l.minimum(wtid, kLanes - 1)
        for row_group in l.static_range(self.kTileRows // self.kNumWarps):
            row = wid + row_group * self.kNumWarps
            valid = row < context.work_m
            metadata = load_words(
                token_metadata,
                0,
                (context.pool_base + row) * 8,
                2,
                self.kPayloadLoadAux,
                valid,
            )
            src_rank = amdgcn_readfirstlane(metadata[1])
            token_topk_idx = amdgcn_readfirstlane(metadata[0])
            output_row = self.Workspace.RouteOutputRows(
                context.workspace, src_rank, token_topk_idx, 1
            )
            output_row = BufferResource.WithRange(
                output_row, l.where(valid, row_bytes, 0)
            )
            words = lds_load_vector(
                output + row * (self.kTileCols // 2) + lane * 4, "v4i32"
            )
            store_words(
                output_row,
                tile_col * 2 + lane * 16,
                0,
                words,
                4,
                self.kReturnStoreAux,
                wtid < kLanes,
            )

    @device_method
    def WriteBack(self, context, shm, tile_col, wid, wtid):
        if self.kWriteThrough:
            self.WriteBackWriteThrough(context, shm, tile_col, wid, wtid)
            return
        output = shm.to(l.pointer_type(l.uint32))
        row_bytes: l.constexpr = self.Config.kHiddenSize * 2
        token_metadata = self.Workspace.TokenMetadata(
            context.workspace, context.workspace.rank_id_
        )
        for row_group in l.static_range(self.kTileRows // self.kNumWarps):
            # Each wave writes one row at a time, so the row's source rank is
            # wave-uniform and the row takes its own buffer resource.
            row = wid + row_group * self.kNumWarps
            valid = row < context.work_m
            metadata = load_words(
                token_metadata,
                0,
                (context.pool_base + row) * 8,
                2,
                self.kPayloadLoadAux,
                valid,
            )
            src_rank = amdgcn_readfirstlane(metadata[1])
            token_topk_idx = amdgcn_readfirstlane(metadata[0])
            output_row = self.Workspace.RouteOutputRows(
                context.workspace, src_rank, token_topk_idx, 1
            )
            output_row = BufferResource.WithRange(
                output_row, l.where(valid, row_bytes, 0)
            )
            for col_half in l.static_range(2):
                pair_col = col_half * 64 + wtid
                value = lds_load(output + row * (self.kTileCols // 2) + pair_col)
                col = tile_col + pair_col * 2
                BufferResource.StoreU32(
                    output_row, col * 2, 0, value, self.kReturnStoreAux
                )


class MegaMoETwoStage2WideEpilogue(MegaMoETwoStage2Epilogue):
    """The stage-2 epilogue of an eight-wave ticket: one 32-row block by two
    adjacent 256-column W2 tiles, waves 0-3 the first tile and 4-7 the second.

    Each wave's accumulators, bias, route weight and BF16 conversion are the
    four-wave epilogue's for its 64 columns; only the LDS staging tile is
    512 columns wide and the write-back covers both tiles. Used by the fused
    stage 1 + stage 2 launch (TOKENSPEED_PETIT_FUSED_STAGE2) of eight-wave
    stage-1 tiles.
    """

    def __init__(self, TileSchedule, kWriteThrough=False):
        super().__init__(TileSchedule, kWriteThrough)
        self._key = (TileSchedule.cache_key, "wide") + (
            ("write_through",) if kWriteThrough else ()
        )
        self.kNumWarps, self.kTileCols = 8, 2 * self.Config.kGroupN
        self.kOutputWords = self.kTileRows * self.kTileCols // 2
        self.kShmWords = self.kOutputWords + 2 * self.kTileRows
        assert self.kTileCols == 512

    @device_method
    def WriteBack(self, context, shm, tile_col, wid, wtid):
        if self.kWriteThrough:
            self.WriteBackWriteThrough(context, shm, tile_col, wid, wtid)
            return
        output = shm.to(l.pointer_type(l.uint32))
        row_bytes: l.constexpr = self.Config.kHiddenSize * 2
        token_metadata = self.Workspace.TokenMetadata(
            context.workspace, context.workspace.rank_id_
        )
        for row_group in l.static_range(self.kTileRows // self.kNumWarps):
            row = wid + row_group * self.kNumWarps
            valid = row < context.work_m
            metadata = load_words(
                token_metadata,
                0,
                (context.pool_base + row) * 8,
                2,
                self.kPayloadLoadAux,
                valid,
            )
            src_rank = amdgcn_readfirstlane(metadata[1])
            token_topk_idx = amdgcn_readfirstlane(metadata[0])
            output_row = self.Workspace.RouteOutputRows(
                context.workspace, src_rank, token_topk_idx, 1
            )
            output_row = BufferResource.WithRange(
                output_row, l.where(valid, row_bytes, 0)
            )
            for col_part in l.static_range(self.kTileCols // 128):
                pair_col = col_part * 64 + wtid
                value = lds_load(output + row * (self.kTileCols // 2) + pair_col)
                col = tile_col + pair_col * 2
                BufferResource.StoreU32(
                    output_row, col * 2, 0, value, self.kReturnStoreAux
                )


class SourceRouteReducer(DeviceTemplate):
    """Read each local token's returned routes with system-coherent loads.

    If ``kReduceRoutes`` is true, the reducer sums a token's routes into one
    ``[hidden]`` output row; otherwise it copies them unsummed into
    ``[topk, hidden]`` rows.
    """

    def __init__(self, Config, kGridBlocks, kBlockThreads, kReduceRoutes):
        self._key = (Config.cache_key, kGridBlocks, kBlockThreads, kReduceRoutes)
        self.kReduceRoutes = kReduceRoutes
        self.Workspace = MegaMoEWorkspace(Config)
        self.kNumRanks = Config.kNumRanks
        self.kNumSMs = Config.kNumSMs if kGridBlocks is None else kGridBlocks
        self.kThreads = Config.kThreads if kBlockThreads is None else kBlockThreads
        self.kTopK, self.kHiddenSize, self.kComputeHiddenSize = (
            Config.kTopK,
            Config.kHiddenSize,
            Config.kComputeHiddenSize,
        )
        self.kElementsPerVec, self.kVecCols = 8, self.kHiddenSize // 8
        assert (
            self.kThreads % 64 == 0
            and self.kHiddenSize % 8 == 0
            and self.kComputeHiddenSize >= self.kHiddenSize
        )

    @device_method
    def ZeroRows(
        self, output, first_row, end_row, output_row_stride, sm_id, wid, wtid
    ):
        """Store zeros into rows ``first_row`` to ``end_row`` (not included)
        of ``output``, 16 bytes a thread over the whole grid, rows of
        ``output_row_stride`` BF16 elements (TOKENSPEED_PETIT_COMBINE_ZERO_FILLER:
        a padded graph replay's filler rows, which Run does not write). The
        bytes are those ``_zero_padded_moe_rows_kernel`` stores (BF16 +0.0)."""
        first_row = (l.full((), 0, l.uint32) + first_row).to(l.uint32)
        end_row = (l.full((), 0, l.uint32) + end_row).to(l.uint32)
        output_row_stride = (l.full((), 0, l.uint32) + output_row_stride).to(l.uint32)
        kWarpsPerBlock: l.constexpr = self.kThreads // 64
        kGridThreads: l.constexpr = self.kNumSMs * self.kThreads
        vecs = (end_row - l.minimum(first_row, end_row)) * self.kVecCols
        thread = (sm_id * kWarpsPerBlock + wid) * 64 + wtid
        zero = wtid * 0
        for vec_base in range(0, vecs, kGridThreads):
            index = vec_base + thread
            row = first_row + index // self.kVecCols
            vec_col = index % self.kVecCols
            store_vector4(
                output.to(l.pointer_type(l.uint32))
                + (row * (output_row_stride // self.kElementsPerVec) + vec_col) * 4,
                (zero, zero, zero, zero),
                index < vecs,
            )

    @device_method
    def Run(self, workspace, output, num_tokens, output_row_stride, sm_id, wid, wtid):
        num_tokens = (l.full((), 0, l.uint32) + num_tokens).to(l.uint32)
        output_row_stride = (l.full((), 0, l.uint32) + output_row_stride).to(l.uint32)
        kWarpsPerBlock: l.constexpr = self.kThreads // 64
        kTotalWaves: l.constexpr = self.kNumSMs * kWarpsPerBlock
        kPackedElements: l.constexpr = self.kElementsPerVec // 2
        if num_tokens == 0:
            return
        if self.kNumRanks > 1:
            global_wave = sm_id * kWarpsPerBlock + wid
            waves_per_token = (kTotalWaves + num_tokens - 1) // num_tokens
            vecs_per_wave = (self.kVecCols + waves_per_token - 1) // waves_per_token
        else:
            global_wave = l.where(
                num_tokens == 8,
                wid * self.kNumSMs + sm_id,
                sm_id * kWarpsPerBlock + wid,
            )
            waves_per_token = l.full((), (self.kVecCols + 63) // 64, l.uint32)
            vecs_per_wave = l.full((), 64, l.uint32)
        total_wave_tasks = num_tokens * waves_per_token
        block_wave_base = sm_id * kWarpsPerBlock
        if self.kNumRanks == 1:
            block_wave_base = l.where(num_tokens == 8, sm_id, block_wave_base)
        for task_base in range(block_wave_base, total_wave_tasks, kTotalWaves):
            wave_task = task_base + global_wave - block_wave_base
            task_valid = wave_task < total_wave_tasks
            token = wave_task // waves_per_token
            wave_in_token = wave_task % waves_per_token
            # A wave reads one token's routes: they take one buffer resource
            # with a 64-bit base at the token's first route row.
            token_routes = self.Workspace.RouteOutputRows(
                workspace,
                workspace.rank_id_,
                amdgcn_readfirstlane(token * self.kTopK),
                self.kTopK,
            )
            for vec_base in range(0, vecs_per_wave, 64):
                vec_in_wave = vec_base + wtid
                valid = (
                    task_valid
                    & (vec_in_wave < vecs_per_wave)
                    & (wave_in_token * vecs_per_wave + vec_in_wave < self.kVecCols)
                )
                vec_col = wave_in_token * vecs_per_wave + vec_in_wave
                col_offset = vec_col * 16
                route_values = ()
                for topk in l.static_range(self.kTopK):
                    route_values += (
                        load_words(
                            token_routes,
                            col_offset,
                            topk * self.kHiddenSize * 2,
                            4,
                            BufferResource.kSC1Bit | BufferResource.kNTBit,
                            valid,
                        ),
                    )
                if self.kReduceRoutes:
                    zero = l.full((), 0.0, l.float32)
                    accum = ((zero, zero),) * kPackedElements
                    for topk in l.static_range(self.kTopK):
                        for pair in l.static_range(kPackedElements):
                            word = route_values[topk][pair]
                            bf16 = (
                                (word << 16).to(l.float32, bitcast=True),
                                (word & 0xFFFF0000).to(l.float32, bitcast=True),
                            )
                            value = amdgcn_pk_add_f32(accum[pair], bf16)
                            accum = accum[:pair] + (value,) + accum[pair + 1 :]
                    packed_output = ()
                    for pair in l.static_range(kPackedElements):
                        packed_output += (
                            amdgcn_cvt_pk_bf16_f32(accum[pair][0], accum[pair][1]),
                        )
                    store_vector4(
                        output.to(l.pointer_type(l.uint32))
                        + (
                            token * (output_row_stride // self.kElementsPerVec)
                            + vec_col
                        )
                        * 4,
                        packed_output,
                        valid,
                    )
                else:
                    # Each route row keeps output_row_stride elements.
                    for topk in l.static_range(self.kTopK):
                        store_vector4(
                            output.to(l.pointer_type(l.uint32))
                            + (
                                (token * self.kTopK + topk)
                                * (output_row_stride // self.kElementsPerVec)
                                + vec_col
                            )
                            * 4,
                            route_values[topk],
                            valid,
                        )
