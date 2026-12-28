"""Native destination route writeback and source-rank FP32 combine."""

from typing import NamedTuple

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    _native_call,
    _resource_content,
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
from tokenspeed_kernel._triton import gluon as g


@g.jit
def _readlane(value, lane: l.constexpr):
    """``value`` of the wave's lane ``lane``, wave-uniform (v_readlane_b32)."""
    return _native_call(
        "llvm.amdgcn.readlane", "i32", ("i32", "#i32"), (value, lane), True
    )


class Context(NamedTuple):
    workspace: object
    pool_base: object
    work_m: object


class MegaMoETwoStage2Epilogue(TwoStageStage2Epilogue):
    # The cache policy of WriteBack's route-output stores (here and in the
    # eight-wave MegaMoETwoStage2WideEpilogue): non-temporal. Petit's decode
    # combine (mega_moe.PETIT_DECODE_COMBINE_REGIONS) builds a copy with
    # system-scope write-through stores (kSC0Bit | kSC1Bit, decode_combine.py),
    # whose completion its CTA's drain then waits for: the same values to the
    # same bytes.
    kRouteStoreAux = BufferResource.kNTBit

    def __init__(self, TileSchedule):
        super().__init__(TileSchedule)
        self.Workspace = MegaMoEWorkspace(self.Config)
        self.kPayloadLoadAux = (
            BufferResource.kSC1Bit
            if self.Config.kNumRanks > 1
            else BufferResource.kNone
        )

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
    def WriteBack(self, context, shm, tile_col, wid, wtid):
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
                    output_row, col * 2, 0, value, self.kRouteStoreAux
                )


class MegaMoETwoStage2BatchedEpilogue(MegaMoETwoStage2Epilogue):
    """The four-wave stage-2 epilogue with its route-output stores issued
    back to back (the prompt rows' stage two, PETIT_PROMPT_STAGE2_REGIONS).

    The base WriteBack loads a row's metadata (source rank and route index)
    with a system-coherent load, reads it into scalars and stores the row,
    row after row; on gfx950 the vector-memory counter also counts stores, so
    each later row's metadata wait (``s_waitcnt vmcnt(0)``) also waits until
    the previous row's stores to its source rank, mostly a peer's memory,
    have completed: eight serial round trips a wave a ticket. Here lane k of
    each wave loads the metadata of the wave's row k in one load before any
    store, each row reads its words from that lane (``readlane``), and the
    rows' stores follow one another with no memory wait between them. Each
    row stores the same values to the same bytes as the base, so every output
    is bit-identical.
    """

    def __init__(self, TileSchedule):
        super().__init__(TileSchedule)
        self._key = (TileSchedule.cache_key, "batched_returns")
        assert self.kTileRows // self.kNumWarps <= 64

    @device_method
    def WriteBack(self, context, shm, tile_col, wid, wtid):
        output = shm.to(l.pointer_type(l.uint32))
        row_bytes: l.constexpr = self.Config.kHiddenSize * 2
        kRowGroups: l.constexpr = self.kTileRows // self.kNumWarps
        token_metadata = self.Workspace.TokenMetadata(
            context.workspace, context.workspace.rank_id_
        )
        # Lane k (k < kRowGroups) of wave w loads row w + k * kNumWarps's
        # metadata, the row the base loads in its k-th row group.
        lane_row = wid + (wtid % kRowGroups) * self.kNumWarps
        metadata = load_words(
            token_metadata,
            lane_row * 8,
            context.pool_base * 8,
            2,
            self.kPayloadLoadAux,
            (wtid < kRowGroups) & (lane_row < context.work_m),
        )
        for row_group in l.static_range(kRowGroups):
            row = wid + row_group * self.kNumWarps
            valid = row < context.work_m
            src_rank = _readlane(metadata[1], row_group)
            token_topk_idx = _readlane(metadata[0], row_group)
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
                    output_row, col * 2, 0, value, BufferResource.kNTBit
                )


class MegaMoETwoStage2WideEpilogue(MegaMoETwoStage2Epilogue):
    """The stage-2 epilogue of an eight-wave ticket: one 32-row block by two
    adjacent 256-column W2 tiles, waves 0-3 the first tile and 4-7 the second.

    Each wave's accumulators, bias, route weight and BF16 conversion are the
    four-wave epilogue's for its 64 columns; only the LDS staging tile is
    512 columns wide and the write-back covers both tiles. Used by the fused
    stage 1 + stage 2 launch (a Petit decode mode) of eight-wave
    stage-1 tiles.
    """

    def __init__(self, TileSchedule):
        super().__init__(TileSchedule)
        self._key = (TileSchedule.cache_key, "wide")
        self.kNumWarps, self.kTileCols = 8, 2 * self.Config.kGroupN
        self.kOutputWords = self.kTileRows * self.kTileCols // 2
        self.kShmWords = self.kOutputWords + 2 * self.kTileRows
        assert self.kTileCols == 512

    @device_method
    def WriteBack(self, context, shm, tile_col, wid, wtid):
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
                    output_row, col * 2, 0, value, self.kRouteStoreAux
                )


class _DecodeReturnsWriteBack:
    """The route returns of Petit's decode stage two (PETIT_DECODE_RETURNS_REGIONS;
    the fused stage two of a call the decode modes run), as vLLM's fused EP
    kernel's GEMM2 epilogue returns them (amd-kernels
    ``fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``, ``kernel.py``
    ``_gemm2_tile``: the rows' destinations read before the K loop, then one
    16-byte store a lane and row, no memory wait between them).

    The base WriteBack loads a row's metadata (route index, source rank) with
    a system-coherent load after the K loop and stores the row as 4-byte
    stores, row after row; on gfx950 stores count in the vector-memory
    counter, so each later row's metadata wait (``s_waitcnt vmcnt(0)``) also
    waits until the previous row's stores to its source rank, mostly a peer's
    memory, have completed: four (eight-wave tile) or eight (four-wave tile)
    serial round trips a wave a block, and four (two) times as many stores in
    the counter ahead of the next ticket's loads. Here:

    - LoadRowMetadata, called before the ticket's K loop, has lane ``k`` of
      each wave load the metadata of the wave's row ``k`` in one load (2
      VGPRs a block held through the K loop);
    - WriteBackLoaded reads each row's words from its lane (``readlane``) and
      stores the row as one 16-byte store a lane (``kTileCols // 8`` lanes:
      64 for the eight-wave 512-column tile, 32 for the four-wave one), the
      LDS-staged words ``4 i`` to ``4 i + 3`` of the row at lane ``i``, with
      the epilogue's own cache policy ``kRouteStoreAux`` (main's
      non-temporal stores, or the decode combine's system-scope write-through
      ones on its copy); the rows' stores follow one another with no memory
      wait between them.

    Each row stores the same values to the same bytes of the same route row
    as the base WriteBack, so every output is bit-identical."""

    def _InitDecodeReturns(self):
        self._key = (self._key, "decode_returns")
        self.kReturnLanes = self.kTileCols // 8
        assert self.kReturnLanes in (32, 64)
        assert self.kTileRows // self.kNumWarps <= 64

    @device_method
    def LoadRowMetadata(self, context, wid, wtid):
        """Lane ``k`` (``k`` below the wave's rows) of wave ``w`` loads the
        (route index, source rank) words of row ``w + k * kNumWarps``, the
        row the base WriteBack loads in its ``k``-th row group; a lane past
        the block's rows loads nothing (its words read as 0)."""
        kRowGroups: l.constexpr = self.kTileRows // self.kNumWarps
        token_metadata = self.Workspace.TokenMetadata(
            context.workspace, context.workspace.rank_id_
        )
        lane_row = wid + (wtid % kRowGroups) * self.kNumWarps
        return load_words(
            token_metadata,
            lane_row * 8,
            context.pool_base * 8,
            2,
            self.kPayloadLoadAux,
            (wtid < kRowGroups) & (lane_row < context.work_m),
        )

    @device_method
    def WriteBackLoaded(self, context, shm, tile_col, wid, wtid, metadata):
        output = shm.to(l.pointer_type(l.uint32))
        row_bytes: l.constexpr = self.Config.kHiddenSize * 2
        kRowGroups: l.constexpr = self.kTileRows // self.kNumWarps
        kLanes: l.constexpr = self.kReturnLanes
        lane = l.minimum(wtid, kLanes - 1)
        for row_group in l.static_range(kRowGroups):
            row = wid + row_group * self.kNumWarps
            valid = row < context.work_m
            src_rank = _readlane(metadata[1], row_group)
            token_topk_idx = _readlane(metadata[0], row_group)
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
                self.kRouteStoreAux,
                wtid < kLanes,
            )


class MegaMoETwoStage2ReturnsEpilogue(
    _DecodeReturnsWriteBack, MegaMoETwoStage2Epilogue
):
    """The four-wave fused stage two's epilogue with Petit's decode returns
    (_DecodeReturnsWriteBack): 32 lanes store a 256-column row."""

    def __init__(self, TileSchedule):
        super().__init__(TileSchedule)
        self._InitDecodeReturns()


class MegaMoETwoStage2WideReturnsEpilogue(
    _DecodeReturnsWriteBack, MegaMoETwoStage2WideEpilogue
):
    """The eight-wave fused stage two's epilogue with Petit's decode returns
    (_DecodeReturnsWriteBack): 64 lanes store a 512-column row."""

    def __init__(self, TileSchedule):
        super().__init__(TileSchedule)
        self._InitDecodeReturns()


# Petit's 8-bit route returns (PETIT_PROMPT_ROUTE_I8_REGIONS): a receiving
# rank whose call is in the table sets this bit in the source-rank word of
# every pool row its dispatch pushes (DirectPushTokenShuffle's kRouteI8), and
# a stage two built kRouteI8Capable returns such a row as RouteI8RowBytes of
# offset INT8 (the reference's served ``route_i8`` format, aiter FlyDSL
# mega_moe_stage2.py, Apache-2.0): the row's values
# ``u8 = round(v / 2^(e - 127)) + 128`` (ties to even) at byte ``col``, then
# one E8M0 exponent ``e`` a 32-column group at byte ``kHiddenSize + col // 32``.
# ``e`` is the smallest with ``max |v| <= 127 * 2^(e - 127)``, computed
# exactly from the bits (RouteI8Scale; the reference rounds
# ``max |v| * fl(1/127)`` up to a power of two, the same exponent but where
# that product's rounding lands on a power of two), 0 for an all-zero group,
# so every value is within half a step (``2^(e - 128)``) of the BF16 value
# main's stage two returns. The receiving combine (SourceRouteReducer's
# kRouteI8) sums ``(u8 - 128) * 2^(e - 127)`` in FP32, the BF16 path's
# accumulation, in the same route order. Non-finite values are not carried.
kRouteI8Flag = 1 << 31
_kRouteI8Flag = l.constexpr(kRouteI8Flag)
_kRouteI8RankMask = l.constexpr(kRouteI8Flag - 1)


def RouteI8RowBytes(hidden_size):
    """Bytes of one 8-bit route row: the values, then a scale a 32 columns."""
    return hidden_size + hidden_size // 32


def RouteI8QuantizeReference(rows):
    """Host reference of a flagged row's 8-bit return, bit for bit as the
    stage-2 epilogue computes it (RouteI8Quantize, RouteI8Scale) for finite
    values that are zero or normal in FP32.

    ``rows``: ``[..., hidden]`` BF16 values (main's returned rows, the route
    weight applied), ``hidden`` a multiple of 32. Returns ``(values, scales)``:
    ``[..., hidden]`` offset-INT8 bytes and ``[..., hidden // 32]`` E8M0
    exponents, both ``torch.uint8``."""
    import torch

    x = rows.to(torch.bfloat16).float()
    groups = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = groups.abs().amax(dim=-1)
    bits = amax.view(torch.int32).long()
    scale = ((bits >> 23) & 0xFF) - 6 + ((bits & 0x7FFFFF) > 0x7E0000).long()
    scale = torch.where(amax == 0, 0, scale.clamp(1, 254))
    # 2^(127 - e) from its bits (exact on any device; e <= 253 for finite
    # BF16 values).
    inverse = ((254 - scale) << 23).to(torch.int32).view(torch.float32)
    shifted = groups * inverse[..., None]
    values = torch.round(shifted).long() + 128
    return values.reshape(x.shape).to(torch.uint8), scale.to(torch.uint8)


def RouteI8DequantizeReference(values, scales):
    """Host reference of the combine's reading of 8-bit rows
    (RouteI8Dequantize): ``(u8 - 128) * 2^(e - 127)`` in FP32, exact."""
    import torch

    # 2^(e - 127) from its bits (0 for e = 0, whose values are all 0).
    factor = (scales.long() << 23).to(torch.int32).view(torch.float32)
    q = (values.long() - 128).float()
    groups = q.reshape(*q.shape[:-1], q.shape[-1] // 32, 32)
    return (groups * factor[..., None]).reshape(q.shape)


def RouteI8CombineReference(routes):
    """Host reference of an 8-bit-return call's reduced output: ``routes``,
    ``[tokens, top_k, hidden]`` main's BF16 returned rows (route weights
    applied), each quantized and dequantized, summed in FP32 in top-k order
    (the combine's order) and rounded to BF16."""
    import torch

    values, scales = RouteI8QuantizeReference(routes)
    dequantized = RouteI8DequantizeReference(values, scales)
    total = torch.zeros_like(dequantized[:, 0])
    for k in range(dequantized.shape[1]):
        total = total + dequantized[:, k]
    return total.to(torch.bfloat16)


def RouteI8ErrorBound(routes):
    """Per value, the largest distance between an 8-bit-return call's reduced
    FP32 sum and main's: half a step a route, ``2^(e - 128)`` of the route's
    group exponent, summed over the routes (``[tokens, top_k, hidden]``
    BF16 rows in; ``[tokens, hidden]`` FP32 out). Each rounds to BF16 after;
    a comparison adds one BF16 rounding of each output."""
    import torch

    _, scales = RouteI8QuantizeReference(routes)
    half_step = torch.exp2(scales.double() - 128.0)
    half_step = torch.where(scales == 0, 0.0, half_step).float()
    per_value = half_step.repeat_interleave(32, dim=-1)
    return per_value.sum(dim=1)


@g.jit
def _dpp(value, control: l.constexpr):
    """``value`` of the lane DPP ``control`` names within its 16-lane row
    (v_mov_b32_dpp; every lane active, so no lane reads outside its row)."""
    return _native_call(
        "llvm.amdgcn.update.dpp.i32",
        "i32",
        ("i32", "i32", "#i32", "#i32", "#i32", "#i1"),
        (value, value, control, 0xF, 0xF, False),
        True,
    )


@g.jit
def _row_max_u32(value):
    """The largest of ``value`` over each 16-lane row: quad_perm [1,0,3,2]
    and [2,3,0,1], then row_ror 4 and 8."""
    value = l.maximum(value, _dpp(value, 0xB1))
    value = l.maximum(value, _dpp(value, 0x4E))
    value = l.maximum(value, _dpp(value, 0x124))
    return l.maximum(value, _dpp(value, 0x128))


@g.jit
def _store_byte(resource, voffset, value, aux: l.constexpr, predicate):
    _native_call(
        "when:llvm.amdgcn.raw.buffer.store.i8",
        "void",
        ("i8", "v4i32", "i32", "i32", "#i32", "i1"),
        (value.to(l.uint8), _resource_content(resource), voffset, 0, aux, predicate),
        False,
    )


@g.jit
def _store_short(resource, voffset, value, aux: l.constexpr, predicate):
    _native_call(
        "when:llvm.amdgcn.raw.buffer.store.i16",
        "void",
        ("i16", "v4i32", "i32", "i32", "#i32", "i1"),
        (value.to(l.uint16), _resource_content(resource), voffset, 0, aux, predicate),
        False,
    )


@g.jit
def _ldexp(value, exponent):
    """``value * 2^exponent`` (v_ldexp_f32): exact for a normal result."""
    return _native_call(
        "llvm.ldexp.f32.i32", "f32", ("f32", "i32"), (value, exponent), True
    )


@g.jit
def _round_even(value):
    """``value`` rounded to the nearest integer, ties to even (v_rndne_f32)."""
    return _native_call("llvm.roundeven.f32", "f32", ("f32",), (value,), True)


@g.jit
def RouteI8Quantize(word):
    """Quantize this lane's two BF16 values (one packed word: columns
    ``2 * lane`` and ``2 * lane + 1`` of a 128-column part, as main's
    epilogue stores them) with the E8M0 scale of its 16-lane, 32-column
    group. Returns the two offset-INT8 bytes (the lower column in the low
    byte) and the scale byte.

    No packed FP32 instruction is involved (DPP moves, v_ldexp_f32,
    v_rndne_f32 and integer operations only): a v_pk_*_f32 that reads a
    register's high dword into its low half reads 0 in lanes 48-63 on gfx950
    while another wave of the SIMD runs MFMA (ROCm/aiter#7818), as stage
    two's do."""
    # |v| as bits: their unsigned order is the float order (finite values).
    amax = _row_max_u32(l.maximum(word & 0x7FFF0000, (word << 16) & 0x7FFF0000))
    scale = RouteI8Scale(amax)
    shift = 127 - scale.to(l.int32)
    low = _round_even(_ldexp((word << 16).to(l.float32, bitcast=True), shift))
    high = _round_even(_ldexp((word & 0xFFFF0000).to(l.float32, bitcast=True), shift))
    packed = ((low.to(l.int32) + 128) & 0xFF) | ((high.to(l.int32) + 128) << 8)
    return packed.to(l.uint32), scale


@g.jit
def RouteI8Scale(amax):
    """The E8M0 exponent of a group whose largest magnitude has FP32 bits
    ``amax``: the smallest ``e`` with ``max |v| <= 127 * 2^(e - 127)``, exactly
    (1.m * 2^E needs 2^(E - 6) when 1.m <= 254 / 128, else 2^(E - 5)), at
    least 1, and 0 for an all-zero group."""
    biased = ((amax >> 23) & 0xFF).to(l.int32)
    scale = biased - 6 + ((amax & 0x7FFFFF) > 0x7E0000).to(l.int32)
    scale = l.minimum(l.maximum(scale, 1), 254)
    return l.where(amax == 0, 0, scale).to(l.uint32)


@g.jit
def RouteI8Dequantize(word, scale):
    """The four FP32 values of an offset-INT8 word under E8M0 ``scale``:
    ``(u8 - 128) * 2^(scale - 127)``, each exact (integer subtract, convert,
    v_ldexp_f32: no packed FP32 instruction)."""
    shift = scale.to(l.int32) - 127
    return (
        _ldexp(((word & 0xFF).to(l.int32) - 128).to(l.float32), shift),
        _ldexp((((word >> 8) & 0xFF).to(l.int32) - 128).to(l.float32), shift),
        _ldexp((((word >> 16) & 0xFF).to(l.int32) - 128).to(l.float32), shift),
        _ldexp(((word >> 24).to(l.int32) - 128).to(l.float32), shift),
    )


@g.jit
def _write_route_row_i8_capable(
    output_row,
    output,
    row,
    valid,
    route_i8,
    tile_col,
    wtid,
    kTileCols: l.constexpr,
    kHiddenSize: l.constexpr,
    kStoreAux: l.constexpr,
):
    """Return one staged tile row to its route: main's BF16 stores when the
    row's receiver did not ask for 8-bit returns, else the same staged words
    quantized (RouteI8Quantize: two offset-INT8 bytes a lane, a 16-bit store
    at the bytes' columns, and each 32-column group's scale byte from its
    first lane); each set is dropped by its buffer range when the other is
    the row's, and the 8-bit set is skipped (a uniform branch) for main's."""
    row_bytes: l.constexpr = kHiddenSize * 2
    i8_row_bytes: l.constexpr = kHiddenSize + kHiddenSize // 32
    bf16_row = BufferResource.WithRange(
        output_row, l.where(valid & (route_i8 == 0), row_bytes, 0)
    )
    is_i8 = valid & (route_i8 != 0)
    i8_row = BufferResource.WithRange(output_row, l.where(is_i8, i8_row_bytes, 0))
    for col_part in l.static_range(kTileCols // 128):
        pair_col = col_part * 64 + wtid
        value = lds_load(output + row * (kTileCols // 2) + pair_col)
        col = tile_col + pair_col * 2
        BufferResource.StoreU32(bf16_row, col * 2, 0, value, kStoreAux)
        packed, scale = RouteI8Quantize(value)
        _store_short(i8_row, col, packed, kStoreAux, is_i8)
        _store_byte(
            i8_row,
            kHiddenSize + col // 32,
            scale,
            kStoreAux,
            is_i8 & (wtid % 16 == 0),
        )


class _RouteI8CapableWriteBack:
    """The WriteBack of a stage two built kRouteI8Capable: each row's source-
    rank word may carry kRouteI8Flag (its receiver's call is in
    PETIT_PROMPT_ROUTE_I8_REGIONS), and such a row returns in 8 bits
    (_write_route_row_i8_capable); every other row's stores are main's. The
    metadata is loaded as the epilogue it replaces loads it: a row at a time,
    or (kBatchedMetadata, the prompt rows' stage two) one load a wave."""

    def _InitRouteI8(self, kBatchedMetadata):
        self.kBatchedMetadata = kBatchedMetadata
        self._key = (self._key, "route_i8") + (
            ("batched_returns",) if kBatchedMetadata else ()
        )
        assert self.kTileCols % 128 == 0
        assert self.Config.kHiddenSize % 256 == 0
        # The scales follow the values in the row: every stored column must
        # be a value column.
        assert self.Config.kComputeHiddenSize == self.Config.kHiddenSize
        assert self.kTileRows // self.kNumWarps <= 64

    @device_method
    def WriteBack(self, context, shm, tile_col, wid, wtid):
        output = shm.to(l.pointer_type(l.uint32))
        kRowGroups: l.constexpr = self.kTileRows // self.kNumWarps
        token_metadata = self.Workspace.TokenMetadata(
            context.workspace, context.workspace.rank_id_
        )
        if self.kBatchedMetadata:
            lane_row = wid + (wtid % kRowGroups) * self.kNumWarps
            metadata = load_words(
                token_metadata,
                lane_row * 8,
                context.pool_base * 8,
                2,
                self.kPayloadLoadAux,
                (wtid < kRowGroups) & (lane_row < context.work_m),
            )
        for row_group in l.static_range(kRowGroups):
            row = wid + row_group * self.kNumWarps
            valid = row < context.work_m
            if self.kBatchedMetadata:
                rank_word = _readlane(metadata[1], row_group)
                token_topk_idx = _readlane(metadata[0], row_group)
            else:
                row_metadata = load_words(
                    token_metadata,
                    0,
                    (context.pool_base + row) * 8,
                    2,
                    self.kPayloadLoadAux,
                    valid,
                )
                rank_word = amdgcn_readfirstlane(row_metadata[1])
                token_topk_idx = amdgcn_readfirstlane(row_metadata[0])
            output_row = self.Workspace.RouteOutputRows(
                context.workspace, rank_word & _kRouteI8RankMask, token_topk_idx, 1
            )
            _write_route_row_i8_capable(
                output_row,
                output,
                row,
                valid,
                rank_word & _kRouteI8Flag,
                tile_col,
                wtid,
                self.kTileCols,
                self.Config.kHiddenSize,
                self.kRouteStoreAux,
            )


class MegaMoETwoStage2RouteI8Epilogue(
    _RouteI8CapableWriteBack, MegaMoETwoStage2Epilogue
):
    """The four-wave stage-2 epilogue built kRouteI8Capable: main's (or,
    ``kBatchedMetadata``, the prompt rows' batched) metadata loads, and each
    row returned in BF16 or in 8 bits as its receiver asked."""

    def __init__(self, TileSchedule, kBatchedMetadata=False):
        super().__init__(TileSchedule)
        self._InitRouteI8(kBatchedMetadata)


class MegaMoETwoStage2WideRouteI8Epilogue(
    _RouteI8CapableWriteBack, MegaMoETwoStage2WideEpilogue
):
    """The eight-wave (fused stage two) epilogue built kRouteI8Capable."""

    def __init__(self, TileSchedule, kBatchedMetadata=False):
        super().__init__(TileSchedule)
        self._InitRouteI8(kBatchedMetadata)


class SourceRouteReducer(DeviceTemplate):
    """Read each local token's returned routes with system-coherent loads.

    If ``kReduceRoutes`` is true, the reducer sums a token's routes into one
    ``[hidden]`` output row; otherwise it copies them unsummed into
    ``[topk, hidden]`` rows.
    """

    def __init__(
        self, Config, kGridBlocks, kBlockThreads, kReduceRoutes, kRouteI8=False
    ):
        self._key = (Config.cache_key, kGridBlocks, kBlockThreads, kReduceRoutes)
        # kRouteI8 (opt-in; this rank's call is in
        # PETIT_PROMPT_ROUTE_I8_REGIONS and its dispatch flagged its rows):
        # every route row holds RouteI8RowBytes of offset INT8 and scales,
        # dequantized here (RouteI8Dequantize) and summed in FP32 as the BF16
        # rows are.
        if kRouteI8:
            self._key += ("route_i8",)
            assert Config.kHiddenSize % 32 == 0
        self.kRouteI8 = kRouteI8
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
                if self.kRouteI8:
                    # 8 values (2 words) at vec_col * 8 and the E8M0 byte
                    # of their 32-column group, (vec_col // 4) % 4 of the
                    # word at kHiddenSize + (vec_col // 16) * 4.
                    scale_shift = ((vec_col // 4) % 4) * 8
                    for topk in l.static_range(self.kTopK):
                        words = load_words(
                            token_routes,
                            vec_col * 8,
                            topk * self.kHiddenSize * 2,
                            2,
                            BufferResource.kSC1Bit | BufferResource.kNTBit,
                            valid,
                        )
                        scale_word = load_words(
                            token_routes,
                            self.kHiddenSize + (vec_col // 16) * 4,
                            topk * self.kHiddenSize * 2,
                            1,
                            BufferResource.kSC1Bit | BufferResource.kNTBit,
                            valid,
                        )
                        route_values += ((words, scale_word),)
                    dequantized = ()
                    for topk in l.static_range(self.kTopK):
                        words, scale_word = route_values[topk]
                        scale = (scale_word >> scale_shift) & 0xFF
                        dequantized += (
                            RouteI8Dequantize(words[0], scale)
                            + RouteI8Dequantize(words[1], scale),
                        )
                else:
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
                if self.kRouteI8 and self.kReduceRoutes:
                    zero = l.full((), 0.0, l.float32)
                    accum = ((zero, zero),) * kPackedElements
                    for topk in l.static_range(self.kTopK):
                        for pair in l.static_range(kPackedElements):
                            value = amdgcn_pk_add_f32(
                                accum[pair],
                                (
                                    dequantized[topk][2 * pair],
                                    dequantized[topk][2 * pair + 1],
                                ),
                            )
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
                elif self.kRouteI8:
                    # Each route row keeps output_row_stride elements: its
                    # dequantized values in BF16 (exact: 8 significant bits).
                    for topk in l.static_range(self.kTopK):
                        packed_route = ()
                        for pair in l.static_range(kPackedElements):
                            packed_route += (
                                amdgcn_cvt_pk_bf16_f32(
                                    dequantized[topk][2 * pair],
                                    dequantized[topk][2 * pair + 1],
                                ),
                            )
                        store_vector4(
                            output.to(l.pointer_type(l.uint32))
                            + (
                                (token * self.kTopK + topk)
                                * (output_row_stride // self.kElementsPerVec)
                                + vec_col
                            )
                            * 4,
                            packed_route,
                            valid,
                        )
                elif self.kReduceRoutes:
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
