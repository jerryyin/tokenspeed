# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""The attention front of K1: ``qkv_a``, ``q_norm``, ``kv_insert`` and
``wq_b`` stages.

TokenSpeed's regular gfx950 decode runs this front of
``DeepseekV41Attention.forward`` (``models/deepseek_v41.py``) as five
kernels after the seam's ``mhc_apply_pre_quantize_fp8``:

* ``gluon_mm_mxfp8_decode_gfx950`` (``gemm/mxfp8/decode.py``): ``wq_a_wkv``
  (1792 x 5120, replicated) on the seam's group-32 E4M3 codes and UE8M0
  scales -> BF16 ``qkv`` (q latent 1280 | latent KV row 512);
* ``_rmsnorm_fp8_group32_ue8m0`` (``rmsnorm_quantize_fp8_group32``):
  ``q_norm`` of the q latent, rounded to BF16, and its group-32 E4M3 codes
  and UE8M0 scales;
* ``gluon_mm_mxfp8_decode_gfx950`` again: the rank's ``wq_b`` rows
  (heads x 512, K 1280) -> BF16 ``q``;
* ``_rope_pad_query`` (``rope_pad_query``): RoPE of each head's last 64
  dims (interleaved pairs), heads padded to 64 with zeros;
* ``_swa_rope_insert`` (``swa_rope_scatter`` with the deferred
  ``kv_norm``): ``kv_norm`` of the latent KV row rounded to BF16, RoPE of
  its last 64 dims, the 528 B SWA record (512 E4M3 values, one UE8M0 scale
  per 32) into the paged cache.

Four stages run it, equal to those kernels bit for bit:

* ``qkv_a``, ``tiles x splits`` tasks: task ``t`` is split ``t // tiles``
  of output column tile ``t % tiles`` of every row, where a tile is
  ``gemv_tile(rows)``: 16 rows x 64 columns up to 16 rows (28 tiles, so
  140 tasks at 5 splits: one round), 64 x 32 above (56 tiles, so 224
  tasks at 4 splits: one round). Each wave computes 16 rows x 16 columns
  of the tile per MFMA. It follows the regular kernel's K order
  exactly: per 32-wide scale group one BF16 MFMA (16x16x32) on the exactly
  upcast E4M3 values, then
  ``acc += partial * (row scale * column scale)`` in group order from zero
  over the split's K range; the FP32 partial goes to launch scratch and
  flag ``t`` of ``front_qkv`` is raised. The split count is the regular
  kernel's at the launch's row count (``qkv_splits``: 5 up to 32 rows, 4
  at 33-64), so the row's ``qkv`` equals the regular one at every row
  count (the regular kernel itself is not row-count independent across
  its M buckets; the monokernel follows it, see the README).
* ``q_norm``, one task a row: polls every ``qkv_a`` flag, sums the row's
  split partials in split order (as the regular kernel's last split
  does), rounds to BF16, then runs ``_rmsnorm_fp8_group32_ue8m0``'s
  arithmetic in its layout (one CTA a row, 4 waves, a 2048-wide block of 8
  values a lane, products not contracted), stores the BF16 normed latent
  (the indexer's input), the codes and canonical scales, and raises flag
  ``row`` of ``front_q``.
* ``kv_insert``, one task a row: the same split sum for the 512 KV
  columns, then ``_swa_rope_insert``'s arithmetic (a 512-wide block of 2
  values a lane, 4 waves): RMSNorm rounded to BF16, RoPE of dims 448-511,
  group-32 quantization; the record goes to the cache page in place. The
  RoPE partner of dim ``d`` (``d ^ 1``) is recomputed from its own split
  partials with the row's same ``rstd`` rather than exchanged between
  lanes: the same operations on the same values, so the same bits.
* ``wq_b``, ``heads x 512 / columns`` tasks of a ``gemv_tile`` (at TP4
  128 tasks up to 16 rows and 256 above: one round either way): polls
  the rows' ``front_q`` flags, the same per-group MFMA chain over all of K
  (the regular decode configurations of ``wq_b`` never split K), BF16; the
  tiles of a head's RoPE tail take the partner columns (``n ^ 1``, in the
  same tile) from their own accumulator and rotate as
  ``_rope_pad_query`` does.
  The query goes to ``q_out`` ``[R, heads_padded, 512]``; padded heads are
  never written (the state allocates the buffer zeroed once).

The regular ``_rmsnorm_fp8_group32_ue8m0``, ``_rope_pad_query`` and
``_swa_rope_insert`` are compiled with ``enable_fp_fusion=False``; these
stages share a launch with the seam, which keeps the default contraction,
so every product of theirs that meets an add is an explicit ``v_mul_f32``
(``seam._mul_rn``). The GEMV's ``partial * scale`` is exact (a power of
two), so contracting it into the add changes nothing, as in the regular
kernel.

Activation loads of values produced in the same launch (the seam's codes,
the partials, the q codes) bypass the caches (``.cv``); every store a later
stage of another CTA reads is written through (``.wt``) before its flag.
A launch that runs these stages is compiled with
``_extern.extern_compile_options()``.

Technique (the FP8 GEMV with rows in the MFMA columns and the split
partials reduced by their consumer): ATOM ``atom/models/deepseek_v41/mono/
kernels/attn_pre.py`` and ``kernels/red.py`` at
380aeb8a094e6506ae08d31f6e0189af302420c5 (MIT), read for the technique
only; the arithmetic is TokenSpeed's own regular kernels'.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _choose_config
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    HEAD_DIM,
    HIDDEN,
    KV_PAGE_ROWS,
    MAX_ROWS,
    Q_RANK,
    ROPE_DIM,
    SWA_RECORD_BYTES,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.seam import _mul_rn
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

QKV_N = Q_RANK + HEAD_DIM  # 1792: wq_a (1280) | wkv (512)
QKV_TILES = QKV_N // 16  # an upper bound on the column tiles
MAX_SPLITS = 5
QKVN = gl.constexpr(QKV_N)  # the same, for the stages
GROUP = gl.constexpr(32)  # one UE8M0 scale group = one 16x16x32 BF16 MFMA
GEMV_CHUNK = gl.constexpr(8)  # groups a GEMV loads and stages at once
# ``_gemv_chain``'s ``TAIL`` value for a K tail that adds nothing past K.
EXACT_TAIL = gl.constexpr(2)
H = gl.constexpr(HIDDEN)
QR = gl.constexpr(Q_RANK)
D = gl.constexpr(HEAD_DIM)
ROPE_START = gl.constexpr(HEAD_DIM - ROPE_DIM)  # 448
Q_BLOCK = gl.constexpr(2048)  # next_power_of_2(Q_RANK), the regular block
PAGE_ROWS = gl.constexpr(KV_PAGE_ROWS)
RECORD_SCALES = gl.constexpr(SWA_RECORD_BYTES - HEAD_DIM)  # 16
# The waves of a launch with these stages: the regular norms' reduction trees.
NUM_WARPS = 4

# One flag a qkv_a task (at most 5 splits) and one a row's q codes, polled in
# row 0's copy. ``seam_in`` (seam.PUBLISH_REGIONS) gates qkv_a in a launch
# that also runs the seam.
REGIONS = (("front_qkv", QKV_TILES * MAX_SPLITS), ("front_q", MAX_ROWS))

assert QKV_N % 16 == 0 and HEAD_DIM == 512 and ROPE_DIM == 64
assert SWA_RECORD_BYTES == HEAD_DIM + HEAD_DIM // 32


def qkv_splits(rows: int) -> int:
    """K splits of the regular ``wq_a_wkv`` decode GEMM at ``rows`` rows
    (``gemm/mxfp8/decode.py`` ``_choose_config``), checked to be whole
    32-wide groups."""
    config = _choose_config(rows, QKV_N, HIDDEN)
    block_k, splits = config[2], config[6]
    tiles = -(-HIDDEN // block_k)
    if tiles % splits or (tiles // splits * block_k) % 32 or splits > MAX_SPLITS:
        raise ValueError(f"unsupported qkv_a split {splits} at {rows} rows")
    return splits


def gemv_tile(rows: int) -> tuple[int, int]:
    """``(rows, columns)`` of a GEMV task's tile at ``rows`` launch rows.

    Each of the 4 waves computes 16-row x 16-column blocks with the same
    16x16x32 MFMA chain. Up to 16 rows the waves take 4 column blocks
    (16 x 64), so a stage has a quarter of the 64 x 16 tasks (``qkv_a`` 140
    rather than 560 at 5 splits, one round instead of three); above 16 rows
    each wave takes a 16-row block of two column blocks (64 x 32: ``qkv_a``
    224 rather than 448 at 4 splits, ``wq_b`` 256 rather than 512 at TP4,
    one round instead of two). An output element sees the same MFMA on the
    same operands and the same group order either way, so the same bits."""
    return (16, 64) if rows <= 16 else (64, 32)


# gemv_tile in the kernels.
@gluon.constexpr_function
def _rt(R):
    return 16 if R <= 16 else 64


@gluon.constexpr_function
def _ct(R):
    return 64 if R <= 16 else 32


def qkv_tasks(rows: int) -> int:
    """``qkv_a`` tasks at ``rows`` rows: column tiles x the regular splits."""
    return QKV_N // gemv_tile(rows)[1] * qkv_splits(rows)


def wqb_splits(rows: int, heads: int) -> int:
    """K splits of the regular ``wq_b`` decode GEMM (1 at every decode row
    count of the tuned table; the stage refuses anything else)."""
    return _choose_config(rows, heads * HEAD_DIM, Q_RANK)[6]


def stages(
    bases: dict[str, int], rows: int, heads: int, wait: bool = False
) -> tuple[Stage, ...]:
    """The front's stages at ``bases`` (``qkv_a``, ``q_norm``, ``kv_insert``,
    ``wq_b``) for ``heads`` query heads a rank; with ``wait``, ``qkv_a``
    polls the seam's ``seam_in`` of the same launch
    (``qkv_a_stage(..., WAIT=True)``)."""
    if wqb_splits(rows, heads) != 1:
        raise ValueError("the wq_b stage follows an unsplit regular GEMM")
    first_qkv, first_q, first_kv, first_wqb = placement(
        bases, ("qkv_a", "q_norm", "kv_insert", "wq_b")
    )
    return (
        Stage(
            "qkv_a",
            qkv_tasks(rows),
            first_qkv,
            reads=("seam_in",) if wait else (),
            writes=("front_qkv",),
        ),
        Stage("q_norm", rows, first_q, reads=("front_qkv",), writes=("front_q",)),
        Stage("kv_insert", rows, first_kv, reads=("front_qkv",)),
        Stage(
            "wq_b",
            heads * HEAD_DIM // gemv_tile(rows)[1],
            first_wqb,
            reads=("front_q",),
        ),
    )


@aggregate
class FrontOperands:
    """The front's tensors (contiguous, row-major, ``R`` rows)."""

    codes: gl.tensor  # E4M3 [R, H]: the seam's normed input
    scales: gl.tensor  # UE8M0 [R, H / 32]
    wqkv: gl.tensor  # E4M3 [1792, H]: wq_a_wkv
    wqkv_scales: gl.tensor  # UE8M0 [1792, H / 32]
    partial: gl.tensor  # FP32 [splits, R, 1792] (launch scratch)
    q_norm_weight: gl.tensor  # BF16 [1280]
    qr: gl.tensor  # BF16 [R, 1280]: the normed q latent (indexer input)
    q_codes: gl.tensor  # E4M3 [R, 1280]
    q_scales: gl.tensor  # UE8M0 [R, 40] (canonical)
    kv_norm_weight: gl.tensor  # BF16 [512]
    positions: gl.tensor  # int [R] (negative: padding, rotated as 0)
    cos_sin: gl.tensor  # FP32 [positions, 64]: cos (32) | sin (32)
    cache: gl.tensor  # uint8 [pages, 64 x 528] at the launch's page stride
    slots: gl.tensor  # int64 [R]: physical SWA slot of the row
    wq_b: gl.tensor  # E4M3 [heads x 512, 1280]: the rank's wq_b rows
    wq_b_scales: gl.tensor  # UE8M0 [heads x 512, 40]
    q_out: gl.tensor  # BF16 [R, heads_padded, 512]: the query


@gluon.jit
def _scale(code):
    """FP32 2^(code - 127) of UE8M0 codes (0 for code 0), as the regular
    kernel's ``_scale_value``."""
    return (code.to(gl.int32) << 23).to(gl.float32, bitcast=True)


@gluon.jit
def _gemv_layouts(R: gl.constexpr):
    NW: gl.constexpr = gl.num_warps()
    WR: gl.constexpr = _rt(R) // 16
    gl.static_assert(WR * (_ct(R) // 16) % NW == 0)
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WR, NW // WR],
    )
    return mfma


@gluon.jit
def _gemv_cols(task, N: gl.constexpr, R: gl.constexpr):
    """Output columns of a split GEMV task: tile ``task % (N / tile)`` of the
    ``N`` columns (the split is ``task // (N / tile)``)."""
    mfma: gl.constexpr = _gemv_layouts(R)
    CT: gl.constexpr = _ct(R)
    TILES: gl.constexpr = N // CT
    return (task % TILES) * CT + gl.arange(0, CT, gl.SliceLayout(0, mfma))


@gluon.jit
def _gemv_tile_cols(task, R: gl.constexpr):
    """Output columns of an unsplit GEMV task: column tile ``task``."""
    mfma: gl.constexpr = _gemv_layouts(R)
    CT: gl.constexpr = _ct(R)
    return task * CT + gl.arange(0, CT, gl.SliceLayout(0, mfma))


@gluon.constexpr_function
def _gemv_raw_layouts(num_warps):
    """The load layouts of the GEMV chain: codes as 32-bit words (4 a lane;
    the LDS copy is read back as E4M3), and scale codes one a lane."""
    raw = gl.BlockedLayout([1, 4], [4, 16], [num_warps, 1], [1, 0])
    raw_s = gl.BlockedLayout([1, 1], [1, 64], [num_warps, 1], [1, 0])
    return raw, raw_s


@gluon.jit
def gemv_weights(
    w_ptr,
    w_scales,
    cols,
    k_group0,
    GROUPS: gl.constexpr,
    K: gl.constexpr,
    R: gl.constexpr,
    TAIL: gl.constexpr = False,
):
    """Issue the loads of the weight operands of ``_gemv_chain`` (codes as
    32-bit words ``[columns, 256]`` and scale codes ``[GEMV_CHUNK, columns]``
    a chunk) for the tile's output columns ``cols`` (``gemv_tile`` at ``R``
    rows) over ``GROUPS`` groups from ``k_group0``. With ``TAIL`` the last
    chunk runs past ``K`` (``GROUPS`` need not fill whole chunks) and the
    groups past ``K`` load zero codes and zero scales (``_gemv_chain``).

    The weights do not depend on anything the launch computes, so a stage
    issues them before it polls its inputs (or a round ahead), and the
    weight stream overlaps the wait rather than following it."""
    gl.static_assert(TAIL != 0 or GROUPS % GEMV_CHUNK == 0)
    NW: gl.constexpr = gl.num_warps()
    raw: gl.constexpr = _gemv_raw_layouts(NW)[0]
    raw_s: gl.constexpr = _gemv_raw_layouts(NW)[1]
    CW: gl.constexpr = GEMV_CHUNK * GROUP // 4
    KG: gl.constexpr = K // GROUP
    ka = gl.arange(0, CW, gl.SliceLayout(0, raw))
    b_cols = gl.convert_layout(cols, gl.SliceLayout(1, raw))
    b_off = b_cols[:, None] * (K // 4) + ka[None, :]
    sj = gl.arange(0, GEMV_CHUNK, gl.SliceLayout(1, raw_s))
    s_c = gl.convert_layout(cols, gl.SliceLayout(0, raw_s))
    sb_off = s_c[None, :] * KG + sj[:, None]
    w_words = w_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
    chunks = ()
    for c in gl.static_range((GROUPS + GEMV_CHUNK - 1) // GEMV_CHUNK):
        kg = k_group0 + c * GEMV_CHUNK
        if TAIL:
            b_live = (b_cols >= 0)[:, None] & (kg * (GROUP // 4) + ka < K // 4)[None, :]
            s_live = (s_c >= 0)[None, :] & (kg + sj < KG)[:, None]
            b = cdna4.buffer_load(
                w_words, b_off + kg * (GROUP // 4), mask=b_live, other=0
            )
            sb = cdna4.buffer_load(w_scales, sb_off + kg, mask=s_live, other=0)
        else:
            b = cdna4.buffer_load(w_words, b_off + kg * (GROUP // 4))
            sb = cdna4.buffer_load(w_scales, sb_off + kg)
        chunks += ((b, sb),)
    return chunks


@gluon.jit
def _gemv_chain(
    a_ptr,
    a_scales,
    weights,
    k_group0,
    GROUPS: gl.constexpr,
    K: gl.constexpr,
    R: gl.constexpr,
    TAIL: gl.constexpr = False,
):
    """``sum_g mfma(a_g, w_g) * (sa_g sb_g)`` from zero over ``GROUPS``
    32-wide groups from ``k_group0``, for the tile's output columns whose
    weights ``gemv_weights`` loaded (any order), of the tile's rows:
    ``gluon_mm_mxfp8_decode_gfx950``'s per-element arithmetic
    (``_mma_tile``, UE8M0 path) in its group order.

    The operands move in chunks of ``GEMV_CHUNK`` groups, every chunk's
    loads issued up front as 32-bit words, and each chunk is staged through
    LDS (rows XOR-swizzled), from which each group's MFMA operands and
    scales are read in the MFMA layouts. Loading each group's operands
    straight in the MFMA layouts compiled to 16 byte loads a lane and one
    memory round trip a group; an unswizzled LDS copy made the 16-row MFMA
    reads conflict on one bank. The arithmetic and its order are
    unchanged.

    ``TAIL`` (the weights loaded with ``TAIL`` too): ``GROUPS`` runs to
    ``K``, the last chunk past it, as the regular kernel's K-tail tile does
    (``_issue_stage`` ``K_TAIL``: zero-filled values past ``K``). Here the
    codes and the scales past ``K`` load as zero, so each such group adds
    ``+0 * 0``, as the regular tail group adds ``+0 * (finite scale)``: the
    same bits (both turn an exact ``-0`` sum into ``+0``). Use it only where
    the regular GEMM has a K tail (``K % BLOCK_K != 0``). ``TAIL == 2``
    (``EXACT_TAIL``): the same loads, but the groups past ``K`` add nothing,
    for a regular GEMM whose ``BLOCK_K`` divides ``K`` (no tail tile, so no
    ``+0`` adds either)."""
    gl.static_assert(TAIL != 0 or GROUPS % GEMV_CHUNK == 0)
    CHUNKS: gl.constexpr = (GROUPS + GEMV_CHUNK - 1) // GEMV_CHUNK
    CK: gl.constexpr = GEMV_CHUNK * GROUP
    KG: gl.constexpr = K // GROUP
    RT: gl.constexpr = _rt(R)
    CT: gl.constexpr = _ct(R)
    mfma: gl.constexpr = _gemv_layouts(R)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    NW: gl.constexpr = gl.num_warps()
    raw: gl.constexpr = _gemv_raw_layouts(NW)[0]
    raw_s: gl.constexpr = _gemv_raw_layouts(NW)[1]
    CW: gl.constexpr = CK // 4
    ra = gl.arange(0, RT, gl.SliceLayout(1, raw))
    ka = gl.arange(0, CW, gl.SliceLayout(0, raw))
    a_off = ra[:, None] * (K // 4) + ka[None, :]
    a_msk = (ra < R)[:, None] & (ka < CW)[None, :]
    sj = gl.arange(0, GEMV_CHUNK, gl.SliceLayout(1, raw_s))
    s_r = gl.minimum(gl.arange(0, RT, gl.SliceLayout(0, raw_s)), R - 1)
    sa_off = s_r[None, :] * KG + sj[:, None]
    # Rows XOR-swizzled in 8-byte vectors (2 words = 8 codes: the same
    # bytes in both views), so the MFMA reads of 16 rows hit distinct banks.
    words: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 16, [1, 0])
    codes: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 16, [1, 0])
    a_smem = gl.allocate_shared_memory(gl.int32, [RT, CW], words)
    b_smem = gl.allocate_shared_memory(gl.int32, [CT, CW], words)
    a_codes = a_smem.reinterpret(gl.float8e4nv, [RT, CK], codes)
    b_codes = b_smem.reinterpret(gl.float8e4nv, [CT, CK], codes)
    flat1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sa_smem = gl.allocate_shared_memory(gl.uint8, [GEMV_CHUNK * RT], flat1)
    sb_smem = gl.allocate_shared_memory(gl.uint8, [GEMV_CHUNK * CT], flat1)
    a_words = a_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
    # Every chunk's activation loads are issued up front, so the task waits
    # about one memory latency rather than one a chunk (or a group).
    acts = ()
    for c in gl.static_range(CHUNKS):
        kg = k_group0 + c * GEMV_CHUNK
        if TAIL:
            a_live = a_msk & (kg * (GROUP // 4) + ka < K // 4)[None, :]
            s_live = (s_r >= 0)[None, :] & (kg + sj < KG)[:, None]
            a = cdna4.buffer_load(
                a_words, a_off + kg * (GROUP // 4), mask=a_live, other=0, cache=".cv"
            )
            sa = cdna4.buffer_load(
                a_scales, sa_off + kg, mask=s_live, other=0, cache=".cv"
            )
        else:
            a = cdna4.buffer_load(
                a_words, a_off + kg * (GROUP // 4), mask=a_msk, other=0, cache=".cv"
            )
            sa = cdna4.buffer_load(a_scales, sa_off + kg, cache=".cv")
        acts += ((a, sa),)
    acc = gl.zeros([RT, CT], gl.float32, mfma)
    for c in gl.static_range(CHUNKS):
        a_c, sa_c = acts[c]
        b_c, sb_c = weights[c]
        gl.barrier()  # every wave read the previous chunk
        a_smem.store(a_c)
        b_smem.store(b_c)
        sa_smem.store(gl.reshape(sa_c, [GEMV_CHUNK * RT]))
        sb_smem.store(gl.reshape(sb_c, [GEMV_CHUNK * CT]))
        gl.barrier()
        for j in gl.static_range(GEMV_CHUNK):
            a = a_codes.slice(j * GROUP, GROUP, dim=1).load(dot_a)
            b = b_codes.slice(j * GROUP, GROUP, dim=1).permute((1, 0)).load(dot_b)
            sa = sa_smem.slice(j * RT, RT).load(gl.SliceLayout(1, mfma))
            sb = sb_smem.slice(j * CT, CT).load(gl.SliceLayout(0, mfma))
            # E4M3 values are exact in BF16: the MFMA's products are exact
            # and only its FP32 sum rounds, as in the regular kernel.
            if TAIL != EXACT_TAIL or c * GEMV_CHUNK + j < GROUPS:
                part = cdna4.mfma(
                    a.to(gl.bfloat16),
                    b.to(gl.bfloat16),
                    gl.zeros([RT, CT], gl.float32, mfma),
                )
                acc += part * (_scale(sa)[:, None] * _scale(sb)[None, :])
    return acc


@gluon.jit
def qkv_a_weights(task, ops, SPLITS: gl.constexpr, R: gl.constexpr):
    """Issue the ``wq_a_wkv`` loads of ``qkv_a`` task ``task``."""
    GROUPS: gl.constexpr = H // GROUP // SPLITS
    TILES: gl.constexpr = QKVN // _ct(R)
    split = task // TILES
    cols = _gemv_cols(task, QKVN, R)
    return gemv_weights(ops.wqkv, ops.wqkv_scales, cols, split * GROUPS, GROUPS, H, R)


@gluon.jit
def wq_b_weights(task, ops, R: gl.constexpr):
    """Issue the ``wq_b`` loads of ``wq_b`` task ``task``."""
    GROUPS: gl.constexpr = QR // GROUP
    cols = _gemv_tile_cols(task, R)
    return gemv_weights(ops.wq_b, ops.wq_b_scales, cols, 0, GROUPS, QR, R)


@gluon.jit
def qkv_a_stage(
    mb,
    task,
    ops,
    weights,
    SPLITS: gl.constexpr,
    WAIT: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Split ``task // tiles`` of the column tile ``task % tiles`` (``tiles``
    = 1792 / the ``gemv_tile`` columns) of ``wq_a_wkv`` for every row, on
    the ``weights`` ``qkv_a_weights(task)`` issued. With ``WAIT`` it first
    polls the seam's ``seam_in`` flags (one a row) of the same launch."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    TILES: gl.constexpr = QKVN // _ct(R)
    GROUPS: gl.constexpr = H // GROUP // SPLITS
    if WAIT:
        flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        mb.poll_flags("seam_in", gl.minimum(gl.arange(0, 64, flags), R - 1))
        gl.barrier()
    mb.stamp(STAGE, trace.READY)
    split = task // TILES
    mfma: gl.constexpr = _gemv_layouts(R)
    cols = _gemv_cols(task, QKVN, R)
    acc = _gemv_chain(ops.codes, ops.scales, weights, split * GROUPS, GROUPS, H, R)
    mb.stamp(STAGE, trace.COMPUTED)
    rows = gl.arange(0, _rt(R), gl.SliceLayout(1, mfma))
    cdna4.buffer_store(
        acc,
        ops.partial,
        (split * R + rows[:, None]) * QKVN + cols[None, :],
        mask=(rows < R)[:, None] & (cols < QKVN)[None, :],
        cache=".wt",
    )
    mb.raise_flag("front_qkv", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _poll_qkv(mb, SPLITS: gl.constexpr):
    NW: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    count: gl.constexpr = QKVN // _ct(R) * SPLITS
    mb.poll_flags("front_qkv", gl.minimum(gl.arange(0, 1024, flags), count - 1))
    gl.barrier()


@gluon.jit
def _qkv_sum(partial, row, cols, mask, R: gl.constexpr, SPLITS: gl.constexpr):
    """Row ``row``'s BF16 ``qkv`` at ``cols``: the split partials summed in
    split order from split 0, as the regular kernel's last split does
    (``acc = p_0; acc += p_s``), then rounded."""
    acc = cdna4.buffer_load(
        partial, row * QKVN + cols, mask=mask, other=0.0, cache=".cv"
    )
    for s in gl.static_range(1, SPLITS):
        acc += cdna4.buffer_load(
            partial, (s * R + row) * QKVN + cols, mask=mask, other=0.0, cache=".cv"
        )
    return acc.to(gl.bfloat16)


@gluon.jit
def q_norm_stage(
    mb, row, ops, EPS: gl.constexpr, SPLITS: gl.constexpr, STAGE: gl.constexpr
):
    """Row ``row``'s ``q_norm`` and group-32 FP8 of the q latent, as
    ``_rmsnorm_fp8_group32_ue8m0`` computes them (canonical scales)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(NW == 4)
    _poll_qkv(mb, SPLITS)
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NW], [0])
    col = gl.arange(0, Q_BLOCK, layout=layout)
    mask = col < QR
    x = _qkv_sum(ops.partial, row, col, mask, R, SPLITS).to(gl.float32)
    w = cdna4.buffer_load(ops.q_norm_weight, col, mask=mask, other=0.0).to(gl.float32)
    inv = gl.rsqrt(gl.sum(_mul_rn(x, x), 0) / QR + EPS)
    normalized = (x * inv * w).to(gl.bfloat16)
    cdna4.buffer_store(normalized, ops.qr, row * QR + col, mask=mask, cache=".wt")
    values = gl.reshape(normalized.to(gl.float32), [Q_BLOCK // 32, 32])
    raw = gl.maximum(gl.max(gl.abs(values), 1), 1e-4) * (1.0 / 448.0)
    bits = raw.to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    quantized = gl.reshape(values * inverse[:, None], [Q_BLOCK]).to(gl.float8e4nv)
    quantized = gl.convert_layout(quantized, layout)
    cdna4.buffer_store(quantized, ops.q_codes, row * QR + col, mask=mask, cache=".wt")
    group = gl.arange(0, Q_BLOCK // 32, layout=gl.SliceLayout(1, values.type.layout))
    cdna4.buffer_store(
        exponent.to(gl.uint8),
        ops.q_scales,
        row * (QR // 32) + group,
        mask=group < QR // 32,
        cache=".wt",
    )
    mb.raise_flag("front_q", row)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def kv_insert_stage(
    mb,
    row,
    ops,
    num_pages,
    page_stride,
    EPS: gl.constexpr,
    SPLITS: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row ``row``'s SWA record, as ``_swa_rope_insert`` (``"swa"`` format,
    deferred ``kv_norm``) computes and writes it, into page ``slot // 64``
    at ``page_stride`` bytes a page (the pool's page stride: dense pages
    are 64 x 528 B, a pool may pad them)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(NW == 4)
    _poll_qkv(mb, SPLITS)
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout([2], [64], [NW], [0])
    d = gl.arange(0, D, layout=layout)
    full = d < D
    x = _qkv_sum(ops.partial, row, QR + d, full, R, SPLITS).to(gl.float32)
    rstd = gl.rsqrt(gl.sum(_mul_rn(x, x), 0) / D + EPS)
    w = cdna4.buffer_load(ops.kv_norm_weight, d).to(gl.float32)
    normalized = (x * rstd * w).to(gl.bfloat16).to(gl.float32)
    # The partner of dim d (d ^ 1) by the same operations on its own values.
    partner_x = _qkv_sum(ops.partial, row, QR + (d ^ 1), full, R, SPLITS)
    partner_w = cdna4.buffer_load(ops.kv_norm_weight, d ^ 1).to(gl.float32)
    partner = (partner_x.to(gl.float32) * rstd * partner_w).to(gl.bfloat16)
    partner = partner.to(gl.float32)
    position = gl.maximum(gl.load(ops.positions + row).to(gl.int64), 0)
    rope = d >= ROPE_START
    pair = (d - ROPE_START) // 2
    cosine = gl.load(ops.cos_sin + position * 64 + pair, mask=rope, other=1.0)
    sine = gl.load(ops.cos_sin + position * 64 + 32 + pair, mask=rope, other=0.0)
    first = _mul_rn(normalized, cosine)
    second = _mul_rn(partner, sine)
    rotated = gl.where((d & 1) != 0, first + second, first - second)
    rotated = gl.where(rope, rotated.to(gl.bfloat16), normalized.to(gl.bfloat16))
    groups = gl.reshape(rotated.to(gl.float32), [D // 32, 32])
    amax = gl.maximum(gl.max(gl.abs(groups), 1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    # A power of two: the exact reciprocal rounds as the regular division.
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    quantized = gl.reshape(groups * inverse[:, None], [D]).to(gl.float8e4nv)
    quantized = gl.convert_layout(quantized, layout)
    slot = gl.load(ops.slots + row).to(gl.int64)
    live = (slot >= PAGE_ROWS) & (slot < num_pages.to(gl.int64) * PAGE_ROWS)
    page = gl.maximum(slot, 0) // PAGE_ROWS
    at = gl.maximum(slot, 0) % PAGE_ROWS
    gl.store(
        ops.cache + page * page_stride + at * D + d,
        quantized.to(gl.uint8, bitcast=True),
        mask=live & full,
    )
    s = gl.arange(0, D // 32, layout=gl.SliceLayout(1, groups.type.layout))
    gl.store(
        ops.cache + page * page_stride + PAGE_ROWS * D + at * RECORD_SCALES + s,
        exponent.to(gl.uint8),
        mask=live & (s < RECORD_SCALES),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _pair_swap(acc, R: gl.constexpr):
    """``acc`` with columns ``n`` and ``n ^ 1`` exchanged: a tile's 16
    columns start at a multiple of 16, so a RoPE partner is in the same
    tile and its value is the tile's own (only moved, not recomputed)."""
    NW: gl.constexpr = gl.num_warps()
    RT: gl.constexpr = _rt(R)
    CT: gl.constexpr = _ct(R)
    mfma: gl.constexpr = _gemv_layouts(R)
    whole: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, NW], [1, 0])
    pairs = gl.reshape(gl.convert_layout(acc, whole), [RT, CT // 2, 2])
    even, odd = gl.split(pairs)
    swapped = gl.reshape(gl.join(odd, even), [RT, CT])
    return gl.convert_layout(swapped, mfma)


@gluon.jit
def wq_b_stage(mb, task, ops, weights, HEADS_PADDED: gl.constexpr, STAGE: gl.constexpr):
    """Columns ``16 task ..`` of the rank's ``wq_b`` for every row, rounded
    to BF16, with ``_rope_pad_query``'s RoPE on a head's last 64 dims, on
    the ``weights`` ``wq_b_weights(task)`` issued."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    flags: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    mb.poll_flags("front_q", gl.minimum(gl.arange(0, 64, flags), R - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    GROUPS: gl.constexpr = QR // GROUP
    mfma: gl.constexpr = _gemv_layouts(R)
    CT: gl.constexpr = _ct(R)
    n = _gemv_tile_cols(task, R)
    acc = _gemv_chain(ops.q_codes, ops.q_scales, weights, 0, GROUPS, QR, R)
    value = acc.to(gl.bfloat16)
    head = task // (D // CT)
    d = n % D
    rows = gl.arange(0, _rt(R), gl.SliceLayout(1, mfma))
    if (task % (D // CT)) * CT >= ROPE_START:
        partner = _pair_swap(acc, R)
        position = gl.load(ops.positions + gl.minimum(rows, R - 1)).to(gl.int64)
        position = gl.maximum(position, 0)
        pair = (d - ROPE_START) // 2
        cosine = gl.load(ops.cos_sin + position[:, None] * 64 + pair[None, :])
        sine = gl.load(ops.cos_sin + position[:, None] * 64 + 32 + pair[None, :])
        first = _mul_rn(value.to(gl.float32), cosine)
        second = _mul_rn(partner.to(gl.bfloat16).to(gl.float32), sine)
        odd = ((d & 1) != 0)[None, :] & (rows >= 0)[:, None]
        value = gl.where(odd, first + second, first - second).to(gl.bfloat16)
    mb.stamp(STAGE, trace.COMPUTED)
    cdna4.buffer_store(
        value,
        ops.q_out,
        (rows[:, None] * HEADS_PADDED + head) * D + d[None, :],
        mask=(rows < R)[:, None] & (d < D)[None, :],
    )
    mb.stamp(STAGE, trace.END)


__all__ = [
    "MAX_SPLITS",
    "NUM_WARPS",
    "QKV_N",
    "QKV_TILES",
    "REGIONS",
    "FrontOperands",
    "gemv_tile",
    "gemv_weights",
    "kv_insert_stage",
    "q_norm_stage",
    "qkv_a_stage",
    "qkv_a_weights",
    "qkv_tasks",
    "qkv_splits",
    "stages",
    "wq_b_stage",
    "wq_b_weights",
    "wqb_splits",
]
