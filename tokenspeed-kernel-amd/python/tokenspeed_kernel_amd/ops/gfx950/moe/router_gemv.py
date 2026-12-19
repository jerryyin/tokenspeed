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

"""Split-K MoE router GEMV and GEMM for AMD GFX950."""

from __future__ import annotations

import weakref

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = [
    "shuffle_router_gate_gfx950",
    "shuffled_router_gate",
    "launch_gluon_router_sqrt_softplus_topk_gemv_gfx950",
    "launch_gluon_router_splitk_gemm_gfx950",
    "router_splitk_config",
    "router_splitk_splits",
    "ROUTER_SPLITK_CONFIGS",
    "ROUTER_SPLITK_MAX_ROWS",
]

cdna4 = gl.amd.cdna4


@gluon.jit
def gluon_router_sqrt_softplus_topk_gemv_gfx950(
    x,
    w,
    partials,
    M,
    stride_xm,
    stride_wn,
    stride_ps,
    stride_pm,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    M_TILES: gl.constexpr,
):
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1)
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, gl.num_warps()],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    k0 = pid_k * BLOCK_K
    bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, dot_b))[:, None]
    bn = (
        pid_n * BLOCK_N
        + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, dot_b))[None, :]
    )
    # The weight tile is read once; every 16-row tile reuses it.
    b = cdna4.buffer_load(w, (bn * stride_wn + k0 + bk).to(gl.int32))
    am = gl.arange(0, 16, layout=gl.SliceLayout(1, dot_a))[:, None]
    ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, dot_a))[None, :]
    cm = gl.arange(0, 16, layout=gl.SliceLayout(1, mfma))[:, None]
    cn = (
        pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, mfma))[None, :]
    )
    for t in gl.static_range(M_TILES):
        rows = t * 16 + am
        a = cdna4.buffer_load(
            x,
            (rows * stride_xm + k0 + ak).to(gl.int32),
            mask=(rows < M) & (ak < BLOCK_K),
            other=0.0,
        )
        acc = cdna4.mfma(a, b, gl.zeros([16, BLOCK_N], gl.float32, mfma))
        out_rows = t * 16 + cm
        cdna4.buffer_store(
            acc,
            partials,
            (pid_k * stride_ps + out_rows * stride_pm + cn).to(gl.int32),
            mask=(out_rows < M) & (cn < (pid_n + 1) * BLOCK_N),
        )


def launch_gluon_router_sqrt_softplus_topk_gemv_gfx950(
    x: torch.Tensor,
    weight: torch.Tensor,
    block_k: int = 512,
    block_n: int = 16,
) -> torch.Tensor:
    """Return FP32 split-K partials ``[K // block_k, M, N]`` of ``x @ weight.T``.

    Summing the partials over dim 0 in order yields the router logits.
    """
    tokens, hidden = x.shape
    experts = weight.shape[0]
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("router GEMV requires BF16 inputs")
    if weight.shape[1] != hidden or x.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("router GEMV requires row-major x and a contiguous weight")
    if hidden % block_k or experts % block_n:
        raise ValueError("router GEMV requires K % block_k == 0 and N % block_n == 0")
    split = hidden // block_k
    partials = torch.empty(
        (split, tokens, experts), dtype=torch.float32, device=x.device
    )
    if tokens == 0:
        return partials
    gluon_router_sqrt_softplus_topk_gemv_gfx950[(experts // block_n, split)](
        x,
        weight,
        partials,
        tokens,
        x.stride(0),
        weight.stride(0),
        partials.stride(0),
        partials.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        M_TILES=triton.cdiv(tokens, 16),
        num_warps=block_n // 16,
    )
    return partials


@gluon.jit
def gluon_router_splitk_gemm_gfx950(
    x,
    w,
    partials,
    M,
    stride_xm,
    stride_wn,
    stride_ps,
    stride_pm,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    K_ITERS: gl.constexpr,
    N_TILES: gl.constexpr,
    SPLITS: gl.constexpr,
    XCD_SLABS: gl.constexpr,
    W_SHUFFLED: gl.constexpr,
    K_STEPS: gl.constexpr,
):
    """One ``BLOCK_M`` x ``BLOCK_N`` tile of one k-slice's FP32 partial of
    ``x @ w.T``: ``K_ITERS`` steps of ``BLOCK_K``, both operands loaded from
    global memory straight into the MFMA operand layouts (no LDS), the waves
    side by side over N. A 1-D grid: with ``XCD_SLABS`` program i runs on XCD
    i % 8 (the hardware's round robin), which owns one of 8 slabs of M tiles,
    so each XCD's L2 reads its rows of x once (the weight once an XCD);
    without it the N tiles vary fastest, then the k-slices, then the M tiles.
    ``W_SHUFFLED``: ``w`` is ``shuffle_router_gate_gfx950``'s layout, so a
    wave's 16 x 32 weight fragment is one contiguous 1 KB run (``K_STEPS`` =
    K / 32); else row-major [N, K]."""
    pid = gl.program_id(0)
    if XCD_SLABS:
        m_tiles = gl.cdiv(M, BLOCK_M)
        slab = gl.cdiv(m_tiles, 8)
        local = pid // 8
        rest = local // slab
        pid_m = (pid % 8) * slab + local % slab
        pid_k = rest % SPLITS
        pid_n = rest // SPLITS
    else:
        pid_n = pid % N_TILES
        pid_k = (pid // N_TILES) % SPLITS
        pid_m = pid // (N_TILES * SPLITS)
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, gl.num_warps()],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    am = (
        pid_m * BLOCK_M
        + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, dot_a))[:, None]
    )
    ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, dot_a))[None, :]
    bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, dot_b))[:, None]
    bn = (
        pid_n * BLOCK_N
        + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, dot_b))[None, :]
    )
    # A slab's last programs may lie past the rows: their loads and stores
    # are masked off.
    a_mask = (am < M) & (ak < BLOCK_K)
    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma)
    k_base = pid_k * (K_ITERS * BLOCK_K)
    for step in gl.static_range(K_ITERS):
        k0 = k_base + step * BLOCK_K
        if W_SHUFFLED:
            # [N / 16, K / 32, 4, 16, 8]: lane 16 g + j holds row 16 t + j,
            # k 32 s + 8 g .. + 7, the MFMA B fragment's order.
            # A row's part plus a k's part; 8 consecutive k (one lane's
            # 16 bytes) are contiguous, which the compiler is told.
            b_offsets = (
                (bn // 16) * (K_STEPS * 512)
                + (bn % 16) * 8
                + (k0 // 32) * 512
                + (bk // 32) * 512
                + ((bk % 32) // 8) * 128
                + bk % 8
            )
            b_offsets = gl.max_contiguous(gl.multiple_of(b_offsets, [8, 1]), [8, 1])
        else:
            b_offsets = bn * stride_wn + k0 + bk
        b = cdna4.buffer_load(w, b_offsets.to(gl.int32))
        a = cdna4.buffer_load(
            x, (am * stride_xm + k0 + ak).to(gl.int32), mask=a_mask, other=0.0
        )
        acc = cdna4.mfma(a, b, acc)
    cm = (
        pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, mfma))[:, None]
    )
    cn = (
        pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, mfma))[None, :]
    )
    cdna4.buffer_store(
        acc,
        partials,
        (pid_k * stride_ps + cm * stride_pm + cn).to(gl.int32),
        mask=(cm < M) & (cn < (pid_n + 1) * BLOCK_N),
    )


#: The split-K router GEMM's rows: decode batches a DEP8 rank serves (the
#: gfx950 router GEMV serves 1-128; above 1,024 rows the prompt pass's
#: hipBLASLt GEMM is level with vLLM's, which runs the same one there).
ROUTER_SPLITK_MAX_ROWS = 1024

#: (rows upper bound, (BLOCK_M, BLOCK_N, BLOCK_K, K_ITERS, WAVES, XCD_SLABS))
#: per row bucket of ``launch_gluon_router_splitk_gemm_gfx950``; the k-slices
#: are K / (BLOCK_K * K_ITERS), the waves side by side over BLOCK_N (each
#: BLOCK_N / WAVES experts, a multiple of 16), XCD_SLABS 1 the per-XCD row
#: slabs (0: N tiles fastest).
ROUTER_SPLITK_CONFIGS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (128, (32, 32, 128, 5, 1, 1)),
    (256, (32, 32, 128, 5, 1, 1)),
    (512, (32, 32, 128, 5, 1, 1)),
    (768, (32, 64, 128, 5, 1, 0)),
    (ROUTER_SPLITK_MAX_ROWS, (32, 64, 128, 5, 1, 0)),
)


def shuffle_router_gate_gfx950(weight: torch.Tensor) -> torch.Tensor:
    """The router gate ``[N, K]`` (BF16, row-major) in the layout the split-K
    GEMM's ``W_SHUFFLED`` reads: ``[N / 16, K / 32, 4, 16, 8]`` with element
    ``w[16 t + j, 32 s + 8 g + e]`` at ``[t, s, g, j, e]``, so lane ``16 g + j``
    of a wave loads its MFMA 16x16x32 B fragment from one contiguous 1 KB run
    (the layout of vLLM's ``router_shuffle_gate``). A permutation: the same
    values, the same sums."""
    experts, hidden = weight.shape
    if weight.dtype != torch.bfloat16 or experts % 16 or hidden % 32:
        raise ValueError("router gate shuffle requires BF16 [N % 16, K % 32]")
    return (
        weight.reshape(experts // 16, 16, hidden // 32, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(experts, hidden)
    )


# Shuffled copies of the gate weights the split-K router has served: by the
# weight tensor's id, with a weak reference that proves the id is still that
# tensor (a freed tensor's id and storage are reused) and the version it was
# shuffled at (an in-place weight update makes a new copy).
_SHUFFLED_GATES: dict[int, tuple] = {}


def shuffled_router_gate(weight: torch.Tensor) -> torch.Tensor | None:
    """``shuffle_router_gate_gfx950(weight)``, made once per weight (and per
    in-place update) and kept while the weight lives; None while a graph is
    being captured and no copy exists yet (the caller then reads the
    row-major weight: the same values; warmup makes the copies before
    capture)."""
    entry = _SHUFFLED_GATES.get(id(weight))
    if entry is not None:
        ref, version, shuffled = entry
        if ref() is weight and version == weight._version:
            return shuffled
    if torch.cuda.is_current_stream_capturing():
        return None
    for key in [k for k, (ref, _, _) in _SHUFFLED_GATES.items() if ref() is None]:
        del _SHUFFLED_GATES[key]
    shuffled = shuffle_router_gate_gfx950(weight)
    _SHUFFLED_GATES[id(weight)] = (weakref.ref(weight), weight._version, shuffled)
    return shuffled


def router_splitk_config(tokens: int, configs=ROUTER_SPLITK_CONFIGS) -> tuple[int, ...]:
    """``(BLOCK_M, BLOCK_N, BLOCK_K, K_ITERS, WAVES, XCD_SLABS)`` of the bucket
    holding ``tokens`` rows (the last bucket's above them)."""
    for bound, config in configs:
        if tokens <= bound:
            return config
    return configs[-1][1]


def router_splitk_splits(hidden: int, config: tuple[int, ...]) -> int:
    """The k-slices (partials) ``config`` splits ``hidden`` into."""
    block_k, k_iters = config[2], config[3]
    if hidden % (block_k * k_iters):
        raise ValueError(
            f"hidden {hidden} is not a multiple of BLOCK_K * K_ITERS "
            f"= {block_k * k_iters}"
        )
    return hidden // (block_k * k_iters)


def launch_gluon_router_splitk_gemm_gfx950(
    x: torch.Tensor,
    weight: torch.Tensor,
    config: tuple[int, ...] | None = None,
    weight_shuffled: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 split-K partials ``[splits, M, N]`` of ``x @ weight.T`` (BF16).

    ``weight_shuffled``: ``shuffle_router_gate_gfx950(weight)``, read instead
    of ``weight`` (the same values in coalesced fragments; same partials).

    Summing the partials over dim 0 in slice order yields the router logits
    (the sqrt-softplus top-k does so on load). ``config`` is ``(BLOCK_M,
    BLOCK_N, BLOCK_K, K_ITERS[, WAVES[, XCD_SLABS]])`` (WAVES default
    min(4, BLOCK_N / 16), XCD_SLABS default 1), default
    ``router_splitk_config(M)``.
    """
    tokens, hidden = x.shape
    experts = weight.shape[0]
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("router GEMM requires BF16 inputs")
    if weight.shape[1] != hidden or x.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("router GEMM requires row-major x and a contiguous weight")
    config = tuple(config or router_splitk_config(tokens))
    block_m, block_n, block_k, k_iters = config[:4]
    waves = config[4] if len(config) > 4 else min(4, block_n // 16)
    xcd_slabs = bool(config[5]) if len(config) > 5 else True
    if (
        experts % block_n
        or block_m % 16
        or block_n % (16 * waves)
        or waves not in (1, 2, 4, 8)
    ):
        raise ValueError(
            "router GEMM requires N % BLOCK_N == 0, BLOCK_M a multiple of 16 and "
            "BLOCK_N a multiple of 16 x WAVES (1, 2, 4 or 8)"
        )
    splits = router_splitk_splits(hidden, config)
    partials = torch.empty(
        (splits, tokens, experts), dtype=torch.float32, device=x.device
    )
    if tokens == 0:
        return partials
    m_tiles = triton.cdiv(tokens, block_m)
    if xcd_slabs:
        m_tiles = 8 * triton.cdiv(m_tiles, 8)
    if weight_shuffled is not None and weight_shuffled.shape != weight.shape:
        raise ValueError("the shuffled gate must have the weight's shape")
    gluon_router_splitk_gemm_gfx950[(experts // block_n * splits * m_tiles,)](
        x,
        weight if weight_shuffled is None else weight_shuffled,
        partials,
        tokens,
        x.stride(0),
        weight.stride(0),
        partials.stride(0),
        partials.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        K_ITERS=k_iters,
        N_TILES=experts // block_n,
        SPLITS=splits,
        XCD_SLABS=xcd_slabs,
        W_SHUFFLED=weight_shuffled is not None,
        K_STEPS=hidden // 32,
        num_warps=waves,
    )
    return partials
