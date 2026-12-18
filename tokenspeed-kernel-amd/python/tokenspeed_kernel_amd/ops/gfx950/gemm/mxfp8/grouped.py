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

"""Grouped MXFP8 GEMM for gfx950: ``out[m, g, :] = x[m, g, :] @ W[g]^T``.

DeepSeek V4.1's wo_a (8 groups of N 1,024 x K 4,096 at DEP8) on the
checkpoint's E4M3 codes with 1 x 32 UE8M0 activation scales and the
checkpoint's 32 x 32 weight scales expanded to one byte per weight row and
32 K (``[G * N, K / 32]``, as the model's loader already stores them). One
launch covers every group: the existing MXFP8 GEMMs treat the stacked weight
``[G * N, K]`` as one ``N = G * N`` GEMM and offset A (token-major
``[M, G, K]``) by the group of each N tile (``GROUP_N``):

- up to ``MAX_M`` (1,024) rows the decode kernel (``decode.py``) with the
  grouped tile table below, optionally quantizing its output in the epilogue
  to the group-32 E4M3 codes and UE8M0 bytes an MXFP8 GEMM (wo_b) reads;
- above, the large-tile kernel (``mm.py``, 256 x 256 eight-wave tiles) with
  BF16 output, followed by ``gluon_quantize_fp8_group32_ue8m0_gfx950`` when
  the caller asks for E4M3 output.

The tile table follows amd_kernels' ``mxfp8_grouped_g8_n1024_k4096`` row
windows (its swept tiles, M rounded up to powers of two; B through LDS, which
this kernel always uses). It is not yet swept on this kernel.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import triton
from tokenspeed_kernel_amd.ops.gfx950 import quantization as _quantization
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode as _decode
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm as _mm

MXFP8_SCALE_GROUP = 32
MAX_M = _decode.MAX_M
GROUPED_M_BUCKETS = _decode.DECODE_M_BUCKETS
_Config = _decode._Config

# (groups, N per group, K) -> M bucket -> decode-kernel config (BLOCK_M,
# BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, NUM_BUFFERS, SPLIT_K, NUM_XCDS). From
# amd_kernels' measured windows for the same shape (tile_m, tile_n, tile_k,
# m_warp, n_warp, num_buffers): <=32 32x32x256 1x2 5; <=64 64x32x128 4x1 5;
# <=128 64x64x256 2x2 3; <=256 64x128x256 1x4 3; <=512 128x128x128 1x4 4;
# <=1024 128x256x128 1x4 3. Its <=768 window (96x128x128, two waves, B in
# registers) takes the 512 bucket's four-wave tile here: with B through LDS a
# two-wave 128 x 128 tile fills one workgroup a CU (101 KiB of LDS) and so
# half the SIMDs. One K split everywhere: the grids are 64-1,024 programs.
_GROUPED_DECODE_CONFIGS: dict[tuple[int, int, int], dict[int, _Config]] = {
    (8, 1024, 4096): {
        16: (16, 32, 256, 1, 2, 5, 1, 8),
        32: (32, 32, 256, 1, 2, 5, 1, 8),
        64: (64, 32, 128, 4, 1, 5, 1, 8),
        128: (64, 64, 256, 2, 2, 3, 1, 8),
        256: (64, 128, 256, 1, 4, 3, 1, 8),
        512: (128, 128, 128, 1, 4, 4, 1, 8),
        768: (128, 128, 128, 1, 4, 4, 1, 8),
        1024: (128, 256, 128, 1, 4, 3, 1, 8),
    },
}


# The tiles that read a (16, 16)-preshuffled stacked weight (b_preshuffled)
# where they differ from the table above: a one-wave-row tile loads B straight
# into registers, so B needs no LDS ring and a 64x128x256 tile (one A ring of
# 48 KiB) keeps two workgroups a CU. Measured on MI355X (r2-preshuffle, FP8 wo_a
# with the quantizing epilogue, graph replay, 256 MiB clear, 3 repetitions):
# at 384 / 450 / 504 / 600 rows 41.7 / 42.8 / 45.2 / 54.5 us against the
# row-major table's 128x128x128 1x4 tile's 45.2 / 45.4 / 45.6 / 70.9 and the
# same tile preshuffled 44.2 / 44.7 / 45.3 / 57.7.
_GROUPED_PRESHUFFLED_DECODE_CONFIGS: dict[tuple[int, int, int], dict[int, _Config]] = {
    (8, 1024, 4096): {
        512: (64, 128, 256, 1, 4, 3, 1, 8),
        768: (64, 128, 256, 1, 4, 3, 1, 8),
    },
}


def _bucket(m: int) -> int:
    return next(bound for bound in GROUPED_M_BUCKETS if m <= bound)


def grouped_decode_config(
    m: int, groups: int, n: int, k: int, b_preshuffled: bool = False
) -> _Config | None:
    """The decode-kernel config of an ``m``-row grouped launch, or None when
    the large-tile kernel serves it (above ``MAX_M`` rows with whole 256-column
    tiles in every group). Shapes without a table entry take the decode
    kernel's heuristic tile of the bucket (at most its 256-row one) without
    split-K. ``b_preshuffled``: the preshuffled weight's own entries first."""
    if m > MAX_M and n % _mm.MXFP8_BLOCK_N == 0:
        return None
    bucket = _bucket(min(m, MAX_M))
    tuned = None
    if b_preshuffled:
        tuned = _GROUPED_PRESHUFFLED_DECODE_CONFIGS.get((groups, n, k), {}).get(bucket)
    if tuned is None:
        tuned = _GROUPED_DECODE_CONFIGS.get((groups, n, k), {}).get(bucket)
    if tuned is not None:
        return tuned
    bucket = min(_bucket(min(m, MAX_M)), 256)
    block_m, block_n, block_k, warps_m, warps_n, buffers, _, xcds = (
        _decode._heuristic_config(min(m, bucket), n, k, bucket)
    )
    k_tiles = triton.cdiv(k, block_k)
    return (
        block_m,
        block_n,
        block_k,
        warps_m,
        warps_n,
        min(buffers, max(2, k_tiles)),
        1,
        xcds,
    )


def supports_gluon_grouped_mm_mxfp8_gfx950(groups: int, n: int, k: int) -> bool:
    """Whether the grouped GEMM covers ``groups`` x ``[n, k]`` weights at any
    row count: whole 32-column scale groups and 64-column tiles in a group,
    and K in whole 128-wide K tiles of whole scale groups."""
    return (
        groups >= 1
        and n % 64 == 0
        and k % 128 == 0
        and k >= 256
        # Buffer offsets are 32-bit.
        and groups * n * k < 2**31
    )


def _check(x, x_scales, weight, weight_scales):
    if x.ndim != 3 or x.dtype != torch.float8_e4m3fn:
        raise ValueError("grouped MXFP8 GEMM takes E4M3 x [M, groups, K]")
    m, groups, k = x.shape
    if weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous():
        raise ValueError("grouped MXFP8 GEMM takes contiguous E4M3 weights")
    if weight.numel() % (groups * k):
        raise ValueError("grouped MXFP8 weight must be [groups * N, K]")
    n = weight.numel() // (groups * k)
    if not supports_gluon_grouped_mm_mxfp8_gfx950(groups, n, k):
        raise ValueError(f"grouped MXFP8 GEMM does not cover {groups} x [{n}, {k}]")
    if x.stride(2) != 1 or x.stride(0) % 16 or x.stride(1) % 16 or x.data_ptr() % 16:
        raise ValueError(
            "grouped MXFP8 x needs a unit inner stride and 16-byte-aligned "
            "token and group strides"
        )
    if (
        x_scales.dtype != torch.uint8
        or tuple(x_scales.shape) != (m, groups, k // MXFP8_SCALE_GROUP)
        or x_scales.stride(2) != 1
        or x_scales.stride(0) % 4
        or x_scales.stride(1) % 4
        or x_scales.data_ptr() % 4
    ):
        raise ValueError(
            "grouped MXFP8 x_scales must be uint8 UE8M0 [M, groups, K/32] with "
            "a unit inner stride and 4-byte-aligned token and group strides"
        )
    if (
        weight_scales.dtype != torch.uint8
        or tuple(weight_scales.shape) != (groups * n, k // MXFP8_SCALE_GROUP)
        or not weight_scales.is_contiguous()
    ):
        raise ValueError(
            "grouped MXFP8 weight_scales must be contiguous uint8 UE8M0 "
            "[groups * N, K/32] (prepare_gluon_grouped_mm_mxfp8_scales)"
        )
    devices = {t.device for t in (x, x_scales, weight, weight_scales)}
    if len(devices) != 1 or not x.is_cuda:
        raise ValueError("grouped MXFP8 operands must share one GPU")
    return m, groups, n, k


def prepare_gluon_grouped_mm_mxfp8_scales(
    weight_scales: torch.Tensor, groups: int
) -> torch.Tensor:
    """The kernel's weight scales: the canonical UE8M0 ``[groups * N, K/32]``
    bytes (one per weight row and 32 K; the loader expands the checkpoint's
    32 x 32 blocks to them), copied once at load so the caller's stay
    unchanged."""
    if (
        weight_scales.dtype != torch.uint8
        or weight_scales.ndim != 2
        or weight_scales.shape[0] % groups
    ):
        raise ValueError("grouped MXFP8 weight scales must be uint8 [groups * N, K/32]")
    return weight_scales.contiguous().clone()


def launch_gluon_grouped_mm_mxfp8_gfx950(
    x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    out_scales: torch.Tensor | None = None,
    b_preshuffled: bool = False,
) -> torch.Tensor:
    """Grouped E4M3 GEMM ``out[m, g, :] = x[m, g, :] @ W[g]^T``.

    Args:
        x: E4M3 ``[M, groups, K]``, unit inner stride, 16-byte-aligned token
            and group strides (token-major, as the group-32 quantizer writes
            ``[M, groups * K]``).
        x_scales: uint8 UE8M0 ``[M, groups, K/32]`` with a unit inner stride.
        weight: Contiguous E4M3 ``[groups * N, K]`` (or ``[groups, N, K]``);
            group g owns rows ``[g * N, (g + 1) * N)``.
        weight_scales: ``prepare_gluon_grouped_mm_mxfp8_scales``' bytes.
        out: BF16 ``[M, groups, N]`` (or ``[M, groups * N]``), contiguous.
            With ``out_scales``: E4M3 ``[M, groups * N]`` codes instead.
        b_preshuffled: ``weight`` holds the (16, 16)-preshuffled bytes of the
            stacked ``[groups * N, K]`` weight
            (``preshuffle_mxfp8_weight_gfx950``, which leaves each group's
            rows in place), read by both kernels; bitwise the row-major
            weight's result.
        out_scales: Contiguous uint8 ``[M, groups * N / 32]``:
            store the group-32 E4M3 codes of the BF16-rounded output and their
            UE8M0 bytes (``quantize_fp8``'s token-group rule) instead of BF16.

    Returns:
        ``out`` (allocated when None).
    """
    m, groups, n, k = _check(x, x_scales, weight, weight_scales)
    quantize = out_scales is not None
    out_dtype = torch.float8_e4m3fn if quantize else torch.bfloat16
    if out is None:
        out = torch.empty((m, groups * n), dtype=out_dtype, device=x.device)
    if (
        out.dtype != out_dtype
        or out.numel() != m * groups * n
        or not out.is_contiguous()
        or out.device != x.device
    ):
        raise ValueError(
            f"grouped MXFP8 out must be contiguous {out_dtype} [M, groups * N]"
        )
    if quantize and (
        out_scales.dtype != torch.uint8
        or tuple(out_scales.shape) != (m, groups * n // MXFP8_SCALE_GROUP)
        or not out_scales.is_contiguous()
        or out_scales.device != x.device
    ):
        raise ValueError(
            "grouped MXFP8 out_scales must be contiguous uint8 [M, groups * N / 32]"
        )
    if m:
        _launch_grouped(
            x,
            x_scales,
            weight.view(groups * n, k),
            weight_scales,
            out,
            out_scales,
            b_preshuffled=b_preshuffled,
        )
    return out


def _launch_grouped(x, x_scales, b, b_scales, out, out_scales, *, b_preshuffled=False):
    """Pick the kernel for ``x``'s rows and launch it (operands as checked by
    ``launch_gluon_grouped_mm_mxfp8_gfx950``; no device checks here)."""
    m, groups, k = x.shape
    n = b.shape[0] // groups
    quantize = out_scales is not None
    a = x[:, 0, :]
    a_scales = x_scales[:, 0, :]
    c = out.view(m, groups * n)
    config = grouped_decode_config(m, groups, n, k, b_preshuffled)
    if config is not None:
        if n % config[1] or (quantize and config[1] % MXFP8_SCALE_GROUP):
            raise ValueError(f"grouped MXFP8 tile {config} does not divide N={n}")
        _decode._launch(
            a,
            b,
            a_scales,
            b_scales,
            c,
            config,
            None,
            group_n=n,
            stride_ag=x.stride(1),
            stride_asg=x_scales.stride(1),
            out_scales=out_scales,
            b_preshuffled=b_preshuffled,
        )
        return
    target = (
        torch.empty((m, groups * n), dtype=torch.bfloat16, device=x.device)
        if quantize
        else c
    )
    _launch_large_tile(
        a,
        b,
        a_scales,
        b_scales,
        target,
        n,
        x.stride(1),
        x_scales.stride(1),
        b_preshuffled=b_preshuffled,
    )
    if quantize:
        # gluon_quantize_fp8_group32_ue8m0_gfx950 straight into the caller's
        # codes and bytes (both contiguous, checked by the launcher).
        width = groups * n
        num_groups = m * (width // MXFP8_SCALE_GROUP)
        per_cta = _quantization._GROUPS_PER_CTA
        _quantization.gluon_quantize_fp8_group32_ue8m0_gfx950[
            (triton.cdiv(num_groups, per_cta),)
        ](
            target,
            c,
            out_scales,
            num_groups,
            K=width,
            X_STRIDE=width,
            GROUPS_PER_CTA=per_cta,
            NUM_WARPS=_quantization._NUM_WARPS,
            num_warps=_quantization._NUM_WARPS,
        )


def _launch_large_tile(
    a, b, a_scales, b_scales, c, group_n, stride_ag, stride_asg, *, b_preshuffled=False
):
    """The 256 x 256 eight-wave kernel over all groups in one launch, one K
    split, native UE8M0 scales copied asynchronously beside the values."""
    m, k = a.shape
    n = b.shape[0]
    block_m, block_n = _mm.MXFP8_BLOCK_M, _mm.MXFP8_BLOCK_N
    grid_mn = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    even_k = k % _mm.MXFP8_K_UNROLL == 0
    async_scales = even_k and all(
        scale.stride(1) == 1 and scale.stride(0) % 4 == 0 and scale.data_ptr() % 4 == 0
        for scale in (a_scales, b_scales)
    )
    _mm._launch_pipeline_fp32_or_native(
        a,
        b,
        a_scales,
        b_scales,
        c,
        m,
        n,
        k,
        block_m,
        block_n,
        grid_mn,
        1,
        _mm.MXFP8_SCALES_ASYNC if async_scales else _mm.MXFP8_SCALES_DIRECT,
        even_k,
        False,
        _mm.MXFP8_NUM_WARPS,
        _mm.MXFP8_WAVES_PER_EU,
        channel_scales=False,
        group_n=group_n,
        stride_ag=stride_ag,
        stride_asg=stride_asg,
        b_preshuffled=b_preshuffled,
    )


__all__ = [
    "MAX_M",
    "grouped_decode_config",
    "launch_gluon_grouped_mm_mxfp8_gfx950",
    "prepare_gluon_grouped_mm_mxfp8_scales",
    "supports_gluon_grouped_mm_mxfp8_gfx950",
]
