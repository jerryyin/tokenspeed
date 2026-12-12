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

"""gfx950 FP8-dot prefill attention over an E4M3 workspace (opt-in,
``TOKENSPEED_DSV41_PREFILL_FP8=1``).

Tolerances. The kernel quantizes q to E4M3 with one scale per (token, head)
and P to E4M3 before the PV MFMA; K and V are the workspace's E4M3 codes. So
against the torch reference fed the same quantized q and the E4M3 workspace
values, the error is P's rounding: each weight carries a relative error of at
most 2**-4 (three mantissa bits, round to nearest even), so an output element
is off by at most 2**-4 of the same attention over |V| (``attn_abs`` below),
plus the BF16 store (2**-8 relative) and FP32 accumulation order (an absolute
4e-3). Against the exact BF16-q reference over the same values, q's rounding
adds a score error (also 2**-4 relative per element, about 3.6 % rms): on these
random inputs the worst cosine similarity per token and head measured 0.9974
(gfx950, first run), so the check is at least 0.995, about twice that
deviation.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
    torch_dsv41_dense_attention,
)
from tokenspeed_kernel.ops.attention import dsv41

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

from utils import is_cdna4  # noqa: E402

from tokenspeed_kernel.benchmark.generators.dsv41 import (  # noqa: E402
    prefill_batch_layout,
)

E4M3_MAX = 448.0
needs_gfx950 = pytest.mark.skipif(
    not is_cdna4() or not torch.cuda.is_available(), reason="gfx950 FP8 prefill gluon"
)


def _quantize_q(q: torch.Tensor) -> torch.Tensor:
    """q as the kernel's prologue rounds it: E4M3 with amax / 448 per head."""
    q32 = q.float()
    scale = q32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / E4M3_MAX
    codes = (q32 / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return codes.float() * scale


def _attend(q32, kv32, indices, lens, sink, scale):
    """Vectorized torch_dsv41_dense_attention, FP32: (out, attention over |V|)."""
    rows = kv32.shape[0]
    width = indices.shape[1]
    idx = indices.long()
    valid = (idx >= 0) & (idx < rows)
    valid &= torch.arange(width, device=idx.device)[None, :] < lens[:, None]
    keys = kv32[idx.clamp(0, rows - 1)]
    logits = torch.einsum("thd,twd->thw", q32, keys) * scale
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    sinks = sink.float()[None, :, None].expand(q32.shape[0], -1, 1)
    p = torch.cat((logits, sinks), dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("thw,twd->thd", p, keys), torch.einsum(
        "thw,twd->thd", p, keys.abs()
    )


def _check(actual, q, kv8, indices, lens, sink, scale):
    kv32 = kv8.float().reshape(-1, 512)
    ref_q, attn_abs = _attend(_quantize_q(q), kv32, indices, lens, sink, scale)
    err = (actual.float() - ref_q).abs()
    bound = 2.0**-4 * attn_abs + 2.0**-8 * ref_q.abs() + 4e-3
    worst = (err / bound).max().item()
    assert worst <= 1.0, f"P rounding bound exceeded: max err / bound = {worst:.3f}"
    exact, _ = _attend(q.float(), kv32, indices, lens, sink, scale)
    live = exact.abs().amax(dim=-1) > 0
    cos = torch.nn.functional.cosine_similarity(actual.float(), exact, dim=-1)
    assert cos[live].min().item() >= 0.995, cos[live].min().item()
    # rows without a key come out exactly zero, as the BF16 kernel's
    assert torch.count_nonzero(actual[~live]).item() == 0
    return worst, cos[live].min().item()


def _fp8_rows(shape, generator, device):
    return torch.randn(shape, device=device, generator=generator).to(
        torch.float8_e4m3fn
    )


@needs_gfx950
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("width", [128, 133, 640])
def test_fp8_prefill_matches_reference_with_holes(heads: int, width: int) -> None:
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(41)
    tokens, kv_rows = 9, width + 96
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv8 = _fp8_rows((kv_rows, 512), g, device)
    # -2 and rows past the workspace are holes, as -1 is
    indices = torch.randint(
        -2, kv_rows + 8, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    lens = torch.tensor(
        [width, 1, 0, width // 2, 3, width, 64, 65, width - 1],
        dtype=torch.int32,
        device=device,
    )
    sink = torch.linspace(-4, 4, heads, dtype=torch.float32, device=device)
    scale = 512**-0.5
    if width == 133:
        # DSpark's window plus its block: no registered dense_prefill width;
        # the selected-attention launcher hands it to the kernel directly.
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

        actual = dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950(
            q, kv8, indices, lens, sink, scale
        )
    else:
        actual = dsv41.dense_prefill(
            q, kv8, indices, lens, sink, scale, out=None, lse=None, override=None,
            solution=None,
        )  # fmt: skip
    _check(actual, q, kv8, indices, lens, sink, scale)
    assert torch.count_nonzero(actual[2]).item() == 0
    # the owner reference agrees with the vectorized one on the E4M3 values
    owner, _ = torch_dsv41_dense_attention(
        _quantize_q(q), kv8.float(), indices, lens, sink, scale
    )
    mine, _ = _attend(_quantize_q(q), kv8.float(), indices, lens, sink, scale)
    torch.testing.assert_close(owner, mine, atol=1e-5, rtol=1e-5)


@needs_gfx950
@pytest.mark.parametrize(
    "requests, ratio",
    [
        ("0:70", 2),
        ("4000:64,100:37", 2),
        ("7872:128,0:300", 1),
        ("200:96,9000:160", 0),
    ],
)
def test_fp8_prefill_serving_layout_through_selected_attention(
    requests: str, ratio: int
) -> None:
    """The backend's workspace order and holes, through the selected-attention
    launcher's prefill branch (the call the backend makes), against the
    reference and against the BF16 kernel on the same E4M3 values."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(7)
    pairs = [tuple(int(x) for x in r.split(":")) for r in requests.split(",")]
    layout = prefill_batch_layout(pairs, 128, 512, ratio, device)
    indices = layout["indices"]
    tokens, width = indices.shape
    q = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv8 = _fp8_rows((layout["workspace_rows"], 512), g, device)
    sink = torch.randn(64, dtype=torch.float32, device=device, generator=g)
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    scale = 512**-0.5
    actual = dsv41.selected_attention(
        q, None, None, None, None, None, None, sink, scale, None, tokens, None,
        kv8[:, None, :], indices, lse=None,
    )  # fmt: skip
    _check(actual, q, kv8, indices, lens, sink, scale)
    bf16 = dsv41.selected_attention(
        q, None, None, None, None, None, None, sink, scale, None, tokens, None,
        kv8.to(torch.bfloat16)[:, None, :], indices, lse=None,
    )  # fmt: skip
    cos = torch.nn.functional.cosine_similarity(actual.float(), bf16.float(), dim=-1)
    assert cos.min().item() >= 0.995, cos.min().item()


@needs_gfx950
def test_fp8_prefill_large_q_rows() -> None:
    """A 32,769-token step at 128 heads: q's last rows lie past 2**31
    elements, so its row offsets must be 64-bit."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(29)
    tokens, heads, width, kv_rows = 32769, 128, 640, 4096
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv8 = _fp8_rows((kv_rows, 512), g, device)
    indices = torch.randint(
        0, kv_rows, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    out = torch.full_like(q, float("nan"))
    dsv41.dense_prefill(
        q, kv8, indices, lens, sink, 512**-0.5, out=out, lse=None, override=None,
        solution=None,
    )  # fmt: skip
    assert not out.isnan().any()
    pick = torch.tensor([0, 1, tokens // 2, tokens - 2, tokens - 1], device=device)
    _check(out[pick], q[pick], kv8, indices[pick], lens[pick], sink, 512**-0.5)


# The opt-in fused RoPE (TOKENSPEED_DSV41_FUSED_ATTN_ROPE): the kernel rotates
# q's RoPE tail in its prologue and the output's back in its epilogue, in place
# of rope_inplace before and after it. Both sides round the same FP32 products
# and sums to BF16 in the same order, so the outputs must be bit-identical.


def _rope_tables(rows: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward and inverse [rows, 64] tables, cosine then sine halves, of the
    checkpoint's base frequencies (the values the model's tables hold)."""
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    angles = torch.arange(rows, dtype=torch.float64)[:, None] * inv_freq[None, :]
    cos, sin = angles.cos().float(), angles.sin().float()
    return (
        torch.cat((cos, sin), dim=1).to(device),
        torch.cat((cos, -sin), dim=1).to(device),
    )


@needs_gfx950
@pytest.mark.parametrize(
    "requests, ratio, heads",
    [
        ("0:70", 2, 64),
        ("4000:64,100:37", 2, 64),
        ("7872:128,0:300", 1, 64),
        ("200:96,9000:160", 0, 64),
        ("200:96,9000:160", 2, 128),
        ("100000:2048", 2, 64),  # the s2k chunk
        ("60000:4096,140000:4096", 1, 64),  # the s8k step
    ],
)
def test_fp8_prefill_fused_rope_matches_separate_rope(
    requests: str, ratio: int, heads: int
) -> None:
    """GPU only: selected_attention_qo_rope over the E4M3 workspace (the
    backend's call with the switch on) against rope_inplace(q), the attention
    and rope_inplace(out) (the call without it): bit-identical outputs, and q
    left unrotated. Over a BF16 workspace the launcher runs the two separate
    launches itself, also bit-identically (it rotates q in place there)."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(83)
    pairs = [tuple(int(x) for x in r.split(":")) for r in requests.split(",")]
    layout = prefill_batch_layout(pairs, 128, 512, ratio, device)
    indices, positions = layout["indices"], layout["positions"]
    tokens = indices.shape[0]
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = _fp8_rows((layout["workspace_rows"], 512), g, device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    scale = 512**-0.5
    forward, inverse = _rope_tables(int(positions.max()) + 1, device)
    for kv in (kv8, kv8.to(torch.bfloat16)):
        rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
        expected = dsv41.selected_attention(
            rotated, None, None, None, None, None, None, sink, scale, None, tokens,
            None, kv[:, None, :], indices, lse=None,
        )  # fmt: skip
        plain = expected.clone()
        expected = dsv41.rope_inplace(expected, positions, inverse, None)
        # The rotations are not no-ops on these inputs.
        assert not torch.equal(plain[..., -64:], expected[..., -64:])
        assert not torch.equal(rotated[..., -64:], q[..., -64:])
        query = q.clone()
        actual = dsv41.selected_attention_qo_rope(
            query, None, None, None, None, None, None, sink, scale, None,
            kv[:, None, :], indices, positions, forward, inverse,
        )  # fmt: skip
        assert torch.equal(actual, expected)
        if kv.dtype == torch.float8_e4m3fn:
            assert torch.equal(query, q)
        else:
            assert torch.equal(query, rotated)


@needs_gfx950
def test_fp8_prefill_fused_rope_writes_the_callers_output_rows() -> None:
    """GPU only: the backend hands a row slice of its output (out=); the fused
    call fills exactly those rows, rotated, and q's other rows stay unread."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(89)
    layout = prefill_batch_layout([(300, 200)], 128, 512, 2, device)
    indices, positions = layout["indices"], layout["positions"]
    tokens = indices.shape[0]
    q = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv8 = _fp8_rows((layout["workspace_rows"], 512), g, device)
    sink = torch.randn(64, dtype=torch.float32, device=device, generator=g)
    forward, inverse = _rope_tables(int(positions.max()) + 1, device)
    whole = torch.full(
        (tokens + 7, 64, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    rows = slice(3, 3 + tokens)
    result = dsv41.selected_attention_qo_rope(
        q, None, None, None, None, None, None, sink, 512**-0.5, None,
        kv8[:, None, :], indices, positions, forward, inverse, out=whole[rows],
    )  # fmt: skip
    expected = dsv41.rope_inplace(
        dsv41.selected_attention(
            dsv41.rope_inplace(q.clone(), positions, forward, None), None, None, None,
            None, None, None, sink, 512**-0.5, None, tokens, None, kv8[:, None, :],
            indices, lse=None,
        ),
        positions, inverse, None,
    )  # fmt: skip
    assert result.data_ptr() == whole[rows].data_ptr()
    assert torch.equal(whole[rows], expected)
    assert whole[:3].isnan().all() and whole[3 + tokens :].isnan().all()


@needs_gfx950
@pytest.mark.parametrize(
    "requests, ratio",
    [("4000:64,100:37", 2), ("7872:128,0:300", 1), ("200:96,9000:160", 0)],
)
def test_fp8_prefill_over_e4m3_cache_rows(requests: str, ratio: int) -> None:
    """The FP8 prefill's workspace from E4M3 cache rows (TOKENSPEED_DSV41_KV_E4M3=1:
    the history gather copies the codes, the SWA keys' cast is exact) against
    the reference over those values (_check: P's bound and cosine >= 0.995),
    and both workspaces -- from the E4M3 rows and from the V4.1 rows (FP4
    global rows gathered and cast to E4M3, MXFP8 SWA rows cast to unit
    scale) -- against the exact attention over the BF16 rows: the E4M3 rows
    round each value once, so their output is at least as close."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(11)
    pairs = [tuple(int(x) for x in r.split(":")) for r in requests.split(",")]
    layout = prefill_batch_layout(pairs, 128, 512, ratio, device)
    indices = layout["indices"]
    tokens, width = indices.shape
    rows = layout["workspace_rows"]
    q = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g)
    sink = torch.randn(64, dtype=torch.float32, device=device, generator=g)
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    scale = 512**-0.5
    bf16_rows = torch.randn((rows, 512), device=device, generator=g).to(torch.bfloat16)
    slots = torch.arange(rows, device=device)
    pages = (rows + 63) // 64

    def workspace(fmt):
        width_bytes = {"global": 288, "swa": 528, "global_e4m3": 512, "swa_e4m3": 512}
        cache = torch.zeros(
            (pages, 64, width_bytes[fmt]), dtype=torch.uint8, device=device
        )
        dsv41.cache_scatter(bf16_rows, cache, slots, fmt)
        out = torch.empty((rows, 512), dtype=torch.float8_e4m3fn, device=device)
        return dsv41.cache_gather(cache, slots, fmt, out)

    # The history rows come from the global cache, the SWA keys from the
    # SWA cache; one format each per workspace, as the backend fills it.
    history = layout["workspace_history_rows"]
    kv_e4m3 = workspace("global_e4m3")
    kv_v41 = workspace("global")
    if history < rows:
        kv_e4m3[history:] = workspace("swa_e4m3")[history:]
        kv_v41[history:] = workspace("swa")[history:]
    results = {}
    for name, kv8 in (("e4m3", kv_e4m3), ("v41", kv_v41)):
        actual = dsv41.selected_attention(
            q, None, None, None, None, None, None, sink, scale, None, tokens, None,
            kv8[:, None, :], indices, lse=None,
        )  # fmt: skip
        _check(actual, q, kv8, indices, lens, sink, scale)
        exact, _ = _attend(q.float(), bf16_rows.float(), indices, lens, sink, scale)
        results[name] = float((actual.float() - exact).norm() / exact.norm())
    assert results["e4m3"] <= results["v41"], results
    assert results["e4m3"] <= 0.1, results


@needs_gfx950
@pytest.mark.parametrize(
    "requests, ratio",
    [("4000:64,100:37", 2), ("7872:128,0:300", 1), ("200:96,9000:160", 0)],
)
def test_fp8_prefill_fused_rope_over_e4m3_cache_rows(
    requests: str, ratio: int
) -> None:
    """GPU only: the FP8 prefill over a workspace gathered from E4M3 cache rows
    (TOKENSPEED_DSV41_KV_E4M3=1) with the fused query and output RoPE
    (TOKENSPEED_DSV41_FUSED_ATTN_ROPE=1): selected_attention_qo_rope against
    rope_inplace(q), the attention and rope_inplace(out) bit for bit, q left
    unrotated; and the attention on the rotated query against the reference
    over the workspace's values (_check: P's bound, cosine >= 0.995)."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(97)
    pairs = [tuple(int(x) for x in r.split(":")) for r in requests.split(",")]
    layout = prefill_batch_layout(pairs, 128, 512, ratio, device)
    indices, positions = layout["indices"], layout["positions"]
    tokens, width = indices.shape
    rows = layout["workspace_rows"]
    q = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g)
    sink = torch.randn(64, dtype=torch.float32, device=device, generator=g)
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    scale = 512**-0.5
    bf16_rows = torch.randn((rows, 512), device=device, generator=g).to(torch.bfloat16)
    slots = torch.arange(rows, device=device)
    pages = (rows + 63) // 64

    def workspace(fmt):
        cache = torch.zeros((pages, 64, 512), dtype=torch.uint8, device=device)
        dsv41.cache_scatter(bf16_rows, cache, slots, fmt)
        out = torch.empty((rows, 512), dtype=torch.float8_e4m3fn, device=device)
        return dsv41.cache_gather(cache, slots, fmt, out)

    # History rows from the global cache, the batch's SWA keys from the SWA
    # cache, as the backend fills the workspace.
    history = layout["workspace_history_rows"]
    kv8 = workspace("global_e4m3")
    if history < rows:
        kv8[history:] = workspace("swa_e4m3")[history:]
    forward, inverse = _rope_tables(int(positions.max()) + 1, device)
    rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
    assert not torch.equal(rotated[..., -64:], q[..., -64:])
    plain = dsv41.selected_attention(
        rotated, None, None, None, None, None, None, sink, scale, None, tokens,
        None, kv8[:, None, :], indices, lse=None,
    )  # fmt: skip
    _check(plain, rotated, kv8, indices, lens, sink, scale)
    expected = dsv41.rope_inplace(plain.clone(), positions, inverse, None)
    assert not torch.equal(plain[..., -64:], expected[..., -64:])
    query = q.clone()
    actual = dsv41.selected_attention_qo_rope(
        query, None, None, None, None, None, None, sink, scale, None,
        kv8[:, None, :], indices, positions, forward, inverse,
    )  # fmt: skip
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    assert torch.equal(query, q)
