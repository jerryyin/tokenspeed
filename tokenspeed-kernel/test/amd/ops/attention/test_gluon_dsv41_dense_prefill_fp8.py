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

"""gfx950 FP8-dot prefill attention over an E4M3 workspace.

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

from tokenspeed_kernel.benchmark.generators.dsv41 import (  # noqa: E402
    prefill_batch_layout,
)
from utils import assert_no_triton_compile, is_cdna4  # noqa: E402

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


def _attend(q32, kv, indices, lens, sink, scale):
    """Vectorized torch_dsv41_dense_attention, FP32: (out, attention over |V|).

    ``kv`` flattens to [rows, 512]: the workspace's E4M3 codes (gathered as
    bytes) or rows of a wider dtype (the BF16 rows the exact reference reads).
    Only the selected rows are widened."""
    kv = kv.reshape(-1, 512)
    rows = kv.shape[0]
    width = indices.shape[1]
    idx = indices.long()
    valid = (idx >= 0) & (idx < rows)
    valid &= torch.arange(width, device=idx.device)[None, :] < lens[:, None]
    picked = idx.clamp(0, rows - 1)
    if kv.dtype == torch.float8_e4m3fn:
        keys = kv.view(torch.uint8)[picked].view(torch.float8_e4m3fn).float()
    else:
        keys = kv[picked].float()
    logits = torch.einsum("thd,twd->thw", q32, keys) * scale
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    sinks = sink.float()[None, :, None].expand(q32.shape[0], -1, 1)
    p = torch.cat((logits, sinks), dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("thw,twd->thd", p, keys), torch.einsum(
        "thw,twd->thd", p, keys.abs()
    )


def _check(actual, q, kv8, indices, lens, sink, scale):
    ref_q, attn_abs = _attend(_quantize_q(q), kv8, indices, lens, sink, scale)
    err = (actual.float() - ref_q).abs()
    bound = 2.0**-4 * attn_abs + 2.0**-8 * ref_q.abs() + 4e-3
    worst = (err / bound).max().item()
    assert worst <= 1.0, f"P rounding bound exceeded: max err / bound = {worst:.3f}"
    exact, _ = _attend(q.float(), kv8, indices, lens, sink, scale)
    live = exact.abs().amax(dim=-1) > 0
    cos = torch.nn.functional.cosine_similarity(actual.float(), exact, dim=-1)
    assert cos[live].min().item() >= 0.995, cos[live].min().item()
    # rows without a key come out exactly zero, as the BF16 kernel's
    assert torch.count_nonzero(actual[~live]).item() == 0
    return worst, cos[live].min().item()


@pytest.mark.parametrize(
    "dtype",
    [torch.float8_e4m3fn, torch.bfloat16, torch.float32],
    ids=["e4m3", "bf16", "fp32"],
)
def test_attend_reads_e4m3_codes_and_wider_rows(dtype: torch.dtype) -> None:
    """CPU: the vectorized reference over rows of each dtype the tests pass it
    (the E4M3 workspace, as [rows, 512] or [rows, 1, 512], and the BF16 or FP32
    rows of the exact reference) equals the owner reference over the same
    values, holes, rows past the end and per-token lengths included."""
    g = torch.Generator().manual_seed(7)
    tokens, heads, rows = 3, 2, 10
    q = torch.randn((tokens, heads, 512), generator=g)
    values = torch.randn((rows, 512), generator=g).to(torch.float8_e4m3fn).float()
    kv = values.to(dtype)
    indices = torch.tensor(
        [[0, 3, -1, 9, 12, 5], [2, 2, 7, -2, 1, 0], [4, 8, 6, 3, 1, 0]],
        dtype=torch.int32,
    )
    lens = torch.tensor([6, 3, 0], dtype=torch.int32)
    sink = torch.tensor([-1.0, 2.0])
    scale = 512**-0.5
    owner, _ = torch_dsv41_dense_attention(q, values, indices, lens, sink, scale)
    for layout in (kv, kv[:, None, :]):
        out, attn_abs = _attend(q, layout, indices, lens, sink, scale)
        assert out.shape == attn_abs.shape == (tokens, heads, 512)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, owner, atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(out[2]).item() == 0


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
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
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
    mine, _ = _attend(_quantize_q(q), kv8, indices, lens, sink, scale)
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
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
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


@needs_gfx950
def test_fp8_prefill_runtime_counts_do_not_specialize() -> None:
    """Query count, workspace rows and selected width are runtime arguments."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(43)
    sink = torch.zeros(64, dtype=torch.float32, device=device)

    def call(tokens: int, width: int, kv_rows: int) -> None:
        q = torch.randn(
            (tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g
        )
        kv8 = _fp8_rows((kv_rows, 512), g, device)
        indices = torch.randint(
            0, kv_rows, (tokens, width), dtype=torch.int32, device=device, generator=g
        )
        lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
        dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950(
            q, kv8, indices, lens, sink, 512**-0.5
        )

    call(1, 128, 256)
    with assert_no_triton_compile(
        dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950
    ):
        for tokens, width, kv_rows in ((3, 133, 300), (17, 640, 1000), (64, 512, 4096)):
            call(tokens, width, kv_rows)


@needs_gfx950
def test_fp8_prefill_keyless_rows_are_zero_under_a_masked_sink() -> None:
    """Padded heads carry a -inf sink. A row without a key under one comes out
    zero, not NaN, and a row with keys ignores it."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(47)
    tokens, heads, width, kv_rows = 4, 128, 128, 256
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = _fp8_rows((kv_rows, 512), g, device)
    indices = torch.randint(
        0, kv_rows, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    indices[1] = -1
    lens = torch.tensor([width, width, 0, 5], dtype=torch.int32, device=device)
    sink = torch.zeros(heads, dtype=torch.float32, device=device)
    sink[64:] = float("-inf")
    actual = dsv41.dense_prefill(
        q, kv8, indices, lens, sink, 512**-0.5, out=None, lse=None, override=None,
        solution=None,
    )  # fmt: skip
    assert not actual.isnan().any()
    assert torch.count_nonzero(actual[1:3]).item() == 0
    keyed = torch.tensor([0, 3], device=device)
    _check(actual[keyed], q[keyed], kv8, indices[keyed], lens[keyed], sink, 512**-0.5)


@needs_gfx950
def test_fp8_prefill_rejects_a_short_or_mistyped_sink() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_fp8_gfx950 as launch,
    )

    device = torch.device("cuda:0")
    q = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    kv8 = torch.zeros((8, 512), dtype=torch.float8_e4m3fn, device=device)
    indices = torch.zeros((2, 128), dtype=torch.int32, device=device)
    lens = torch.full((2,), 128, dtype=torch.int32, device=device)
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="one value per query head"):
        launch(q, kv8, indices, lens, sink[:63], 1.0)
    with pytest.raises(TypeError, match="FP32 or BF16"):
        launch(q, kv8, indices, lens, sink.half(), 1.0)
    with pytest.raises(ValueError, match="same device"):
        launch(q, kv8, indices, lens, sink.cpu(), 1.0)


# E4M3 rows past 2 GiB, the reach of 32-bit buffer byte offsets.
_PAST_2GIB_ROWS = (1 << 22) + 4096


@pytest.fixture(scope="module")
def kv8_past_2gib() -> torch.Tensor:
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(41)
    kv8 = torch.empty((_PAST_2GIB_ROWS, 512), dtype=torch.float8_e4m3fn, device=device)
    chunk = 1 << 18
    for start in range(0, _PAST_2GIB_ROWS, chunk):
        part = kv8[start : start + chunk]
        part.copy_(torch.randn(part.shape, device=device, generator=g))
    return kv8


@needs_gfx950
@pytest.mark.parametrize("heads, width, tokens", [(64, 640, 64), (128, 133, 33)])
def test_fp8_prefill_reads_kv_past_2gib(
    kv8_past_2gib: torch.Tensor, heads: int, width: int, tokens: int
) -> None:
    """One call reads rows over a workspace of more than 2**22 512-byte rows.

    Each token selects rows spread over the whole workspace and ends with
    rows from its far end, past what 32-bit buffer offsets address. Holes,
    rows at or past the end, and slots past a shorter length are skipped.
    """
    kv8 = kv8_past_2gib
    rows = kv8.shape[0]
    device = kv8.device
    g = torch.Generator(device=device).manual_seed(43)
    indices = torch.randint(
        0, rows, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    far = (
        torch.arange(32, device=device)[None, :] * 61
        + torch.arange(tokens, device=device)[:, None]
    )
    indices[:, -32:] = (rows - 1 - far % 4096).to(torch.int32)
    indices[:, 1:-32:9] = -1
    indices[:, 4:-32:9] = rows
    indices[:, 7:-32:9] = 2**31 - 1
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    lens[1::2] = width - 21
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    actual = dsv41.dense_prefill(
        q, kv8, indices, lens, sink, 512**-0.5, out=None, lse=None, override=None,
        solution=None,
    )  # fmt: skip
    _check(actual, q, kv8, indices, lens, sink, 512**-0.5)


@needs_gfx950
def test_fp8_prefill_kv_slice_does_not_recompile(kv8_past_2gib: torch.Tensor) -> None:
    """A short slice of a workspace past 2 GiB reuses the full workspace's
    kernel: serving passes each batch the leading rows of one workspace. Rows
    past the slice but still inside the workspace are out of range for it."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    device = kv8_past_2gib.device
    g = torch.Generator(device=device).manual_seed(53)
    tokens, heads, width, short_rows = 64, 64, 640, 4095
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    indices = torch.randint(
        0, 2 * short_rows, (tokens, width), dtype=torch.int32, device=device,
        generator=g,
    )  # fmt: skip
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    dsv41.dense_prefill(
        q, kv8_past_2gib, indices, lens, sink, 512**-0.5, out=None, lse=None,
        override=None, solution=None,
    )  # fmt: skip
    short = kv8_past_2gib[:short_rows]
    with assert_no_triton_compile(
        dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950
    ):
        actual = dsv41.dense_prefill(
            q, short, indices, lens, sink, 512**-0.5, out=None, lse=None,
            override=None, solution=None,
        )  # fmt: skip
    _check(actual, q, short, indices, lens, sink, 512**-0.5)


@needs_gfx950
@pytest.mark.parametrize(
    "requests, ratio",
    [("4000:64,100:37", 2), ("7872:128,0:300", 1), ("200:96,9000:160", 0)],
)
def test_fp8_prefill_over_e4m3_cache_rows(requests: str, ratio: int) -> None:
    """The FP8 prefill's workspace from E4M3 cache rows (FP8 attention:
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
        exact, _ = _attend(q.float(), bf16_rows, indices, lens, sink, scale)
        results[name] = float((actual.float() - exact).norm() / exact.norm())
    assert results["e4m3"] <= results["v41"], results
    assert results["e4m3"] <= 0.1, results


# The fused RoPE (dsv41.selected_attention_qo_rope, and the served prefill op
# over an E4M3 workspace): the kernel rotates q's RoPE tail in its prologue
# and the output's back in its epilogue, in place of rope_inplace before and
# after it. Both sides round the same FP32 products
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
    """GPU only: selected_attention_qo_rope over the E4M3 workspace against
    rope_inplace(q), the attention and rope_inplace(out): bit-identical outputs, and q
    left unrotated. Over a BF16 workspace the launcher runs the two separate
    launches itself, also bit-identically (on a copy of q there)."""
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
        assert torch.equal(query, q)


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
def test_fp8_prefill_served_op_fuses_rope() -> None:
    """GPU only: main's served prefill op (dsv41.selected_prefill_attention_rope,
    both tables) over the E4M3 workspace: the FP8 kernel's prologue and
    epilogue rotate (q left unrotated), bit-identical to the separate
    path."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(97)
    layout = prefill_batch_layout([(4000, 64), (100, 37)], 128, 512, 2, device)
    indices, positions = layout["indices"], layout["positions"]
    tokens = indices.shape[0]
    q = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv8 = _fp8_rows((layout["workspace_rows"], 512), g, device)
    sink = torch.randn(64, dtype=torch.float32, device=device, generator=g)
    forward, inverse = _rope_tables(int(positions.max()) + 1, device)
    rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
    expected = dsv41.rope_inplace(
        dsv41.selected_attention(
            rotated, None, None, None, None, None, None, sink, 512**-0.5, None,
            tokens, None, kv8[:, None, :], indices, lse=None,
        ),
        positions, inverse, None,
    )  # fmt: skip
    query = q.clone()
    actual = dsv41.selected_prefill_attention_rope(
        query, None, None, sink, 512**-0.5, None, tokens, kv8[:, None, :],
        indices, positions, forward, inverse,
    )  # fmt: skip
    assert torch.equal(actual, expected)
    assert torch.equal(query, q)


def test_served_prefill_op_takes_the_fp8_kernel_over_an_e4m3_workspace(
    monkeypatch,
) -> None:
    """CPU: the gfx950 served prefill op hands an E4M3 workspace with both
    tables to the launcher's fused-RoPE FP8 path (no switch); without the
    query table it returns None (main's separate launches)."""
    if not is_cdna4():
        pytest.skip("gfx950 FP8 prefill")
    from tokenspeed_kernel.ops.attention.dsv41 import gluon

    calls = []
    monkeypatch.setattr(
        gluon, "_dsv41_selected_gfx950", lambda *a, **k: calls.append((a, k)) or a[9]
    )
    q = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
    kv8 = torch.zeros((16, 1, 512), dtype=torch.float8_e4m3fn)
    indices = torch.zeros((4, 640), dtype=torch.int32)
    positions = torch.zeros((4,), dtype=torch.int64)
    forward = torch.zeros((8, 64), dtype=torch.float32)
    inverse = torch.zeros((8, 64), dtype=torch.float32)
    sink = torch.zeros((64,), dtype=torch.float32)
    op = gluon.gluon_dsv41_selected_prefill_attention_rope_gfx950
    op(q, None, None, sink, 1.0, None, 4, kv8, indices, positions, forward, inverse)
    ((args, kwargs),) = calls
    assert args[12] is kv8 and args[13] is indices and args[15] is inverse
    assert kwargs == {"query_cos_sin": forward}
    # Without the query table it is main's op (which refuses E4M3).
    assert (
        op(q, None, None, sink, 1.0, None, 4, kv8, indices, positions, None, inverse)
        is None
    )
    assert len(calls) == 1


# The MXFP8 wo_a's input at prompt rows (WO_A_MXFP8_PROMPT_REGIONS): the FP8
# prefill kernel's group-32 epilogue (out_group32) in place of its BF16 store.


def _separate_quantize(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """quantize_fp8 (token groups of 32, UE8M0) of BF16 [T, H, 512] rows: the
    served path's quantize the epilogue replaces, as codes bytes and bytes."""
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    codes, scales = quantize_fp8(
        out.reshape(out.shape[0], -1),
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override=None,
        solution=None,
    )
    return codes.view(torch.uint8).view(out.shape), scales


def _poisoned_pair(
    tokens: int, heads: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """A destination every byte of which the call must write."""
    codes = torch.full((tokens, heads, 512), 0x7F, dtype=torch.uint8, device=device)
    scales = torch.full((tokens, heads * 16), 0xAB, dtype=torch.uint8, device=device)
    return codes.view(torch.float8_e4m3fn), scales


def _prefill_case(requests: str, ratio: int, heads: int, device, seed: int):
    g = torch.Generator(device=device).manual_seed(seed)
    pairs = [tuple(int(x) for x in r.split(":")) for r in requests.split(",")]
    layout = prefill_batch_layout(pairs, 128, 512, ratio, device)
    indices, positions = layout["indices"], layout["positions"]
    tokens = indices.shape[0]
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = _fp8_rows((layout["workspace_rows"], 512), g, device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    forward, inverse = _rope_tables(int(positions.max()) + 1, device)
    return q, kv8, indices, positions, sink, forward, inverse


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
        ("24832:8192", 2, 64),  # a P1 chunk (8,192 rows after 24,832 cached)
        ("238080:8192", 1, 64),  # a P1 chunk after the longest P1 history
        ("20000:8192,0:14000,90000:300", 2, 64),
    ],
)
def test_fp8_prefill_group32_output_is_the_separate_quantize(
    requests: str, ratio: int, heads: int
) -> None:
    """GPU only: the served op's MXFP8 form (both RoPEs, the group-32
    epilogue) writes, into a poisoned destination, exactly quantize_fp8
    (token groups of 32, UE8M0) of the BF16 output the served op
    (selected_prefill_attention_rope) returns for the same call: codes and
    bytes bit for bit, every byte written, q left unrotated."""
    device = torch.device("cuda:0")
    q, kv8, indices, positions, sink, forward, inverse = _prefill_case(
        requests, ratio, heads, device, 83
    )
    tokens = q.shape[0]
    bf16 = dsv41.selected_prefill_attention_rope(
        q.clone(), None, None, sink, 512**-0.5, None, tokens, kv8[:, None, :],
        indices, positions, forward, inverse,
    )  # fmt: skip
    want_codes, want_scales = _separate_quantize(bf16)
    destination = _poisoned_pair(tokens, heads, device)
    query = q.clone()
    result = dsv41.selected_prefill_attention_rope_mxfp8(
        query, sink, 512**-0.5, kv8[:, None, :], indices, positions, forward,
        inverse, destination,
    )  # fmt: skip
    assert result[0] is destination[0] and result[1] is destination[1]
    assert torch.equal(destination[0].view(torch.uint8), want_codes)
    assert torch.equal(destination[1], want_scales)
    assert torch.equal(query, q)
    # Allocated by the op when no destination is given: the same bytes.
    codes, scales = dsv41.selected_prefill_attention_rope_mxfp8(
        q.clone(), sink, 512**-0.5, kv8[:, None, :], indices, positions, forward,
        inverse,
    )  # fmt: skip
    assert torch.equal(codes.view(torch.uint8), want_codes)
    assert torch.equal(scales, want_scales)


@needs_gfx950
def test_fp8_prefill_group32_output_writes_the_callers_rows() -> None:
    """GPU only: a row slice of a larger destination (a batch of the
    backend's, or a mixed round's prompt rows) gets exactly its rows; the
    rows around it stay untouched."""
    device = torch.device("cuda:0")
    q, kv8, indices, positions, sink, forward, inverse = _prefill_case(
        "300:200", 2, 64, device, 89
    )
    tokens = q.shape[0]
    codes, scales = _poisoned_pair(tokens + 7, 64, device)
    rows = slice(3, 3 + tokens)
    dsv41.selected_prefill_attention_rope_mxfp8(
        q.clone(), sink, 512**-0.5, kv8[:, None, :], indices, positions, forward,
        inverse, (codes[rows], scales[rows]),
    )  # fmt: skip
    want_codes, want_scales = _separate_quantize(
        dsv41.selected_prefill_attention_rope(
            q.clone(), None, None, sink, 512**-0.5, None, tokens, kv8[:, None, :],
            indices, positions, forward, inverse,
        )
    )  # fmt: skip
    assert torch.equal(codes[rows].view(torch.uint8), want_codes)
    assert torch.equal(scales[rows], want_scales)
    for part in (slice(0, 3), slice(3 + tokens, tokens + 7)):
        assert (codes[part].view(torch.uint8) == 0x7F).all()
        assert (scales[part] == 0xAB).all()


def test_prefill_group32_zero_byte_is_the_quantizers() -> None:
    """The byte of an all-zero group (rows a destination's attention leaves
    empty): max(0, 1e-4) / 448 rounded up to a power of two."""
    byte = dsv41.GROUP32_ZERO_BYTE
    assert 2.0 ** (byte - 127) >= 1.0e-4 / 448 > 2.0 ** (byte - 128)
    assert byte == 105


def test_prefill_mxfp8_op_hands_the_fp8_launcher_its_destination(monkeypatch) -> None:
    """CPU: the gfx950 MXFP8 prefill op hands an E4M3 workspace with both
    tables to the FP8 launcher with out_group32 (the destination, or one it
    allocates), both rotations and full lengths; over a BF16 workspace,
    without a table or at heads that are not 64-blocks it returns None
    having launched nothing (the caller keeps main's BF16 path)."""
    if not is_cdna4():
        pytest.skip("gfx950 FP8 prefill")
    from tokenspeed_kernel.ops.attention.dsv41 import gluon

    calls = []
    monkeypatch.setattr(
        gluon,
        "_dsv41_dense_prefill_fp8_gfx950",
        lambda *a, **k: calls.append((a, k)) or k["out_group32"],
    )
    op = gluon.gluon_dsv41_selected_prefill_attention_rope_mxfp8_gfx950
    q = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
    kv8 = torch.zeros((16, 1, 512), dtype=torch.float8_e4m3fn)
    indices = torch.zeros((4, 640), dtype=torch.int32)
    positions = torch.zeros((4,), dtype=torch.int64)
    forward = torch.zeros((8, 64), dtype=torch.float32)
    inverse = torch.ones((8, 64), dtype=torch.float32)
    sink = torch.zeros((64,), dtype=torch.float32)
    destination = (
        torch.empty((4, 64, 512), dtype=torch.float8_e4m3fn),
        torch.empty((4, 1024), dtype=torch.uint8),
    )
    result = op(q, sink, 1.0, kv8, indices, positions, forward, inverse, destination)
    ((args, kwargs),) = calls
    assert result is destination
    assert args[0] is q and args[1] is kv8 and args[6] is None
    assert torch.equal(args[3], torch.full((4,), 640, dtype=torch.int32))
    assert kwargs["out_group32"] is destination
    assert kwargs["cos_sin"] is forward and kwargs["positions"] is positions
    assert kwargs["rotate_query"] is True and kwargs["rotate_output"] is True
    calls.clear()
    codes, scales = op(q, sink, 1.0, kv8, indices, positions, forward, inverse, None)
    assert codes.shape == (4, 64, 512) and codes.dtype == torch.float8_e4m3fn
    assert scales.shape == (4, 1024) and scales.dtype == torch.uint8
    calls.clear()
    bf16_kv = kv8.to(torch.bfloat16)
    for call in (
        (q, sink, 1.0, bf16_kv, indices, positions, forward, inverse, None),
        (q, sink, 1.0, kv8, indices, positions, None, inverse, None),
        (q, sink, 1.0, kv8, indices, positions, forward, None, None),
        (q[:, :48], sink, 1.0, kv8, indices, positions, forward, inverse, None),
    ):
        assert op(*call) is None
    assert calls == []


def test_fp8_prefill_launcher_checks_the_group32_destination() -> None:
    """CPU: out_group32 excludes out and must be contiguous E4M3 codes of
    q's rows and heads with uint8 [T, H * 16] bytes (checked before any
    launch)."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    launch = dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950
    q = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
    kv8 = torch.zeros((16, 512), dtype=torch.float8_e4m3fn)
    indices = torch.zeros((4, 640), dtype=torch.int32)
    lens = torch.full((4,), 640, dtype=torch.int32)
    sink = torch.zeros((64,), dtype=torch.float32)
    good = (
        torch.empty((4, 64 * 512), dtype=torch.float8_e4m3fn),
        torch.empty((4, 1024), dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="exclusive"):
        launch(q, kv8, indices, lens, sink, 1.0, torch.empty_like(q), out_group32=good)
    for bad in (
        (good[0].view(torch.uint8), good[1]),
        (good[0][:3], good[1]),
        (good[0], good[1][:, :512]),
        (good[0], good[1].float()),
        (good[0].view(4, 64, 512).transpose(0, 1), good[1]),
    ):
        with pytest.raises(ValueError, match="group-32"):
            launch(q, kv8, indices, lens, sink, 1.0, out_group32=bad)
    # No rows: the destination returns as it is, nothing launched.
    empty = (
        torch.empty((0, 64, 512), dtype=torch.float8_e4m3fn),
        torch.empty((0, 1024), dtype=torch.uint8),
    )
    assert (
        launch(q[:0], kv8, indices[:0], lens[:0], sink, 1.0, out_group32=empty) is empty
    )


def _amdhsa(asm: str, field: str) -> int:
    import re

    match = re.search(rf"^\s*{re.escape(field)}\s+(\d+)", asm, re.MULTILINE)
    assert match, field
    return int(match.group(1))


class _Warmup:
    """kernel[grid](...) compiles the launch with ``warmup`` (no device: the
    platform stand-in's Triton driver) and records it."""

    def __init__(self, kernel, launches):
        self.kernel, self.launches = kernel, launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.kernel.warmup(*args, grid=grid, **kwargs)
            self.launches.append((kwargs, compiled))

        return launch


def _compile_fp8_prefill(monkeypatch, rows: int, out_group32: bool):
    """The FP8 prefill kernel as its launcher launches it with both RoPEs
    (and the group-32 destination), compiled for gfx950 without a device:
    host tensors, the launch replaced by ``warmup``. Returns the launch's
    keyword arguments and the compiled kernel."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    kernel = dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950
    if isinstance(kernel, _Warmup):
        # A second compile in one test finds the first one's stand-in.
        kernel = kernel.kernel
    launches = []
    monkeypatch.setattr(
        dense_prefill_fp8,
        "gluon_dsv41_dense_prefill_fp8_gfx950",
        _Warmup(kernel, launches),
    )
    monkeypatch.setattr(
        dense_prefill_fp8._scratch,
        "device_constant",
        lambda key, device, factory: factory(),
    )
    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
    destination = (
        {
            "out_group32": (
                torch.zeros((rows, 64 * 512), dtype=torch.float8_e4m3fn),
                torch.zeros((rows, 1024), dtype=torch.uint8),
            )
        }
        if out_group32
        else {"out": torch.empty_like(q)}
    )
    dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950(
        q,
        torch.zeros((4096, 512), dtype=torch.float8_e4m3fn),
        torch.zeros((rows, 640), dtype=torch.int32),
        torch.full((rows,), 640, dtype=torch.int32),
        torch.zeros((64,), dtype=torch.float32),
        512**-0.5,
        positions=torch.zeros((rows,), dtype=torch.int64),
        cos_sin=torch.zeros((4096, 64), dtype=torch.float32),
        rotate_query=True,
        rotate_output=True,
        # the served prologue, whatever TOKENSPEED_DSV41_PREFILL_FP8_OVERLAP
        overlap=False,
        **destination,
    )
    ((kwargs, compiled),) = launches
    return kwargs, compiled


@pytest.mark.parametrize("rows", [8192, 32768])
def test_fp8_prefill_group32_epilogue_compiles_beside_the_bf16_store(
    monkeypatch, rows
) -> None:
    """CPU (gfx950 stand-in): the group-32 epilogue compiles with the BF16
    store's resources (registers, LDS, occupancy: two waves a SIMD, as the
    served kernel), scaled FP8 MFMAs only, the codes and bytes leaving by
    buffer stores and no BF16 output row stored; without out_group32 the
    launch passes none of its arguments (main's binary)."""
    if not is_cdna4():
        pytest.skip("gfx950 FP8 prefill")
    plain_kwargs, plain = _compile_fp8_prefill(monkeypatch, rows, False)
    assert not {"OUT_GROUP32", "out_scales_ptr", "OS_STRIDE0"} & set(plain_kwargs)
    kwargs, compiled = _compile_fp8_prefill(monkeypatch, rows, True)
    assert kwargs["OUT_GROUP32"] is True and kwargs["OS_STRIDE0"] == 1024
    asm, base = compiled.asm["amdgcn"], plain.asm["amdgcn"]
    for field in (".amdhsa_next_free_vgpr", ".amdhsa_accum_offset"):
        assert _amdhsa(asm, field) == _amdhsa(base, field)
    assert compiled.metadata.shared == plain.metadata.shared <= 160 * 1024
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in asm
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert "buffer_store_byte" in asm or "buffer_store_b8" in asm
    assert "buffer_store_byte" not in base and "buffer_store_b8" not in base


# The overlapped prologue (candidate P1 of dsv41-mi355-dep8-catch-up-vllm,
# request r3-p1; prefill_fp8_route.PREFILL_FP8_OVERLAP_REGIONS, its switch
# TOKENSPEED_DSV41_PREFILL_FP8_OVERLAP): tile 0's gather issued before q is
# quantized, q in the operand layout, the scale's reciprocal with one FMA
# correction, the output's RoPE in the store layout. The output is the served
# kernel's bit for bit.


def _rn32(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    """FP32 round-to-nearest-even of the exact FP64 sum hi + lo, hi being
    that sum rounded to FP64 (TwoSum): ``hi.float()`` except where hi lies
    exactly halfway between two FP32 values and lo breaks the tie."""
    h32 = hi.float()
    back = h32.double()
    d = hi - back
    up = torch.nextafter(h32, torch.full_like(h32, float("inf")))
    down = torch.nextafter(h32, torch.full_like(h32, float("-inf")))
    above = (d > 0) & (d == (up.double() - back) / 2) & (lo > 0)
    below = (d < 0) & (-d == (back - down.double()) / 2) & (lo < 0)
    return torch.where(above, up, torch.where(below, down, h32))


def _fma32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """FP32 fma(a, b, c) (one rounding) on the CPU: the FP64 product of two
    FP32 values is exact, the FP64 sum is completed by TwoSum."""
    p = a.double() * b.double()
    cd = c.double()
    hi = p + cd
    bv = hi - p
    lo = (p - (hi - bv)) + (cd - bv)
    return _rn32(hi, lo)


def test_fma32_emulation_is_exact() -> None:
    """CPU: ``_fma32`` against exact rational arithmetic, round to nearest
    even, on random FP32 triples and on sums placed on FP32 midpoints."""
    from fractions import Fraction

    g = torch.Generator().manual_seed(5)
    a = torch.randn(4000, generator=g)
    b = torch.randn(4000, generator=g) * 2.0 ** torch.randint(
        -20, 20, (4000,), generator=g
    )
    c = -(a.double() * b.double()).float() * (
        1 + torch.randn(4000, generator=g) * 2**-20
    )
    # c chosen so a * b + c cancels: the residual magnitudes the correction sees
    got = _fma32(a, b, c)
    for i in range(a.numel()):
        exact = Fraction(a[i].item()) * Fraction(b[i].item()) + Fraction(c[i].item())
        lo = torch.tensor(float(exact), dtype=torch.float64).float()
        # the two FP32 neighbours around the exact value and its nearest-even
        cands = {
            lo.item(),
            torch.nextafter(lo, torch.tensor(float("inf"))).item(),
            torch.nextafter(lo, torch.tensor(float("-inf"))).item(),
        }
        best = min(
            cands,
            key=lambda v: (
                abs(Fraction(v) - exact),
                torch.tensor(v).view(torch.int32).item() & 1,
            ),
        )
        assert got[i].item() == best, (i, got[i].item(), best)


def _codes(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e4m3fn).view(torch.uint8)


def _overlap_quotient(q, s, r):
    """The overlapped prologue's q / s on the CPU, FP32 denormals kept as the
    kernel keeps them (``.amdhsa_float_denorm_mode_32 3``, checked by the
    compile test): x = q r, then x + (q - s x) r, each FMA rounded once.
    Returns that and the plain product x."""
    x = q * r
    return _fma32(_fma32(-s, x, q), r, x), x


def test_overlap_q_quotient_is_the_division() -> None:
    """CPU, exhaustive: the overlapped prologue's q / s (x = q * r with r =
    1 / s, then fma(fma(-s, x, q), r, x)) gives the E4M3 codes the served
    prologue's IEEE division gives, so the scores are the same.

    Every head's scale is s = max(amax, 1e-30) / 448 of a BF16 amax and every
    q a BF16 value with |q| <= amax. Without underflow, scaling amax and q by
    a power of two scales s, r, the residual and the quotient exactly, so
    amax's 128 mantissas in [1, 2), q's 128 mantissas at each exponent from
    amax's down 33 octaves (a quotient below E4M3's smallest code, 2**-9,
    after 18) and both signs cover every amax down to 2**-80: there the
    quotient is the division's in FP32, bit for bit. Below (amax 2**-100 to
    2**-81, and the rows clamped to 1e-30 over every smaller BF16 q) the
    residual of a tiny q can be subnormal (kept, as the kernel's FP32
    denormal mode keeps it): there the E4M3 codes are compared. The plain
    product q * r alone moves
    some codes (counted), so the correction is needed."""
    mantissas = 1 + torch.arange(128, dtype=torch.float32) / 128
    cases = codes_moved_by_plain_product = 0
    for exponent in [0] + list(range(-100, -80)):
        amax = mantissas[:, None].expand(128, 128) * 2.0**exponent
        s = torch.clamp(amax, min=1e-30) / E4M3_MAX
        r = 1.0 / s
        for octave in range(34):
            q = mantissas[None, :].expand(128, 128) * 2.0 ** (exponent - octave)
            inside = q <= amax
            for sign in (1.0, -1.0):
                qq, ss, rr = sign * q[inside], s[inside], r[inside]
                want = qq / ss
                got, plain = _overlap_quotient(qq, ss, rr)
                if exponent == 0:
                    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
                    codes_moved_by_plain_product += int(
                        (_codes(plain) != _codes(want)).sum()
                    )
                    cases += qq.numel()
                assert torch.equal(_codes(got), _codes(want)), (exponent, octave)
    assert cases == 1_097_856
    assert codes_moved_by_plain_product > 0
    # Rows of amax under 1e-30 (s pinned at 1e-30 / 448): every BF16 q below.
    bits = torch.arange(1, 0x7F80, dtype=torch.int32).to(torch.int16)
    tiny = bits.view(torch.bfloat16).float()
    tiny = tiny[tiny < 1e-30]
    s_tiny = torch.full_like(tiny, 1e-30) / E4M3_MAX
    r_tiny = 1.0 / s_tiny
    for qq in (tiny, -tiny):
        got, _ = _overlap_quotient(qq, s_tiny, r_tiny)
        assert torch.equal(_codes(got), _codes(qq / s_tiny))


def test_prefill_fp8_overlap_table_is_keyed_by_layer_kind() -> None:
    """CPU: the overlapped prologue's region table has one row a layer kind
    (r3-scr6's and r3-scr7's screens: 64 heads, 8,192-32,768 rows a call), so
    with the switch unset it runs there (the prompt-carrying rounds' P1-P3
    calls) and the served prologue at every other key; ``1`` forces it everywhere,
    ``0`` keeps main's; the key's layout is ``kvp1/swa`` for window-only rows
    (128 keys or fewer) and ``kvp1/csa`` above; the module read the switch
    once, at import, as ``read_force_switch`` reads the environment."""
    import os

    from tokenspeed_kernel.regions import MAIN, Span, read_force_switch
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import prefill_fp8_route

    route = prefill_fp8_route
    table = route.PREFILL_FP8_OVERLAP_REGIONS
    assert {(row.layout, row.heads, row.rows) for row in table.rows} == {
        ("kvp1/swa", Span(64, 64), Span(8192, 32768)),
        ("kvp1/csa", Span(64, 64), Span(8192, 32768)),
    }
    assert table.switch == "TOKENSPEED_DSV41_PREFILL_FP8_OVERLAP"
    assert table.forced_impl == route.PREFILL_FP8_OVERLAP
    assert route._FORCED is read_force_switch(table.switch, os.environ)
    assert route.prefill_fp8_overlap_key(64, 32400, 128).layout == "kvp1/swa"
    assert route.prefill_fp8_overlap_key(64, 32400, 640).layout == "kvp1/csa"
    assert route.prefill_fp8_overlap_key(64, 32400, 133).layout == "kvp1/csa"
    for heads in (64, 128):
        for rows in (1, 1024, 8191, 8192, 16384, 32400, 32401, 32768, 32769):
            for width in (128, 640):
                key = route.prefill_fp8_overlap_key(heads, rows, width)
                row = heads == 64 and 8192 <= rows <= 32768
                assert table.lookup(key) == (route.PREFILL_FP8_OVERLAP if row else MAIN)
                assert route.prefill_fp8_overlap(heads, rows, width, None) is row
                assert route.prefill_fp8_overlap(heads, rows, width, True) is True
                assert route.prefill_fp8_overlap(heads, rows, width, False) is False
                assert route.prefill_fp8_overlap(heads, rows, width) is (
                    route._FORCED is True or (route._FORCED is None and row)
                )


# The 64-bit gather's workspace: past 2 GiB of E4M3 rows (KV_INT64), as the
# served workspace of a 1,048,558-token context is.
_INT64_KV_ROWS = (1 << 22) + 4096


def _compile_fp8_prefill_overlap(
    monkeypatch,
    overlap,
    rope: str,
    out_group32: bool,
    rows: int = 32400,
    kv_rows: int = 4096,
):
    """The FP8 prefill launch with ``overlap`` (True, False or None: the
    route), ``rope`` "both", "query", "output" or "none", BF16 or group-32
    out, over ``kv_rows`` E4M3 rows (empty: never touched), compiled for
    gfx950 without a device; returns the launch's keyword arguments and the
    kernel."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    kernel = dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950
    if isinstance(kernel, _Warmup):
        kernel = kernel.kernel
    launches = []
    monkeypatch.setattr(
        dense_prefill_fp8,
        "gluon_dsv41_dense_prefill_fp8_gfx950",
        _Warmup(kernel, launches),
    )
    monkeypatch.setattr(
        dense_prefill_fp8._scratch,
        "device_constant",
        lambda key, device, factory: factory(),
    )
    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
    destination = (
        {
            "out_group32": (
                torch.zeros((rows, 64 * 512), dtype=torch.float8_e4m3fn),
                torch.zeros((rows, 1024), dtype=torch.uint8),
            )
        }
        if out_group32
        else {"out": torch.empty_like(q)}
    )
    tables = {
        "positions": torch.zeros((rows,), dtype=torch.int64),
        "cos_sin": torch.zeros((4096, 64), dtype=torch.float32),
    }
    rope = {
        "both": {**tables, "rotate_query": True, "rotate_output": True},
        "query": {**tables, "rotate_query": True},
        "output": {**tables, "rotate_output": True},
        "none": {},
    }[rope]
    dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950(
        q,
        torch.empty((kv_rows, 512), dtype=torch.float8_e4m3fn),
        torch.zeros((rows, 640), dtype=torch.int32),
        torch.full((rows,), 640, dtype=torch.int32),
        torch.zeros((64,), dtype=torch.float32),
        512**-0.5,
        overlap=overlap,
        **rope,
        **destination,
    )
    ((kwargs, compiled),) = launches
    return kwargs, compiled


def _listing_lines(asm: str) -> list[str]:
    return [
        line.strip()
        for line in asm.splitlines()
        if line.strip() and not line.strip().startswith((";", "."))
    ]


@pytest.mark.parametrize(
    "rope, out_group32, kv_rows",
    [
        ("both", False, 4096),
        ("both", True, 4096),
        ("query", False, 4096),
        ("output", False, 4096),
        ("none", False, 4096),
        ("none", True, 4096),
        ("both", False, _INT64_KV_ROWS),
        ("both", True, _INT64_KV_ROWS),
    ],
    ids=[
        "both-bf16",
        "both-group32",
        "query-bf16",
        "output-bf16",
        "none-bf16",
        "none-group32",
        "both-bf16-int64",
        "both-group32-int64",
    ],
)
def test_fp8_prefill_overlap_compiles_without_spills(
    monkeypatch, rope: str, out_group32: bool, kv_rows: int
) -> None:
    """CPU (gfx950 stand-in): the overlapped prologue compiles in every
    combination the served kernel takes (N4a's query RoPE and the output's
    inverse RoPE, alone or together, D1r's group-32 store, the 32- and 64-bit
    gathers) with no VGPR spill or scratch, the
    served kernel's LDS and two waves a SIMD, the same tile loop's MFMAs,
    fewer instructions than the served kernel, two IEEE divisions a lane for
    q (its head's scale and reciprocal) instead of 132 (an element's and
    four heads' scales), no LDS access
    or barrier before tile 0's gather, and q quantized after that gather is
    issued. ``overlap=False`` launches the served kernel (no OVERLAP
    argument); ``None`` with the switch unset takes the table's row at these
    32,400 rows and 64 heads (r3-scr6), the overlapped launch."""
    if not is_cdna4():
        pytest.skip("gfx950 FP8 prefill")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import prefill_fp8_route

    served_kwargs, served = _compile_fp8_prefill_overlap(
        monkeypatch, False, rope, out_group32, kv_rows=kv_rows
    )
    assert "OVERLAP" not in served_kwargs
    assert served_kwargs["KV_INT64"] is (kv_rows > 4096)
    monkeypatch.setattr(prefill_fp8_route, "_FORCED", None)
    routed_kwargs, _ = _compile_fp8_prefill_overlap(
        monkeypatch, None, rope, out_group32, kv_rows=kv_rows
    )
    assert routed_kwargs["OVERLAP"] is True
    kwargs, compiled = _compile_fp8_prefill_overlap(
        monkeypatch, True, rope, out_group32, kv_rows=kv_rows
    )
    assert kwargs["OVERLAP"] is True
    asm, base = compiled.asm["amdgcn"], served.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert _amdhsa(asm, ".vgpr_spill_count:") == 0
    # FP32 denormals kept (test_overlap_q_quotient_is_the_division's model)
    assert _amdhsa(asm, ".amdhsa_float_denorm_mode_32") == 3
    assert compiled.metadata.shared == served.metadata.shared <= 80 * 1024
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    lines, base_lines = _listing_lines(asm), _listing_lines(base)
    for mfma in (
        "v_mfma_scale_f32_16x16x128_f8f6f4",
        "v_mfma_scale_f32_32x32x64_f8f6f4",
    ):
        assert sum(x.startswith(mfma) for x in lines) == sum(
            x.startswith(mfma) for x in base_lines
        )
    assert len(lines) < len(base_lines)
    # q's 128 elements a lane and its 4 heads a lane divided (served)
    # against 1 head's scale and reciprocal a lane (overlapped)
    divisions = sum(x.startswith("v_div_fixup_f32") for x in lines)
    assert sum(x.startswith("v_div_fixup_f32") for x in base_lines) - divisions == 130
    # tile 0's gather: a buffer (32-bit) or global (64-bit) load into LDS
    gather = next(
        i
        for i, x in enumerate(lines)
        if x.endswith(" lds") or x.startswith("global_load_lds_")
    )
    assert not any(x.startswith(("ds_", "s_barrier")) for x in lines[:gather])
    first_code = next(
        i for i, x in enumerate(lines) if x.startswith("v_cvt_scalef32_pk_fp8")
    )
    assert gather < first_code


@needs_gfx950
@pytest.mark.parametrize(
    "requests, ratio, heads",
    [
        ("0:70", 2, 64),
        ("4000:64,100:37", 2, 64),
        ("7872:128,0:300", 1, 64),
        ("200:96,9000:160", 0, 64),
        ("200:96,9000:160", 2, 128),
        ("24832:8192", 0, 64),  # a P1 chunk, window only (swa)
        ("24832:8192", 2, 64),  # a P1 chunk after 24,832 cached (csa2)
        ("238080:7824", 1, 64),  # P1's chunk after its longest history (csa1)
        ("20000:8192,0:14000,90000:300", 2, 64),
    ],
)
def test_fp8_prefill_overlap_is_the_served_kernel_bit_for_bit(
    requests: str, ratio: int, heads: int
) -> None:
    """GPU only: the overlapped prologue against the served one on the same
    call, in every combination the launcher takes (no RoPE, the query RoPE
    alone, both RoPEs, both with the group-32 store), the backend's workspace
    order and holes: outputs (codes and bytes) equal bit for bit, q left
    unrotated."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    launch = dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950
    device = torch.device("cuda:0")
    q, kv8, indices, positions, sink, forward, inverse = _prefill_case(
        requests, ratio, heads, device, 101
    )
    tokens, width = indices.shape
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    rope = {"positions": positions, "cos_sin": forward}
    for extra in (
        {},
        {**rope, "rotate_query": True},
        {**rope, "rotate_query": True, "rotate_output": True},
        {**rope, "rotate_output": True},
    ):
        query = q.clone()
        served = launch(
            query, kv8, indices, lens, sink, 512**-0.5, overlap=False, **extra
        )
        overlapped = launch(
            query, kv8, indices, lens, sink, 512**-0.5, overlap=True, **extra
        )
        assert torch.equal(served, overlapped), sorted(extra)
        assert torch.equal(query, q)
    served = launch(
        q, kv8, indices, lens, sink, 512**-0.5, overlap=False,
        out_group32=_poisoned_pair(tokens, heads, device),
        **rope, rotate_query=True, rotate_output=True,
    )  # fmt: skip
    overlapped = launch(
        q, kv8, indices, lens, sink, 512**-0.5, overlap=True,
        out_group32=_poisoned_pair(tokens, heads, device),
        **rope, rotate_query=True, rotate_output=True,
    )  # fmt: skip
    assert torch.equal(served[0].view(torch.uint8), overlapped[0].view(torch.uint8))
    assert torch.equal(served[1], overlapped[1])


@needs_gfx950
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("width", [128, 133, 640])
def test_fp8_prefill_overlap_holes_and_keyless_rows(heads: int, width: int) -> None:
    """GPU only: holes, rows past the workspace, short and empty lengths and a
    -inf sink on padded heads: the overlapped prologue's output is the served
    one's bit for bit, and within the FP8 bound of the reference."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    launch = dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(103)
    tokens, kv_rows = 9, width + 96
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = _fp8_rows((kv_rows, 512), g, device)
    indices = torch.randint(
        -2, kv_rows + 8, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    indices[1] = -1
    lens = torch.tensor(
        [width, width, 0, width // 2, 3, width, 64, 65, width - 1],
        dtype=torch.int32,
        device=device,
    )
    sink = torch.linspace(-4, 4, heads, dtype=torch.float32, device=device)
    if heads > 64:
        sink[64:] = float("-inf")
    served = launch(q, kv8, indices, lens, sink, 512**-0.5, overlap=False)
    overlapped = launch(q, kv8, indices, lens, sink, 512**-0.5, overlap=True)
    assert torch.equal(served, overlapped)
    assert not overlapped.isnan().any()
    assert torch.count_nonzero(overlapped[1:3]).item() == 0
    keyed = torch.tensor([0, 3, 4, 5, 6, 7, 8], device=device)
    _check(
        overlapped[keyed], q[keyed], kv8, indices[keyed], lens[keyed], sink,
        512**-0.5,
    )  # fmt: skip


@needs_gfx950
@pytest.mark.parametrize("heads, width, tokens", [(64, 640, 64), (128, 133, 33)])
def test_fp8_prefill_overlap_reads_kv_past_2gib(
    kv8_past_2gib: torch.Tensor, heads: int, width: int, tokens: int
) -> None:
    """GPU only: the 64-bit gather (a workspace past 2 GiB) under the
    overlapped prologue: the served kernel's bits."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    launch = dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950
    kv8 = kv8_past_2gib
    rows, device = kv8.shape[0], kv8.device
    g = torch.Generator(device=device).manual_seed(107)
    indices = torch.randint(
        0, rows, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    indices[:, 1::9] = -1
    indices[:, 4::9] = rows
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    lens[1::2] = width - 21
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    served = launch(q, kv8, indices, lens, sink, 512**-0.5, overlap=False)
    overlapped = launch(q, kv8, indices, lens, sink, 512**-0.5, overlap=True)
    assert torch.equal(served, overlapped)


@needs_gfx950
def test_fp8_prefill_overlap_switch_reaches_the_served_ops(monkeypatch) -> None:
    """GPU only: with the route forced on (the switch's ``1`` as read at
    import), the served ops (main's selected_prefill_attention_rope, the
    fused selected_attention_qo_rope, D1r's MXFP8 op) launch the overlapped
    prologue and return the bits they return forced off."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        dense_prefill_fp8,
        prefill_fp8_route,
    )

    device = torch.device("cuda:0")
    q, kv8, indices, positions, sink, forward, inverse = _prefill_case(
        "24832:2048,0:300", 1, 64, device, 109
    )
    tokens = q.shape[0]
    seen = []
    real = dense_prefill_fp8.prefill_fp8_overlap

    def recorded(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(dense_prefill_fp8, "prefill_fp8_overlap", recorded)

    def calls():
        return (
            dsv41.selected_prefill_attention_rope(
                q.clone(), None, None, sink, 512**-0.5, None, tokens,
                kv8[:, None, :], indices, positions, forward, inverse,
            ),
            dsv41.selected_attention_qo_rope(
                q.clone(), None, None, None, None, None, None, sink, 512**-0.5,
                None, kv8[:, None, :], indices, positions, forward, inverse,
            ),
            dsv41.selected_prefill_attention_rope_mxfp8(
                q.clone(), sink, 512**-0.5, kv8[:, None, :], indices, positions,
                forward, inverse,
            ),
        )  # fmt: skip

    results = {}
    for forced in (False, True):
        monkeypatch.setattr(prefill_fp8_route, "_FORCED", forced)
        seen.clear()
        results[forced] = calls()
        assert seen == [forced] * 3
    off, on = results[False], results[True]
    assert torch.equal(off[0], on[0]) and torch.equal(off[1], on[1])
    assert torch.equal(off[2][0].view(torch.uint8), on[2][0].view(torch.uint8))
    assert torch.equal(off[2][1], on[2][1])
