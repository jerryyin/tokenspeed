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
        dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950(
            q, kv8, indices, lens, sink, 512**-0.5
        )

    call(1, 128, 256)
    with assert_no_triton_compile(
        dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_kernel
    ):
        for tokens, width, kv_rows in ((3, 133, 300), (17, 640, 1000), (64, 512, 4096)):
            call(tokens, width, kv_rows)
