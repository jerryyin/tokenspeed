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

"""gfx950 DeepSeek V4.1 attention writing the FP8 wo_a's input
(``TOKENSPEED_DSV41_WO_A_FP8``): ``selected_attention_qo_rope(...,
out_group32=(codes, bytes))`` against ``quantize_fp8`` (token groups of 32,
UE8M0) of the same call's BF16 output, bit for bit, in the paged decode
attention (the eight-wave FP8 kernel's epilogue at 129 rows and more, one
split; the quantize after it below) and the E4M3 prefill attention's
epilogue (the separate quantize after the BF16 workspace's kernel)."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.quantization import quantize_fp8

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

from tokenspeed_kernel.benchmark.generators.dsv41 import (  # noqa: E402
    prefill_batch_layout,
)
from utils import is_cdna4  # noqa: E402

needs_gfx950 = pytest.mark.skipif(
    not is_cdna4() or not torch.cuda.is_available(),
    reason="gfx950 group-32 attention output",
)
HEADS = 64


def _rope_tables(rows, device):
    """Forward and inverse [rows, 64] tables, cosine then sine halves, of the
    checkpoint's base frequencies."""
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    angles = torch.arange(rows, dtype=torch.float64)[:, None] * inv_freq[None, :]
    cos, sin = angles.cos().float(), angles.sin().float()
    return (
        torch.cat((cos, sin), dim=1).to(device),
        torch.cat((cos, -sin), dim=1).to(device),
    )


def _separate(out):
    """The FP8 wo_a's separate input quantize of BF16 rows (the model's)."""
    tokens = out.shape[0]
    codes, scales = quantize_fp8(
        out.reshape(tokens, -1),
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override=None,
        solution=None,
    )
    return codes.view(torch.uint8), scales


def _poisoned(tokens, heads, device):
    """A destination every byte of which the call must write."""
    codes = torch.full((tokens, heads * 512), 0x7F, dtype=torch.uint8, device=device)
    scales = torch.full((tokens, heads * 16), 0xAB, dtype=torch.uint8, device=device)
    return codes.view(torch.float8_e4m3fn), scales


def _assert_equal(actual, expected):
    codes, scales = actual
    expected_codes, expected_scales = expected
    assert torch.equal(codes.view(torch.uint8), expected_codes)
    assert torch.equal(scales, expected_scales)


def _arena_cache(rows, fmt, page_pad):
    width = {"swa": 528, "global": 288}[fmt]
    pages = (rows.shape[0] + 63) // 64
    stride = 64 * width + page_pad
    raw = torch.zeros(pages * stride, dtype=torch.uint8, device=rows.device)
    cache = raw.as_strided((pages, 64, width), (stride, width, 1))
    dsv41.cache_scatter(
        rows, cache, torch.arange(rows.shape[0], device=rows.device), fmt
    )
    return cache


def _decode_args(tokens, live, device, seed):
    """Paged decode inputs (128 SWA and 512 global slots a row) and the
    qo_rope call's arguments after q; rows from ``live`` on are graph
    padding (no keys, position -1)."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    swa = _arena_cache(
        torch.randn((256, 512), generator=generator).bfloat16().to(device), "swa", 512
    )
    glob = _arena_cache(
        torch.randn((1024, 512), generator=generator).bfloat16().to(device),
        "global",
        256,
    )
    swa_slots = torch.randint(-2, 256, (tokens, 128), generator=generator)
    global_slots = torch.randint(-1, 1100, (tokens, 512), generator=generator)
    swa_lens = torch.randint(0, 129, (tokens,), generator=generator)
    global_lens = torch.randint(0, 513, (tokens,), generator=generator)
    swa_lens[:2] = 128
    global_lens[:2] = 512
    positions = torch.randint(0, 196608, (tokens,), generator=generator)
    if live is not None:
        swa_slots[live:] = -1
        global_slots[live:] = -1
        swa_lens[live:] = 0
        global_lens[live:] = 0
        positions[live:] = -1
    q = torch.randn((tokens, HEADS, 512), generator=generator).bfloat16().to(device)
    sink = torch.linspace(-3, 3, HEADS).to(device)
    forward, inverse = _rope_tables(196608, device)
    args = (
        swa,
        swa_slots.to(device),
        swa_lens.int().to(device),
        glob,
        global_slots.to(device),
        global_lens.int().to(device),
        sink,
        512**-0.5,
        None,
        None,
        None,
        positions.to(device),
        forward,
        inverse,
    )
    return q, args


# The served decode rows (257-1,024 a GPU at DEP8, every tile bucket's ends),
# the rows that split over workgroups (the quantize after the reduce), and
# graph-padded classes.
_DECODE_ROWS = [
    (1, None),
    (6, None),
    (128, None),
    (129, None),
    (192, None),
    (256, None),
    (257, None),
    (384, None),
    (450, None),
    (512, None),
    (513, None),
    (592, None),
    (600, None),
    (705, 588),
    (768, None),
    (769, None),
    (1024, None),
    (1024, 1000),
]


@needs_gfx950
@pytest.mark.parametrize(("tokens", "live"), _DECODE_ROWS)
def test_decode_group32_output_is_the_separate_quantize(tokens, live):
    """GPU: the paged decode attention's group-32 output equals
    quantize_fp8 of its BF16 output, codes and bytes, every byte written."""
    device = torch.device("cuda:0")
    q, args = _decode_args(tokens, live, device, 4101 + tokens)
    expected = _separate(dsv41.selected_attention_qo_rope(q.clone(), *args))
    destination = _poisoned(tokens, HEADS, device)
    result = dsv41.selected_attention_qo_rope(q.clone(), *args, out_group32=destination)
    assert result[0] is destination[0] and result[1] is destination[1]
    _assert_equal(destination, expected)


@needs_gfx950
@pytest.mark.parametrize(
    ("tokens", "in_kernel"),
    [(6, False), (128, False), (129, True), (450, True), (1024, True)],
)
def test_decode_group32_epilogue_runs_in_one_split(tokens, in_kernel):
    """GPU: the launcher writes the destination in the eight-wave FP8
    kernel's epilogue exactly where the rows run in one split (129 and more
    a 64-head block); below it returns the BF16 rows for the caller."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    device = torch.device("cuda:0")
    q, args = _decode_args(tokens, None, device, 7)
    swa, swa_slots, swa_lens, glob, gslots, glens, sink, scale = args[:8]
    positions, forward, inverse = args[11:]
    destination = _poisoned(tokens, HEADS, device)
    result = selected.launch_gluon_dsv41_selected_attention_gfx950(
        q.clone(), swa, swa_slots, swa_lens, glob, gslots, glens, sink, scale,
        None, 256, None, None, None, positions, inverse, query_cos_sin=forward,
        out_group32=destination,
    )  # fmt: skip
    assert isinstance(result, tuple) is in_kernel
    if not in_kernel:
        assert result.dtype == torch.bfloat16 and result.shape == q.shape


@needs_gfx950
@pytest.mark.parametrize("tokens", [257, 450, 600])
def test_decode_group32_output_graph_replays(tokens):
    """GPU: a captured decode call with the group-32 destination, replayed on
    new queries and positions, equals the eager call bit for bit."""
    device = torch.device("cuda:0")
    q, args = _decode_args(tokens, None, device, 23)
    positions = args[11]
    destination = _poisoned(tokens, HEADS, device)
    query = q.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsv41.selected_attention_qo_rope(query, *args, out_group32=destination)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsv41.selected_attention_qo_rope(query, *args, out_group32=destination)
    generator = torch.Generator(device="cpu").manual_seed(29)
    fresh = torch.randn(q.shape, generator=generator).bfloat16().to(device)
    query.copy_(fresh)
    positions.copy_(torch.randint(0, 196608, positions.shape, generator=generator))
    graph.replay()
    torch.cuda.synchronize()
    expected = _poisoned(tokens, HEADS, device)
    dsv41.selected_attention_qo_rope(fresh.clone(), *args, out_group32=expected)
    _assert_equal(destination, (expected[0].view(torch.uint8), expected[1]))


def _prefill_case(requests, ratio, heads, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    pairs = [tuple(int(x) for x in r.split(":")) for r in requests.split(",")]
    layout = prefill_batch_layout(pairs, 128, 512, ratio, device)
    indices, positions = layout["indices"], layout["positions"]
    tokens = indices.shape[0]
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = torch.randn((layout["workspace_rows"], 512), device=device, generator=g).to(
        torch.float8_e4m3fn
    )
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
        ("100000:2048", 2, 64),
        ("60000:4096,140000:4096", 1, 64),
        ("20000:8192,0:14000,90000:300", 2, 64),
    ],
)
def test_prefill_group32_output_is_the_separate_quantize(requests, ratio, heads):
    """GPU: the prefill attention's group-32 output (the E4M3 workspace's
    epilogue; the BF16 workspace's kernel then the quantize) equals
    quantize_fp8 of the BF16 output, codes and bytes, every byte written."""
    device = torch.device("cuda:0")
    q, kv8, indices, positions, sink, forward, inverse = _prefill_case(
        requests, ratio, heads, device, 83
    )
    tokens = q.shape[0]
    for kv in (kv8, kv8.to(torch.bfloat16)):
        args = (sink, 512**-0.5, None, kv[:, None, :], indices, positions)
        bf16 = dsv41.selected_attention_qo_rope(
            q.clone(), None, None, None, None, None, None, *args, forward, inverse
        )
        expected = _separate(bf16)
        destination = _poisoned(tokens, heads, device)
        result = dsv41.selected_attention_qo_rope(
            q.clone(), None, None, None, None, None, None, *args, forward, inverse,
            out_group32=destination,
        )  # fmt: skip
        assert result[0] is destination[0] and result[1] is destination[1]
        _assert_equal(destination, expected)


@needs_gfx950
def test_prefill_group32_output_writes_the_callers_rows():
    """GPU: a row slice of a larger destination (the backend's batches) gets
    exactly those rows; the rows around it stay untouched."""
    device = torch.device("cuda:0")
    q, kv8, indices, positions, sink, forward, inverse = _prefill_case(
        "300:200", 2, HEADS, device, 89
    )
    tokens = q.shape[0]
    codes, scales = _poisoned(tokens + 7, HEADS, device)
    rows = slice(3, 3 + tokens)
    dsv41.selected_attention_qo_rope(
        q.clone(), None, None, None, None, None, None, sink, 512**-0.5, None,
        kv8[:, None, :], indices, positions, forward, inverse,
        out_group32=(codes[rows], scales[rows]),
    )  # fmt: skip
    expected = _separate(
        dsv41.selected_attention_qo_rope(
            q.clone(), None, None, None, None, None, None, sink, 512**-0.5, None,
            kv8[:, None, :], indices, positions, forward, inverse,
        )
    )  # fmt: skip
    _assert_equal((codes[rows], scales[rows]), expected)
    untouched = _poisoned(7, HEADS, device)
    for part in (slice(0, 3), slice(3 + tokens, tokens + 7)):
        assert torch.equal(
            codes[part].view(torch.uint8),
            untouched[0].view(torch.uint8)[: part.stop - part.start],
        )
        assert torch.equal(scales[part], untouched[1][: part.stop - part.start])


def test_zero_scale_byte_is_the_quantizers():
    """The byte of an all-zero group (rows a destination's attention leaves
    empty): max(0, 1e-4) / 448 rounded up to a power of two."""
    byte = dsv41.group32_zero_scale_byte()
    assert 2.0 ** (byte - 127) >= 1.0e-4 / 448 > 2.0 ** (byte - 128)
    assert byte == 105
