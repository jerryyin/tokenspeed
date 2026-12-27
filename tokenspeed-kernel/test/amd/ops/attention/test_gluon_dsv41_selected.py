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

"""GFX950/GFX1250 fused two-reader DeepSeek V4.1 selected-attention checks."""

from __future__ import annotations

import re

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")


def _selected_name(op: str, traits: dict) -> str:
    kernel = select_kernel(
        "attention",
        op,
        format_signature(x=dense_tensor_format(torch.bfloat16)),
        traits=traits,
    )
    return kernel.name


@pytest.mark.parametrize(
    ("op", "traits"),
    [
        ("dsv41_selected_attention", {"flashmla_eligible": False}),
        ("dsv41_selected_attention_rope", {}),
    ],
)
def test_fused_gluon_is_selected_on_supported_amd(op, traits):
    platform = current_platform()
    if platform.is_cdna4:
        arch = "gfx950"
    elif platform.is_cdna5:
        arch = "gfx1250"
    else:
        pytest.skip("AMD fused selected attention")
    assert _selected_name(op, traits) == f"gluon_{op}_{arch}"


def _make_cache(x, fmt):
    width = {"swa": 528, "global": 288}[fmt]
    # 0xFF is a NaN E4M3 code and E8M0 scale: a row that is read but never
    # written poisons the output.
    cache = torch.full(
        ((x.shape[0] + 63) // 64, 64, width),
        0xFF,
        dtype=torch.uint8,
        device=x.device,
    )
    dsv41.cache_scatter(x, cache, torch.arange(x.shape[0], device=x.device), fmt)
    return cache


# Each head count once, with and without the global reader.
@pytest.mark.parametrize(
    ("heads", "with_global"),
    [
        pytest.param(7, False, id="False-7"),
        pytest.param(1, True, id="True-1"),
        pytest.param(16, True, id="True-16"),
    ],
)
def test_fused_selected_attention_matches_gather_softmax(heads, with_global):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm")
    platform = current_platform()
    if not (platform.is_cdna4 or platform.is_cdna5):
        pytest.skip("AMD fused selected attention")
    torch.manual_seed(43)
    device = torch.device("cuda:0")
    q = torch.randn((5, heads, 512), dtype=torch.bfloat16, device=device) * 2
    swa = _make_cache(
        torch.randn((130, 512), dtype=torch.bfloat16, device=device), "swa"
    )
    glob = _make_cache(
        torch.randn((65, 512), dtype=torch.bfloat16, device=device), "global"
    )
    swa_slots = torch.tensor(
        [
            [63, 64, 129, -1],
            [-1, -1, -1, -1],
            [192, -2, 63, 0],
            [0, 0, 1, 2],
            [1, 2, 3, 4],
        ],
        device=device,
    )
    global_slots = torch.tensor(
        [[0, 64, -1], [-1, -1, -1], [128, 0, 1], [0, 1, 2], [2, 3, 4]],
        device=device,
    )
    swa_lens = torch.tensor([3, 4, 3, 4, 0], dtype=torch.int32, device=device)
    global_lens = torch.tensor([2, 3, 2, 3, 0], dtype=torch.int32, device=device)
    sink = torch.linspace(-10, 10, heads, dtype=torch.float32, device=device)
    parts, masks = [], []
    for cache, slots, lens, fmt in [(swa, swa_slots, swa_lens, "swa")] + (
        [(glob, global_slots, global_lens, "global")] if with_global else []
    ):
        parts.append(dsv41.cache_gather(cache, slots, fmt, None).float())
        masks.append(
            (torch.arange(slots.shape[1], device=device) < lens[:, None])
            & (slots >= 0)
            & (slots < cache.shape[0] * 64)
        )
    kv, valid = torch.cat(parts, dim=1), torch.cat(masks, dim=1)
    logits = torch.bmm(q.float(), kv.transpose(1, 2)) * 512**-0.5
    logits.masked_fill_(~valid[:, None], -torch.inf)
    logits = torch.cat((logits, sink[None, :, None].expand(5, -1, 1)), dim=-1)
    expected = torch.bmm(logits.softmax(dim=-1)[..., :-1], kv).bfloat16()
    out = dsv41.selected_attention(
        q,
        swa,
        swa_slots,
        swa_lens,
        glob if with_global else None,
        global_slots if with_global else None,
        global_lens if with_global else None,
        sink,
        512**-0.5,
        None,
        5,
        None,
        None,
        None,
        lse=None,
    )
    torch.testing.assert_close(out, expected, rtol=0.008, atol=0.004)
    assert torch.count_nonzero(out[[1, 4]]).item() == 0


@pytest.mark.parametrize("heads", [64, 128])
def test_compact_workspace_with_absent_rows_matches_gather_softmax(heads):
    """Check sparse prefill with a compact workspace and absent rows.

    The DSpark window workspace (width 133, not a whole 32-row tile) with -1
    rows inside the width runs the gfx950 sparse prefill kernel.
    """
    if not current_platform().is_cdna4:
        pytest.skip("gfx950 compact-workspace route")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    torch.manual_seed(44)
    device = torch.device("cuda:0")
    requests, verify, width = 9, 5, 133
    tokens = requests * verify
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((requests * width, 1, 512), dtype=torch.bfloat16, device=device)
    rows = torch.arange(requests * width, dtype=torch.int32, device=device)
    rows = rows.view(requests, width)
    rows.masked_fill_(torch.rand((requests, width), device=device) < 0.3, -1)
    rows[0] = -1
    indices = rows[:, None, :].expand(-1, verify, -1).reshape(tokens, width)
    sink = torch.linspace(-2, 2, heads, dtype=torch.float32, device=device)
    out = selected.launch_gluon_dsv41_selected_attention_gfx950(
        q,
        None,
        None,
        None,
        None,
        None,
        None,
        sink,
        512**-0.5,
        None,
        256,
        None,
        kv,
        indices,
    )
    gathered = kv[indices.clamp_min(0).long(), 0].float()
    logits = torch.bmm(q.float(), gathered.transpose(1, 2)) * 512**-0.5
    logits.masked_fill_(indices[:, None, :] < 0, -torch.inf)
    logits = torch.cat((logits, sink[None, :, None].expand(tokens, -1, 1)), dim=-1)
    expected = torch.bmm(logits.softmax(dim=-1)[..., :-1], gathered).bfloat16()
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.004)
    assert torch.count_nonzero(out[:verify]).item() == 0


def _arena_cache(rows, fmt, page_pad):
    """Page-planar cache view with an arena-style padded page stride."""
    width = {"swa": 528, "global": 288}[fmt]
    pages = (rows.shape[0] + 63) // 64
    stride = 64 * width + page_pad
    raw = torch.full((pages * stride,), 0xFF, dtype=torch.uint8, device=rows.device)
    cache = raw.as_strided((pages, 64, width), (stride, width, 1))
    dsv41.cache_scatter(
        rows, cache, torch.arange(rows.shape[0], device=rows.device), fmt
    )
    return cache


def _gather_softmax(q, sink, segments):
    parts, masks = [], []
    for cache, slots, lens, fmt in segments:
        parts.append(dsv41.cache_gather(cache, slots, fmt, None).float())
        masks.append(
            (torch.arange(slots.shape[1], device=q.device) < lens[:, None])
            & (slots >= 0)
            & (slots < cache.shape[0] * 64)
        )
    kv, valid = torch.cat(parts, dim=1), torch.cat(masks, dim=1)
    logits = torch.bmm(q.float(), kv.transpose(1, 2)) * 512**-0.5
    logits.masked_fill_(~valid[:, None], -torch.inf)
    sinks = sink[None, :, None].expand(q.shape[0], -1, 1)
    probs = torch.cat((logits, sinks), dim=-1).softmax(dim=-1)[..., :-1]
    return torch.bmm(probs, kv)


def _decode_inputs(tokens, device, seed):
    """Decode-shaped selections: 128 SWA and 512 global slots per query row."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    swa = _arena_cache(
        torch.randn((256, 512), generator=generator).bfloat16().to(device),
        "swa",
        512,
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
    return [
        (swa, swa_slots.to(device), swa_lens.int().to(device), "swa"),
        (glob, global_slots.to(device), global_lens.int().to(device), "global"),
    ]


def _padded_query(tokens, real_heads, heads, device, seed):
    """rope_pad_query-style queries: zero padded heads with -inf sinks."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16)
    q[:, :real_heads] = torch.randn((tokens, real_heads, 512), generator=generator)
    sink = torch.full((heads,), -torch.inf)
    sink[:real_heads] = torch.linspace(-3, 3, real_heads)
    return q.to(device), sink.to(device)


def _decode_shape(with_rope, tokens, real_heads, heads):
    return pytest.param(
        tokens,
        real_heads,
        heads,
        with_rope,
        id=f"{with_rope}-{tokens}-{real_heads}-{heads}",
    )


# The rope case runs the plain launch too and checks its output through the
# rope launch's, so every shape runs with rope and one shape also without.
@pytest.mark.parametrize(
    ("tokens", "real_heads", "heads", "with_rope"),
    [
        _decode_shape(False, 6, 16, 64),
        _decode_shape(True, 6, 16, 64),
        _decode_shape(True, 6, 64, 64),
        _decode_shape(True, 24, 16, 64),
        _decode_shape(True, 48, 16, 64),
        _decode_shape(True, 192, 16, 64),
        _decode_shape(True, 192, 64, 64),
        _decode_shape(True, 6, 16, 128),
    ],
)
def test_fused_selected_attention_decode_shapes(tokens, real_heads, heads, with_rope):
    """Split (6, 24, 48 rows) and single-workgroup (192 rows) decode paths.

    On gfx1250 the 6/24/48-row cases launch one, two and four 16-head groups
    per workgroup, and 192 rows launch four groups without a split.

    Padded zero-query heads take the row-sum shortcut and must still match the
    softmax over their (all-zero) scores. 128 heads span several head blocks,
    so the split reduce maps active groups per block and every block writes
    the shared row sum.
    """
    platform = current_platform()
    if not (platform.is_cdna4 or platform.is_cdna5):
        pytest.skip("AMD fused selected attention")
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 7)
    q, sink = _padded_query(tokens, real_heads, heads, device, 11)
    expected = _gather_softmax(q, sink, segments).bfloat16()
    (swa, swa_slots, swa_lens, _), (glob, global_slots, global_lens, _) = segments
    out = dsv41.selected_attention(
        q,
        swa,
        swa_slots,
        swa_lens,
        glob,
        global_slots,
        global_lens,
        sink,
        512**-0.5,
        None,
        256,
        None,
        None,
        None,
        lse=None,
    )
    if with_rope:
        positions = torch.arange(tokens, dtype=torch.int64, device=device) - 1
        angles = torch.arange(tokens * 32, dtype=torch.float32, device=device)
        angles = angles.reshape(tokens, 32) * 0.03125
        cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)
        unrotated = out.clone()
        expected_rope = dsv41.rope_inplace(out, positions, cos_sin, None)
        out = dsv41.selected_attention_rope(
            q,
            swa,
            swa_slots,
            swa_lens,
            glob,
            global_slots,
            global_lens,
            sink,
            512**-0.5,
            None,
            positions,
            cos_sin,
            None,
        )
        torch.testing.assert_close(out[..., :-64], unrotated[..., :-64], rtol=0, atol=0)
        torch.testing.assert_close(
            out[..., -64:], expected_rope[..., -64:], rtol=0.008, atol=0.0005
        )
        expected = dsv41.rope_inplace(expected, positions, cos_sin, None)
    torch.testing.assert_close(out, expected, rtol=0.008, atol=0.004)


@pytest.mark.parametrize("with_rope", [False, True])
def test_fused_selected_attention_no_recompile_across_rows(with_rope):
    """Row count changes the grid and split count without recompiling.

    On gfx1250 it also picks one of three head-group widths, all compiled by
    the warmup rows.
    """
    platform = current_platform()
    if platform.is_cdna4:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

        launch = selected.launch_gluon_dsv41_selected_attention_gfx950
        kernels = (
            selected.gluon_dsv41_selected_attention_gfx950,
            selected.gluon_dsv41_selected_attention_reduce_gfx950,
        )
    elif platform.is_cdna5:
        from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41 import selected

        launch = selected.launch_gluon_dsv41_selected_attention_gfx1250
        kernels = (
            selected.gluon_dsv41_selected_attention_gfx1250,
            selected.gluon_dsv41_selected_attention_reduce_gfx1250,
        )
    else:
        pytest.skip("AMD fused selected attention")

    device = torch.device("cuda:0")
    segments = _decode_inputs(320, device, 3)
    (swa, swa_slots, swa_lens, _), (glob, global_slots, global_lens, _) = segments
    q, sink = _padded_query(320, 16, 64, device, 5)
    positions = torch.arange(320, dtype=torch.int64, device=device)
    angles = torch.randn((320, 32), dtype=torch.float32, device=device)
    cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)

    def run(tokens):
        rope = (
            {"rope_positions": positions[:tokens], "rope_cos_sin": cos_sin}
            if with_rope
            else {}
        )
        launch(
            q[:tokens],
            swa,
            swa_slots[:tokens],
            swa_lens[:tokens],
            glob,
            global_slots[:tokens],
            global_lens[:tokens],
            sink,
            512**-0.5,
            None,
            256,
            None,
            None,
            None,
            **rope,
        )

    for tokens in (1, 24, 96, 192):
        run(tokens)
    rows = (2, 5, 16, 17, 32, 33, 64, 150, 191)
    if platform.is_cdna5:
        # From 257 rows a row runs one split, which must reuse the kernel
        # compiled for split launches.
        rows += (257, 320)
    with assert_no_triton_compile(*kernels):
        for tokens in rows:
            run(tokens)
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    ("tokens", "real_heads"), [(6, 16), (24, 16), (192, 16), (192, 64)]
)
def test_fp8_output_is_quantize_fp8_of_bf16_output(tokens, real_heads):
    """MXFP8 output equals quantize_fp8 of the BF16 output, bit for bit.

    6 and 24 rows store through the split reduce, 192 rows through the
    single-split epilogue.
    """
    if not current_platform().is_cdna4:
        pytest.skip("gfx950 MXFP8 selected-attention output")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 13)
    (swa, swa_slots, swa_lens, _), (glob, global_slots, global_lens, _) = segments
    q, sink = _padded_query(tokens, real_heads, 64, device, 17)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    angles = torch.randn((tokens, 32), dtype=torch.float32, device=device)
    cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)

    def run(out, out_scales):
        selected.launch_gluon_dsv41_selected_attention_gfx950(
            q,
            swa,
            swa_slots,
            swa_lens,
            glob,
            global_slots,
            global_lens,
            sink,
            512**-0.5,
            out,
            256,
            None,
            None,
            None,
            rope_positions=positions,
            rope_cos_sin=cos_sin,
            out_scales=out_scales,
        )

    out = torch.empty_like(q)
    run(out, None)
    codes = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((tokens, 64 * 16), dtype=torch.uint8, device=device)
    run(codes, scales)
    want_codes, want_scales = quantize_fp8(
        out.view(tokens, -1),
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
    )
    assert torch.equal(
        codes.view(tokens, -1).view(torch.uint8), want_codes.view(torch.uint8)
    )
    assert torch.equal(scales, want_scales.view(torch.uint8))


# The eight-wave FP8 kernel over E4M3 rows (selected_waves.py, ported from
# the final build onto main's launcher, FP8 attention's decode): plan,
# dispatch and compiled resources, then GPU checks against the torch
# reference and main's kernel (selected.py, the launcher's kernel over the
# V4.1 rows).


def _gfx950_selected():
    if not current_platform().is_cdna4:
        pytest.skip("gfx950 eight-wave selected attention")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        selected,
        selected_waves,
    )

    return selected, selected_waves


def _gfx950_device():
    """``_gfx950_selected`` for a case that launches on the GPU: it skips
    first without a device (a CPU stand-in that reports gfx950 has none)."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    return _gfx950_selected()


@pytest.mark.parametrize(
    ("heads", "swa_width", "global_width", "plan"),
    [
        (64, 128, 512, (2, 8)),  # served ratio-1/2 layers
        (64, 128, 0, (2, 1)),  # SWA-only layers
        (128, 128, 512, (2, 8)),  # two 64-head blocks
        (64, 4, 3, (1, 1)),
        (64, 256, 1024, (4, 16)),
        (64, 129, 513, (4, 16)),  # 3 and 9 tiles round up to powers of two
        (16, 128, 512, None),  # padded TP>1 layouts keep main's kernel
        (48, 128, 512, None),
        (96, 128, 512, None),
        (64, 257, 512, None),  # slot lists past the LDS staging
        (64, 128, 1025, None),
        (64, 0, 512, None),
    ],
)
def test_selected_waves_plan(heads, swa_width, global_width, plan):
    selected, _ = _gfx950_selected()
    assert selected.selected_waves_plan(heads, swa_width, global_width) == plan


class _HostTensor(torch.Tensor):
    """A CPU tensor the launcher's device check accepts (no kernel runs)."""

    @property
    def is_cuda(self):
        return True


def _host(t):
    return None if t is None else t.as_subclass(_HostTensor)


def _host_decode_args(rows, heads, with_global, with_rope):
    q = torch.zeros((rows, heads, 512), dtype=torch.bfloat16)
    args = [
        q,
        torch.zeros((16, 64, 528), dtype=torch.uint8),
        torch.zeros((rows, 128), dtype=torch.int32),
        torch.zeros((rows,), dtype=torch.int32),
        torch.zeros((16, 64, 288), dtype=torch.uint8) if with_global else None,
        torch.zeros((rows, 512), dtype=torch.int32) if with_global else None,
        torch.zeros((rows,), dtype=torch.int32) if with_global else None,
        torch.zeros((heads,), dtype=torch.float32),
        512**-0.5,
        None,
        256,
        None,
        None,
        None,
    ]
    rope = {}
    if with_rope:
        rope = {
            "rope_positions": _host(torch.zeros((rows,), dtype=torch.int64)),
            "rope_cos_sin": _host(torch.zeros((4096, 64), dtype=torch.float32)),
        }
    return [_host(a) if isinstance(a, torch.Tensor) else a for a in args], rope


class _Record:
    """kernel[grid](...) records the launch, or compiles it with
    ``warmup`` (no device: the platform stand-in's Triton driver)."""

    def __init__(self, name, launches, kernel=None):
        self.name, self.launches, self.kernel = name, launches, kernel

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = None
            if self.kernel is not None:
                compiled = self.kernel.warmup(*args, grid=grid, **kwargs)
            self.launches.append((self.name, grid, kwargs, compiled))

        return launch


def _record_launches(monkeypatch, selected, selected_waves, compile_kernels=False):
    launches = []
    for module, name in (
        (selected, "gluon_dsv41_selected_attention_gfx950"),
        (selected, "gluon_dsv41_selected_attention_reduce_gfx950"),
        (selected_waves, "gluon_dsv41_selected_attention_waves_gfx950"),
        (selected_waves, "gluon_dsv41_selected_attention_waves_reduce_gfx950"),
    ):
        kernel = getattr(module, name)
        monkeypatch.setattr(
            module,
            name,
            _Record(name, launches, kernel if compile_kernels else None),
        )
    # main's kernel reads a zero row kept in the scratch region, which needs a
    # device: the factory's host tensor stands in.
    monkeypatch.setattr(
        selected._scratch,
        "device_constant",
        lambda key, device, factory: factory(),
    )
    return launches


@pytest.mark.parametrize(
    ("rows", "heads", "with_global"),
    [
        (768, 64, True),
        (768, 64, False),
        (522, 64, True),
        (6, 64, True),
        (24, 128, True),
        (768, 16, True),
        (6, 48, True),
    ],
)
def test_v41_rows_take_mains_kernel(monkeypatch, rows, heads, with_global):
    """Over the V4.1 rows every paged launch takes main's kernel (and its
    reduce for split rows), whatever the shape: the eight-wave kernel reads
    E4M3 rows only (FP8 attention), so TOKENSPEED_DSV41_KV_E4M3=0 serves
    main's attention."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(rows, heads, with_global, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope)
    names = [name for name, _, _, _ in launches]
    assert names[0] == "gluon_dsv41_selected_attention_gfx950"
    assert set(names) <= {
        "gluon_dsv41_selected_attention_gfx950",
        "gluon_dsv41_selected_attention_reduce_gfx950",
    }


def _amdhsa(asm, field):
    import re

    match = re.search(rf"^\s*{re.escape(field)}\s+(\d+)", asm, re.MULTILINE)
    assert match, field
    return int(match.group(1))


# main's kernel (the launch over the V4.1 rows) alone against the torch
# reference on the eight-wave kernel's shapes and tolerances, so a tolerance
# failure there can be placed on it.


def _rope_pairs_close(actual, expected, rope_dim, rtol, atol):
    """The RoPE tail compared as the (even, odd) pairs it rotates, each pair's
    error norm held to sqrt(2) * atol + rtol * |pair|."""
    a = actual[..., -rope_dim:].float()
    e = expected[..., -rope_dim:].float()
    err = torch.hypot(a[..., 0::2] - e[..., 0::2], a[..., 1::2] - e[..., 1::2])
    bound = atol * 2**0.5 + rtol * torch.hypot(e[..., 0::2], e[..., 1::2])
    bad = err > bound
    assert not bool(bad.any()), (
        f"{int(bad.sum())} of {bad.numel()} RoPE pairs outside sqrt(2)*{atol} + "
        f"{rtol}*|pair|; worst excess {float((err - bound).max())}"
    )


def _launch_default(q, sink, segments, rope=None):
    """main's kernel, the launch over the V4.1 rows."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    (swa, swa_slots, swa_lens, _), *rest = segments
    glob, global_slots, global_lens = (rest[0][:3]) if rest else (None, None, None)
    return selected.launch_gluon_dsv41_selected_attention_gfx950(
        q,
        swa,
        swa_slots,
        swa_lens,
        glob,
        global_slots,
        global_lens,
        sink,
        512**-0.5,
        None,
        256,
        None,
        None,
        None,
        **(rope or {}),
    )


@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "with_rope", "live"),
    [
        pytest.param(6, 64, True, True, None, id="6-64-global-rope"),
        pytest.param(24, 64, True, False, None, id="24-64-global-plain"),
        pytest.param(48, 64, False, True, None, id="48-64-swa-rope"),
        pytest.param(192, 64, True, True, None, id="192-64-global-rope"),
        pytest.param(6, 128, True, True, None, id="6-128-global-rope"),
        pytest.param(252, 64, True, True, None, id="252-64-global-rope"),
        pytest.param(522, 64, True, True, None, id="522-64-global-rope"),
        pytest.param(768, 64, True, True, 498, id="768-64-global-rope-live498"),
        pytest.param(768, 64, False, True, 498, id="768-64-swa-rope-live498"),
    ],
)
def test_default_selected_matches_reference_on_waves_shapes(
    tokens, heads, with_global, with_rope, live
):
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    if not current_platform().is_cdna4:
        pytest.skip("gfx950 selected attention")
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 17)
    if not with_global:
        segments = segments[:1]
    if live is not None:
        for _, slots, lens, _ in segments:
            slots[live:] = -1
            lens[live:] = 0
    q, sink = _padded_query(tokens, heads, heads, device, 19)
    expected = _gather_softmax(q, sink, segments).bfloat16()
    out = _launch_default(q, sink, segments)
    torch.testing.assert_close(out, expected, rtol=0.008, atol=0.004)
    if with_rope:
        positions = torch.arange(tokens, dtype=torch.int64, device=device) + 5
        generator = torch.Generator(device="cpu").manual_seed(31)
        angles = torch.randn(
            (tokens + 5, 32), dtype=torch.float32, generator=generator
        ).to(device)
        cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)
        rope = {"rope_positions": positions, "rope_cos_sin": cos_sin}
        rotated = _launch_default(q, sink, segments, rope)
        torch.testing.assert_close(rotated[..., :-64], out[..., :-64], rtol=0, atol=0)
        torch.testing.assert_close(
            rotated[..., -64:],
            dsv41.rope_inplace(out.clone(), positions, cos_sin, None)[..., -64:],
            rtol=0.008,
            atol=0.0005,
        )
        expected = dsv41.rope_inplace(expected, positions, cos_sin, None)
        _rope_pairs_close(rotated, expected, 64, rtol=0.008, atol=0.004)
        out = rotated
    if live is not None:
        assert torch.count_nonzero(out[live:]).item() == 0


# The eight-wave kernel's FP8 operands (selected_waves.py,
# _waves_row_fp8): an emulation of its quantization, which the E4M3 checks
# below hold it to.


def _e4m3(x):
    """Round to E4M3 (round to nearest even), back in FP32."""
    return x.float().to(torch.float8_e4m3fn).float()


def _fp8_queries(q):
    """The eight-wave FP8 kernel's queries: E4M3 with an E8M0 scale 2^e a 32-dim group,
    e = floor(log2(max |q|)) - 7 (0 for an all-zero group), dequantized."""
    x = q.float().reshape(*q.shape[:-1], q.shape[-1] // 32, 32)
    amax = x.abs().amax(-1, keepdim=True)
    _, e = torch.frexp(amax)  # amax = m 2^e, m in [0.5, 1)
    e = (e - 1 - 7).clamp_min(-127).float()
    e = torch.where(amax > 0, e, torch.zeros_like(e))
    return (_e4m3(x * torch.exp2(-e)) * torch.exp2(e)).reshape(q.shape)


def _fp8_emulation(q, sink, segments):
    """The eight-wave FP8 kernel's arithmetic but P: E4M3 queries (_fp8_queries), keys
    and values rounded once to E4M3 from the exact cache values, FP64 scores
    and softmax with the sink. Returns (output, bound), the bound on |kernel -
    output| elementwise that the kernel's only remaining roundings give:

    - P in E4M3 (round to nearest even): each key's weight w_i is off by at
      most 2^-4 of itself while P' = 2^8 P / P_max is normal (P' >= 2^-6),
      so the output by at most 2^-4 sum_i w_i |v_i|;
    - P' in E4M3's subnormal range: off by at most 2^-10 in P' units, which is
      2^-18 of the top weight (1 / sum) or less: 2^-18 max_j w_j sum_i |v_i|;
    - the BF16 output: 2^-8 |output|; and 1e-5 for the FP32 sums.
    """
    parts, masks = [], []
    for cache, slots, lens, fmt in segments:
        parts.append(_e4m3(dsv41.cache_gather(cache, slots, fmt, None).float()))
        masks.append(
            (torch.arange(slots.shape[1], device=q.device) < lens[:, None])
            & (slots >= 0)
            & (slots < cache.shape[0] * 64)
        )
    kv, valid = torch.cat(parts, dim=1).double(), torch.cat(masks, dim=1)
    logits = torch.bmm(_fp8_queries(q).double(), kv.transpose(1, 2)) * 512**-0.5
    logits.masked_fill_(~valid[:, None], -torch.inf)
    sinks = sink.double()[None, :, None].expand(q.shape[0], -1, 1)
    probs = torch.cat((logits, sinks), dim=-1).softmax(dim=-1)
    top = probs.amax(-1, keepdim=True)
    probs = probs[..., :-1]
    out = torch.bmm(probs, kv)
    absolute = kv.abs() * valid[..., None]
    bound = (
        2.0**-4 * torch.bmm(probs, absolute)
        + 2.0**-18 * top * absolute.sum(1)[:, None, :]
        + 2.0**-8 * out.abs()
        + 1e-5
    )
    return out, bound


# The fused query RoPE: the launcher's query_cos_sin against rope_inplace on
# the query before the same launch. The eight-wave grid kernel rotates the
# tail in its prologue with the separate kernel's arithmetic (FP32 products
# rounded one by one, the sum, one BF16 rounding), so the outputs must be
# bit-identical; the portable path gets the query rotated in a copy by that
# separate launch.


def _query_rope_tables(rows, device):
    """Forward and inverse [rows, 64] tables, cosine then sine halves, of the
    checkpoint's base frequencies."""
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
    angles = torch.arange(rows, dtype=torch.float64)[:, None] * inv_freq[None, :]
    cos, sin = angles.cos().float(), angles.sin().float()
    return (
        torch.cat((cos, sin), dim=1).to(device),
        torch.cat((cos, -sin), dim=1).to(device),
    )


def _query_rope_positions(tokens, live, device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    positions = torch.randint(0, 196608, (tokens,), generator=generator)
    if live is not None:
        positions[live:] = -1  # graph padding rows: row 0 of the table
    return positions.to(device)


# main's kernel rotates the query in its own prologue (#4566); its tests
# check it.


def test_selected_query_rope_is_selected_on_gfx950():
    _gfx950_selected()
    assert (
        _selected_name("dsv41_selected_attention_qo_rope", {})
        == "gluon_dsv41_selected_attention_qo_rope_gfx950"
    )


def _assert_query_rope_graph_replays():
    """GPU: the served decode bucket (705 launched rows, 588 live) over E4M3
    rows with the query RoPE in the kernel, captured once in a CUDA graph
    through dsv41.selected_attention_rope with query_cos_sin (main's backend
    call); replays after new queries, positions and live rows are written in
    place give the eager separate-RoPE result bit for bit."""
    _gfx950_device()
    device = torch.device("cuda:0")
    tokens = 705
    segments = _e4m3_segments(_decode_inputs(tokens, device, 73))
    lens_full = [seg[2].clone() for seg in segments]
    q, sink = _padded_query(tokens, 64, 64, device, 79)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, 588, device, 83)
    (swa, swa_slots, swa_lens, _), (glob, global_slots, global_lens, _) = segments

    def fused():
        return dsv41.selected_attention_rope(
            q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink,
            512**-0.5, None, positions, inverse, forward,
        )  # fmt: skip

    def separate():
        return dsv41.selected_attention_rope(
            dsv41.rope_inplace(q.clone(), positions, forward, None), swa, swa_slots,
            swa_lens, glob, global_slots, global_lens, sink, 512**-0.5, None,
            positions, inverse, None,
        )  # fmt: skip

    def set_step(live, seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        q.copy_(torch.randn(q.shape, generator=generator).bfloat16())
        positions.copy_(_query_rope_positions(tokens, live, device, seed + 1))
        for (_, _, lens, _), full in zip(segments, lens_full):
            lens.copy_(full)
            lens[live:] = 0

    set_step(588, 89)
    fused()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused()
    for live, seed in ((588, 97), (222, 101), (705, 103), (460, 107)):
        set_step(live, seed)
        before = q.clone()
        out.fill_(float("nan"))
        graph.replay()
        expected = separate()
        torch.cuda.synchronize()
        assert torch.equal(out, expected), live
        assert torch.equal(q, before)
        assert torch.count_nonzero(out[live:]).item() == 0


# E4M3 cache rows (FP8 attention's "swa_e4m3" / "global_e4m3" formats: 512
# E4M3 codes a row at unit scale, no scale bytes). The eight-wave kernel
# DMAs them straight into its E4M3 MFMA tiles (selected_waves.py's
# _row_tiles_e4m3): no conversion. Its only roundings are the queries' and
# P's, so the FP8 emulation (_fp8_emulation, which rounds the cache values
# to E4M3: the identity on these rows) holds it to its bound; the exact
# reference is the attention over the stored rows.


def _e4m3_segments(segments):
    """The same rows in E4M3 caches: each V4.1 cache decoded (exact) and
    rewritten as E4M3 rows at unit scale, at the same slots and with the same
    arena page stride padding."""
    converted = []
    for cache, slots, lens, fmt in segments:
        pages = cache.shape[0]
        rows = dsv41.cache_gather(
            cache, torch.arange(pages * 64, device=cache.device), fmt, None
        )
        stride = 64 * 512 + 512
        raw = torch.zeros(pages * stride, dtype=torch.uint8, device=cache.device)
        e4m3 = raw.as_strided((pages, 64, 512), (stride, 512, 1))
        dsv41.cache_scatter(
            rows, e4m3, torch.arange(pages * 64, device=cache.device), fmt + "_e4m3"
        )
        converted.append((e4m3, slots, lens, fmt + "_e4m3"))
    return converted


def _host_e4m3_args(rows, heads, with_global, with_rope):
    args, rope = _host_decode_args(rows, heads, with_global, with_rope)
    args[1] = _host(torch.zeros((16, 64, 512), dtype=torch.uint8))
    if with_global:
        args[4] = _host(torch.zeros((16, 64, 512), dtype=torch.uint8))
    return args, rope


@pytest.mark.parametrize(
    ("rows", "heads", "with_global", "expected"),
    [
        # E4M3 rows: the eight-wave FP8 kernel reads them in place wherever
        # the plan allows (the served decode graphs: 426, 492, 570 and 705
        # launched rows at 64 heads).
        (705, 64, True, "waves"),
        (705, 64, False, "waves"),
        (570, 64, True, "waves"),
        (492, 64, True, "waves"),
        (426, 64, True, "waves"),
        (6, 64, True, "waves"),
        (24, 128, True, "waves"),
        # A shape the plan refuses: the portable gather (no gfx950
        # selected-attention launch).
        (705, 16, True, None),
        (705, 48, True, None),
    ],
)
def test_selected_e4m3_dispatch(monkeypatch, rows, heads, with_global, expected):
    """The served launch over E4M3 rows: the eight-wave kernel with nothing
    but its shape's constexprs (its FP8 operands, early loads and two-tile
    ring are the kernel's own, no switch reaches it)."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    portable = []
    monkeypatch.setattr(
        selected, "_e4m3_portable", lambda *a: portable.append(a) or a[9]
    )
    args, rope = _host_e4m3_args(rows, heads, with_global, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope)
    if expected is None:
        assert not launches and len(portable) == 1
        return
    assert not portable
    name, _, launch_kwargs, _ = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert sorted(launch_kwargs) == [
        "GLOBAL_TILES",
        "HAS_GLOBAL",
        "ROPE_DIM",
        "SWA_TILES",
        "num_stages",
        "num_warps",
    ]
    assert launch_kwargs["num_warps"] == 8
    assert selected_waves._E4M3_SLOTS.value == 2


def test_selected_e4m3_refuses_mixed_cache_formats():
    selected, _ = _gfx950_selected()
    args, rope = _host_e4m3_args(705, 64, True, True)
    args[4] = _host(torch.zeros((16, 64, 288), dtype=torch.uint8))
    with pytest.raises(ValueError, match="global cache must be uint8"):
        selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope)


@pytest.mark.parametrize(
    ("rows", "with_global", "with_rope"),
    [(705, True, True), (705, False, True), (705, True, False), (6, True, True)],
)
def test_selected_e4m3_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_rope
):
    """Compiled for gfx950 without a device: at most 256 registers a wave, no
    spill or scratch, LDS within 160 KiB; the tiles arrive by four 16-byte
    DMAs a lane and the tile loop waits for every copy before the tile it
    attends (two slots: one tile in flight); no conversion of cache rows
    (no FP4 or FP8 upcast) and scaled FP8 MFMAs only."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope = _host_e4m3_args(rows, 64, with_global, with_rope)
    selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope)
    name, _, _, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "global_load_lds_dwordx4" in asm
    # The tile loop waits for all but the other slots' four copies a lane.
    assert f"s_waitcnt vmcnt({4 * (selected_waves._E4M3_SLOTS.value - 2)})" in asm
    assert "v_cvt_scalef32_pk_f32_fp4" not in asm
    assert "v_cvt_scalef32_pk_f32_fp8" not in asm
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in asm
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert "v_mfma_f32_16x16x32_bf16" not in asm


def _e4m3_case(tokens, heads, with_global, live=None, dead_every=None):
    return pytest.param(
        tokens,
        heads,
        with_global,
        live,
        dead_every,
        id=f"{tokens}-{heads}-{'global' if with_global else 'swa'}"
        + (f"-live{live}" if live is not None else "")
        + (f"-dead{dead_every}" if dead_every else ""),
    )


_E4M3_SHAPES = [
    _e4m3_case(6, 64, True),  # split over 10 workgroups + reduce
    _e4m3_case(24, 64, True),
    _e4m3_case(48, 64, False),  # SWA-only layers, split
    _e4m3_case(192, 64, True),  # one split
    _e4m3_case(6, 128, True),  # two 64-head blocks
    _e4m3_case(522, 64, True),
    _e4m3_case(361, 64, True, 222),  # the served live-row classes, padded
    _e4m3_case(668, 64, True, 460),
    _e4m3_case(705, 64, True, 588),
    _e4m3_case(705, 64, False, 588),
    _e4m3_case(810, 64, True, 705),
    _e4m3_case(705, 64, True, None, 7),  # rows with no key between live rows
    _e4m3_case(705, 64, True, 0),  # no live row
]


def _kill_rows(segments, tokens, live, dead_every, device):
    dead = torch.zeros(tokens, dtype=torch.bool)
    if live is not None:
        dead[live:] = True
    if dead_every is not None:
        dead[::dead_every] = True
    for _, slots, lens, _ in segments:
        slots[dead.to(device)] = -1
        lens[dead.to(device)] = 0
    return dead.to(device)


def _rope_table(tokens, device):
    positions = torch.arange(tokens, dtype=torch.int64, device=device) + 5
    generator = torch.Generator(device="cpu").manual_seed(31)
    angles = torch.randn((tokens + 5, 32), dtype=torch.float32, generator=generator)
    cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1).to(device)
    return {"rope_positions": positions, "rope_cos_sin": cos_sin}


def _launch_e4m3(q, sink, segments, out=None, rope=None, **kwargs):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected as sel

    (swa, swa_slots, swa_lens, _), *rest = segments
    glob, global_slots, global_lens = rest[0][:3] if rest else (None, None, None)
    return sel.launch_gluon_dsv41_selected_attention_gfx950(
        q,
        swa,
        swa_slots,
        swa_lens,
        glob,
        global_slots,
        global_lens,
        sink,
        512**-0.5,
        out,
        256,
        None,
        None,
        None,
        **(rope or {}),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "live", "dead_every"), _E4M3_SHAPES
)
def test_selected_e4m3_matches_emulation_and_reference(
    tokens, heads, with_global, live, dead_every
):
    """GPU only: the eight-wave FP8 kernel over E4M3 rows against the FP8
    emulation within its P-rounding bound elementwise (the rows need no
    rounding: the cache values are E4M3), and against the exact torch
    attention over the stored rows with the FP8 kernel's tolerance: every row's cosine >= 0.99 and the
    relative Frobenius error <= 0.1 (Q and P are the two E4M3 roundings
    left). Rows without keys stay zero; the output RoPE equals rope_inplace
    on the plain output. With DSV41_FP8_ACCURACY_OUT set, each case appends
    its measured accuracy as a JSON line there (``"cache": "e4m3"``)."""
    _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(tokens, device, 17))
    if not with_global:
        segments = segments[:1]
    dead = _kill_rows(segments, tokens, live, dead_every, device)
    q, sink = _padded_query(tokens, heads, heads, device, 19)
    out = _launch_e4m3(q, sink, segments, torch.full_like(q, float("nan")))
    emulated, bound = _fp8_emulation(q, sink, segments)
    error = (out.double() - emulated).abs()
    bad = error > bound
    assert not bool(bad.any()), (
        f"{int(bad.sum())} of {bad.numel()} outside the P-rounding bound; "
        f"worst excess {float((error - bound).max())}"
    )
    assert torch.count_nonzero(out[dead]).item() == 0
    exact = _gather_softmax(q, sink, segments).double()
    rows = exact.norm(dim=-1) > 0
    if bool(rows.any()):
        cosine = torch.nn.functional.cosine_similarity(out.double(), exact, dim=-1)
        worst = float(cosine[rows].min())
        relative = float((out.double() - exact).norm() / exact.norm())
        emulated_relative = float((out.double() - emulated).norm() / emulated.norm())
        import json
        import os

        record = os.environ.get("DSV41_FP8_ACCURACY_OUT")
        if record:
            with open(record, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "cache": "e4m3",
                            "case": f"{tokens}-{heads}-{with_global}-{live}-{dead_every}",
                            "worst_row_cosine": worst,
                            "mean_row_cosine": float(cosine[rows].mean()),
                            "relative_error_vs_exact": relative,
                            "relative_error_vs_emulation": emulated_relative,
                            "max_error_over_bound": float((error / bound).max()),
                        }
                    )
                    + "\n"
                )
        assert worst >= 0.99, worst
        assert relative <= 0.1, relative
    rope = _rope_table(tokens, device)
    rotated = _launch_e4m3(q, sink, segments, None, rope)
    torch.testing.assert_close(rotated[..., :-64], out[..., :-64], rtol=0, atol=0)
    torch.testing.assert_close(
        rotated[..., -64:],
        dsv41.rope_inplace(
            out.clone(), rope["rope_positions"], rope["rope_cos_sin"], None
        )[..., -64:],
        rtol=0.008,
        atol=0.0005,
    )


@pytest.mark.parametrize("heads", [7, 48])
def test_selected_e4m3_portable_shapes_match_reference(heads):
    """GPU only: heads that are not whole 64-head blocks read E4M3 rows
    through the portable gather and dense attention (BF16 operands: the
    E4M3 rows are exact in BF16), against the exact reference."""
    _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(24, device, 17))
    q, sink = _padded_query(24, heads, heads, device, 19)
    out = _launch_e4m3(q, sink, segments)
    exact = _gather_softmax(q, sink, segments)
    torch.testing.assert_close(out.float(), exact.float(), rtol=0.02, atol=0.002)


def test_selected_e4m3_graph_replays_other_live_rows():
    """GPU only: a captured launch over E4M3 rows replayed after the live
    rows change on the device equals the eager launch bit for bit."""
    _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(705, device, 47))
    lens_full = [seg[2].clone() for seg in segments]
    q, sink = _padded_query(705, 64, 64, device, 53)
    out = torch.empty_like(q)

    def set_live(live):
        for (_, _, lens, _), full in zip(segments, lens_full):
            lens.copy_(full)
            lens[live:] = 0

    set_live(705)
    _launch_e4m3(q, sink, segments, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch_e4m3(q, sink, segments, out)
    for live in (588, 222, 516, 705, 6, 0):
        set_live(live)
        out.fill_(float("nan"))
        graph.replay()
        eager = _launch_e4m3(q, sink, segments, torch.empty_like(q))
        torch.cuda.synchronize()
        assert torch.equal(out, eager), live


def test_selected_e4m3_no_recompile_across_rows():
    """GPU only: row counts (split or not) reuse one compiled kernel."""
    _, selected_waves = _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(768, device, 23))
    q, sink = _padded_query(768, 64, 64, device, 29)

    def run(rows):
        cut = [(c, s[:rows], n[:rows], f) for c, s, n, f in segments]
        _launch_e4m3(q[:rows], sink, cut)

    for rows in (6, 768):
        run(rows)
    with assert_no_triton_compile(
        selected_waves.gluon_dsv41_selected_attention_waves_gfx950,
    ):
        for rows in (5, 17, 24, 96, 252, 258, 498, 510, 516, 522, 705):
            run(rows)
    torch.cuda.synchronize()


# The served decode: E4M3 cache rows read in place by the eight-wave FP8
# kernel with the fused query RoPE (the launcher's query_cos_sin). The
# prologue rotates the query between its loads and its quantization, so the
# output must equal the same launch after the separate rope_inplace bit for
# bit; shapes the kernel does not take get a copy of the query rotated by
# that separate launch before the portable path.


@pytest.mark.parametrize(
    ("rows", "heads", "kernel"),
    [
        (705, 64, True),
        (6, 64, True),
        (705, 48, False),  # not whole 64-head blocks: portable
    ],
)
def test_selected_e4m3_query_rope_dispatch(monkeypatch, rows, heads, kernel):
    """The launcher hands query_cos_sin to the eight-wave FP8 kernel over
    E4M3 rows (its Q_ROPE prologue), or rotates a copy of q with
    rope_inplace before the portable path."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    portable, rotations = [], []
    monkeypatch.setattr(
        selected, "_e4m3_portable", lambda *a: portable.append(a) or a[9]
    )
    monkeypatch.setattr(
        selected, "rope_inplace", lambda *a: rotations.append(a) or a[0]
    )
    args, rope = _host_e4m3_args(rows, heads, True, True)
    table = rope["rope_cos_sin"]
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, query_cos_sin=table
    )
    if not kernel:
        assert not launches and len(portable) == 1
        assert len(rotations) == 1 and rotations[0][2] is table
        return
    assert not portable and not rotations
    name, _, launch_kwargs, _ = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert launch_kwargs["q_rope_cos_sin"] is table
    assert launch_kwargs["Q_ROPE"] == 64
    assert not any(k.startswith("FP8") for k in launch_kwargs)


def test_selected_e4m3_query_rope_compiles_at_two_waves_a_simd(monkeypatch):
    """Compiled for gfx950 without a device: the served decode kernel (E4M3
    rows, the query RoPE prologue) keeps the E4M3 path's facts: at most 256
    registers a wave, no spill or scratch, LDS within 160 KiB, no conversion
    of cache rows, scaled FP8 MFMAs only."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope = _host_e4m3_args(705, 64, True, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, query_cos_sin=rope["rope_cos_sin"]
    )
    name, _, kwargs, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert kwargs["Q_ROPE"] == 64
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "global_load_lds_dwordx4" in asm
    assert "v_cvt_scalef32_pk_f32_fp4" not in asm
    assert "v_cvt_scalef32_pk_f32_fp8" not in asm
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in asm
    assert "v_mfma_f32_16x16x32_bf16" not in asm


@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "live", "dead_every"), _E4M3_SHAPES
)
def test_selected_e4m3_query_rope_matches_separate_rope(
    tokens, heads, with_global, live, dead_every
):
    """GPU only: over E4M3 rows, the eight-wave FP8 kernel with
    query_cos_sin (the served decode) against rope_inplace(q) before the same
    launch without query_cos_sin, output RoPE on: bit-identical (NaN-filled
    outputs), rows without keys zero, q unchanged by the fused call."""
    _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(tokens, device, 17))
    if not with_global:
        segments = segments[:1]
    dead = _kill_rows(segments, tokens, live, dead_every, device)
    q, sink = _padded_query(tokens, heads, heads, device, 19)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, live, device, 71)
    positions[dead] = -1
    rope = {"rope_positions": positions, "rope_cos_sin": inverse}

    def launch(query, **extra):
        out = torch.full_like(query, float("nan"))
        return _launch_e4m3(query, sink, segments, out, rope, **extra)

    rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
    if not bool(dead.all()):
        assert not torch.equal(rotated[..., -64:], q[..., -64:])
    separate = launch(rotated)
    query = q.clone()
    fused = launch(query, query_cos_sin=forward)
    torch.cuda.synchronize()
    assert not bool(separate.isnan().any())
    assert torch.equal(fused, separate)
    assert torch.equal(query, q)
    assert torch.count_nonzero(fused[dead]).item() == 0


@pytest.mark.parametrize("heads", [48])
def test_selected_e4m3_query_rope_portable_rotates_a_copy(heads):
    """GPU only: over E4M3 rows outside the eight-wave kernel's shapes,
    query_cos_sin rotates a copy of q (rope_inplace) before the portable
    gather and dense attention: the output equals that path on the rotated
    query bit for bit, and q is unchanged, as main's launcher leaves it."""
    _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(24, device, 17))
    q, sink = _padded_query(24, heads, heads, device, 19)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(24, None, device, 71)
    rope = {"rope_positions": positions, "rope_cos_sin": inverse}
    rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
    separate = _launch_e4m3(rotated, sink, segments, None, rope)
    query = q.clone()
    fused = _launch_e4m3(query, sink, segments, None, rope, query_cos_sin=forward)
    torch.cuda.synchronize()
    assert torch.equal(fused, separate)
    assert torch.equal(query, q)


def test_selected_e4m3_query_rope_graph_replays_new_queries_and_positions():
    """GPU only: the graph check of the fused query RoPE through
    dsv41.selected_attention_rope (main's backend call) over E4M3 rows:
    replays after new queries, positions and live rows equal the eager
    separate-RoPE call bit for bit."""
    _assert_query_rope_graph_replays()


# wo_a's MXFP8 input written by the eight-wave kernel over E4M3 rows (the
# launcher's out_scales): in a row's one split the epilogue stores the
# group-32 E4M3 codes and UE8M0 bytes quantize_fp8 (token groups of 32,
# UE8M0) writes for the BF16 rows it would have stored, as vLLM's sparse MLA
# decode hands its grouped MXFP8 wo_a its input. Split rows have no such
# epilogue: the launcher refuses them and the op returns None, so the model
# keeps the BF16 output and main's BF16 wo_a (a quantize launch after the
# attention lost: the rebuild campaign's r3-place).


@pytest.mark.parametrize(
    ("rows", "heads", "swa_width", "global_width", "served"),
    [
        (129, 64, 128, 512, True),  # one split from 129 rows a block
        (128, 64, 128, 512, False),
        (120, 64, 128, 512, False),  # H1's smallest ramp graph: two splits
        (150, 64, 128, 512, True),
        (558, 64, 128, 512, True),
        (636, 64, 128, 0, True),  # SWA-only layers
        (1024, 64, 128, 512, True),
        (65, 128, 128, 512, True),  # two 64-head blocks
        (64, 128, 128, 512, False),
        (705, 48, 128, 512, False),  # the portable path
        (705, 64, 257, 512, False),
        (0, 64, 128, 512, False),
    ],
)
def test_e4m3_mxfp8_output_served_rows(rows, heads, swa_width, global_width, served):
    selected, _ = _gfx950_selected()
    assert (
        selected.e4m3_mxfp8_output_served(rows, heads, swa_width, global_width)
        is served
    )


def _host_e4m3_mxfp8_args(rows, heads, with_global, with_rope):
    args, rope = _host_e4m3_args(rows, heads, with_global, with_rope)
    args[9] = _host(torch.zeros((rows, heads, 512), dtype=torch.float8_e4m3fn))
    scales = _host(torch.zeros((rows, heads * 16), dtype=torch.uint8))
    return args, rope, scales


@pytest.mark.parametrize(
    ("rows", "with_global"), [(705, True), (705, False), (129, True), (558, True)]
)
def test_selected_e4m3_mxfp8_dispatch(monkeypatch, rows, with_global):
    """With out_scales over E4M3 rows in one split: the eight-wave kernel
    alone (no reduce) with the group-32 epilogue's constexprs, writing the
    codes into out and the bytes into out_scales; without out_scales the
    launch's keywords are unchanged (test_selected_e4m3_dispatch)."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope, scales = _host_e4m3_mxfp8_args(rows, 64, with_global, True)
    out = selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, query_cos_sin=rope["rope_cos_sin"], out_scales=scales
    )
    assert out is args[9]
    assert [name for name, _, _, _ in launches] == [
        "gluon_dsv41_selected_attention_waves_gfx950"
    ]
    _, grid, launch_kwargs, _ = launches[0]
    assert grid == (rows, 1, 1)
    assert launch_kwargs["OUT_GROUP32"] is True
    assert launch_kwargs["out_scales"] is scales
    assert launch_kwargs["STRIDE_OS_T"] == 64 * 16
    assert launch_kwargs["Q_ROPE"] == 64


@pytest.mark.parametrize(("rows", "heads"), [(128, 64), (6, 64), (705, 48)])
def test_selected_e4m3_mxfp8_refuses_split_and_portable_rows(monkeypatch, rows, heads):
    """Split rows (and the portable path) have no group-32 epilogue over
    E4M3 rows: the launcher refuses before any launch."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    portable = []
    monkeypatch.setattr(
        selected, "_e4m3_portable", lambda *a: portable.append(a) or a[9]
    )
    args, rope, scales = _host_e4m3_mxfp8_args(rows, heads, True, True)
    with pytest.raises(ValueError, match="one split"):
        selected.launch_gluon_dsv41_selected_attention_gfx950(
            *args, **rope, out_scales=scales
        )
    assert not launches and not portable


@pytest.mark.parametrize("rows", [6, 128])
def test_selected_e4m3_mxfp8_op_returns_none_on_split_rows(rows):
    """dsv41.selected_attention_rope_mxfp8 over E4M3 split rows: None, with
    nothing run, so the backend calls the BF16 op instead."""
    _gfx950_selected()
    args, rope = _host_e4m3_args(rows, 64, True, True)
    q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink = args[:8]
    result = dsv41.selected_attention_rope_mxfp8(
        q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink,
        512**-0.5, None, rope["rope_positions"], rope["rope_cos_sin"], None,
    )  # fmt: skip
    assert result is None


@pytest.mark.parametrize(
    ("rows", "with_global", "with_query_rope"),
    [(705, True, True), (705, False, True), (129, True, True), (705, True, False)],
)
def test_selected_e4m3_mxfp8_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_query_rope
):
    """The group-32 epilogue compiled for gfx950 without a device: at most
    256 registers a wave, no spill or scratch, LDS within 160 KiB, scaled FP8
    MFMAs only; the codes and bytes leave by buffer stores and no BF16 row is
    stored (one split: no partials either)."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope, scales = _host_e4m3_mxfp8_args(rows, 64, with_global, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args,
        **rope,
        out_scales=scales,
        **({"query_cos_sin": rope["rope_cos_sin"]} if with_query_rope else {}),
    )
    name, _, launch_kwargs, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert launch_kwargs["OUT_GROUP32"] is True
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in asm
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert "v_mfma_f32_16x16x32_bf16" not in asm
    assert "buffer_store_byte" in asm or "buffer_store_b8" in asm


@pytest.mark.parametrize(
    ("tokens", "live", "with_global"),
    [
        (129, None, True),
        (192, None, True),
        (450, None, True),
        (522, None, False),
        (558, 450, True),
        (705, 588, True),
        (1024, 1000, True),
    ],
)
def test_selected_e4m3_mxfp8_is_quantize_fp8_of_bf16_output(tokens, live, with_global):
    """GPU only: the group-32 epilogue's codes and bytes equal quantize_fp8
    (token groups of 32, UE8M0) of the same launch's BF16 output bit for bit,
    into poisoned destinations (every byte must be written), with the
    query RoPE in the prologue and the inverse RoPE on the output's tail, at
    served launched rows (H1's 450 / 558, 588 live of 705 at graph padding)."""
    _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(tokens, device, 113))
    if not with_global:
        segments = segments[:1]
    _kill_rows(segments, tokens, live, None, device)
    q, sink = _padded_query(tokens, 64, 64, device, 127)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, live, device, 131)
    rope = {"rope_positions": positions, "rope_cos_sin": inverse}
    bf16 = _launch_e4m3(q, sink, segments, None, rope, query_cos_sin=forward)
    codes = torch.full((tokens, 64, 512), 0x7F, dtype=torch.uint8, device=device)
    scales = torch.full((tokens, 64 * 16), 0xFF, dtype=torch.uint8, device=device)
    out = _launch_e4m3(
        q,
        sink,
        segments,
        codes.view(torch.float8_e4m3fn),
        rope,
        query_cos_sin=forward,
        out_scales=scales,
    )
    want_codes, want_scales = quantize_fp8(
        bf16.reshape(tokens, -1),
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
    )
    torch.cuda.synchronize()
    assert out.data_ptr() == codes.data_ptr()
    assert torch.equal(codes.reshape(tokens, -1), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales.view(torch.uint8))


def test_selected_e4m3_mxfp8_graph_replays_new_queries():
    """GPU only: the epilogue captured once at the served 705-row graph
    (588 live) through dsv41.selected_attention_rope_mxfp8 replays new
    queries, positions and live rows into the same codes and bytes as the
    eager call, bit for bit."""
    _gfx950_device()
    device = torch.device("cuda:0")
    tokens = 705
    segments = _e4m3_segments(_decode_inputs(tokens, device, 137))
    lens_full = [seg[2].clone() for seg in segments]
    q, sink = _padded_query(tokens, 64, 64, device, 139)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, 588, device, 149)
    (swa, swa_slots, swa_lens, _), (glob, global_slots, global_lens, _) = segments

    def call():
        return dsv41.selected_attention_rope_mxfp8(
            q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink,
            512**-0.5, None, positions, inverse, forward,
        )  # fmt: skip

    def set_step(live, seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        q.copy_(torch.randn(q.shape, generator=generator).bfloat16())
        positions.copy_(_query_rope_positions(tokens, live, device, seed + 1))
        for (_, _, lens, _), full in zip(segments, lens_full):
            lens.copy_(full)
            lens[live:] = 0

    set_step(588, 151)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        codes, scales = call()
    for live, seed in ((588, 157), (222, 163), (705, 167)):
        set_step(live, seed)
        codes.view(torch.uint8).fill_(0x7F)
        scales.fill_(0xFF)
        graph.replay()
        want_codes, want_scales = call()
        torch.cuda.synchronize()
        assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
        assert torch.equal(scales, want_scales), live


@pytest.mark.parametrize("tokens", [129, 432, 705])
def test_selected_e4m3_mxfp8_writes_the_callers_rows(tokens):
    """GPU only: dsv41.selected_attention_rope_mxfp8 with ``out`` (a mixed
    round's decode rows of its whole destination, the MXFP8 wo_a at prompt
    rows) writes exactly those rows, the same codes and bytes as the call
    that allocates them, and leaves the rows around them untouched; at split
    rows it returns None having written nothing."""
    _gfx950_device()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(tokens, device, 173))
    q, sink = _padded_query(tokens, 64, 64, device, 179)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, None, device, 181)
    (swa, swa_slots, swa_lens, _), (glob, global_slots, global_lens, _) = segments
    args = (
        swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink, 512**-0.5,
        None, positions, inverse, forward,
    )  # fmt: skip
    want_codes, want_scales = dsv41.selected_attention_rope_mxfp8(q, *args)
    codes = torch.full((tokens + 9, 64, 512), 0x7F, dtype=torch.uint8, device=device)
    scales = torch.full((tokens + 9, 1024), 0xAB, dtype=torch.uint8, device=device)
    rows = slice(9, 9 + tokens)
    destination = (codes[rows].view(torch.float8_e4m3fn), scales[rows])
    result = dsv41.selected_attention_rope_mxfp8(q, *args, out=destination)
    torch.cuda.synchronize()
    assert result[0] is destination[0] and result[1] is destination[1]
    assert torch.equal(codes[rows], want_codes.view(torch.uint8))
    assert torch.equal(scales[rows], want_scales)
    assert (codes[:9] == 0x7F).all() and (scales[:9] == 0xAB).all()
    split = slice(0, 100)
    before = codes.clone()
    assert (
        dsv41.selected_attention_rope_mxfp8(
            q[split], swa, swa_slots[split], swa_lens[split], glob,
            global_slots[split], global_lens[split], sink, 512**-0.5, None,
            positions[split], inverse, forward,
            out=(codes[:100].view(torch.float8_e4m3fn), scales[:100]),
        )  # fmt: skip
        is None
    )
    torch.cuda.synchronize()
    assert torch.equal(codes, before)
