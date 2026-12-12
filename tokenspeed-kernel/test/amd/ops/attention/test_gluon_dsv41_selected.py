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

import contextlib
import re

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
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
    cache = torch.zeros(
        ((x.shape[0] + 63) // 64, 64, width), dtype=torch.uint8, device=x.device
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
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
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
    raw = torch.zeros(pages * stride, dtype=torch.uint8, device=rows.device)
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
        _decode_shape(True, 24, 128, 128),
        _decode_shape(True, 6, 48, 64),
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

    On gfx950 a 64-head block whose four 16-head groups are all real (64 and
    128 real heads) runs the one-pass all-heads path, split (6, 24 rows) and
    single (192 rows); 16 or 48 real heads of 64 run the per-group passes.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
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
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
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


# The opt-in eight-wave kernel (selected_waves.py): device-free checks of its
# plan, switch, dispatch and compiled resources, then GPU checks against the
# torch reference and the four-wave kernel.


def _gfx950_selected():
    if not current_platform().is_cdna4:
        pytest.skip("gfx950 eight-wave selected attention")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        selected,
        selected_waves,
    )

    return selected, selected_waves


@pytest.mark.parametrize(
    ("heads", "swa_width", "global_width", "plan"),
    [
        (64, 128, 512, (2, 8)),  # served ratio-1/2 layers
        (64, 128, 0, (2, 1)),  # SWA-only layers
        (128, 128, 512, (2, 8)),  # two 64-head blocks
        (64, 4, 3, (1, 1)),
        (64, 256, 1024, (4, 16)),
        (64, 129, 513, (4, 16)),  # 3 and 9 tiles round up to powers of two
        (16, 128, 512, None),  # padded TP>1 layouts keep the four-wave kernel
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


def test_selected_waves_switch_is_off_by_default():
    selected, _ = _gfx950_selected()
    import os

    expected = os.environ.get("TOKENSPEED_DSV41_SELECTED_WAVES", "0") == "1"
    assert selected._waves_default is expected
    with selected.use_selected_waves(True):
        assert selected._waves_default is True
        with selected.use_selected_waves(False):
            assert selected._waves_default is False
        assert selected._waves_default is True
    assert selected._waves_default is expected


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
        (selected_waves, "gluon_dsv41_selected_attention_persistent_gfx950"),
        (selected, "gluon_dsv41_selected_attention_tail_reduce_gfx950"),
    ):
        kernel = getattr(module, name)
        monkeypatch.setattr(
            module,
            name,
            _Record(name, launches, kernel if compile_kernels else None),
        )
    return launches


@pytest.mark.parametrize(
    ("rows", "heads", "with_global", "waves", "expected"),
    [
        # Graph bucket 768 rows: one split, no reduce.
        (768, 64, True, True, [("waves", (768, 1, 1))]),
        (768, 64, False, True, [("waves", (768, 1, 1))]),
        (522, 64, True, True, [("waves", (522, 1, 1))]),  # a Mix round's rows
        (252, 64, True, True, [("waves", (252, 1, 1))]),
        # Few rows split over workgroups: the four-wave reduce merges them.
        (6, 64, True, True, [("waves", (6, 10, 1)), ("reduce", (6, 4, 8))]),
        (6, 64, False, True, [("waves", (6, 2, 1)), ("reduce", (6, 4, 8))]),
        (24, 128, True, True, [("waves", (24, 5, 2)), ("reduce", (24, 8, 8))]),
        # Switch off, or a shape the plan refuses: the four-wave kernel.
        (768, 64, True, False, [("four", (768, 1, 1))]),
        (768, 16, True, True, [("four", (768, 1, 1))]),
        (6, 48, True, True, [("four", (6, 10, 1)), ("reduce", (6, 3, 8))]),
    ],
)
def test_selected_waves_dispatch(
    monkeypatch, rows, heads, with_global, waves, expected
):
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(rows, heads, with_global, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope, waves=waves)
    short = {
        "gluon_dsv41_selected_attention_waves_gfx950": "waves",
        "gluon_dsv41_selected_attention_gfx950": "four",
        "gluon_dsv41_selected_attention_reduce_gfx950": "reduce",
    }
    assert [(short[name], tuple(grid)) for name, grid, _, _ in launches] == expected
    for name, _, kwargs, _ in launches:
        if short[name] == "waves":
            assert kwargs["num_warps"] == 8
            assert (kwargs["SWA_TILES"], kwargs["GLOBAL_TILES"]) == (
                (2, 8) if with_global else (2, 1)
            )
            assert kwargs["HAS_GLOBAL"] is with_global
            assert kwargs["ROPE_DIM"] == 64
        if short[name] == "reduce" and short[launches[0][0]] == "waves":
            # Every 16-head group of a 64-head block is active.
            assert kwargs["HEAD_GROUPS"] == 4


def test_selected_waves_switch_selects_kernel(monkeypatch):
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(768, 64, True, True)
    with selected.use_selected_waves(True):
        selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope)
    with selected.use_selected_waves(False):
        selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope)
        selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope, waves=True)
    assert [name for name, _, _, _ in launches] == [
        "gluon_dsv41_selected_attention_waves_gfx950",
        "gluon_dsv41_selected_attention_gfx950",
        "gluon_dsv41_selected_attention_waves_gfx950",
    ]


def _amdhsa(asm, field):
    import re

    match = re.search(rf"^\s*{re.escape(field)}\s+(\d+)", asm, re.MULTILINE)
    assert match, field
    return int(match.group(1))


@pytest.mark.parametrize(
    ("rows", "with_global", "with_rope"),
    [(768, True, True), (768, False, True), (768, True, False), (6, True, True)],
)
def test_selected_waves_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_rope
):
    """Compiled for gfx950 without a device: at most 256 registers a wave (8
    waves fill 2 a SIMD), no spill or scratch, LDS within 160 KiB, and the
    tile loop waits for one tile's 5 copies a lane (vmcnt(5)), not for every
    copy in flight."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope = _host_decode_args(rows, 64, with_global, with_rope)
    selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope, waves=True)
    name, _, _, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    asm = compiled.asm["amdgcn"]
    registers = _amdhsa(asm, ".amdhsa_next_free_vgpr")
    assert registers <= 256
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "s_waitcnt vmcnt(5)" in asm


def _launch_selected(q, sink, segments, waves, rope=None):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    (swa, swa_slots, swa_lens, _), *rest = segments
    if rest:
        (glob, global_slots, global_lens, _) = rest[0]
    else:
        glob = global_slots = global_lens = None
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
        waves=waves,
    )


def _waves_shape(tokens, heads, with_global, with_rope, live=None):
    return pytest.param(
        tokens,
        heads,
        with_global,
        with_rope,
        live,
        id=f"{tokens}-{heads}-{'global' if with_global else 'swa'}"
        f"-{'rope' if with_rope else 'plain'}" + (f"-live{live}" if live else ""),
    )


def _assert_rope_pairs_close(actual, expected, rope_dim, rtol, atol):
    """The RoPE tail compared as the (even, odd) pairs it rotates.

    RoPE rotates each pair, so an elementwise check after the rotation does not
    hold the same error budget as before it: a pair of large values that
    rotates to one small value keeps the pair's absolute error (one BF16 ulp of
    the large values, which the elementwise check before the rotation allows)
    against the small value's tolerance. Every pair's error norm is held to the
    bound an elementwise |error| <= atol + rtol * |value| before the rotation
    gives after it: sqrt(2) * atol + rtol * |pair|.
    """
    a = actual[..., -rope_dim:].float()
    e = expected[..., -rope_dim:].float()
    err = torch.hypot(a[..., 0::2] - e[..., 0::2], a[..., 1::2] - e[..., 1::2])
    bound = atol * 2**0.5 + rtol * torch.hypot(e[..., 0::2], e[..., 1::2])
    bad = err > bound
    assert not bool(bad.any()), (
        f"{int(bad.sum())} of {bad.numel()} RoPE pairs outside sqrt(2)*{atol} + "
        f"{rtol}*|pair|; worst excess {float((err - bound).max())}"
    )


@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "with_rope", "live"),
    [
        _waves_shape(6, 64, True, True),  # split over 10 workgroups + reduce
        _waves_shape(24, 64, True, False),
        _waves_shape(48, 64, False, True),  # SWA-only layers, split
        _waves_shape(192, 64, True, True),  # one split
        _waves_shape(6, 128, True, True),  # two 64-head blocks
        _waves_shape(252, 64, True, True),
        _waves_shape(522, 64, True, True),  # a Mix round's eager rows
        _waves_shape(768, 64, True, True, 498),  # decode graph bucket, padded
        _waves_shape(768, 64, False, True, 498),
    ],
)
def test_selected_waves_matches_reference_and_four_wave(
    tokens, heads, with_global, with_rope, live
):
    """GPU only: the eight-wave kernel against the gathered torch softmax and
    against the four-wave kernel (same dequant, BF16 P and FP32 softmax, so
    within one BF16 rounding of it).

    With RoPE the launcher rotates its BF16 output tail as rope_inplace would
    afterwards (the launcher's documented semantics), so the attention is
    checked elementwise on the plain launch, the RoPE launch against
    rope_inplace of that plain output, and the rotated tail against the rotated
    reference pair by pair (_assert_rope_pairs_close)."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 17)
    if not with_global:
        segments = segments[:1]
    if live is not None:
        # Graph rows past the live batch select nothing.
        for _, slots, lens, _ in segments:
            slots[live:] = -1
            lens[live:] = 0
    q, sink = _padded_query(tokens, heads, heads, device, 19)
    expected = _gather_softmax(q, sink, segments).bfloat16()
    out = _launch_selected(q, sink, segments, True, None)
    four = _launch_selected(q, sink, segments, False, None)
    torch.testing.assert_close(out, expected, rtol=0.008, atol=0.004)
    torch.testing.assert_close(out, four, rtol=0.008, atol=0.001)
    if with_rope:
        positions = torch.arange(tokens, dtype=torch.int64, device=device) + 5
        generator = torch.Generator(device="cpu").manual_seed(31)
        angles = torch.randn(
            (tokens + 5, 32), dtype=torch.float32, generator=generator
        ).to(device)
        cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)
        rope = {"rope_positions": positions, "rope_cos_sin": cos_sin}
        rotated = _launch_selected(q, sink, segments, True, rope)
        rotated_four = _launch_selected(q, sink, segments, False, rope)
        # The launch rotates its own BF16 output: unrotated dims bit-equal to
        # the plain launch, the tail as rope_inplace of it.
        torch.testing.assert_close(rotated[..., :-64], out[..., :-64], rtol=0, atol=0)
        torch.testing.assert_close(
            rotated[..., -64:],
            dsv41.rope_inplace(out.clone(), positions, cos_sin, None)[..., -64:],
            rtol=0.008,
            atol=0.0005,
        )
        expected = dsv41.rope_inplace(expected, positions, cos_sin, None)
        _assert_rope_pairs_close(rotated, expected, 64, rtol=0.008, atol=0.004)
        _assert_rope_pairs_close(rotated, rotated_four, 64, rtol=0.008, atol=0.001)
        out = rotated
    if live is not None:
        assert torch.count_nonzero(out[live:]).item() == 0


def test_selected_waves_no_recompile_across_rows():
    """GPU only: row counts (split or not, padded or not) reuse one compiled
    eight-wave kernel and one reduce."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, selected_waves = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(768, device, 23)
    q, sink = _padded_query(768, 64, 64, device, 29)
    positions = torch.arange(768, dtype=torch.int64, device=device)
    angles = torch.randn((768, 32), dtype=torch.float32, device=device)
    rope = {
        "rope_positions": positions,
        "rope_cos_sin": torch.cat((angles.cos(), -angles.sin()), dim=1),
    }

    def run(rows):
        cut = [(c, s[:rows], n[:rows], f) for c, s, n, f in segments]
        _launch_selected(
            q[:rows],
            sink,
            cut,
            True,
            {k: (v[:rows] if k == "rope_positions" else v) for k, v in rope.items()},
        )

    for rows in (6, 768):
        run(rows)
    with assert_no_triton_compile(
        selected_waves.gluon_dsv41_selected_attention_waves_gfx950,
        selected.gluon_dsv41_selected_attention_reduce_gfx950,
    ):
        for rows in (1, 5, 17, 24, 96, 252, 258, 498, 510, 516, 522):
            run(rows)
    torch.cuda.synchronize()


# The eight-wave kernel's opt-in persistent work-list mode
# (gluon_dsv41_selected_attention_persistent_gfx950 + the tail reduce).


def test_selected_persistent_switch_is_off_by_default():
    selected, _ = _gfx950_selected()
    import os

    expected = os.environ.get("TOKENSPEED_DSV41_SELECTED_PERSISTENT", "0") == "1"
    assert selected._persistent_default is expected
    with selected.use_selected_persistent(True, 2):
        assert (selected._persistent_default, selected._persistent_pieces) == (True, 2)
        with selected.use_selected_persistent(False):
            assert selected._persistent_default is False
            assert selected._persistent_pieces == selected._PERSISTENT_MAX_PIECES
        assert (selected._persistent_default, selected._persistent_pieces) == (True, 2)
    assert selected._persistent_default is expected
    with pytest.raises(ValueError, match="max_pieces"):
        with selected.use_selected_persistent(True, 17):
            pass


@pytest.mark.parametrize(
    ("rows", "heads", "with_global", "persistent", "expected"),
    [
        # A fixed grid of 256 workgroups whatever the rows, then the reduce of
        # the split rows' 128 slots.
        (768, 64, True, True, [("persistent", (256,)), ("tail", (128, 4, 2))]),
        (705, 64, True, True, [("persistent", (256,)), ("tail", (128, 4, 2))]),
        (6, 64, True, True, [("persistent", (256,)), ("tail", (128, 4, 2))]),
        (705, 64, False, True, [("persistent", (256,)), ("tail", (128, 4, 2))]),
        # Two 64-head blocks, or more rows than the live-row count stages:
        # the eight-wave grid; switch off: the eight-wave grid.
        (24, 128, True, True, [("waves", (24, 5, 2)), ("reduce", (24, 8, 8))]),
        (2049, 64, True, True, [("waves", (2049, 1, 1))]),
        (705, 64, True, False, [("waves", (705, 1, 1))]),
    ],
)
def test_selected_persistent_dispatch(
    monkeypatch, rows, heads, with_global, persistent, expected
):
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(rows, heads, with_global, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, waves=True, persistent=persistent
    )
    short = {
        "gluon_dsv41_selected_attention_persistent_gfx950": "persistent",
        "gluon_dsv41_selected_attention_tail_reduce_gfx950": "tail",
        "gluon_dsv41_selected_attention_waves_gfx950": "waves",
        "gluon_dsv41_selected_attention_reduce_gfx950": "reduce",
    }
    assert [(short[name], tuple(grid)) for name, grid, _, _ in launches] == expected
    for name, _, kwargs, _ in launches:
        if short[name] == "persistent":
            assert kwargs["num_warps"] == 8
            assert (kwargs["XCDS"], kwargs["MAX_ROWS"]) == (8, 2048)
            assert kwargs["HAS_GLOBAL"] is with_global


def test_selected_persistent_switch_selects_kernel(monkeypatch):
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(705, 64, True, True)
    with selected.use_selected_persistent(True):
        selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope, waves=True)
        # The persistent mode is the eight-wave kernel's: without it, nothing.
        selected.launch_gluon_dsv41_selected_attention_gfx950(
            *args, **rope, waves=False
        )
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, waves=True, persistent=False
    )
    assert [name for name, _, _, _ in launches] == [
        "gluon_dsv41_selected_attention_persistent_gfx950",
        "gluon_dsv41_selected_attention_tail_reduce_gfx950",
        "gluon_dsv41_selected_attention_gfx950",
        "gluon_dsv41_selected_attention_waves_gfx950",
    ]


@pytest.mark.parametrize(
    ("rows", "with_global", "with_rope"),
    [(705, True, True), (705, False, True), (768, True, False)],
)
def test_selected_persistent_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_rope
):
    """Compiled for gfx950 without a device: at most 256 registers a wave (8
    waves fill 2 a SIMD), LDS within 160 KiB with the live-row counts, the
    tile loop's one-tile wait (vmcnt(5)), and the tail reduce compiles."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope = _host_decode_args(rows, 64, with_global, with_rope)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, waves=True, persistent=True
    )
    (name, _, _, compiled), (tail_name, _, _, tail) = launches
    assert name == "gluon_dsv41_selected_attention_persistent_gfx950"
    assert tail_name == "gluon_dsv41_selected_attention_tail_reduce_gfx950"
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    assert compiled.metadata.shared <= 160 * 1024
    assert "s_waitcnt vmcnt(5)" in asm
    assert tail.asm["amdgcn"]


def _persistent_split_rows(live, max_pieces, ctas=256, xcds=8):
    """A host model of the persistent mode's plan: {row: pieces} of the rows
    its last round splits (XCD x owns live ranks [x U, x U + n_x); its W
    workgroups take whole rows, then T tail rows split W // T ways)."""
    ranks = [row for row, alive in enumerate(live) if alive]
    per_xcd, units = ctas // xcds, -(-len(ranks) // xcds)
    split = {}
    for xcd in range(xcds):
        first = xcd * units
        mine = min(max(len(ranks) - first, 0), units)
        full = max(mine - 1, 0) // per_xcd
        tail = mine - full * per_xcd
        pieces = max(min(per_xcd // max(tail, 1), max_pieces), 1)
        if pieces > 1:
            for t in range(tail):
                split[ranks[first + full * per_xcd + t]] = pieces
    return split


def _persistent_shape(tokens, with_global, with_rope, live=None, dead_every=None):
    return pytest.param(
        tokens,
        with_global,
        with_rope,
        live,
        dead_every,
        id=f"{tokens}-{'global' if with_global else 'swa'}"
        f"-{'rope' if with_rope else 'plain'}"
        + (f"-live{live}" if live else "")
        + (f"-dead{dead_every}" if dead_every else ""),
    )


@pytest.mark.parametrize(
    ("tokens", "with_global", "with_rope", "live", "dead_every"),
    [
        # The eight-wave tests' 64-head shapes.
        _persistent_shape(6, True, True),
        _persistent_shape(24, True, False),
        _persistent_shape(48, False, True),
        _persistent_shape(192, True, True),
        _persistent_shape(252, True, True),
        _persistent_shape(522, True, True),
        _persistent_shape(768, True, True, 498),
        _persistent_shape(768, False, True, 498),
        # The served live-row classes (live / launched rows).
        _persistent_shape(361, True, True, 222),
        _persistent_shape(668, True, True, 460),
        _persistent_shape(705, True, True, 588),
        _persistent_shape(705, False, True, 588),
        # The row sweep's step points, padded.
        _persistent_shape(256, True, True, 250),
        _persistent_shape(510, True, True, 498),
        _persistent_shape(516, True, True, 516),
        _persistent_shape(768, True, True, 700),
        _persistent_shape(810, True, True, 705),
        # Rows with no key between live rows (the plan ranks live rows).
        _persistent_shape(705, True, True, None, 7),
    ],
)
def test_selected_persistent_matches_reference_and_eight_wave(
    tokens, with_global, with_rope, live, dead_every
):
    """GPU only: the persistent mode against the gathered torch softmax at
    the eight-wave tests' tolerance (rtol 0.008, atol 0.004), and against the
    eight-wave grid: a row neither launch splits runs the same row pass, so
    it must be bit-identical; a row the persistent mode's last round splits
    (``_persistent_split_rows``) merges FP32 partials whose BF16 P is taken
    against each key range's own running max, so it is held to the
    reference's tolerance (as is every row where the eight-wave grid splits
    too, below 256 rows). Rows with no key are zero."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 17)
    if not with_global:
        segments = segments[:1]
    dead = torch.zeros(tokens, dtype=torch.bool)
    if live is not None:
        dead[live:] = True
    if dead_every is not None:
        dead[::dead_every] = True
    for _, slots, lens, _ in segments:
        slots[dead.to(device)] = -1
        lens[dead.to(device)] = 0
    q, sink = _padded_query(tokens, 64, 64, device, 19)
    rope = None
    if with_rope:
        positions = torch.arange(tokens, dtype=torch.int64, device=device) + 5
        generator = torch.Generator(device="cpu").manual_seed(31)
        angles = torch.randn(
            (tokens + 5, 32), dtype=torch.float32, generator=generator
        ).to(device)
        cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)
        rope = {"rope_positions": positions, "rope_cos_sin": cos_sin}
    expected = _gather_softmax(q, sink, segments).bfloat16()
    with selected.use_selected_persistent(True):
        # NaN-filled outputs: every row must be written.
        out = torch.full_like(q, float("nan"))
        _launch_selected_into(q, sink, segments, out, None)
        rotated = None
        if rope is not None:
            rotated = torch.full_like(q, float("nan"))
            _launch_selected_into(q, sink, segments, rotated, rope)
    waves = _launch_selected(q, sink, segments, True, None)
    torch.testing.assert_close(out, expected, rtol=0.008, atol=0.004)
    torch.testing.assert_close(out, waves, rtol=0.008, atol=0.004)
    lens = sum(seg[2].cpu() for seg in segments)
    alive = (lens > 0).tolist()
    max_tiles = 2 + (8 if with_global else 0)
    split = _persistent_split_rows(alive, min(16, max_tiles))
    waves_splits = selected._splits(tokens, 1, max_tiles)
    if waves_splits == 1:
        same = torch.tensor([row not in split for row in range(tokens)])
        assert torch.equal(out[same.to(device)], waves[same.to(device)])
    assert torch.count_nonzero(out[~torch.tensor(alive).to(device)]).item() == 0
    if rope is not None:
        rotated_waves = _launch_selected(q, sink, segments, True, rope)
        torch.testing.assert_close(rotated[..., :-64], out[..., :-64], rtol=0, atol=0)
        expected = dsv41.rope_inplace(expected, positions, cos_sin, None)
        _assert_rope_pairs_close(rotated, expected, 64, rtol=0.008, atol=0.004)
        _assert_rope_pairs_close(rotated, rotated_waves, 64, rtol=0.008, atol=0.004)
        if waves_splits == 1:
            assert torch.equal(rotated[same.to(device)], rotated_waves[same.to(device)])


def _launch_selected_into(q, sink, segments, out, rope):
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
        out,
        256,
        None,
        None,
        None,
        **(rope or {}),
        waves=True,
    )


@pytest.mark.parametrize("max_pieces", [1, 2, 3])
def test_selected_persistent_pieces_bound_keeps_results(max_pieces):
    """GPU only: the class-3 call (588 live / 705 rows) with the last round's
    split rows bounded to 1, 2 or 3 key ranges, against the eight-wave grid:
    bit-identical where not split, else within the reference's tolerance."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(705, device, 41)
    for _, slots, lens, _ in segments:
        slots[588:] = -1
        lens[588:] = 0
    q, sink = _padded_query(705, 64, 64, device, 43)
    with selected.use_selected_persistent(True, max_pieces):
        out = _launch_selected(q, sink, segments, True, None)
    waves = _launch_selected(q, sink, segments, True, None)
    torch.testing.assert_close(out, waves, rtol=0.008, atol=0.004)
    alive = (sum(seg[2].cpu() for seg in segments) > 0).tolist()
    split = _persistent_split_rows(alive, max_pieces)
    assert bool(split) is (max_pieces > 1)
    same = torch.tensor([row not in split for row in range(705)]).to(device)
    assert torch.equal(out[same], waves[same])


def test_selected_persistent_graph_replays_other_live_rows():
    """GPU only: one captured launch (fixed grid) replayed after the live rows
    change on the device writes each replay's rows, as the eager call does."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(705, device, 47)
    lens_full = [seg[2].clone() for seg in segments]
    q, sink = _padded_query(705, 64, 64, device, 53)
    out = torch.empty_like(q)

    def set_live(live):
        for (_, _, lens, _), full in zip(segments, lens_full):
            lens.copy_(full)
            lens[live:] = 0

    with selected.use_selected_persistent(True):
        set_live(705)
        _launch_selected_into(q, sink, segments, out, None)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _launch_selected_into(q, sink, segments, out, None)
        for live in (588, 222, 516, 705):
            set_live(live)
            out.fill_(float("nan"))
            graph.replay()
            eager = _launch_selected_into(q, sink, segments, torch.empty_like(q), None)
            torch.cuda.synchronize()
            assert torch.equal(out, eager), live


def test_selected_persistent_no_recompile_across_rows():
    """GPU only: row counts (split or not, padded or not) reuse one compiled
    persistent kernel and one tail reduce."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, selected_waves = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(768, device, 23)
    q, sink = _padded_query(768, 64, 64, device, 29)

    def run(rows):
        cut = [(c, s[:rows], n[:rows], f) for c, s, n, f in segments]
        _launch_selected(q[:rows], sink, cut, True, None)

    with selected.use_selected_persistent(True):
        for rows in (6, 768):
            run(rows)
        with assert_no_triton_compile(
            selected_waves.gluon_dsv41_selected_attention_persistent_gfx950,
            selected.gluon_dsv41_selected_attention_tail_reduce_gfx950,
        ):
            for rows in (1, 5, 17, 24, 96, 252, 258, 498, 510, 516, 522, 705):
                run(rows)
    torch.cuda.synchronize()


# The default (non-opt-in) kernel alone against the torch reference on the
# eight-wave tests' shapes and tolerances, so a tolerance failure there can be
# placed on the kernel each tree serves by default.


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
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    (swa, swa_slots, swa_lens, _), *rest = segments
    glob, global_slots, global_lens = (rest[0][:3]) if rest else (None, None, None)
    return selected.launch_gluon_dsv41_selected_attention_gfx950(
        q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink,
        512**-0.5, None, 256, None, None, None, **(rope or {}),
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


# The eight-wave kernel's opt-in FP8 operand mode (selected_waves.py,
# _waves_row_fp8): device-free checks of its switch, dispatch and compiled
# resources, then GPU checks against an emulation of its quantization and
# against the torch reference.


def test_selected_fp8_switch_is_off_by_default():
    selected, _ = _gfx950_selected()
    import os

    expected = os.environ.get("TOKENSPEED_DSV41_SELECTED_FP8", "0") == "1"
    assert selected._fp8_default is expected
    with selected.use_selected_fp8(True):
        assert selected._fp8_default is True
        with selected.use_selected_fp8(False):
            assert selected._fp8_default is False
        assert selected._fp8_default is True
    assert selected._fp8_default is expected


@pytest.mark.parametrize(
    ("waves", "fp8", "persistent", "expected"),
    [
        (True, True, False, {"FP8": 1}),
        (True, False, False, {}),
        (True, None, False, {}),
        (False, True, False, None),  # the four-wave kernel has no FP8 mode
        (True, True, True, None),  # nor has the persistent mode
    ],
)
def test_selected_fp8_dispatch(monkeypatch, waves, fp8, persistent, expected):
    """fp8=True sends the eight-wave grid kernel FP8=1 and nothing else; the
    switch does not reach the four-wave kernel or the persistent mode."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(768, 64, True, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, waves=waves, fp8=fp8, persistent=persistent
    )
    name, _, kwargs, _ = launches[0]
    if expected is None:
        assert "FP8" not in kwargs
        assert name != "gluon_dsv41_selected_attention_waves_gfx950"
    else:
        assert name == "gluon_dsv41_selected_attention_waves_gfx950"
        assert {k: v for k, v in kwargs.items() if k == "FP8"} == expected


@pytest.mark.parametrize(
    ("rows", "with_global", "with_rope"),
    [(768, True, True), (768, False, True), (768, True, False), (6, True, True)],
)
def test_selected_fp8_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_rope
):
    """Compiled for gfx950 without a device, as the eight-wave kernel's own
    check: at most 256 registers a wave, no spill or scratch, LDS within
    160 KiB, the tile loop waiting for one tile's 5 copies a lane; and its
    MFMAs are the scaled FP8 ones only (QK 16x16x128, PV 32x32x64)."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope = _host_decode_args(rows, 64, with_global, with_rope)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, waves=True, fp8=True
    )
    name, _, kwargs, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert kwargs["FP8"] == 1
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "s_waitcnt vmcnt(5)" in asm
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in asm
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert "v_mfma_f32_16x16x32_bf16" not in asm


def _e4m3(x):
    """Round to E4M3 (round to nearest even), back in FP32."""
    return x.float().to(torch.float8_e4m3fn).float()


def _fp8_queries(q):
    """The FP8 mode's queries: E4M3 with an E8M0 scale 2^e a 32-dim group,
    e = floor(log2(max |q|)) - 7 (0 for an all-zero group), dequantized."""
    x = q.float().reshape(*q.shape[:-1], q.shape[-1] // 32, 32)
    amax = x.abs().amax(-1, keepdim=True)
    _, e = torch.frexp(amax)  # amax = m 2^e, m in [0.5, 1)
    e = (e - 1 - 7).clamp_min(-127).float()
    e = torch.where(amax > 0, e, torch.zeros_like(e))
    return (_e4m3(x * torch.exp2(-e)) * torch.exp2(e)).reshape(q.shape)


def _fp8_emulation(q, sink, segments):
    """The FP8 mode's arithmetic but P: E4M3 queries (_fp8_queries), keys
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


@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "with_rope", "live"),
    [
        _waves_shape(6, 64, True, True),  # split over 10 workgroups + reduce
        _waves_shape(24, 64, True, False),
        _waves_shape(48, 64, False, True),  # SWA-only layers, split
        _waves_shape(192, 64, True, True),  # one split
        _waves_shape(6, 128, True, True),  # two 64-head blocks
        _waves_shape(522, 64, True, True),  # a Mix round's eager rows
        _waves_shape(768, 64, True, True, 498),  # decode graph bucket, padded
        _waves_shape(768, 64, False, True, 498),
    ],
)
def test_selected_fp8_matches_emulation_and_reference(
    tokens, heads, with_global, with_rope, live
):
    """GPU only: the FP8 mode against its emulation (_fp8_emulation) within
    the P-rounding bound elementwise, and its accuracy against the exact
    torch reference: every row's cosine at least 0.99 and the relative
    Frobenius error at most 0.1. Each of the four roundings (Q, the global
    keys, the global values, P) is at most 2^-4 relative a value, about 3 %
    rms, and moves the output by about 3 % of its norm, so together about
    6 %; 0.1 and 0.99 (an error of 14 % of a row) leave room for rows of few
    keys. With DSV41_FP8_ACCURACY_OUT set, each case appends its measured
    worst cosine, relative error and largest bound use as a JSON line there.
    Rows without keys stay zero; the RoPE launch rotates the plain launch's
    output as rope_inplace does."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 17)
    if not with_global:
        segments = segments[:1]
    if live is not None:
        for _, slots, lens, _ in segments:
            slots[live:] = -1
            lens[live:] = 0
    q, sink = _padded_query(tokens, heads, heads, device, 19)
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    with selected.use_selected_fp8(True):
        out = _launch_selected(q, sink, segments, True, None)
    emulated, bound = _fp8_emulation(q, sink, segments)
    error = (out.double() - emulated).abs()
    bad = error > bound
    assert not bool(bad.any()), (
        f"{int(bad.sum())} of {bad.numel()} outside the P-rounding bound; "
        f"worst excess {float((error - bound).max())}"
    )
    exact = _gather_softmax(q, sink, segments).double()
    rows = exact.norm(dim=-1) > 0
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
                        "case": f"{tokens}-{heads}-{with_global}-{with_rope}-{live}",
                        "lazy": False,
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
    if with_rope:
        positions = torch.arange(tokens, dtype=torch.int64, device=device) + 5
        generator = torch.Generator(device="cpu").manual_seed(31)
        angles = torch.randn(
            (tokens + 5, 32), dtype=torch.float32, generator=generator
        ).to(device)
        cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)
        rope = {"rope_positions": positions, "rope_cos_sin": cos_sin}
        with selected.use_selected_fp8(True):
            rotated = _launch_selected(q, sink, segments, True, rope)
        torch.testing.assert_close(rotated[..., :-64], out[..., :-64], rtol=0, atol=0)
        torch.testing.assert_close(
            rotated[..., -64:],
            dsv41.rope_inplace(out.clone(), positions, cos_sin, None)[..., -64:],
            rtol=0.008,
            atol=0.0005,
        )
        out = rotated
    if live is not None:
        assert torch.count_nonzero(out[live:]).item() == 0


# Probes of the FP8 mode on hand-built selections (r2-attn-fp8's
# test_fp8_probe.py): one-hot rows (each key a single dimension, so a wrong
# dimension, byte order or key position shows as a misplaced value) and
# random rows, on the SWA and on the global cache, against the mode's
# quantization in FP32 with no sink.

_PROBE_DIMS = [0, 5, 31, 32, 127, 128, 200, 255, 256, 300, 383, 384, 450, 500, 510, 511]


def _probe_rows(n, kind, generator):
    if kind == "onehot":
        x = torch.zeros((n, 512))
        for k in range(n):
            x[k, _PROBE_DIMS[k % len(_PROBE_DIMS)]] = 1.0
        return x.bfloat16()
    return torch.randn((n, 512), generator=generator).bfloat16()


def _probe_segment(fmt, rows, positions, tokens, width, device):
    """Every token selects key i (row i of the cache) at slot positions[i]."""
    cache = _arena_cache(rows.to(device), fmt, 512 if fmt == "swa" else 256)
    slots = torch.full((tokens, width), -1, dtype=torch.int64)
    for i, p in enumerate(positions):
        slots[:, p] = i
    lens = torch.full((tokens,), max(positions) + 1, dtype=torch.int32)
    return cache, slots.to(device), lens.to(device), fmt


@pytest.mark.parametrize("fmt", ["swa", "global"])
@pytest.mark.parametrize(
    ("kind", "positions"),
    [
        ("onehot", [0]),
        ("random", [0]),
        ("onehot", list(range(16))),
        ("onehot", [0, 63, 64, 127]),
        ("random", list(range(64))),
        ("random", list(range(128))),
    ],
)
def test_selected_fp8_probes_match_emulation(fmt, kind, positions):
    """GPU only: the FP8 mode on one-hot and random keys at chosen slot
    positions (one key; a tile of 16; the tile edges 63/64 and 127; one and
    two full 64-key tiles), on the SWA cache alone or on the global cache
    beside an empty SWA segment, 192 query rows, no sink, against the FP32
    softmax of the E4M3 queries (_fp8_queries) and the E4M3-rounded keys and
    values: relative Frobenius error below 0.07 (P's E4M3 rounding is at most
    2^-4 of a weight, about 3 % rms; the rest is FP32 order). The message
    carries the error and head 0's expected and kernel dimensions."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    tokens = 192
    device = torch.device("cuda:0")
    generator = torch.Generator(device="cpu").manual_seed(5)
    rows = _probe_rows(len(positions), kind, generator)
    q = torch.randn((tokens, 64, 512), generator=generator).bfloat16().to(device)
    sink = torch.full((64,), -torch.inf, device=device)
    if fmt == "swa":
        segments = [_probe_segment("swa", rows, positions, tokens, 128, device)]
    else:
        empty = _probe_segment("swa", rows[:1], [0], tokens, 128, device)
        empty[2].zero_()
        segments = [
            empty,
            _probe_segment("global", rows, positions, tokens, 512, device),
        ]
    with selected.use_selected_fp8(True):
        out = _launch_selected(q, sink, segments, True, None).float()
    cache, slots, lens, f = segments[-1]
    kv = _e4m3(dsv41.cache_gather(cache, slots, f, None).float())
    valid = (torch.arange(slots.shape[1], device=device) < lens[:, None]) & (slots >= 0)
    logits = torch.bmm(_fp8_queries(q).float(), kv.transpose(1, 2)) * 512**-0.5
    logits.masked_fill_(~valid[:, None], -torch.inf)
    weights = logits.softmax(-1)
    expected = torch.bmm(weights, kv)
    error = (out - expected).abs()
    relative = float(error.norm() / expected.norm())
    dims = (expected[0, 0].abs() > 0).nonzero().flatten().tolist()[:16]
    kernel_dims = (out[0, 0].abs() > 1e-3).nonzero().flatten().tolist()[:16]
    assert relative < 0.07, (
        f"{fmt} {kind} {len(positions)} keys: rel {relative:.4g} max "
        f"{float(error.max()):.4g}; head 0 expected dims {dims} values "
        f"{[round(float(expected[0, 0, d]), 4) for d in dims]}; kernel dims "
        f"{kernel_dims} values {[round(float(out[0, 0, d]), 4) for d in kernel_dims]}"
    )



# The FP8 mode's opt-in early loads (fp8_early_loads, use_selected_fp8_early_loads,
# TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS): every load of a row's start is
# issued before any is waited for, and the first tiles' DMAs before the query
# quantization. The arithmetic is the FP8 mode's, so the outputs must be
# bit-identical to it.


def test_selected_fp8_early_loads_switch_is_off_by_default():
    selected, _ = _gfx950_selected()
    import os

    expected = os.environ.get("TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS", "0") == "1"
    assert selected._fp8_early_loads_default is expected
    with selected.use_selected_fp8_early_loads(True):
        assert selected._fp8_early_loads_default is True
        with selected.use_selected_fp8_early_loads(False):
            assert selected._fp8_early_loads_default is False
        assert selected._fp8_early_loads_default is True
    assert selected._fp8_early_loads_default is expected


@pytest.mark.parametrize(
    ("fp8", "early", "expected"),
    [
        (True, True, {"FP8": 1, "FP8_EARLY_LOADS": True}),
        (True, False, {"FP8": 1}),
        (True, None, {"FP8": 1}),
        (False, True, {}),  # no FP8 mode: the switch does nothing
    ],
)
def test_selected_fp8_early_loads_dispatch(monkeypatch, fp8, early, expected):
    """fp8_early_loads reaches the eight-wave grid kernel as FP8_EARLY_LOADS,
    and only with the FP8 mode."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(705, 64, True, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, waves=True, fp8=fp8, fp8_early_loads=early
    )
    name, _, kwargs, _ = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert {k: v for k, v in kwargs.items() if k.startswith("FP8")} == expected


def _fp8_variant_kwargs(variant):
    """The launcher keywords of an FP8 variant: a set of its opt-in steps."""
    return {
        "fp8_early_loads": "early" in variant,
        "fp8_branch_dma": "branch" in variant,
    }


def _assert_fp8_variant_compiles(monkeypatch, rows, with_global, with_rope, variant):
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope = _host_decode_args(rows, 64, with_global, with_rope)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, waves=True, fp8=True, **_fp8_variant_kwargs(variant)
    )
    name, _, kwargs, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert kwargs["FP8"] == 1
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "s_waitcnt vmcnt(5)" in asm
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in asm
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert "v_mfma_f32_16x16x32_bf16" not in asm
    return asm


@pytest.mark.parametrize(
    ("rows", "with_global", "with_rope"),
    [(705, True, True), (705, False, True), (705, True, False), (6, True, True)],
)
def test_selected_fp8_early_loads_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_rope
):
    """Compiled for gfx950 without a device, as the FP8 mode's own check (at
    most 256 registers a wave, no spill or scratch, LDS within 160 KiB, the
    tile loop waiting for one tile's 5 copies a lane, scaled FP8 MFMAs
    only); and the row's start waits for no query load before the first
    tiles' DMAs (global_load_lds) are issued."""
    asm = _assert_fp8_variant_compiles(
        monkeypatch, rows, with_global, with_rope, ("early",)
    )
    body = asm[asm.index("global_load_dwordx4") :]
    first_dma = body.index("global_load_lds_dwordx4")
    waits = re.findall(r"s_waitcnt vmcnt\((\d+)\)", body[:first_dma])
    # Every wait before the first DMA leaves the eight query loads in flight.
    assert waits and min(int(w) for w in waits) >= 8, waits


def _fp8_variant_shape(tokens, with_global, with_rope, live=None, dead_every=None):
    return _persistent_shape(tokens, with_global, with_rope, live, dead_every)


_FP8_VARIANT_SHAPES = [
    # Split over workgroups with the reduce, and one split.
    _fp8_variant_shape(6, True, True),
    _fp8_variant_shape(24, True, False),
    _fp8_variant_shape(48, False, True),
    _fp8_variant_shape(192, True, True),
    _fp8_variant_shape(522, True, True),
    # The served live-row classes (live / launched rows), padded.
    _fp8_variant_shape(361, True, True, 222),
    _fp8_variant_shape(668, True, True, 460),
    _fp8_variant_shape(705, True, True, 588),
    _fp8_variant_shape(705, False, True, 588),
    _fp8_variant_shape(810, True, True, 705),
    # Rows with no key between live rows; no live row at all.
    _fp8_variant_shape(705, True, True, None, 7),
    _fp8_variant_shape(705, True, True, 0),
]


def _assert_fp8_variants_bit_identical(
    variants, tokens, with_global, with_rope, live, dead_every
):
    """GPU: each FP8 variant's output equals the FP8 mode's bit for bit
    (NaN-filled outputs, every row written; rows without keys zero), with
    and without the RoPE epilogue."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 17)
    if not with_global:
        segments = segments[:1]
    dead = torch.zeros(tokens, dtype=torch.bool)
    if live is not None:
        dead[live:] = True
    if dead_every is not None:
        dead[::dead_every] = True
    for _, slots, lens, _ in segments:
        slots[dead.to(device)] = -1
        lens[dead.to(device)] = 0
    q, sink = _padded_query(tokens, 64, 64, device, 19)
    ropes = [None]
    if with_rope:
        positions = torch.arange(tokens, dtype=torch.int64, device=device) + 5
        generator = torch.Generator(device="cpu").manual_seed(31)
        angles = torch.randn(
            (tokens + 5, 32), dtype=torch.float32, generator=generator
        ).to(device)
        cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1)
        ropes.append({"rope_positions": positions, "rope_cos_sin": cos_sin})
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected as sel

    def launch(variant, rope):
        out = torch.full_like(q, float("nan"))
        (swa, swa_slots, swa_lens, _), *rest = segments
        glob, global_slots, global_lens = (
            rest[0][:3] if rest else (None, None, None)
        )
        sel.launch_gluon_dsv41_selected_attention_gfx950(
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
            waves=True,
            fp8=True,
            **_fp8_variant_kwargs(variant),
        )
        return out

    for rope in ropes:
        reference = launch((), rope)
        torch.cuda.synchronize()
        assert not bool(reference.isnan().any())
        assert torch.count_nonzero(reference[dead.to(device)]).item() == 0
        for variant in variants:
            out = launch(variant, rope)
            torch.cuda.synchronize()
            assert torch.equal(out, reference), (variant, rope is not None)


@pytest.mark.parametrize(
    ("tokens", "with_global", "with_rope", "live", "dead_every"),
    _FP8_VARIANT_SHAPES,
)
def test_selected_fp8_early_loads_is_bit_identical(
    tokens, with_global, with_rope, live, dead_every
):
    """GPU only: the early loads change no output bit of the FP8 mode, which
    test_selected_fp8_matches_emulation_and_reference holds to its emulation
    and the exact reference."""
    _assert_fp8_variants_bit_identical(
        [("early",)], tokens, with_global, with_rope, live, dead_every
    )


def _assert_fp8_variant_graph_replays(variant):
    """GPU: a captured launch of the variant replayed after the live rows
    change on the device equals the eager FP8 mode bit for bit."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(705, device, 47)
    lens_full = [seg[2].clone() for seg in segments]
    q, sink = _padded_query(705, 64, 64, device, 53)
    out = torch.empty_like(q)
    kwargs = _fp8_variant_kwargs(variant)

    def set_live(live):
        for (_, _, lens, _), full in zip(segments, lens_full):
            lens.copy_(full)
            lens[live:] = 0

    def run(target, **switches):
        with selected.use_selected_fp8(True), selected.use_selected_fp8_early_loads(
            switches.get("fp8_early_loads", False)
        ), selected.use_selected_fp8_branch_dma(switches.get("fp8_branch_dma", False)):
            return _launch_selected_into(q, sink, segments, target, None)

    set_live(705)
    run(out, **kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out, **kwargs)
    for live in (588, 222, 516, 705, 6, 0):
        set_live(live)
        out.fill_(float("nan"))
        graph.replay()
        eager = run(torch.empty_like(q))
        torch.cuda.synchronize()
        assert torch.equal(out, eager), live


def test_selected_fp8_early_loads_graph_replays_other_live_rows():
    _assert_fp8_variant_graph_replays(("early",))


def _assert_fp8_variant_no_recompile(variant):
    """GPU: row counts (split or not, padded or not) reuse one compiled
    variant kernel."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, selected_waves = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(768, device, 23)
    q, sink = _padded_query(768, 64, 64, device, 29)
    kwargs = _fp8_variant_kwargs(variant)

    def run(rows):
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected as sel

        (swa, swa_slots, swa_lens, _), (glob, gs, gn, _) = segments
        sel.launch_gluon_dsv41_selected_attention_gfx950(
            q[:rows],
            swa,
            swa_slots[:rows],
            swa_lens[:rows],
            glob,
            gs[:rows],
            gn[:rows],
            sink,
            512**-0.5,
            None,
            256,
            None,
            None,
            None,
            waves=True,
            fp8=True,
            **kwargs,
        )

    for rows in (6, 768):
        run(rows)
    with assert_no_triton_compile(
        selected_waves.gluon_dsv41_selected_attention_waves_gfx950,
    ):
        for rows in (5, 17, 24, 96, 252, 258, 498, 510, 516, 522, 705):
            run(rows)
    torch.cuda.synchronize()


def test_selected_fp8_early_loads_no_recompile_across_rows():
    _assert_fp8_variant_no_recompile(("early",))



# The FP8 mode's opt-in branch-chosen tile DMAs (fp8_branch_dma,
# use_selected_fp8_branch_dma, TOKENSPEED_DSV41_SELECTED_FP8_BRANCH_DMA): a
# tile's SWA / global choice (uniform) by a branch, each side reading its
# own slot list once. The copies are the same, so the outputs must be
# bit-identical to the FP8 mode's, alone and with the early loads.


def test_selected_fp8_branch_dma_switch_is_off_by_default():
    selected, _ = _gfx950_selected()
    import os

    expected = os.environ.get("TOKENSPEED_DSV41_SELECTED_FP8_BRANCH_DMA", "0") == "1"
    assert selected._fp8_branch_dma_default is expected
    with selected.use_selected_fp8_branch_dma(True):
        assert selected._fp8_branch_dma_default is True
        with selected.use_selected_fp8_branch_dma(False):
            assert selected._fp8_branch_dma_default is False
        assert selected._fp8_branch_dma_default is True
    assert selected._fp8_branch_dma_default is expected


@pytest.mark.parametrize(
    ("fp8", "early", "branch", "expected"),
    [
        (True, False, True, {"FP8": 1, "FP8_BRANCH_DMA": True}),
        (
            True,
            True,
            True,
            {"FP8": 1, "FP8_EARLY_LOADS": True, "FP8_BRANCH_DMA": True},
        ),
        (True, False, None, {"FP8": 1}),
        (False, False, True, {}),  # no FP8 mode: the switch does nothing
    ],
)
def test_selected_fp8_branch_dma_dispatch(monkeypatch, fp8, early, branch, expected):
    """fp8_branch_dma reaches the eight-wave grid kernel as FP8_BRANCH_DMA,
    and only with the FP8 mode."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    args, rope = _host_decode_args(705, 64, True, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args,
        **rope,
        waves=True,
        fp8=fp8,
        fp8_early_loads=early,
        fp8_branch_dma=branch,
    )
    name, _, kwargs, _ = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert {k: v for k, v in kwargs.items() if k.startswith("FP8")} == expected


@pytest.mark.parametrize("variant", [("branch",), ("early", "branch")])
@pytest.mark.parametrize(
    ("rows", "with_global", "with_rope"),
    [(705, True, True), (705, False, True), (705, True, False), (6, True, True)],
)
def test_selected_fp8_branch_dma_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_rope, variant
):
    """Compiled for gfx950 without a device, as the FP8 mode's own check."""
    _assert_fp8_variant_compiles(monkeypatch, rows, with_global, with_rope, variant)


@pytest.mark.parametrize(
    ("tokens", "with_global", "with_rope", "live", "dead_every"),
    _FP8_VARIANT_SHAPES,
)
def test_selected_fp8_branch_dma_is_bit_identical(
    tokens, with_global, with_rope, live, dead_every
):
    """GPU only: the branch-chosen DMAs, alone and with the early loads,
    change no output bit of the FP8 mode."""
    _assert_fp8_variants_bit_identical(
        [("branch",), ("early", "branch")],
        tokens,
        with_global,
        with_rope,
        live,
        dead_every,
    )


def test_selected_fp8_branch_dma_graph_replays_other_live_rows():
    _assert_fp8_variant_graph_replays(("early", "branch"))


def test_selected_fp8_branch_dma_no_recompile_across_rows():
    _assert_fp8_variant_no_recompile(("early", "branch"))


# The opt-in fused query RoPE (TOKENSPEED_DSV41_FUSED_ATTN_ROPE): the
# launcher's query_cos_sin against rope_inplace on the query before the same
# launch. The eight-wave grid kernel rotates the tail in its prologue with the
# separate kernel's arithmetic (FP32 products rounded one by one, the sum, one
# BF16 rounding), so the outputs must be bit-identical; the other kernels get
# the query rotated in place by that separate launch.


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


_QUERY_ROPE_MODES = ("waves-fp8", "waves", "four-wave", "persistent")


def _query_rope_switches(selected, mode):
    stack = contextlib.ExitStack()
    stack.enter_context(selected.use_selected_fp8(mode == "waves-fp8"))
    stack.enter_context(selected.use_selected_persistent(mode == "persistent"))
    return stack, mode != "four-wave"


@pytest.mark.parametrize("mode", _QUERY_ROPE_MODES)
@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "live"),
    [
        pytest.param(6, 64, True, None, id="6-64-global-split"),
        pytest.param(48, 64, False, None, id="48-64-swa"),
        pytest.param(192, 64, True, None, id="192-64-global"),
        pytest.param(6, 128, True, None, id="6-128-global"),
        pytest.param(522, 64, True, None, id="522-64-global"),
        # the served decode classes: launched rows, live rows
        pytest.param(361, 64, True, 222, id="361-64-global-live222"),
        pytest.param(668, 64, True, 460, id="668-64-global-live460"),
        pytest.param(705, 64, True, 588, id="705-64-global-live588"),
        pytest.param(768, 64, False, 498, id="768-64-swa-live498"),
    ],
)
def test_selected_query_rope_matches_separate_rope(
    tokens, heads, with_global, live, mode
):
    """GPU only: query_cos_sin against rope_inplace(q) before the launch, with
    the output RoPE on, in each kernel the launcher picks: bit-identical, rows
    without keys zero, and q unchanged where the kernel rotates it in its
    prologue (the eight-wave grid kernel in both operand modes)."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 61)
    if not with_global:
        segments = segments[:1]
    if live is not None:
        for _, slots, lens, _ in segments:
            slots[live:] = -1
            lens[live:] = 0
    q, sink = _padded_query(tokens, heads, heads, device, 67)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, live, device, 71)
    stack, waves = _query_rope_switches(selected, mode)
    with stack:
        rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
        expected = _launch_selected(
            rotated,
            sink,
            segments,
            waves,
            {"rope_positions": positions, "rope_cos_sin": inverse},
        )
        query = q.clone()
        actual = _launch_selected(
            query,
            sink,
            segments,
            waves,
            {
                "rope_positions": positions,
                "rope_cos_sin": inverse,
                "query_cos_sin": forward,
            },
        )
    assert not torch.equal(rotated[..., -64:], q[..., -64:])
    assert torch.equal(actual, expected)
    in_place = mode == "four-wave" or (
        mode == "persistent" and selected.selected_persistent_applies(tokens, heads)
    )
    assert torch.equal(query, rotated if in_place else q)
    if live is not None:
        assert torch.count_nonzero(actual[live:]).item() == 0


def test_selected_query_rope_is_selected_on_gfx950():
    _gfx950_selected()
    assert (
        _selected_name("dsv41_selected_attention_qo_rope", {})
        == "gluon_dsv41_selected_attention_qo_rope_gfx950"
    )


@pytest.mark.parametrize("fp8", [True, False])
def test_selected_query_rope_graph_replays_new_queries_and_positions(fp8):
    """GPU only: the served decode bucket (705 launched rows, 588 live) with
    the fused query RoPE captured once in a CUDA graph through
    dsv41.selected_attention_qo_rope (the backend's call); replays after new
    queries, positions and live rows are written in place give the eager
    separate-RoPE result bit for bit."""
    _assert_query_rope_graph_replays(fp8, ())


def _assert_query_rope_graph_replays(fp8, steps, e4m3=False):
    """GPU: the graph check above, with the FP8 mode's opt-in ``steps``
    (``early``, ``branch``) switched on for both the fused and the separate
    call; ``e4m3``: over the same rows as E4M3 cache rows."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    tokens = 705
    segments = _decode_inputs(tokens, device, 73)
    if e4m3:
        segments = _e4m3_segments(segments)
    lens_full = [seg[2].clone() for seg in segments]
    q, sink = _padded_query(tokens, 64, 64, device, 79)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, 588, device, 83)
    (swa, swa_slots, swa_lens, _), (glob, global_slots, global_lens, _) = segments

    def fused():
        return dsv41.selected_attention_qo_rope(
            q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink,
            512**-0.5, None, None, None, positions, forward, inverse,
        )  # fmt: skip

    def separate():
        return dsv41.selected_attention_rope(
            dsv41.rope_inplace(q.clone(), positions, forward, None), swa, swa_slots,
            swa_lens, glob, global_slots, global_lens, sink, 512**-0.5, None,
            positions, inverse,
        )  # fmt: skip

    def set_step(live, seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        q.copy_(torch.randn(q.shape, generator=generator).bfloat16())
        positions.copy_(_query_rope_positions(tokens, live, device, seed + 1))
        for (_, _, lens, _), full in zip(segments, lens_full):
            lens.copy_(full)
            lens[live:] = 0

    with selected.use_selected_waves(True), selected.use_selected_persistent(
        False
    ), selected.use_selected_fp8(fp8), selected.use_selected_fp8_early_loads(
        "early" in steps
    ), selected.use_selected_fp8_branch_dma(
        "branch" in steps
    ):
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


# The fused query RoPE together with the FP8 mode's opt-in steps: the five
# decode switches (TOKENSPEED_DSV41_SELECTED_WAVES, _SELECTED_FP8,
# _SELECTED_FP8_EARLY_LOADS, _SELECTED_FP8_BRANCH_DMA, and the model's
# TOKENSPEED_DSV41_FUSED_ATTN_ROPE, which hands the query to the launcher's
# query_cos_sin). The steps rotate the query between its loads and its
# quantization in both prologue orders, so the output must equal the FP8 mode
# with the same steps after the separate rope_inplace, and the FP8 mode
# without them, bit for bit.

_FP8_STEP_VARIANTS = [("early",), ("branch",), ("early", "branch")]


@pytest.mark.parametrize(
    "variant", _FP8_STEP_VARIANTS, ids=lambda v: "-".join(v)
)
@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "live", "dead_every"),
    [
        pytest.param(6, 64, True, None, None, id="6-64-global-split"),
        pytest.param(48, 64, False, None, None, id="48-64-swa"),
        pytest.param(192, 64, True, None, None, id="192-64-global"),
        pytest.param(6, 128, True, None, None, id="6-128-global"),
        pytest.param(522, 64, True, None, None, id="522-64-global"),
        pytest.param(361, 64, True, 222, None, id="361-64-global-live222"),
        pytest.param(668, 64, True, 460, None, id="668-64-global-live460"),
        pytest.param(705, 64, True, 588, None, id="705-64-global-live588"),
        pytest.param(768, 64, False, 498, None, id="768-64-swa-live498"),
        pytest.param(705, 64, True, None, 7, id="705-64-global-dead7"),
        pytest.param(705, 64, True, 0, None, id="705-64-global-live0"),
    ],
)
def test_selected_fp8_steps_query_rope_matches_separate_rope(
    tokens, heads, with_global, live, dead_every, variant
):
    """GPU only: the FP8 mode with its opt-in steps and query_cos_sin against
    rope_inplace(q) before the same launch without query_cos_sin, with and
    without the steps, output RoPE on: bit-identical (NaN-filled outputs),
    rows without keys zero, q unchanged by the fused call."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _decode_inputs(tokens, device, 61)
    if not with_global:
        segments = segments[:1]
    dead = torch.zeros(tokens, dtype=torch.bool)
    if live is not None:
        dead[live:] = True
    if dead_every is not None:
        dead[::dead_every] = True
    for _, slots, lens, _ in segments:
        slots[dead.to(device)] = -1
        lens[dead.to(device)] = 0
    q, sink = _padded_query(tokens, heads, heads, device, 67)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(tokens, live, device, 71)
    if dead_every is not None:
        positions[dead.to(device)] = -1
    (swa, swa_slots, swa_lens, _), *rest = segments
    glob, global_slots, global_lens = rest[0][:3] if rest else (None, None, None)

    def launch(query, steps, query_cos_sin):
        out = torch.full_like(query, float("nan"))
        selected.launch_gluon_dsv41_selected_attention_gfx950(
            query, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink,
            512**-0.5, out, 256, None, None, None,
            rope_positions=positions, rope_cos_sin=inverse,
            **({"query_cos_sin": query_cos_sin} if query_cos_sin is not None else {}),
            waves=True, persistent=False, fp8=True, **_fp8_variant_kwargs(steps),
        )  # fmt: skip
        return out

    rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
    if live != 0:
        # Every row a padding row (position -1, table row 0) rotates by the
        # identity; any other shape has rows the RoPE changes.
        assert not torch.equal(rotated[..., -64:], q[..., -64:])
    four = launch(rotated, variant, None)
    fp8_mode = launch(rotated, (), None)
    query = q.clone()
    five = launch(query, variant, forward)
    torch.cuda.synchronize()
    assert not bool(four.isnan().any())
    assert torch.equal(four, fp8_mode)
    assert torch.equal(five, four)
    assert torch.equal(query, q)
    assert torch.count_nonzero(five[dead.to(device)]).item() == 0


@pytest.mark.parametrize("variant", _FP8_STEP_VARIANTS, ids=lambda v: "-".join(v))
def test_selected_fp8_steps_query_rope_graph_replays_new_queries_and_positions(
    variant,
):
    """GPU only: the graph check of the fused query RoPE through
    dsv41.selected_attention_qo_rope with the FP8 mode's steps switched on as
    a server's environment does (use_selected_fp8_early_loads /
    use_selected_fp8_branch_dma are those switches' defaults)."""
    _assert_query_rope_graph_replays(True, variant)


# E4M3 cache rows (TOKENSPEED_DSV41_KV_E4M3=1's "swa_e4m3" / "global_e4m3"
# formats: 512 E4M3 codes a row at unit scale, no scale bytes). The FP8 mode
# DMAs them straight into its E4M3 MFMA tiles (selected_waves.py's
# _row_tiles_e4m3, FP8_E4M3_SLOTS): no conversion. Its only roundings left
# are the queries' and P's, so the FP8 emulation (_fp8_emulation, which
# rounds the cache values to E4M3: the identity on these rows) holds it to
# the same bound; the exact reference is the attention over the stored rows.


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
    ("rows", "heads", "with_global", "kwargs", "expected"),
    [
        # E4M3 rows: the FP8 mode reads them in place wherever the plan
        # allows, whatever the waves / FP8 switches say.
        (705, 64, True, {}, ("waves", {"FP8": 1, "FP8_E4M3_SLOTS": 2})),
        (705, 64, False, {}, ("waves", {"FP8": 1, "FP8_E4M3_SLOTS": 2})),
        (
            705,
            64,
            True,
            {"fp8_early_loads": True, "fp8_branch_dma": True},
            ("waves", {"FP8": 1, "FP8_EARLY_LOADS": True, "FP8_E4M3_SLOTS": 2}),
        ),
        (6, 64, True, {}, ("waves", {"FP8": 1, "FP8_E4M3_SLOTS": 2})),
        (24, 128, True, {}, ("waves", {"FP8": 1, "FP8_E4M3_SLOTS": 2})),
        # A shape the plan refuses, or a call asking for another kernel: the
        # portable gather (no gfx950 selected-attention launch).
        (705, 16, True, {}, None),
        (705, 64, True, {"waves": False}, None),
        (705, 64, True, {"fp8": False}, None),
    ],
)
def test_selected_e4m3_dispatch(monkeypatch, rows, heads, with_global, kwargs, expected):
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(monkeypatch, selected, selected_waves)
    portable = []
    monkeypatch.setattr(
        selected, "_e4m3_portable", lambda *a: portable.append(a) or a[9]
    )
    args, rope = _host_e4m3_args(rows, heads, with_global, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope, **kwargs)
    if expected is None:
        assert not launches and len(portable) == 1
        return
    assert not portable
    name, _, launch_kwargs, _ = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    # The ring's slot count is the tuning switch's (2 unless set).
    want = dict(expected[1], FP8_E4M3_SLOTS=selected._E4M3_SLOTS)
    assert {k: v for k, v in launch_kwargs.items() if k.startswith("FP8")} == want


def test_selected_e4m3_refuses_mixed_cache_formats():
    selected, _ = _gfx950_selected()
    args, rope = _host_e4m3_args(705, 64, True, True)
    args[4] = _host(torch.zeros((16, 64, 288), dtype=torch.uint8))
    with pytest.raises(ValueError, match="global cache must be uint8"):
        selected.launch_gluon_dsv41_selected_attention_gfx950(*args, **rope)


@pytest.mark.parametrize(
    ("rows", "with_global", "with_rope", "early"),
    [
        (705, True, True, False),
        (705, False, True, False),
        (705, True, False, False),
        (6, True, True, False),
        (705, True, True, True),
    ],
)
def test_selected_e4m3_compiles_at_two_waves_a_simd(
    monkeypatch, rows, with_global, with_rope, early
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
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args, **rope, fp8_early_loads=early
    )
    name, _, kwargs, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert kwargs["FP8_E4M3_SLOTS"] == selected._E4M3_SLOTS
    asm = compiled.asm["amdgcn"]
    assert _amdhsa(asm, ".amdhsa_next_free_vgpr") <= 256
    assert _amdhsa(asm, ".amdhsa_private_segment_fixed_size") == 0
    assert "scratch_" not in asm
    assert compiled.metadata.shared <= 160 * 1024
    assert "global_load_lds_dwordx4" in asm
    # The tile loop waits for all but the other slots' four copies a lane.
    assert f"s_waitcnt vmcnt({4 * (selected._E4M3_SLOTS - 2)})" in asm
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
    """GPU only: the FP8 mode over E4M3 rows against the FP8 emulation within
    its P-rounding bound elementwise (the rows need no rounding: the cache
    values are E4M3), and against the exact torch attention over the stored
    rows with r2-fp8-commit's tolerance: every row's cosine >= 0.99 and the
    relative Frobenius error <= 0.1 (Q and P are the two E4M3 roundings
    left). Rows without keys stay zero; the output RoPE equals rope_inplace
    on the plain output. With DSV41_FP8_ACCURACY_OUT set, each case appends
    its measured accuracy as a JSON line there (``"cache": "e4m3"``)."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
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
        emulated_relative = float(
            (out.double() - emulated).norm() / emulated.norm()
        )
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


@pytest.mark.parametrize(
    ("tokens", "with_global", "live"),
    [(6, True, None), (192, True, None), (705, True, 588), (705, False, 588)],
)
def test_selected_e4m3_against_the_fp8_mode_on_v41_rows(tokens, with_global, live):
    """GPU only: the same BF16 rows stored both ways -- the V4.1 rows (MXFP8
    SWA, FP4 global) read by the FP8 mode with its per-tile conversion, and
    E4M3 rows read in place -- against the exact attention over the BF16
    rows themselves. The E4M3 rows round each value once (E4M3, 2^-4
    relative) where the V4.1 rows round the global values to FP4 (2^-2) and
    the conversion rounds every value a second time, so with a global
    reader the E4M3 output is at least twice as close to the BF16 attention;
    on SWA-only layers the two agree to 0.1 % of their error. The outputs
    differ by that rounding. With
    DSV41_FP8_ACCURACY_OUT set, the case appends both errors as a JSON line."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    selected, _ = _gfx950_selected()
    device = torch.device("cuda:0")
    generator = torch.Generator(device="cpu").manual_seed(61)
    swa_rows = torch.randn((256, 512), generator=generator).bfloat16().to(device)
    global_rows = torch.randn((1024, 512), generator=generator).bfloat16().to(device)
    template = _decode_inputs(tokens, device, 17)
    segments_v41 = [
        (_arena_cache(swa_rows, "swa", 512),) + template[0][1:],
        (_arena_cache(global_rows, "global", 256),) + template[1][1:],
    ]
    if not with_global:
        segments_v41 = segments_v41[:1]
    _kill_rows(segments_v41, tokens, live, None, device)
    q, sink = _padded_query(tokens, 64, 64, device, 19)
    with selected.use_selected_fp8(True):
        out_v41 = _launch_e4m3(q, sink, segments_v41, waves=True)
    # E4M3 rows from the BF16 rows directly (not from the V4.1 rows).
    segments_e4m3 = []
    for (cache, slots, lens, fmt), rows in zip(segments_v41, (swa_rows, global_rows)):
        pages = cache.shape[0]
        e4m3 = torch.zeros((pages, 64, 512), dtype=torch.uint8, device=device)
        dsv41.cache_scatter(
            rows, e4m3, torch.arange(rows.shape[0], device=device), fmt + "_e4m3"
        )
        segments_e4m3.append((e4m3, slots, lens, fmt + "_e4m3"))
    out_e4m3 = _launch_e4m3(q, sink, segments_e4m3)
    # The exact attention over the BF16 rows (BF16 caches of a fake format:
    # the reference gathers rows by slot itself).
    parts, masks = [], []
    for (cache, slots, lens, _), rows in zip(segments_v41, (swa_rows, global_rows)):
        valid = (
            (torch.arange(slots.shape[1], device=device) < lens[:, None])
            & (slots >= 0)
            & (slots < cache.shape[0] * 64)
        )
        parts.append(rows.float()[slots.clamp(0, rows.shape[0] - 1)] * valid[..., None])
        masks.append(valid & (slots < rows.shape[0]))
    kv, valid = torch.cat(parts, 1).double(), torch.cat(masks, 1)
    logits = torch.bmm(q.double(), kv.transpose(1, 2)) * 512**-0.5
    logits.masked_fill_(~valid[:, None], -torch.inf)
    sinks = sink.double()[None, :, None].expand(tokens, -1, 1)
    exact = torch.bmm(torch.cat((logits, sinks), -1).softmax(-1)[..., :-1], kv)
    rows = exact.norm(dim=-1) > 0

    def errors(out):
        cosine = torch.nn.functional.cosine_similarity(out.double(), exact, dim=-1)
        return (
            float(cosine[rows].min()),
            float((out.double() - exact).norm() / exact.norm()),
        )

    cos_v41, rel_v41 = errors(out_v41)
    cos_e4m3, rel_e4m3 = errors(out_e4m3)
    between = float((out_e4m3.double() - out_v41.double()).norm() / exact.norm())
    import json
    import os

    record = os.environ.get("DSV41_FP8_ACCURACY_OUT")
    if record:
        with open(record, "a") as f:
            f.write(
                json.dumps(
                    {
                        "cache": "e4m3-vs-v41",
                        "case": f"{tokens}-{with_global}-{live}",
                        "v41_worst_row_cosine": cos_v41,
                        "v41_relative_error_vs_bf16_rows": rel_v41,
                        "e4m3_worst_row_cosine": cos_e4m3,
                        "e4m3_relative_error_vs_bf16_rows": rel_e4m3,
                        "relative_difference": between,
                    }
                )
                + "\n"
            )
    assert cos_e4m3 >= 0.99 and rel_e4m3 <= 0.1, (cos_e4m3, rel_e4m3)
    if with_global:
        # FP4 global values (2^-2) against E4M3 (2^-4): measured 2.3x closer.
        assert rel_e4m3 <= 0.5 * rel_v41, (rel_e4m3, rel_v41)
    else:
        # SWA-only: both end as unit-scale E4M3 codes (MXFP8 converted, or
        # rounded once); they differ only where the conversion rounds twice
        # or a value is below E4M3's normal range, a few in 10^4 (measured
        # 0.045013 against 0.045010).
        assert rel_e4m3 <= rel_v41 * 1.001, (rel_e4m3, rel_v41)


@pytest.mark.parametrize("with_global", [True, False])
def test_selected_e4m3_early_loads_are_bit_identical(with_global):
    """GPU only: the early loads change no output bit over E4M3 rows."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(705, device, 17))
    if not with_global:
        segments = segments[:1]
    _kill_rows(segments, 705, 588, None, device)
    q, sink = _padded_query(705, 64, 64, device, 19)
    rope = _rope_table(705, device)
    plain = _launch_e4m3(q, sink, segments, None, rope, fp8_early_loads=False)
    early = _launch_e4m3(q, sink, segments, None, rope, fp8_early_loads=True)
    torch.cuda.synchronize()
    assert torch.equal(plain, early)


@pytest.mark.parametrize("heads", [7, 48])
def test_selected_e4m3_portable_shapes_match_reference(heads):
    """GPU only: heads that are not whole 64-head blocks read E4M3 rows
    through the portable gather and dense attention (BF16 operands: the
    E4M3 rows are exact in BF16), against the exact reference."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(24, device, 17))
    q, sink = _padded_query(24, heads, heads, device, 19)
    out = _launch_e4m3(q, sink, segments)
    exact = _gather_softmax(q, sink, segments)
    torch.testing.assert_close(out.float(), exact.float(), rtol=0.02, atol=0.002)


def test_selected_e4m3_graph_replays_other_live_rows():
    """GPU only: a captured launch over E4M3 rows replayed after the live
    rows change on the device equals the eager launch bit for bit."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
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
    _launch_e4m3(q, sink, segments, out, fp8_early_loads=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch_e4m3(q, sink, segments, out, fp8_early_loads=True)
    for live in (588, 222, 516, 705, 6, 0):
        set_live(live)
        out.fill_(float("nan"))
        graph.replay()
        eager = _launch_e4m3(
            q, sink, segments, torch.empty_like(q), fp8_early_loads=True
        )
        torch.cuda.synchronize()
        assert torch.equal(out, eager), live


def test_selected_e4m3_no_recompile_across_rows():
    """GPU only: row counts (split or not) reuse one compiled kernel."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _, selected_waves = _gfx950_selected()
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


# The six decode switches: E4M3 cache rows (TOKENSPEED_DSV41_KV_E4M3=1) read in
# place by the FP8 mode with its opt-in steps (TOKENSPEED_DSV41_SELECTED_WAVES,
# _SELECTED_FP8, _SELECTED_FP8_EARLY_LOADS, _SELECTED_FP8_BRANCH_DMA; the
# branch DMAs do not apply to E4M3 rows) and the fused query RoPE
# (TOKENSPEED_DSV41_FUSED_ATTN_ROPE: the launcher's query_cos_sin). The
# prologue rotates the query between its loads and its quantization as on
# the V4.1 rows, so the output must equal the same launch after the separate
# rope_inplace bit for bit; shapes the FP8 mode does not take get the query
# rotated in place by that separate launch before the portable path.


@pytest.mark.parametrize(
    ("rows", "heads", "kwargs", "kernel"),
    [
        (705, 64, {}, True),
        (705, 64, {"fp8_early_loads": True, "fp8_branch_dma": True}, True),
        (6, 64, {}, True),
        (705, 48, {}, False),  # not whole 64-head blocks: portable
        (705, 64, {"waves": False}, False),
    ],
)
def test_selected_e4m3_query_rope_dispatch(monkeypatch, rows, heads, kwargs, kernel):
    """The launcher hands query_cos_sin to the FP8 mode over E4M3 rows (its
    Q_ROPE prologue, with the E4M3 ring), or rotates q in place with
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
        *args, **rope, query_cos_sin=table, **kwargs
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
    assert launch_kwargs["FP8"] == 1
    assert launch_kwargs["FP8_E4M3_SLOTS"] == selected._E4M3_SLOTS
    assert "FP8_BRANCH_DMA" not in launch_kwargs
    assert launch_kwargs.get("FP8_EARLY_LOADS", False) is bool(
        kwargs.get("fp8_early_loads", selected._fp8_early_loads_default)
    )


@pytest.mark.parametrize("early", [False, True])
def test_selected_e4m3_query_rope_compiles_at_two_waves_a_simd(monkeypatch, early):
    """Compiled for gfx950 without a device: the six-switch kernel (E4M3 rows,
    the query RoPE prologue, with and without the early loads) keeps the E4M3
    path's facts: at most 256 registers a wave, no spill or scratch, LDS
    within 160 KiB, no conversion of cache rows, scaled FP8 MFMAs only."""
    selected, selected_waves = _gfx950_selected()
    launches = _record_launches(
        monkeypatch, selected, selected_waves, compile_kernels=True
    )
    args, rope = _host_e4m3_args(705, 64, True, True)
    selected.launch_gluon_dsv41_selected_attention_gfx950(
        *args,
        **rope,
        query_cos_sin=rope["rope_cos_sin"],
        fp8_early_loads=early,
        fp8_branch_dma=True,
    )
    name, _, kwargs, compiled = launches[0]
    assert name == "gluon_dsv41_selected_attention_waves_gfx950"
    assert kwargs["Q_ROPE"] == 64 and kwargs["FP8_E4M3_SLOTS"] == selected._E4M3_SLOTS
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


_E4M3_STEP_VARIANTS = [(), ("early",), ("early", "branch")]


@pytest.mark.parametrize(
    "steps", _E4M3_STEP_VARIANTS, ids=lambda v: "-".join(v) or "plain"
)
@pytest.mark.parametrize(
    ("tokens", "heads", "with_global", "live", "dead_every"), _E4M3_SHAPES
)
def test_selected_e4m3_query_rope_matches_separate_rope(
    tokens, heads, with_global, live, dead_every, steps
):
    """GPU only: over E4M3 rows, the FP8 mode with the steps and
    query_cos_sin (``("early", "branch")`` is the six-switch decode) against
    rope_inplace(q) before the same launch without query_cos_sin, and that
    against the FP8 mode without the steps, output RoPE on: bit-identical
    (NaN-filled outputs), rows without keys zero, q unchanged by the fused
    call."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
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
    mode = {"waves": True, "persistent": False, "fp8": True}

    def launch(query, variant, **extra):
        out = torch.full_like(query, float("nan"))
        return _launch_e4m3(
            query, sink, segments, out, rope, **mode,
            **_fp8_variant_kwargs(variant), **extra,
        )  # fmt: skip

    rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
    if not bool(dead.all()):
        assert not torch.equal(rotated[..., -64:], q[..., -64:])
    separate = launch(rotated, steps)
    plain = launch(rotated, ())
    query = q.clone()
    fused = launch(query, steps, query_cos_sin=forward)
    torch.cuda.synchronize()
    assert not bool(separate.isnan().any())
    assert torch.equal(separate, plain)
    assert torch.equal(fused, separate)
    assert torch.equal(query, q)
    assert torch.count_nonzero(fused[dead]).item() == 0


@pytest.mark.parametrize(
    ("heads", "kwargs"), [(48, {}), (64, {"waves": False}), (64, {"fp8": False})]
)
def test_selected_e4m3_query_rope_portable_rotates_in_place(heads, kwargs):
    """GPU only: over E4M3 rows outside the FP8 mode's shapes, query_cos_sin
    rotates q in place (rope_inplace) before the portable gather and dense
    attention: the output equals that path on the rotated query bit for
    bit."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    _gfx950_selected()
    device = torch.device("cuda:0")
    segments = _e4m3_segments(_decode_inputs(24, device, 17))
    q, sink = _padded_query(24, heads, heads, device, 19)
    forward, inverse = _query_rope_tables(196608, device)
    positions = _query_rope_positions(24, None, device, 71)
    rope = {"rope_positions": positions, "rope_cos_sin": inverse}
    rotated = dsv41.rope_inplace(q.clone(), positions, forward, None)
    separate = _launch_e4m3(rotated, sink, segments, None, rope, **kwargs)
    query = q.clone()
    fused = _launch_e4m3(
        query, sink, segments, None, rope, query_cos_sin=forward, **kwargs
    )
    torch.cuda.synchronize()
    assert torch.equal(fused, separate)
    assert torch.equal(query, rotated)


def test_selected_e4m3_six_switches_graph_replays_new_queries_and_positions():
    """GPU only: the graph check of the fused query RoPE through
    dsv41.selected_attention_qo_rope (the backend's call) over E4M3 rows, with
    the four kernel switches' defaults on as a server's environment sets
    them: replays after new queries, positions and live rows equal the eager
    separate-RoPE call bit for bit."""
    _assert_query_rope_graph_replays(True, ("early", "branch"), e4m3=True)
