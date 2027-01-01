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

"""EXPERIMENT. Main query expansion on rectangular V4.1 target decode."""

import csv
from bisect import bisect_left
from dataclasses import replace
from importlib.resources import files
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.moe import amd_reference_decode as ref
from utils import is_cdna4

_EXPERIMENT = pytest.mark.skipif(
    not ref.MAIN_QUERY.forced(), reason="requires main query EXPERIMENT"
)
_ROWS = (
    1,
    3,
    6,
    48,
    192,
    193,
    256,
    257,
    480,
    498,
    516,
    528,
    544,
    545,
    546,
    564,
    576,
    577,
    720,
    736,
    737,
    738,
    756,
    767,
    768,
    769,
    960,
    1024,
)


class _DeviceWeight(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _attention(weight, scale, decode):
    linear = SimpleNamespace(
        weight=weight,
        weight_scale_inv=scale,
        quant_method=SimpleNamespace(decode_weight=decode),
    )
    return SimpleNamespace(
        indexer=None,
        n_local_heads=64,
        head_dim=512,
        wq_b=linear,
        decode_q=ref.dense_weight(linear),
    )


def test_query_region(monkeypatch):
    tables = ref.MAIN_QUERY, ref.REGIONS, ref.RECTANGULAR
    for table in tables:
        monkeypatch.setenv(table.switch, "1")
    for table in tables:
        monkeypatch.delenv(table.switch)
        assert ref.MainQuery.prepare(6, None) is None
        monkeypatch.setenv(table.switch, "0")
        assert ref.MainQuery.prepare(6, None) is None
        monkeypatch.setenv(table.switch, "1")
    assert ref.MainQuery.prepare(3, None) is None
    weight = torch.empty(32768, 1280, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(32768, 40, dtype=torch.uint8)
    attn = _attention(weight, scale, weight)
    assert ref.MainQuery.prepare(6, attn) is None
    weight = weight.as_subclass(_DeviceWeight)
    attn.decode_q = weight, None
    monkeypatch.setattr(ref, "platform_tag", lambda: "gfx950")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=128),
    )
    assert ref.MainQuery.prepare(6, attn) is None
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=256),
    )
    for field, value in (
        ("indexer", object()),
        ("n_local_heads", 32),
        ("head_dim", 256),
        ("decode_q", (weight[:4096], None)),
        ("decode_q", (weight.view(torch.uint8), None)),
        ("decode_q", (weight.view(1280, 32768).T, None)),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(attn, field, value)
            assert ref.MainQuery.prepare(6, attn) is None
    for invalid in (scale[::32], scale.float(), scale[:, :-1]):
        attn.wq_b.weight_scale_inv = invalid
        assert ref.MainQuery.prepare(6, attn) is None
    attn.wq_b.weight_scale_inv = scale
    scale[-1, -1] = 1
    assert ref.MainQuery.prepare(6, attn) is None
    scale.zero_()
    monkeypatch.setattr(ref, "platform_tag", lambda: "gfx942")
    assert ref.MainQuery.prepare(6, attn) is None


@_EXPERIMENT
def test_query_dispatch(monkeypatch):
    """Use the pinned CSV and prequantized blocker, standing in for device work."""
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import parse_bmm_kernel_name
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import (
        fits_shape,
        parse_mxfp8_8wave_kernel_name,
    )
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        parse_kernel_name,
    )
    from aiter.ops.shuffle import shuffle_weight
    from amd_kernels import gemm

    path = files("aiter").joinpath(
        "configs",
        "model_configs",
        "dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv",
    )
    with path.open() as stream:
        entries = {
            int(r["M"]): (r["kernelId"], r["kernelName"])
            for r in csv.DictReader(stream)
            if (r["gfx"], r["cu_num"], r["w_scale_block"], r["N"], r["K"])
            == ("gfx950", "256", "32x32", "32768", "1280")
        }
    sizes = sorted(entries)
    raw = torch.randint(
        256,
        (32768, 1280),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(22),
    )
    weight = raw.view(torch.float8_e4m3fn).as_subclass(_DeviceWeight)
    compact = torch.arange(1024 * 40, dtype=torch.uint8).view(1024, 40)
    attn = _attention(weight, compact.repeat_interleave(32, 0), None)
    assert torch.equal(
        attn.decode_q[0].view(torch.uint8),
        shuffle_weight(weight, layout=(16, 16)).view(torch.uint8),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=256),
    )
    plan = ref.MainQuery.prepare(6, attn)
    assert plan is not None
    assert plan.projection[0] is attn.decode_q[0]
    assert torch.equal(plan.projection[1].view(torch.uint8), compact)
    codes = torch.empty(1025, 1280, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(1025, 40, dtype=torch.uint8)
    for m in range(1, 1025):
        blocked = gemm.mxfp8_gemm_blocker(codes[:m], scales[:m], *attn.decode_q)
        assert (blocked is None) == (m > 768)
        if m > 768:
            assert m not in plan.configs
            continue
        expected = entries[sizes[bisect_left(sizes, m)]]
        assert plan.configs[m] == (expected,)
        family, name = expected
        if family == "bmm":
            assert parse_bmm_kernel_name(name)
        elif name.startswith("flydsl_mxfp8_8w_"):
            assert fits_shape(m, 32768, 1280) and parse_mxfp8_8wave_kernel_name(name)
        else:
            assert parse_kernel_name(name)

    def check(x, w, xs, ws, out, family, name):
        assert (family, name) == entries[sizes[bisect_left(sizes, rows)]]
        assert x.shape == (rows, 1280) and w.shape == (32768, 1280)
        assert xs.shape == (rows, 40) and ws.shape == (1024, 40)
        assert xs.dtype == ws.dtype == torch.float8_e8m0fnu
        assert x.dtype == w.dtype == torch.float8_e4m3fn
        assert all(t.is_contiguous() for t in (x, w, xs, ws, out))
        assert out.shape == (rows, 32768) and out.dtype == torch.bfloat16
        out[0, :64] = 1
        return out

    def dense(x, w, xs, ws, out, name, block):
        assert block == "32x32"
        return check(x, w, xs, ws, out, "mxfp8", name)

    def batched(x, w, xs, ws, out, *, kernel_name, x_scale_transposed):
        assert x.shape[1] == xs.shape[1] == out.shape[1] == 1
        assert w.shape[0] == ws.shape[0] == 1 and not x_scale_transposed
        check(x[:, 0], w[0], xs[:, 0], ws[0], out[:, 0], "bmm", kernel_name)

    plan = replace(plan, gemm=dense, bmm=batched)
    monkeypatch.setattr(gemm, "mxfp8_gemm", lambda *args: "original")
    for rows in (*_ROWS, 0, 1025):
        args = codes[:rows], scales[:rows], attn.decode_q
        old = ref.project_query(*args, fallback=None)
        result = ref.project_query(*args, fallback=plan)
        if 1 <= rows <= 768:
            assert old is None and result[0, :64].eq(1).all()
        else:
            assert result == old == ("original" if 769 <= rows <= 1024 else None)
    for x, s in (
        (codes[:6].view(torch.uint8), scales[:6]),
        (codes[:6], scales[:6].float()),
        (codes[:6, ::2], scales[:6]),
        (codes[:6], scales[:6, ::2]),
        (codes[:6].T.contiguous().T, scales[:6]),
        (codes[:6], scales[:6].T.contiguous().T),
    ):
        assert plan(x, s) is None


def _dequant(codes, exponents):
    return codes.float() * torch.exp2(exponents.float() - 127).repeat_interleave(32, 1)


def _agree(result, expected):
    # amd-kernels mxfp8_n32768_k1280/reference.py dense BF16 tolerances.
    assert result.shape == expected.shape and result.dtype == expected.dtype
    assert torch.isfinite(result).all()
    a, b = result.float().flatten(), expected.float().flatten()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
    error = (a - b).norm() / b.norm()
    assert cosine >= 0.99999 and error <= 0.001, (cosine, error)


@_EXPERIMENT
@pytest.mark.parametrize("rows", _ROWS)
@torch.no_grad()
def test_query_device(rows):
    """Actual dual norm through unrotated heads, including changed-input replay."""
    from aiter.ops.shuffle import shuffle_weight
    from tokenspeed_kernel.ops import gemm

    assert is_cdna4()
    gen = torch.Generator(device="cuda").manual_seed(2200 + rows)
    w = torch.randint(
        -4, 5, (32768, 1280), device="cuda", dtype=torch.float32, generator=gen
    ).to(torch.float8_e4m3fn)
    compact = torch.randint(
        121, 124, (1024, 40), device="cuda", dtype=torch.uint8, generator=gen
    )
    ws = compact.repeat_interleave(32, 0)
    decode = gemm.prepare_mxfp8_decode_weight(w, ws)
    attn = _attention(w, ws, decode)
    plan = ref.MainQuery.prepare(6, attn)
    assert plan is not None
    assert torch.equal(
        plan.projection[0].view(torch.uint8),
        shuffle_weight(w, layout=(16, 16)).view(torch.uint8),
    )
    assert torch.equal(plan.projection[1].view(torch.uint8), compact)
    qkv = torch.empty(rows, 1792, device="cuda", dtype=torch.bfloat16)

    def fill():
        qkv.normal_(generator=gen)
        if rows > 1:
            qkv[-1].zero_()

    def norm(width):
        return SimpleNamespace(weight=qkv.new_ones(width), variance_epsilon=1e-6)

    q_norm, kv_norm = norm(1280), norm(512)

    def produce():
        q, kv = qkv.split((1280, 512), dim=-1)
        codes, scale, _ = ref.dual_norm(q, kv, q_norm, kv_norm)
        return codes, scale

    def run():
        result = ref.project_query(*produce(), attn.decode_q, fallback=plan)
        assert result is not None and result.is_contiguous()
        return result.view(rows, 64, 512)

    def check(result):
        codes, scale = produce()
        assert scale.shape == (rows, 40)
        assert scale.untyped_storage().nbytes() >= (rows + 31) // 32 * 32 * 40
        expected = (_dequant(codes, scale) @ _dequant(w, ws).T).bfloat16()
        _agree(result, expected.view(rows, 64, 512))
        if rows > 1:
            assert not result[-1].count_nonzero()
        original = ref.project(codes, attn.decode_q, scale)
        if rows <= 768:
            assert original is None
            original = gemm.mm(
                codes,
                w,
                A_scales=scale,
                B_scales=ws,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[1, 32],
                shuffled_B_scales=gemm.prepare_shuffled_mxfp8_weight_scales(w, ws),
                decode_B=decode,
            )
        else:
            assert original is not None
            assert torch.equal(result.flatten(1), original)
        _agree(result, original.view(rows, 64, 512))

    fill()
    first = run()
    check(first)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    assert torch.equal(captured, first)
    fill()
    graph.replay()
    assert not torch.equal(captured, first)
    assert torch.equal(captured, run())
    check(captured)
