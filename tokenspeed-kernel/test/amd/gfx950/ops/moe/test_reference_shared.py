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

"""EXPERIMENT. V4.1 shared expert on the rectangular target decode path."""

import csv
import sys
from bisect import bisect_left
from importlib.resources import files
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.moe import amd_reference_decode as ref
from tokenspeed_kernel.thirdparty.triton import vllm_shared
from utils import assert_no_triton_compile, is_cdna4

_ROWS = (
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
    546,
    564,
    720,
    738,
    756,
    960,
    1024,
)
_EXPERIMENT = pytest.mark.skipif(
    not ref.SERIAL_SHARED.forced(), reason="requires shared expert EXPERIMENT"
)


def test_shared_region(monkeypatch):
    for table in (ref.REGIONS, ref.RECTANGULAR, ref.SERIAL_SHARED):
        monkeypatch.setenv(table.switch, "1")
    gate = torch.empty(4608, 5120, device="meta")
    down = torch.empty(5120, 2304, device="meta")

    def prepare(k):
        return ref.SerialShared.prepare(k, gate, down, None, None)

    for table in (ref.REGIONS, ref.RECTANGULAR, ref.SERIAL_SHARED):
        monkeypatch.delenv(table.switch)
        assert prepare(6) is None
        monkeypatch.setenv(table.switch, "0")
        assert prepare(6) is None
        monkeypatch.setenv(table.switch, "1")
    assert prepare(3) is None
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=128),
    )
    assert prepare(6) is None


def test_shared_scale():
    x = torch.arange(144, dtype=torch.uint8).reshape(2, 72)
    expanded = x.repeat_interleave(32, dim=0)
    compact = ref._compact_shared_scale(expanded)
    assert compact.is_contiguous() and compact.dtype == torch.float8_e8m0fnu
    assert torch.equal(compact.view(torch.uint8), x)
    expanded[-1, -1] += 1
    assert ref._compact_shared_scale(expanded) is None


@_EXPERIMENT
def test_shared_dispatch(monkeypatch):
    """Use the image table. Only the two unavailable runners and activation are stand-ins."""
    path = files("aiter").joinpath(
        "configs",
        "model_configs",
        "dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv",
    )
    with path.open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if (r["gfx"], r["cu_num"], r["w_scale_block"]) == ("gfx950", "256", "32x32")
        ]
    expected = {}
    for n, k in ((4608, 5120), (5120, 2304)):
        entries = {
            int(r["M"]): (r["kernelId"], r["kernelName"])
            for r in rows
            if (int(r["N"]), int(r["K"])) == (n, k)
        }
        sizes = sorted(entries)
        for m in range(1, 1025):
            expected[m, n] = entries[sizes[bisect_left(sizes, m)]]

    def check(x, w, xs, ws, out, family, name):
        m, k = x.shape
        n = len(w)
        assert (family, name) == expected[m, n]
        assert x.dtype == w.dtype == torch.float8_e4m3fn
        assert xs.dtype == ws.dtype == torch.float8_e8m0fnu
        assert xs.shape == (m, k // 32) and ws.shape == (n // 32, k // 32)
        assert all(t.is_contiguous() for t in (x, w, xs, ws, out))
        assert out.shape == (m, n) and out.dtype == torch.bfloat16
        return out.fill_(1 if n == 4608 else 2)

    def gemm(x, w, xs, ws, out, name, block):
        assert block == "32x32"
        return check(x, w, xs, ws, out, "mxfp8", name)

    def bmm(x, w, xs, ws, out, *, kernel_name, x_scale_transposed):
        assert x.shape[1] == out.shape[1] == xs.shape[1] == 1
        assert w.shape[0] == ws.shape[0] == 1 and not x_scale_transposed
        check(x[:, 0], w[0], xs[:, 0], ws[0], out[:, 0], "bmm", kernel_name)

    def activate(y):
        assert y.shape == (m, 4608) and y.eq(1).all()
        return codes.new_empty((m, 2304)), scales.new_empty((m, 72))

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=256),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.mxscale_preshuffle_kernels",
        SimpleNamespace(run_gemm_a8w8_mxfp8_gfx950=gemm),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.batched_gemm_a8w8",
        SimpleNamespace(run_bmm_a8w8_mxfp8=bmm),
    )
    monkeypatch.setattr(vllm_shared, "silu_and_mul_mxfp8", activate)
    codes = torch.empty(1025, 5120, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(1025, 160, dtype=torch.uint8)
    plan = ref.SerialShared.prepare(
        6,
        codes.new_empty((4608, 5120)),
        codes.new_empty((5120, 2304)),
        scales.new_zeros((4608, 160)),
        scales.new_zeros((5120, 72)),
    )
    assert plan is not None
    bad = scales.new_zeros((5120, 72))
    bad[-1, -1] = 1
    assert (
        ref.SerialShared.prepare(
            6, plan.gate_up[0], plan.down[0], scales.new_zeros((4608, 160)), bad
        )
        is None
    )
    for m in range(1, 1025):
        assert plan.configs[m] == (expected[m, 4608], expected[m, 5120])
    for m in (*_ROWS, 1, 3, 9, 16, 576, 577, 672, 673, 736, 737, 768, 769):
        result = plan(codes[:m], scales[:m])
        assert result.shape == (m, 5120) and result.eq(2).all()
    assert plan(codes, scales) is None
    assert plan(codes[:0], scales[:0]) is None
    assert plan(codes[:6], scales[:6, ::2]) is None
    assert plan(codes[:6], scales[:6].float()) is None
    assert plan(codes[:6], scales[:6].T.contiguous().T) is None


@pytest.mark.parametrize("m,bm,bn,warps", [(256, 1, 256, 1), (257, 16, 128, 4)])
def test_shared_activation_compile(m, bm, bn, warps):
    if not is_cdna4():
        pytest.skip("requires gfx950")
    kernel = vllm_shared._silu_and_mul_mxfp8_kernel

    def compile_for(rows):
        kernel.warmup(
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
            rows,
            2304,
            bm,
            bn,
            torch.finfo(torch.float32).tiny,
            grid=((rows + bm - 1) // bm, 2304 // bn),
            num_warps=warps,
        )

    compile_for(m)
    with assert_no_triton_compile(kernel):
        compile_for(1 if m == 256 else 1024)
        compile_for(47 if m == 256 else 498)


def _activation_reference(gate_up):
    gate, up = gate_up.float().chunk(2, dim=1)
    gate = gate.clamp_max(10)
    y = (gate / (1 + torch.exp(-gate)) * up.clamp(-10, 10)).bfloat16()
    groups = y.float().unflatten(1, (-1, 32))
    amax = groups.abs().amax(-1).clamp_min(torch.finfo(torch.float32).tiny)
    scales = (torch.ceil(torch.log2(amax / 448)) + 127).clamp(0, 254)
    q = groups * torch.exp2(127 - scales).unsqueeze(-1)
    return q.flatten(1).to(torch.float8_e4m3fn), scales.to(torch.uint8)


def _dequant(codes, scales):
    return codes.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, 1)


def _agree(actual, expected, limit):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and not actual[-2:].count_nonzero()
    a, b = actual.float().flatten(), expected.float().flatten()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
    error = (a - b).norm() / b.norm()
    assert cosine >= 0.99999 and error <= limit, (cosine, error)


@_EXPERIMENT
@pytest.mark.parametrize("rows", [256, 257])
def test_shared_device_activation(rows):
    """Exact clamp, tiny, tie, zero group and row-tail fixtures on both tiles."""
    assert is_cdna4()
    data = torch.tensor(
        [-12, -4, -1, 0, 1, 2, 10, 12], device="cuda", dtype=torch.bfloat16
    )
    gate = data.repeat(rows, 288)
    up = data.flip(0).repeat(rows, 288)
    up[:, :32] = 0
    up[:, 32:64] *= 2**-25
    gate[:, 64:96] = 10
    up[:, 64:96] = 0.125
    up[:, 64] = 0.875
    y = torch.cat((gate, up), dim=1)
    q, s = vllm_shared.silu_and_mul_mxfp8(y)
    eq, es = _activation_reference(y)
    assert torch.equal(s, es)
    assert torch.equal(q.view(torch.uint8), eq.view(torch.uint8))


@_EXPERIMENT
@pytest.mark.parametrize("rows", _ROWS)
@torch.no_grad()
def test_shared_device_chain(rows):
    """Compare both projections, the base kernels, the serial sum and replay."""
    from aiter.ops.shuffle import shuffle_weight
    from tokenspeed_kernel.ops import gemm
    from tokenspeed_kernel.ops.quantization import silu_and_mul_quantize_fp8_group32

    assert is_cdna4()
    gen = torch.Generator(device="cuda").manual_seed(2100 + rows)

    def operand(n, k, low, block):
        # Small integers keep the independent gate/up dot products exact in FP32.
        codes = torch.randint(
            -4, 5, (n, k), generator=gen, device="cuda", dtype=torch.float32
        )
        scales = torch.randint(
            low,
            low + 3,
            (n // block, k // 32),
            generator=gen,
            device="cuda",
            dtype=torch.uint8,
        )
        return codes.to(torch.float8_e4m3fn), scales.repeat_interleave(block, 0)

    def weight(n, k):
        w, s = operand(n, k, 121, 32)
        prepared = gemm.prepare_mxfp8_decode_weight(w, s)
        linear = SimpleNamespace(
            weight=w,
            weight_scale_inv=s,
            quant_method=SimpleNamespace(decode_weight=prepared),
        )
        packed, _ = ref.dense_weight(linear)
        expected = shuffle_weight(w, layout=(16, 16))
        assert torch.equal(packed.view(torch.uint8), expected.view(torch.uint8))
        return w, s, packed, prepared

    w1, s1, p1, d1 = weight(4608, 5120)
    w2, s2, p2, d2 = weight(5120, 2304)
    plan = ref.SerialShared.prepare(6, p1, p2, s1, s2)
    assert plan is not None
    for (packed, compact), original, scale in (
        (plan.gate_up, p1, s1),
        (plan.down, p2, s2),
    ):
        assert packed.data_ptr() == original.data_ptr()
        assert compact.is_contiguous()
        assert torch.equal(compact.view(torch.uint8), scale[::32])

    def base_mm(codes, scales, weight, ws, decode):
        return gemm.mm(
            codes,
            weight,
            A_scales=scales,
            B_scales=ws,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[1, 32],
            shuffled_B_scales=gemm.prepare_shuffled_mxfp8_weight_scales(weight, ws),
            decode_B=decode,
        )

    x, xs = operand(rows, 5120, 123, 1)
    x[-2:].view(torch.uint8).zero_()
    routed = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16, generator=gen)
    routed[-2:].zero_()

    def run():
        shared = plan(x, xs)
        assert shared is not None
        return shared, routed + shared

    def check(shared, total):
        up = plan.project(x, xs, plan.gate_up, plan.configs[rows][0])
        expected = (_dequant(x, xs) @ _dequant(w1, s1).T).bfloat16()
        _agree(up, expected, 0.001)
        q, s = vllm_shared.silu_and_mul_mxfp8(up)
        assert q.dtype == torch.float8_e4m3fn and q.shape == (rows, 2304)
        assert s.dtype == torch.uint8 and s.shape == (rows, 72)
        assert q.is_contiguous() and s.is_contiguous()
        activation = _dequant(*_activation_reference(expected))
        _agree(_dequant(q, s), activation, 0.005)
        down = _dequant(w2, s2)
        _agree(shared, (_dequant(q, s) @ down.T).bfloat16(), 0.001)
        target = (activation @ down.T).bfloat16()
        _agree(shared, target, 0.005)
        _agree(total, routed + target, 0.005)
        original = gemm.mm_mxfp8_swiglu_quantize_fp8(x, xs, w1, s1, 10.0, d1)
        if original is None:
            original = silu_and_mul_quantize_fp8_group32(
                base_mm(x, xs, w1, s1, d1), 10.0
            )
        _agree(shared, base_mm(*original, w2, s2, d2), 0.005)

    first = run()
    check(*first)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for change in (False, True):
        if change:
            new_x, new_s = operand(rows, 5120, 123, 1)
            x[:-2].copy_(new_x[:-2])
            xs.copy_(new_s)
            routed[:-2].neg_()
        graph.replay()
        eager = run() if change else first
        for out, wanted in zip(captured, eager, strict=True):
            assert torch.equal(out, wanted)
        if change:
            check(*captured)
