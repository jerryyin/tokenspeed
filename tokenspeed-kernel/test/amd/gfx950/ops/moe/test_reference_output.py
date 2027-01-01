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


"""EXPERIMENT. V4.1 wo_b after the quantizing grouped attention projection."""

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
    not ref.ATTENTION_OUTPUT.forced(), reason="requires attention output EXPERIMENT"
)
# DEP8 capture batches, six target rows per request. Also probe partial tiles
# and both sides of the deferred and BF16 routes that bound the experiment.
_BATCHES = (
    1,
    2,
    3,
    4,
    6,
    7,
    8,
    10,
    11,
    12,
    14,
    15,
    16,
    18,
    19,
    20,
    22,
    23,
    24,
    26,
    27,
    28,
    30,
    31,
    32,
    34,
    35,
    36,
    38,
    39,
    40,
    42,
    43,
    46,
    48,
    51,
    54,
    56,
    59,
    62,
    64,
    67,
    70,
    72,
    75,
    78,
    80,
    83,
    86,
    88,
    91,
    94,
    96,
    99,
    102,
    104,
    107,
    110,
    112,
    115,
    118,
    120,
    123,
    126,
    128,
    131,
    134,
    136,
    139,
    142,
    144,
    147,
    150,
    152,
    155,
    158,
    160,
)
_ROWS = sorted(
    {6 * bs for bs in _BATCHES}
    | {1, 64, 65, 97, 193, 256, 257, 545, 577, 737, 767, 769, 1024}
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
        n_local_heads=64,
        head_dim=512,
        n_local_groups=8,
        wo_b=linear,
        decode_wo_b=ref.dense_weight(linear),
    )


def test_output_region(monkeypatch):
    prepare = ref.AttentionOutput.prepare
    tables = ref.ATTENTION_OUTPUT, ref.REGIONS, ref.RECTANGULAR
    for table in tables:
        monkeypatch.setenv(table.switch, "1")
    for table in tables:
        monkeypatch.delenv(table.switch)
        assert prepare(6, None) is None
        monkeypatch.setenv(table.switch, "0")
        assert prepare(6, None) is None
        monkeypatch.setenv(table.switch, "1")
    assert prepare(3, None) is None
    weight = torch.empty(5120, 8192, dtype=torch.float8_e4m3fn)
    scale = torch.zeros(5120, 256, dtype=torch.uint8)
    attn = _attention(weight, scale, weight)
    assert prepare(6, attn) is None
    weight = weight.as_subclass(_DeviceWeight)
    attn.decode_wo_b = weight, None
    monkeypatch.setattr(ref, "platform_tag", lambda: "gfx950")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=128),
    )
    assert prepare(6, attn) is None
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=256),
    )
    for field, value in (
        ("n_local_heads", 32),
        ("head_dim", 256),
        ("n_local_groups", 4),
        ("decode_wo_b", (weight[:4096], None)),
        ("decode_wo_b", (weight.view(torch.uint8), None)),
        ("decode_wo_b", (weight.view(8192, 5120).T, None)),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(attn, field, value)
            assert prepare(6, attn) is None
    for invalid in (scale[::32], scale.float(), scale[:, :-1], scale.to("meta")):
        attn.wo_b.weight_scale_inv = invalid
        assert prepare(6, attn) is None
    attn.wo_b.weight_scale_inv = scale
    scale[-1, -1] = 1
    assert prepare(6, attn) is None
    scale.zero_()
    monkeypatch.setattr(ref, "platform_tag", lambda: "gfx942")
    assert prepare(6, attn) is None


@_EXPERIMENT
def test_output_dispatch(monkeypatch):
    """Check the whole ladder against the upstream blockers and tuning rows."""
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import (
        bmm_config_runs,
        parse_bmm_kernel_name,
    )
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        parse_kernel_name,
    )
    from aiter.ops.shuffle import shuffle_weight
    from amd_kernels.gemm.mxfp8_n5120_k8192.host import serves_after_wo_a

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
            == ("gfx950", "256", "32x32", "5120", "8192")
        }
    sizes = sorted(entries)
    raw = torch.randint(
        256,
        (5120, 8192),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(23),
    )
    weight = raw.view(torch.float8_e4m3fn).as_subclass(_DeviceWeight)
    compact = torch.arange(160 * 256, dtype=torch.uint8).view(160, 256)
    # Distinguish output blocks even though each contains 256 bytes.
    compact[:, 0] = torch.arange(160, dtype=torch.uint8)
    attn = _attention(weight, compact.repeat_interleave(32, 0), None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=256),
    )
    plan = ref.AttentionOutput.prepare(6, attn)
    assert plan is not None and plan.projection[0] is attn.decode_wo_b[0]
    assert torch.equal(
        plan.projection[0].view(torch.uint8),
        shuffle_weight(weight, layout=(16, 16)).view(torch.uint8),
    )
    assert torch.equal(plan.projection[1].view(torch.uint8), compact)
    codes = torch.empty(1025, 8192, dtype=torch.float8_e4m3fn)
    scales = torch.empty(1025, 256, dtype=torch.uint8)
    scale_args = dict(
        x_scale_k=32, w_scale_n=32, w_scale_k=32, x_scale_transposed=False
    )
    for m in range(1, 1025):
        deferred = ref.post_supported(
            codes[:m], scales[:m], attn.decode_wo_b, routed=False
        )
        assert deferred == (m <= 64)
        assert serves_after_wo_a(m) == (m >= 769)
        if deferred or serves_after_wo_a(m):
            assert m not in plan.configs
            continue
        expected = entries[sizes[bisect_left(sizes, m)]]
        assert plan.configs[m] == (expected,)
        family, name = expected
        if family == "bmm":
            cfg = parse_bmm_kernel_name(name)
            assert cfg and bmm_config_runs(1, 5120, 8192, scale_args, cfg)
        else:
            assert family == "mxfp8" and parse_kernel_name(name)

    def check(x, w, xs, ws, out, family, name):
        assert (family, name) == entries[sizes[bisect_left(sizes, rows)]]
        assert x.shape == (rows, 8192) and w.shape == (5120, 8192)
        assert xs.shape == (rows, 256) and ws.shape == (160, 256)
        assert x.data_ptr() == codes.data_ptr() and xs.data_ptr() == scales.data_ptr()
        assert w.data_ptr() == attn.decode_wo_b[0].data_ptr()
        assert xs.dtype == ws.dtype == torch.float8_e8m0fnu
        assert x.dtype == w.dtype == torch.float8_e4m3fn
        assert all(t.is_contiguous() for t in (x, w, xs, ws, out))
        assert out.shape == (rows, 5120) and out.dtype == torch.bfloat16
        out[-1, -1] = 1
        return out

    def dense(x, w, xs, ws, out, name, block):
        assert block == "32x32"
        return check(x, w, xs, ws, out, "mxfp8", name)

    def batched(x, w, xs, ws, out, *, kernel_name, x_scale_transposed):
        assert x.shape[1] == xs.shape[1] == out.shape[1] == 1
        assert w.shape[0] == ws.shape[0] == 1 and not x_scale_transposed
        check(x[:, 0], w[0], xs[:, 0], ws[0], out[:, 0], "bmm", kernel_name)

    plan = replace(plan, gemm=dense, bmm=batched)
    for rows in (*_ROWS, 0, 1025):
        result = plan(codes[:rows], scales[:rows])
        if 65 <= rows <= 768:
            assert result[-1, -1] == 1
        else:
            assert result is None
    x, s = codes[:564], scales[:564]
    for invalid in (x.view(torch.uint8), x[:, ::2], x.T.contiguous().T, x.to("meta")):
        assert plan(invalid, s) is None
    for invalid in (
        s.float(),
        s[:, ::2],
        s.T.contiguous().T,
        s.to("meta"),
        scales[:576],
    ):
        assert plan(x, invalid) is None


@pytest.fixture(scope="module")
def output_weights():
    from aiter.ops.shuffle import shuffle_weight
    from tokenspeed_kernel.ops import gemm

    assert is_cdna4()
    gen = torch.Generator(device="cuda").manual_seed(2201)

    def weight(n, k):
        w = torch.randint(
            -4, 5, (n, k), generator=gen, device="cuda", dtype=torch.float32
        )
        s = torch.randint(
            121,
            124,
            (n // 32, k // 32),
            generator=gen,
            device="cuda",
            dtype=torch.uint8,
        )
        return w.to(torch.float8_e4m3fn), s

    a, sa = weight(8192, 4096)
    b, sb = weight(5120, 8192)
    grouped = ref.grouped_weight(a, sa)
    ws = sb.repeat_interleave(32, 0)
    decode = gemm.prepare_mxfp8_decode_weight(b, ws)
    attn = _attention(b, ws, decode)
    plan = ref.AttentionOutput.prepare(6, attn)
    assert plan is not None
    assert torch.equal(
        plan.projection[0].view(torch.uint8),
        shuffle_weight(b, layout=(16, 16)).view(torch.uint8),
    )
    assert torch.equal(plan.projection[1].view(torch.uint8), sb)
    ref.warmup_output(grouped, attn.decode_wo_b)
    return a, sa, b, ws, decode, grouped, attn.decode_wo_b, plan


@_EXPERIMENT
@pytest.mark.parametrize("rows", _ROWS)
@torch.no_grad()
def test_output_device(rows, output_weights):
    """Check the grouped producer, wo_b arithmetic, displaced path and replay."""
    from amd_kernels import gemm as amd
    from amd_kernels.gemm.mxfp8_grouped_g8_n1024_k4096 import reference as group
    from amd_kernels.gemm.mxfp8_n5120_k8192 import reference as dense
    from tokenspeed_kernel.ops import gemm

    a, sa, b, ws, decode, grouped, down, plan = output_weights
    gen = torch.Generator(device="cuda").manual_seed(2300 + rows)
    x = torch.empty(rows, 32768, dtype=torch.float8_e4m3fn, device="cuda")
    xs = torch.empty(rows, 1024, dtype=torch.uint8, device="cuda")
    padding = min(rows - 1, 6)
    if rows <= 64:
        # Identity postmix exposes wo_b in each residual stream.
        residual = torch.zeros(rows, 4, 5120, dtype=torch.bfloat16, device="cuda")
        post = torch.ones(rows, 4, dtype=torch.float32, device="cuda")
        comb = torch.zeros(rows, 4, 4, dtype=torch.float32, device="cuda")

    def fill():
        x.copy_(
            torch.randint(
                -4, 5, x.shape, dtype=torch.float32, device="cuda", generator=gen
            )
        )
        xs.random_(121, 124, generator=gen)
        if padding:
            x[-padding:].zero_()

    def run():
        pair = ref.project_output(x, xs, grouped, down)
        if rows >= 769:
            assert isinstance(pair, torch.Tensor)
            return pair
        codes, scales = pair
        if rows <= 64:
            assert ref.post_supported(codes, scales, down, routed=False)
            assert plan(codes, scales) is None
            return ref.DecodePost(down, pair, None).finish(residual, post, comb)[:, 0]
        y = plan(codes, scales)
        assert y is not None and y.is_contiguous()
        return y

    def agree(got, expected, limit):
        assert got.shape == expected.shape and got.dtype == expected.dtype
        assert torch.isfinite(got).all()
        metrics = dense.compare(got, expected)
        assert metrics["cos"] >= dense.COS_MIN and metrics["rel_l2"] <= limit, metrics

    def check(result):
        assert result.shape == (rows, 5120) and result.dtype == torch.bfloat16
        if padding:
            assert not result[-padding:].count_nonzero()
        if rows >= 769:
            z = amd.mxfp8_grouped_gemm(x, xs, *grouped)
            agree(
                z,
                group.grouped_gemm_reference(x, xs, a, sa.view(8, 32, 128)),
                group.REL_L2_MAX,
            )
            expected = dense.mxfp8_linear_reference(z, b, ws)
            assert torch.equal(result, amd.mxfp8_linear(z, *down))
        else:
            codes, scales = amd.mxfp8_grouped_gemm_mxfp8(x, xs, *grouped)
            oracle = group.grouped_gemm_mxfp8_reference(x, xs, a, sa.view(8, 32, 128))
            agree(
                group.dequantize_mxfp8(codes, scales),
                group.dequantize_mxfp8(*oracle),
                group.QUANT_REL_L2_MAX,
            )
            expected = dense.mxfp8_linear_reference(codes, b, ws, scales)
            if rows > 64:
                displaced = gemm.mm(
                    codes,
                    b,
                    A_scales=scales,
                    B_scales=ws,
                    out_dtype=torch.bfloat16,
                    quant="mxfp8",
                    block_size=[1, 32],
                    shuffled_B_scales=gemm.prepare_shuffled_mxfp8_weight_scales(b, ws),
                    decode_B=decode,
                )
                agree(result, displaced, dense.REL_L2_MAX)
        agree(result, expected, dense.REL_L2_MAX)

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
