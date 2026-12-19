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

"""gluon_mhc_post_apply_pre_gfx950 against the served four-kernel seam, bit
for bit: the new streams, the layer input, its E4M3 codes and UE8M0 scales,
and the mixes the unchanged project and reduce kernels form from them."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.residual import try_mhc_post_apply_pre
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required for the mHC tests", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950 import mhc  # noqa: E402

DEVICE = "cuda"
HIDDEN = 5120
RMS_EPS = 1e-20
HC_EPS = 1e-6
SINKHORN_ITERS = 20
# DEP8 decode rows (6 x 64, 75, 84, 100), 592 and 768, block edges, and one
# token; 1,024 is the switch's limit.
ROWS = [1, 6, 63, 64, 65, 384, 450, 504, 592, 600, 768, 1024]
# Mix-pass rows a GPU (DEP8: 8,192-32,768 prompt tokens; 22,408 the served
# mean), the post kernel's streaming edge (2,048 / 2,049) and 1,025.
MIX_ROWS = [1025, 2048, 2049, 8192, 22408, 32768]


def _seam_args(tokens: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=DEVICE, dtype=dtype, generator=generator)

    def rand(*shape):
        return torch.rand(*shape, device=DEVICE, generator=generator)

    comb = rand(tokens, 4, 4)
    return {
        "hidden_states": randn(tokens, HIDDEN),
        "residual": randn(tokens, 4, HIDDEN),
        "post": rand(tokens, 4) * 2,
        "comb": comb / comb.sum(-1, keepdim=True),
        "pre": rand(tokens, 4),
        "norm_weight": randn(HIDDEN),
        "fn": randn(24, 4 * HIDDEN, dtype=torch.float32) * 0.01,
        "scale": torch.tensor([0.7, 1.1, 0.5], device=DEVICE),
        "base": randn(24, dtype=torch.float32) * 0.1,
    }


def _four_kernels(a: dict[str, torch.Tensor], quantize: bool) -> tuple:
    """The served seam: post, the mixes of the new streams, apply-pre."""
    streams = mhc.launch_gluon_mhc_post_gfx950(
        a["hidden_states"], a["residual"], a["post"].unsqueeze(-1), a["comb"]
    )
    mixes = mhc.launch_gluon_mhc_mixes_gfx950(
        streams, a["fn"], a["scale"], a["base"], RMS_EPS, HC_EPS, SINKHORN_ITERS
    )
    layer_input = mhc.launch_gluon_mhc_apply_pre_gfx950(
        streams, a["pre"], a["norm_weight"], RMS_EPS, quantize
    )
    if not quantize:
        layer_input = (layer_input,)
    return (streams, *layer_input, *mixes)


def _fused(
    a: dict[str, torch.Tensor], quantize: bool, halves=None, stream=None
) -> tuple:
    """The registered op (``halves`` and ``stream`` None: the module's
    default variant), or the launcher with the variant named."""
    if halves is None and stream is None:
        out = try_mhc_post_apply_pre(
            a["hidden_states"],
            a["residual"],
            a["post"],
            a["comb"],
            a["pre"],
            a["norm_weight"],
            RMS_EPS,
            quantize=quantize,
        )
    else:
        out = mhc.launch_gluon_mhc_post_apply_pre_gfx950(
            a["hidden_states"],
            a["residual"],
            a["post"],
            a["comb"],
            a["pre"],
            a["norm_weight"],
            RMS_EPS,
            quantize,
            halves=halves,
            stream=stream,
        )
    assert out is not None, "no kernel serves mhc_post_apply_pre on gfx950"
    mixes = mhc.launch_gluon_mhc_mixes_gfx950(
        out[0], a["fn"], a["scale"], a["base"], RMS_EPS, HC_EPS, SINKHORN_ITERS
    )
    return (*out, *mixes)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.uint8)


def _assert_bitwise(actual: tuple, expected: tuple) -> None:
    assert len(actual) == len(expected)
    for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
        assert a.shape == e.shape and a.dtype == e.dtype, index
        differ = (_bits(a) != _bits(e)).sum().item()
        assert differ == 0, f"output {index}: {differ} bytes differ"


VARIANTS = [None, True, False]
VARIANT_IDS = ["op", "halves", "one-pass"]


@pytest.mark.parametrize("halves", VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("quantize", [True, False], ids=["attention", "ffn"])
@pytest.mark.parametrize("tokens", ROWS)
def test_fused_post_apply_pre_matches_four_kernels_bitwise(tokens, quantize, halves):
    args = _seam_args(tokens, seed=1000 + tokens)
    expected = _four_kernels(args, quantize)
    _assert_bitwise(_fused(args, quantize, halves), expected)


# The registered op (streaming above 2,048 rows), and the launcher with the
# non-temporal accesses forced on and off; each the default halves form.
STREAMS = [(None, None), (None, True), (None, False)]
STREAM_IDS = ["op", "stream", "cached"]


@pytest.mark.parametrize("halves,stream", STREAMS, ids=STREAM_IDS)
@pytest.mark.parametrize("quantize", [True, False], ids=["attention", "ffn"])
@pytest.mark.parametrize("tokens", MIX_ROWS)
def test_fused_post_apply_pre_matches_four_kernels_bitwise_at_mix_rows(
    tokens, quantize, halves, stream
):
    # Above 2,048 rows the four-kernel post streams (flat grid, non-temporal
    # accesses); the mixes take their large-batch tiles and split counts.
    args = _seam_args(tokens, seed=2000 + tokens)
    expected = _four_kernels(args, quantize)
    _assert_bitwise(_fused(args, quantize, halves, stream), expected)


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "cached"])
@pytest.mark.parametrize("quantize", [True, False], ids=["attention", "ffn"])
@pytest.mark.parametrize("tokens", [1, 450, 1024])
def test_fused_post_apply_pre_stream_is_bitwise_at_decode_rows(
    tokens, quantize, stream
):
    args = _seam_args(tokens, seed=3000 + tokens)
    expected = _four_kernels(args, quantize)
    _assert_bitwise(_fused(args, quantize, True, stream), expected)


@pytest.mark.parametrize("halves", VARIANTS, ids=VARIANT_IDS)
@pytest.mark.parametrize("quantize", [True, False], ids=["attention", "ffn"])
def test_fused_post_apply_pre_bitwise_on_served_magnitudes(quantize, halves):
    # Streams of a deep layer (|x| up to ~1e3) and a small sublayer output,
    # where the collapse's roundings decide the layer input's last bits.
    args = _seam_args(450, seed=77)
    args["residual"].mul_(300.0)
    args["hidden_states"].mul_(0.05)
    _assert_bitwise(_fused(args, quantize, halves), _four_kernels(args, quantize))


def test_post_shapes_and_registered_op():
    """The op takes the model's [T, 4] post and the benchmark's [T, 4, 1]."""
    args = _seam_args(64, seed=3)
    expected = _fused(args, True)
    args["post"] = args["post"].unsqueeze(-1).contiguous()
    _assert_bitwise(_fused(args, True), expected)


def test_graph_replay_matches_eager_four_kernels():
    args = _seam_args(450, seed=11)
    for quantize in (True, False):
        _fused(args, quantize)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _fused(args, True)
    for seed in (12, 13, 14):
        fresh = _seam_args(450, seed=seed)
        for name, tensor in fresh.items():
            args[name].copy_(tensor)
        graph.replay()
        torch.cuda.synchronize()
        _assert_bitwise(captured, _four_kernels(args, True))


def test_no_recompile_across_decode_rows():
    args = _seam_args(1024, seed=5)

    def run(tokens: int, halves: bool) -> None:
        sliced = {
            name: (t[:tokens] if t.dim() > 1 and t.shape[0] == 1024 else t)
            for name, t in args.items()
        }
        for quantize in (True, False):
            mhc.launch_gluon_mhc_post_apply_pre_gfx950(
                sliced["hidden_states"],
                sliced["residual"],
                sliced["post"],
                sliced["comb"],
                sliced["pre"],
                sliced["norm_weight"],
                RMS_EPS,
                quantize,
                halves=halves,
            )

    for halves in (True, False):
        run(1, halves)
    with assert_no_triton_compile(mhc.gluon_mhc_post_apply_pre_gfx950):
        for tokens in (2, 6, 63, 384, 450, 504, 592, 600, 768, 1024):
            for halves in (True, False):
                run(tokens, halves)


def test_no_recompile_across_mix_rows():
    """One specialization a (quantize, stream) pair over the Mix rows."""
    args = _seam_args(32768, seed=6)

    def run(tokens: int) -> None:
        sliced = {
            name: (t[:tokens] if t.dim() > 1 and t.shape[0] == 32768 else t)
            for name, t in args.items()
        }
        for quantize in (True, False):
            mhc.launch_gluon_mhc_post_apply_pre_gfx950(
                sliced["hidden_states"],
                sliced["residual"],
                sliced["post"],
                sliced["comb"],
                sliced["pre"],
                sliced["norm_weight"],
                RMS_EPS,
                quantize,
            )

    run(2049)
    with assert_no_triton_compile(mhc.gluon_mhc_post_apply_pre_gfx950):
        for tokens in (4096, 8192, 16384, 22408, 32768):
            run(tokens)
