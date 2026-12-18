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

"""DeepSeek V4.1's FP8 wo_a on gfx950 (``TOKENSPEED_DSV41_WO_A_FP8``, on by
default; ``=0`` keeps the BF16 wo_a), without a device: where the model
quantizes wo_a's input, which kernels it plans, and how wo_b reads wo_a's
quantized output.

The grouped kernel itself and its registry selection are tested in
``tokenspeed-kernel/test/amd/gfx950/ops/gemm/test_gluon_grouped_mxfp8_gfx950.py``;
here its calls are stand-ins that compute the same values in torch, so the
layer runs on the CPU.
"""

from test.runtime.test_deepseek_v41_engram import _mapping
from test.runtime.test_deepseek_v41_model import _config, _initialize, _quant

import pytest
import torch
from tokenspeed_kernel.numerics.torch.quantization import dequantize_fp8_groups

from tokenspeed.runtime.models import deepseek_v41 as v41_model
from tokenspeed.runtime.models.deepseek_v41 import (
    DeepseekV41Attention,
    _ReferenceFp8LinearMethod,
    v41_mxfp8_config,
    v41_quantize_fp8,
)

GROUPS, RANK, HEADS, HEAD_DIM = 8, 128, 64, 512
INPUT = HEADS * HEAD_DIM // GROUPS  # wo_a's 4,096 input channels a group


def _attention(monkeypatch):
    """A 64-head, 8-group V4.1 attention whose wo_a keeps FP8 codes, as on
    gfx950 with the switch on (the kernel's availability stood in)."""
    monkeypatch.setattr(v41_model, "has_grouped_fp8_projection", lambda *args: True)
    torch.manual_seed(4101)
    config = _config()
    config.num_attention_heads = HEADS
    config.head_dim = HEAD_DIM
    config.qk_rope_head_dim = 64
    config.q_lora_rank = 128
    config.o_groups = GROUPS
    config.o_lora_rank = RANK
    attn = DeepseekV41Attention(
        config,
        _mapping(0, 1, 1),
        1,
        config.num_hidden_layers,
        v41_mxfp8_config(_quant()),
        "layers.1.attn",
        aux_stream=None,
    )
    _initialize(attn)
    assert attn.wo_a_fp8 and attn.wo_a.weight.dtype == torch.float8_e4m3fn
    assert attn.wo_a_scale_inv.shape == (GROUPS * RANK, INPUT // 32)
    attn.wo_a_scale_inv.copy_(
        torch.randint(118, 124, attn.wo_a_scale_inv.shape, dtype=torch.uint8)
    )
    return attn


def _grouped_reference(x, x_scales, weight, weight_scales):
    """BF16 [tokens, groups, N]: the dequantized grouped product."""
    groups, n, k = weight.shape
    w = dequantize_fp8_groups(weight.reshape(groups * n, k), weight_scales, 32).view(
        groups, n, k
    )
    return torch.einsum(
        "tgk,gnk->tgn", dequantize_fp8_groups(x, x_scales, 32), w
    ).bfloat16()


class _Recorder:
    def __init__(self):
        self.calls = []


def _prepare(attn, monkeypatch, planned):
    """prepare_output_projections with the gfx950 registry stood in: the
    canonical bytes prepared, every plan recorded, no fp8_projection kernel."""
    monkeypatch.setattr(
        v41_model,
        "prepare_grouped_fp8_projection",
        lambda weight, scales, groups: scales.clone(),
    )
    monkeypatch.setattr(
        v41_model,
        "plan_fp8_projection",
        lambda **kwargs: planned.append(kwargs) or kwargs["mode"],
    )
    monkeypatch.setattr(v41_model, "prepare_fp8_projection", lambda *a, **k: None)
    attn.prepare_output_projections()


def test_wo_b_reads_wo_a_codes_through_its_own_method(monkeypatch):
    attn = _attention(monkeypatch)
    planned = []
    _prepare(attn, monkeypatch, planned)
    assert attn.wo_a_scales.dtype == torch.uint8
    assert torch.equal(attn.wo_a_scales, attn.wo_a_scale_inv)
    assert attn.wo_b_fp8 is False and attn.wo_b_reads_wo_a_codes
    assert isinstance(attn.wo_b.quant_method, _ReferenceFp8LinearMethod)
    assert [(p["mode"], p["scale_dtype"]) for p in planned] == [
        ("grouped_fp8_projection", torch.uint8),
        ("grouped_fp8_projection_fp8", torch.uint8),
    ]
    assert attn._wo_a_grouped_fp8_plan == "grouped_fp8_projection_fp8"
    # A refresh keeps the decision and the plans; the bytes are copied in place.
    scales = attn.wo_a_scales
    attn.prepare_output_projections()
    assert attn.wo_a_scales is scales and attn.wo_b_reads_wo_a_codes


def test_bf16_wo_b_keeps_bf16_projection(monkeypatch):
    attn = _attention(monkeypatch)
    attn.wo_b.weight.data = attn.wo_b.weight.data.to(torch.bfloat16)
    planned = []
    _prepare(attn, monkeypatch, planned)
    assert attn.wo_b_fp8 is False and not attn.wo_b_reads_wo_a_codes
    assert [p["mode"] for p in planned] == ["grouped_fp8_projection"]


@pytest.mark.parametrize("tokens", [1, 6, 37])
@torch.inference_mode()
def test_rotated_cdna_rows_are_quantized_once_and_feed_wo_b(monkeypatch, tokens):
    """With CDNA attention's output already rotated back, wo_a's input is
    quantized without another inverse RoPE, in canonical token-group rows;
    wo_a's quantizing projection then hands wo_b codes and bytes."""
    attn = _attention(monkeypatch)
    _prepare(attn, monkeypatch, [])
    monkeypatch.setattr(attn, "_out_rope_cache", lambda out: object())

    def no_rotation(*args, **kwargs):
        raise AssertionError("CDNA rows are rotated back by the attention")

    monkeypatch.setattr(attn.rotary_emb, "inverse_quantize_grouped", no_rotation)
    quantized = []

    def quantize_fp8(x, **kwargs):
        assert kwargs["granularity"] == "token_group"
        assert kwargs["group_size"] == 32 and kwargs["scale_encoding"] == "ue8m0"
        quantized.append(x)
        return v41_quantize_fp8(x)

    monkeypatch.setattr(v41_model, "quantize_fp8", quantize_fp8)
    projected = []

    def project(codes, scales, weight, weight_scales, *, plan):
        projected.append((codes, scales, weight, weight_scales, plan))
        return v41_quantize_fp8(
            _grouped_reference(codes, scales, weight, weight_scales).flatten(1)
        )

    monkeypatch.setattr(v41_model, "grouped_fp8_projection_quantize_fp8", project)
    fed = []

    def wo_b(codes, *, scale, out):
        fed.append((codes, scale, out))
        return torch.zeros(codes.shape[0], 7), None

    monkeypatch.setattr(attn.wo_b, "forward", wo_b)
    out = torch.randn(tokens, HEADS, HEAD_DIM).bfloat16()
    positions = torch.arange(tokens)
    result = attn._project_output(out, positions, reduce_output=True)

    assert result.shape == (tokens, 7)
    ((x,),) = [quantized]
    assert x.shape == (tokens, HEADS * HEAD_DIM) and torch.equal(x, out.flatten(1))
    ((codes, scales, weight, weight_scales, plan),) = projected
    expected_codes, expected_scales = v41_quantize_fp8(out.flatten(1))
    assert codes.shape == (tokens, GROUPS, INPUT)
    assert scales.shape == (tokens, GROUPS, INPUT // 32)
    assert scales.dtype == torch.uint8
    assert torch.equal(
        codes.view(torch.uint8).flatten(1), expected_codes.view(torch.uint8)
    )
    assert torch.equal(scales.flatten(1), expected_scales)
    assert weight.shape == (GROUPS, RANK, INPUT) and weight_scales is attn.wo_a_scales
    assert plan == "grouped_fp8_projection_fp8"
    ((b_codes, b_scales, target),) = fed
    assert b_codes.shape == (tokens, GROUPS * RANK)
    assert b_codes.dtype == torch.float8_e4m3fn
    assert b_scales.shape == (tokens, GROUPS * RANK // 32)
    assert b_scales.dtype == torch.uint8 and target is None


@torch.inference_mode()
def test_rows_without_rotated_output_keep_the_inverse_rope_quantizer(monkeypatch):
    """Off CDNA (or on CPU) the attention output still carries RoPE: the
    fused inverse-RoPE quantizer runs as before."""
    attn = _attention(monkeypatch)
    _prepare(attn, monkeypatch, [])
    calls = []

    def inverse_quantize(out, positions, groups):
        calls.append(groups)
        codes, scales = v41_quantize_fp8(out.flatten(1))
        rows = out.shape[0]
        return codes.view(rows, groups, -1), scales.view(rows, groups, -1)

    monkeypatch.setattr(attn.rotary_emb, "inverse_quantize_grouped", inverse_quantize)
    monkeypatch.setattr(
        v41_model,
        "grouped_fp8_projection_quantize_fp8",
        lambda codes, scales, weight, weight_scales, *, plan: v41_quantize_fp8(
            _grouped_reference(codes, scales, weight, weight_scales).flatten(1)
        ),
    )
    monkeypatch.setattr(
        attn.wo_b, "forward", lambda codes, *, scale, out: (codes.float()[:, :3], None)
    )
    out = torch.randn(3, HEADS, HEAD_DIM).bfloat16()
    assert attn._project_output(out, torch.arange(3), True).shape == (3, 3)
    assert calls == [GROUPS]


@torch.inference_mode()
def test_attention_group32_output_feeds_wo_a_without_a_quantize(monkeypatch):
    """With the attention's group-32 output (``_wo_a_input_destination``,
    written in its epilogue) wo_a reads those codes and bytes as they are:
    no quantize and no inverse RoPE run before it."""
    attn = _attention(monkeypatch)
    _prepare(attn, monkeypatch, [])

    def no_quantize(*args, **kwargs):
        raise AssertionError("the attention wrote wo_a's input already")

    monkeypatch.setattr(v41_model, "quantize_fp8", no_quantize)
    monkeypatch.setattr(attn.rotary_emb, "inverse_quantize_grouped", no_quantize)
    projected = []

    def project(codes, scales, weight, weight_scales, *, plan):
        projected.append((codes, scales, weight_scales, plan))
        return v41_quantize_fp8(
            _grouped_reference(codes, scales, weight, weight_scales).flatten(1)
        )

    monkeypatch.setattr(v41_model, "grouped_fp8_projection_quantize_fp8", project)
    monkeypatch.setattr(
        attn.wo_b, "forward", lambda codes, *, scale, out: (codes.float()[:, :5], None)
    )
    tokens = 9
    codes, scales = v41_quantize_fp8(torch.randn(tokens, HEADS * HEAD_DIM).bfloat16())
    result = attn._project_output((codes, scales), torch.arange(tokens), True)
    assert result.shape == (tokens, 5)
    ((a_codes, a_scales, weight_scales, plan),) = projected
    assert a_codes.shape == (tokens, GROUPS, INPUT)
    assert a_codes.data_ptr() == codes.data_ptr()
    assert a_scales.shape == (tokens, GROUPS, INPUT // 32)
    assert a_scales.data_ptr() == scales.data_ptr()
    assert weight_scales is attn.wo_a_scales and plan == "grouped_fp8_projection_fp8"


def test_wo_a_input_destination_only_where_the_attention_rotates(monkeypatch):
    """The FP8 wo_a's group-32 destination: E4M3 [T, heads x 512] and UE8M0
    [T, heads x 16] where the CDNA attention rotates its output back and its
    heads are the layer's own; none for padded heads or without the FP8
    wo_a or the rotated output."""
    attn = _attention(monkeypatch)
    q = torch.zeros(5, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    assert attn._wo_a_input_destination(q) is None  # CPU: no rotated output
    monkeypatch.setattr(attn, "_out_rope_cache", lambda out: object())
    codes, scales = attn._wo_a_input_destination(q)
    assert codes.shape == (5, HEADS * HEAD_DIM) and codes.dtype == torch.float8_e4m3fn
    assert scales.shape == (5, HEADS * HEAD_DIM // 32) and scales.dtype == torch.uint8
    padded = torch.zeros(5, 2 * HEADS, HEAD_DIM, dtype=torch.bfloat16)
    assert attn._wo_a_input_destination(padded) is None
    attn.wo_a_fp8 = False
    assert attn._wo_a_input_destination(q) is None
