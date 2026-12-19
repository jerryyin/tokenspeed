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

"""TOKENSPEED_DSV41_MHC_POST_APPLY_PRE: a decode seam's post-mapping and its
consumer's input in one launch (CPU: the switch, the rows it acts on and the
join's dispatch; the kernel's bitwise proof is the gfx950 device test)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import tokenspeed.runtime.models.deepseek_v41 as v41

ROWS, HIDDEN = 3, 256


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, True), ("0", False), ("true", True), ("1", True)],
)
def test_switch_is_on_unless_0(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv(v41.MHC_POST_APPLY_PRE_ENV, raising=False)
    else:
        monkeypatch.setenv(v41.MHC_POST_APPLY_PRE_ENV, value)
    assert v41.MHC_POST_APPLY_PRE_ENV == "TOKENSPEED_DSV41_MHC_POST_APPLY_PRE"
    assert v41.mhc_post_apply_pre_enabled() is enabled
    assert v41.DeepseekV41DecoderLayer.mhc_post_apply_pre is False


@pytest.mark.parametrize(
    ("enabled", "decode", "is_cuda", "rows", "expected"),
    [
        (True, True, True, 450, True),
        (True, True, True, v41._MHC_POST_APPLY_PRE_MAX_ROWS, True),
        (True, True, True, v41._MHC_POST_APPLY_PRE_MAX_ROWS + 1, False),
        (True, False, True, 450, False),
        (True, False, True, 22408, False),
        (True, True, False, 450, False),
        (False, True, True, 450, False),
    ],
)
def test_fused_input_acts_on_device_decode_rows_up_to_the_limit(
    enabled, decode, is_cuda, rows, expected
):
    layer = SimpleNamespace(mhc_post_apply_pre=enabled)
    residual = SimpleNamespace(is_cuda=is_cuda, shape=(rows, 4, HIDDEN))
    assert bool(v41._fuses_mhc_input(layer, decode, residual)) is expected


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, True), ("0", False), ("true", True), ("1", True)],
)
def test_mix_switch_is_on_unless_0(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv(v41.MHC_POST_APPLY_PRE_MIX_ENV, raising=False)
    else:
        monkeypatch.setenv(v41.MHC_POST_APPLY_PRE_MIX_ENV, value)
    assert v41.MHC_POST_APPLY_PRE_MIX_ENV == "TOKENSPEED_DSV41_MHC_POST_APPLY_PRE_MIX"
    assert v41.mhc_post_apply_pre_mix_enabled() is enabled
    assert v41.DeepseekV41DecoderLayer.mhc_post_apply_pre_mix is False


@pytest.mark.parametrize(
    ("enabled", "mix", "decode", "rows", "is_cuda", "expected"),
    [
        # Non-decode (Mix, prefill) forwards at any rows with both switches.
        (True, True, False, 450, True, True),
        (True, True, False, 1025, True, True),
        (True, True, False, 22408, True, True),
        (True, True, False, 32768, True, True),
        # Decode keeps its own row limit.
        (True, True, True, v41._MHC_POST_APPLY_PRE_MAX_ROWS + 1, True, False),
        (True, True, True, 450, True, True),
        # Either switch off, or a host tensor: the unfused seam.
        (True, False, False, 22408, True, False),
        (False, True, False, 22408, True, False),
        (True, True, False, 22408, False, False),
    ],
)
def test_fused_input_acts_on_mix_rows_with_the_mix_switch(
    enabled, mix, decode, rows, is_cuda, expected
):
    layer = SimpleNamespace(mhc_post_apply_pre=enabled, mhc_post_apply_pre_mix=mix)
    residual = SimpleNamespace(is_cuda=is_cuda, shape=(rows, 4, HIDDEN))
    assert bool(v41._fuses_mhc_input(layer, decode, residual)) is expected


def test_fused_input_needs_no_layer_attribute():
    """A stand-in layer without the switch (a test running the sublayer
    methods on a SimpleNamespace) keeps the unfused path."""
    residual = SimpleNamespace(is_cuda=True, shape=(450, 4, HIDDEN))
    assert not v41._fuses_mhc_input(SimpleNamespace(), True, residual)


def _seam_inputs():
    generator = torch.Generator().manual_seed(5)
    residual = torch.randn(ROWS, 4, HIDDEN, generator=generator).bfloat16()
    x = torch.randn(ROWS, HIDDEN, generator=generator).bfloat16()
    pre = torch.rand(ROWS, 4, generator=generator)
    post = torch.rand(ROWS, 4, generator=generator) * 2
    comb = torch.rand(ROWS, 4, 4, generator=generator)
    return residual, x, pre, post, comb


def _join(residual, pre, pending, norm, **kwargs):
    return v41._v41_hc_post_pre(
        residual,
        pre,
        pending,
        hc_weights=(torch.zeros(24, 4 * HIDDEN), torch.ones(3), torch.zeros(24)),
        packed_weight=None,
        norm=norm,
        hc_norm_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=1,
        prefer_overlap=True,
        quantize_fp8=False,
        fp8_staging=None,
        **kwargs,
    )


@pytest.mark.parametrize("codes", [False, True])
def test_join_returns_the_fused_launch_outputs(monkeypatch, codes):
    residual, x, pre, post, comb = _seam_inputs()
    norm = v41.RMSNorm(HIDDEN, eps=1e-6)
    calls = []
    new_residual, layer_input = residual + 1, x + 1
    quantized = (torch.zeros(ROWS, HIDDEN), torch.zeros(ROWS, HIDDEN // 32))

    def fused(*args, **kwargs):
        calls.append((args, kwargs))
        return (new_residual, layer_input, *(quantized if kwargs["quantize"] else ()))

    monkeypatch.setattr(v41, "try_mhc_post_apply_pre", fused)
    out = _join(
        residual,
        pre,
        v41.V41HCPost(x, post, comb, None),
        norm,
        fused_input=True,
        input_codes=codes,
    )
    ((args, kwargs),) = calls
    # The pending output, the streams, the producer's post and comb, the
    # carried pre, and the consumer's norm weight and epsilon.
    assert args[0] is x and args[1] is residual and args[2] is post
    assert args[3] is comb and args[4] is pre and args[5] is norm.weight
    assert args[6] == norm.variance_epsilon and kwargs == {"quantize": codes}
    assert out[0] is new_residual and out[1] is layer_input and out[2] is None
    if codes:
        assert all(a is b for a, b in zip(out[3], quantized, strict=True))
    else:
        assert out[3] is None


def test_join_falls_back_to_the_unfused_post_when_no_kernel_serves(monkeypatch):
    residual, x, pre, post, comb = _seam_inputs()
    norm = v41.RMSNorm(HIDDEN, eps=1e-6)
    monkeypatch.setattr(v41, "try_mhc_post_apply_pre", lambda *a, **k: None)
    pending = v41.V41HCPost(x, post, comb, None)
    out = _join(residual, pre, pending, norm, fused_input=True, input_codes=True)
    assert out[1:] == (None, None, None)
    assert torch.equal(out[0], v41.v41_hc_post(x, residual, post, comb))


def test_switch_off_never_calls_the_fused_launch(monkeypatch):
    residual, x, pre, post, comb = _seam_inputs()
    norm = v41.RMSNorm(HIDDEN, eps=1e-6)

    def fused(*args, **kwargs):
        raise AssertionError("fused post/apply-pre called with the switch off")

    monkeypatch.setattr(v41, "try_mhc_post_apply_pre", fused)
    out = _join(residual, pre, v41.V41HCPost(x, post, comb, None), norm)
    assert out[1:] == (None, None, None)
    assert torch.equal(out[0], v41.v41_hc_post(x, residual, post, comb))


def test_earlier_joins_keep_precedence(monkeypatch):
    """A MegaMHC join (prefer_overlap off) serves before the fused input."""
    residual, x, pre, post, comb = _seam_inputs()
    norm = v41.RMSNorm(HIDDEN, eps=1e-6)

    def fused(*args, **kwargs):
        raise AssertionError("fused post/apply-pre called before MegaMHC")

    monkeypatch.setattr(v41, "try_mhc_post_apply_pre", fused)
    monkeypatch.setattr(
        v41,
        "try_mhc_shifted_post_pre_norm",
        lambda *a, **k: (residual + 2, x, pre, post, comb),
    )
    out = v41._v41_hc_post_pre(
        residual,
        pre,
        v41.V41HCPost(x, post, comb, None),
        hc_weights=(torch.zeros(24, 4 * HIDDEN), torch.ones(3), torch.zeros(24)),
        packed_weight=None,
        norm=norm,
        hc_norm_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=1,
        prefer_overlap=False,
        quantize_fp8=False,
        fp8_staging=None,
        fused_input=True,
    )
    assert torch.equal(out[0], residual + 2) and out[2] is not None
