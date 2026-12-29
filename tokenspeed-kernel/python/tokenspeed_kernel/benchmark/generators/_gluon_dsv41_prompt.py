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

"""EXPERIMENT: a checkpoint projection and its first real prompt readers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from tokenspeed_kernel.benchmark.generators import _gluon_dsv41_chain as chain
from tokenspeed_kernel.benchmark.generators import dsv41, gemm, residual
from tokenspeed_kernel.benchmark.graph import PreparedInvocation
from tokenspeed_kernel.benchmark.harness import (
    PreparedBenchmark,
    PreparedValidation,
    ValidationInvocation,
)
from tokenspeed_kernel.benchmark.validation import OutputValidationSpec
from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
    dsv41_key_norm_rope,
    torch_dsv41_dense_attention,
)
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from tokenspeed_kernel.numerics.torch.quantization import (
    dequantize_fp8_groups,
    quantize_fp8_ue8m0_groups,
)
from tokenspeed_kernel.ops.attention import dsv41 as attention
from tokenspeed_kernel.ops.attention.dsv41.triton import _swa_rope_insert
from tokenspeed_kernel.ops.quantization import rmsnorm_quantize_fp8_group32
from tokenspeed_kernel.ops.quantization.triton import _rmsnorm_fp8_group32_ue8m0
from tokenspeed_kernel.registry import KernelSpec
from tokenspeed_kernel_amd.ops.gfx950 import mhc
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_fp8 import (
    gluon_dsv41_dense_prefill_fp8_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import dep8_regions, mm


def _weights(root, attn, site):
    parts = ("wq_a", "wkv") if site == "wq_a_wkv" else (site,)
    names = [f"attn.{part}.{field}" for part in parts for field in ("weight", "scale")]
    extra = {
        "wq_b": ("attn.attn_sink",),
        "wq_a_wkv": ("attn.q_norm.weight", "attn.kv_norm.weight"),
        "wo_b": ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight"),
    }
    weights = chain._checkpoint(root, attn.layer_id, names + list(extra[site]))
    linear = getattr(attn, site)
    device = linear.weight.device

    def merge(field):
        # Concatenate as bytes (float8 cat has limited backend coverage).
        tensors = [weights[f"attn.{part}.{field}"] for part in parts]
        return (
            torch.cat([t.view(torch.uint8) for t in tensors])
            .view(tensors[0].dtype)
            .to(device)
        )

    b, bs = merge("weight"), merge("scale")
    linear.weight.copy_(b)
    scale = linear.weight_scale_inv
    scale.weight_loader(scale, bs)
    linear.quant_method.process_weights_after_loading(linear)
    return b, bs.view(torch.uint8), {k: weights[k].to(device) for k in extra[site]}


def _close(tol):
    return OutputValidationSpec("close", {k: tol[k] for k in ("atol", "rtol")})


def _query_reader(shape, layout, attn, weights, seed):
    idx, pos = layout["indices"], layout["positions"]
    kv = dsv41._randn(
        (layout["workspace_rows"], 1, attn.head_dim), generator=dsv41._generator(seed)
    ).to(torch.float8_e4m3fn)
    sink = weights["attn.attn_sink"].float()
    table = attn.rotary_emb.cos_sin_cache
    inverse = attn.rotary_emb.inverse_cos_sin_cache
    lens = torch.full_like(pos, idx.shape[1], dtype=torch.int32)

    def read(q):
        result = attention.selected_prefill_attention_rope_mxfp8(
            q.view(len(pos), shape.local_heads, -1),
            sink,
            shape.softmax_scale,
            kv,
            idx,
            pos,
            table,
            inverse,
        )
        if result is None:
            raise AssertionError("missing group-32 prefill reader")
        return q, *result

    def check(q, codes, scales):
        query = q.view_as(codes).clone()
        attention.rope_inplace(query, pos, table, None)
        expected, _ = torch_dsv41_dense_attention(
            query, kv.bfloat16(), idx, lens, sink, shape.softmax_scale
        )
        attention.rope_inplace(expected, pos, inverse, None)
        actual = dequantize_fp8_groups(codes.flatten(1), scales, 32).view_as(codes)
        return (actual,), (expected,)

    spec = OutputValidationSpec(
        "dsv41_fp8_attention", dsv41.VALIDATION_TOLERANCES["selected_attention_fp8"]
    )
    return read, check, ("query", "attention codes", "attention scales"), (spec,)


def _latent_readers(layout, attn, weights, stride):
    pos = layout["positions"]
    rows = len(pos)
    page = dsv41._PAGE_ROWS
    pages = 1 + (rows + page - 1) // page
    cache = torch.zeros(
        (pages * stride,), device=pos.device, dtype=torch.uint8
    ).as_strided((pages, page, attn.head_dim), (stride, attn.head_dim, 1))
    slots = torch.arange(page, page + rows, device=pos.device, dtype=torch.int64)
    out = torch.empty((rows, attn.head_dim), device=pos.device, dtype=torch.bfloat16)
    table = attn.rotary_emb.cos_sin_cache
    wq, wkv = weights["attn.q_norm.weight"], weights["attn.kv_norm.weight"]
    dims = (wq.numel(), wkv.numel())
    eps = attn.q_norm.variance_epsilon
    scale_layout = attn._q_scale_layout(None, False)
    if scale_layout != "canonical":
        raise AssertionError(scale_layout)

    def read(qkv):
        q, kv = qkv.split(dims, -1)
        _, codes, scales = rmsnorm_quantize_fp8_group32(
            q,
            wq,
            eps,
            scale_layout=scale_layout,
            return_normalized=False,
            override=None,
            solution="triton",
        )
        attention.swa_rope_scatter(
            kv,
            pos,
            table,
            cache,
            slots,
            "swa_e4m3",
            out,
            wkv,
            attn.kv_norm.variance_epsilon,
        )
        return qkv, codes, scales, out, cache

    def check(qkv, codes, scales, current, pages):
        q, kv = qkv.split(dims, -1)
        x = q.float()
        normalized = (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * wq.float()
        ).bfloat16()
        _, exponents = quantize_fp8_ue8m0_groups(normalized, 32, min_amax=1e-4)
        rotated = dsv41_key_norm_rope(
            kv, wkv, pos, table, attn.kv_norm.variance_epsilon, round_normalized=True
        )
        expected = rotated.float().clamp(-448, 448).to(torch.float8_e4m3fn)
        stored = pages[slots // page, slots % page]
        step = (stored.view(torch.int8).int() - expected.view(torch.int8).int()).abs()
        if step.max() > 1 or (step > 0).float().mean() >= 1e-3 or pages[0].any():
            raise AssertionError("SWA cache violates E4M3 rounding or null page")
        if not torch.equal(current, stored.view(torch.float8_e4m3fn).bfloat16()):
            raise AssertionError("SWA workspace differs from cache")
        return (dequantize_fp8_groups(codes, scales, 32), scales.float()), (
            normalized.float(),
            exponents.float(),
        )

    tol = gemm._grouped_mxfp8_validation_config({})
    return (
        read,
        check,
        ("QKV", "latent codes", "latent scales", "SWA workspace", "SWA pages"),
        (_close(tol), _close({"atol": tol["scale_atol"], "rtol": 0.0})),
    )


def _output_reader(config, rows, weights, seed):
    _, skip, post, comb, pre, *_ = residual._mhc_seam_inputs(
        seed, rows, config.hc_mult, config.hidden_size
    )
    inputs = (
        skip,
        post,
        comb,
        pre,
        weights["hc_ffn_fn"],
        weights["hc_ffn_scale"],
        weights["hc_ffn_base"],
        weights["ffn_norm.weight"],
    )

    def check(projected, *outputs):
        return outputs, residual._mhc_seam_reference(
            (projected, *inputs),
            config.rms_norm_eps,
            config.hc_eps,
            config.hc_sinkhorn_iters,
        )

    return (
        chain._join(inputs, config, rows),
        check,
        ("B", "residual", "pre", "post", "comb", "normalized"),
        (_close(residual._mhc_validation_config({})),) * 5,
    )


def _check_launches(site, calls, outputs, forced):
    readers = {
        "wo_b": (
            (mhc.gluon_mhc_shifted_post_pre_norm_gfx950, "hidden_states"),
            (mhc.gluon_mhc_shifted_post_pre_norm_finish_gfx950, "collapse"),
        ),
        "wq_b": ((gluon_dsv41_dense_prefill_fp8_gfx950, "q_ptr"),),
        "wq_a_wkv": ((_rmsnorm_fp8_group32_ue8m0, "X"), (_swa_rope_insert, "X")),
    }[site]
    if [op for op, _ in calls] != [
        mm.gluon_mm_mxfp8_gfx950,
        *(op for op, _ in readers),
    ]:
        raise AssertionError(
            f"unexpected {site} path: {[op.__name__ for op,_ in calls]}"
        )
    launch = calls[0][1]
    projected = outputs[0]
    if not (
        launch["SPLITS"] == 1
        and launch["SHUFFLED_B_SCALES"]
        and not launch["FP32_SCALES"]
        and not launch["CHANNEL_SCALES"]
        and launch.get("NT_STORE_ALLOWED", False) == forced
        and launch["c_ptr"].data_ptr() == projected.data_ptr()
    ):
        raise AssertionError(f"wrong {site} final store")
    sources = [projected]
    if site == "wo_b":
        first, finish = calls[1][1], calls[2][1]
        if (
            finish["QUANT"]
            or first["out_mul"].data_ptr() != finish["projection"].data_ptr()
        ):
            raise AssertionError("wrong shifted mHC finish")
        sources.append(outputs[-1])
    elif site == "wq_a_wkv":
        sources.append(projected[:, -outputs[3].shape[-1] :])
    for (_, args), (_, name), source in zip(calls[1:], readers, sources, strict=True):
        if args[name].data_ptr() != source.data_ptr():
            raise AssertionError(f"{site} storage did not reach {name}")
    if site == "wq_b":
        att = calls[1][1]
        if not (att["OUT_GROUP32"] and att["Q_ROPE"] == att["O_ROPE"] == 64):
            raise AssertionError("wrong prefill epilogue")


@torch.no_grad()
def prepare(request, platform):
    from tokenspeed.runtime.models import deepseek_v41 as model

    p = request.parameters
    shape = dsv41._resolve_config(request)
    site = p["projection"]
    root = Path(os.environ["TOKENSPEED_DSV41_CHECKPOINT"])
    raw = json.loads((root / "config.json").read_text())
    requests = dsv41.parse_prefill_requests(p["requests"])
    rows = sum(count for _, count in requests)
    if (
        request.timing_mode != "eager"
        or request.selection_mode != "normal"
        or p.get("validation") != {"runs": 1}
        or p["endpoint"] not in ("producer", "consumer")
        or rows not in (32400, 32767, 32768)
        or shape.local_heads != 64
        or p["compress_ratio"] != raw["text_config"]["compress_ratios"][p["layer"]]
        or dep8_regions.NT_STORE_FORCED is None
    ):
        raise dsv41._invalid("requires an explicit paired EXPERIMENT prompt case")
    config, attn = chain._attention_layer(raw, p["layer"], "cuda")
    b, bs, weights = _weights(root, attn, site)
    if b.shape != (p["N"], p["K"]):
        raise AssertionError("checkpoint shape mismatch")
    x = dsv41._randn((rows, b.shape[1]), generator=dsv41._generator(request.seed))
    a, scales = model.v41_quantize_fp8(x)
    if site == "wo_b":
        read, check, names, specs = _output_reader(
            config, rows, weights, request.seed + 1
        )

        def project():
            return attn.wo_b(a, scale=scales, out=None)[0]

    else:
        attn.rotary_emb._prepare_cache(a.device)
        layout = dsv41.prefill_batch_layout(
            requests,
            shape.swa_window,
            shape.index_topk,
            p["compress_ratio"],
            a.device,
            "shared",
        )
        if site == "wq_b":
            if attn._wo_a_mxfp8_prompt_impl(rows) != model.WO_A_MXFP8_PROMPT_LARGE:
                raise AssertionError("expected prompt MXFP8 output")
            read, check, names, specs = _query_reader(
                shape, layout, attn, weights, request.seed + 1
            )

            def project():
                return attn.wq_b(a, block_scale=scales, output_dtype=x.dtype)[0]

        else:
            read, check, names, specs = _latent_readers(
                layout, attn, weights, p["swa_page_stride"]
            )
            encoded = model.MXFP8Rows(a, scales, "rowwise")

            def project():
                return attn._project_qkv(x, encoded)

    def invoke():
        return read(project())

    selected = dep8_regions.NT_STORE_FORCED

    def snapshot(forced):
        try:
            dep8_regions.NT_STORE_FORCED = forced
            with chain._observe_launches(
                gluon_dsv41_dense_prefill_fp8_gfx950,
                _rmsnorm_fp8_group32_ue8m0,
                _swa_rope_insert,
                mhc.gluon_mhc_shifted_post_pre_norm_gfx950,
                mhc.gluon_mhc_shifted_post_pre_norm_finish_gfx950,
            ) as calls:
                outputs = invoke()
            _check_launches(site, calls, outputs, forced)
            saved = tuple(t.clone() for t in outputs)
            if site == "wq_a_wkv":
                # Poison shared destinations between arms to expose a skipped write.
                outputs[3].fill_(float("nan"))
                outputs[4][1:].fill_(255)
                outputs[4][-1, rows % dsv41._PAGE_ROWS or dsv41._PAGE_ROWS :].zero_()
            return saved
        finally:
            dep8_regions.NT_STORE_FORCED = selected

    def validate(index):
        control = snapshot(False)
        chain._compare_bytes(snapshot(True), control, names)
        actual, expected = check(*control)
        return ValidationInvocation(
            candidate=lambda: (control[0], *actual),
            reference=lambda: (
                torch_mm_fp8_blockscale(
                    a, b, scales, bs, torch.bfloat16, block_size=[32, 32]
                ),
                *expected,
            ),
        )

    tol = gemm._parse_validation({}, dtype=torch.bfloat16, K=b.shape[1])
    observed = {}
    return PreparedBenchmark(
        registration=KernelSpec(
            name="dsv41_prompt_through_reader_gfx950",
            family=request.family,
            mode=request.mode,
            solution="gluon",
        ),
        invocation=PreparedInvocation(
            invoke=project if p["endpoint"] == "producer" else invoke,
            observe_launch=chain._projection_observer(
                observed, arm=selected, wo_b96=False, nt_store=selected
            ),
        ),
        parameters={
            **p,
            "experiment": "EXPERIMENT",
            "observed_launch": observed,
            "nt_store": selected,
            "rows": rows,
            "output_bytes": rows * b.shape[0] * x.element_size(),
            "outputs": names,
        },
        validation=PreparedValidation((_close(tol), *specs), 1, validate),
    )
