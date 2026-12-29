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

"""EXPERIMENT: capture the served DEP8 output projections through consumption."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
from collections.abc import Callable
from pathlib import Path

import torch
from tokenspeed_kernel.benchmark.generators import dsv41, gemm, residual
from tokenspeed_kernel.benchmark.graph import PreparedInvocation, _TorchCudaBackend
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkStatus,
    PreparedBenchmark,
    PreparedValidation,
    ValidationInvocation,
)
from tokenspeed_kernel.benchmark.validation import OutputValidationSpec
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from tokenspeed_kernel.numerics.torch.quantization import dequantize_fp8_groups
from tokenspeed_kernel.registry import KernelSpec
from tokenspeed_kernel_amd.ops.gfx950 import mhc
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected_waves
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, dep8_regions, mm


def _checkpoint(root, layer, names):
    from safetensors import safe_open

    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    for name in names:
        key = f"layers.{layer}.{name}"
        with safe_open(root / index[key], framework="pt", device="cpu") as shard:
            tensors[name] = shard.get_tensor(key)
    return tensors


def _layer_weights(root, layer):
    return _checkpoint(
        root,
        layer,
        (
            "attn.wo_a.weight",
            "attn.wo_a.scale",
            "attn.wo_b.weight",
            "attn.wo_b.scale",
            "attn.attn_sink",
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
            "ffn_norm.weight",
        ),
    )


def _attention_layer(raw, layer, device):
    from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41TextConfig
    from tokenspeed.runtime.models import deepseek_v41 as model

    config = DeepseekV41TextConfig(**raw["text_config"])
    quant = model.v41_mxfp8_config(
        model.Fp8Config.from_config(raw["quantization_config"])
    )
    # All attention weights are local at head TP 1. No collective or expert
    # is part of this graph.
    mapping = model.Mapping(
        rank=0,
        world_size=1,
        attn_tp_size=1,
        attn_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nprocs_per_node=1,
        nnodes=1,
    )
    with torch.device(device):
        attn = model.DeepseekV41Attention(
            config,
            mapping,
            layer,
            config.num_hidden_layers,
            quant,
            f"layers.{layer}.attn",
            aux_stream=None,
        )
    return config, attn


def _inputs(root, config, attn, source, rows, seed):
    values = residual._mhc_seam_inputs(seed, rows, config.hc_mult, config.hidden_size)
    _, skip, post, comb, pre, mixer, scale, base, norm, _ = values
    if source == "checkpoint":
        weights = _layer_weights(root, attn.layer_id)

        def load(name):
            return weights[name].to(device=skip.device)

        a = gemm._expand_weight(load("attn.wo_a.weight"), load("attn.wo_a.scale"))
        b, bs = load("attn.wo_b.weight"), load("attn.wo_b.scale")
        mixer, scale, base = (load("hc_ffn_" + key) for key in ("fn", "scale", "base"))
        norm, sink = load("ffn_norm.weight"), load("attn.attn_sink")
    else:
        _, raw = gemm._random_tensors(
            seed, torch.bfloat16, (rows, 8 * 4096), (8192, 4096)
        )
        a = gemm._expand_weight(*gemm._grouped_weight(raw, seed))
        (raw,) = gemm._random_tensors(seed + 1, torch.bfloat16, (5120, 8192))
        b, bs = gemm._grouped_weight(raw, seed + 1)
        sink = None

    attn.wo_a.weight.copy_(a)
    attn._prepare_wo_a_decode_weight()
    linear = attn.wo_b
    linear.weight.copy_(b)
    linear.weight_scale_inv.weight_loader(linear.weight_scale_inv, bs)
    linear.quant_method.process_weights_after_loading(linear)
    if (
        attn.wo_a_decode_weight is None
        or linear.quant_method.prepared_weight_scales is not None
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE, "no exact grouped MXFP8 output route"
        )
    attn.rotary_emb._prepare_cache(skip.device)
    tables = sink, attn.rotary_emb.cos_sin_cache, attn.rotary_emb.inverse_cos_sin_cache
    return (
        tables,
        (skip, post, comb, pre, mixer, scale, base, norm),
        (a, b, bs.view(torch.uint8)),
    )


def _check_bytes(actual, expected, *, b_weights=None):
    _compare_bytes(
        actual,
        expected,
        (
            "attention codes",
            "attention scales",
            "A codes",
            "A scales",
            "B",
            "residual",
            "pre",
            "post",
            "comb",
            "normalized",
        ),
        b_weights=b_weights,
    )


def _b_rounding(codes, scales, b, bs, row, col):
    """Model FP32 rounding after each exact partial for a single B element."""
    x = dequantize_fp8_groups(codes[row].cpu(), scales[row].cpu(), 32)
    w = dequantize_fp8_groups(b[col].cpu(), bs[col // 32].cpu(), 32)
    terms = x.double() * w.double()

    def walk(values, width):
        acc = torch.zeros((), dtype=torch.float32)
        for tile in values.view(-1, width):
            acc = (acc + tile.sum()).float()
        return acc

    # The large tile divides K into three contiguous runs of 256-value pairs.
    pairs = terms.numel() // 256
    bounds = [i * pairs // 3 * 256 for i in range(4)]
    parts = [walk(terms[lo:hi], 64) for lo, hi in zip(bounds, bounds[1:])]
    ordered = parts[0] + parts[1] + parts[2]
    serial = walk(terms, 128)
    return (
        f"dot64={terms.sum().item()} model_split64={ordered.item()}"
        f" -> {ordered.bfloat16().item()} model_serial128={serial.item()}"
        f" -> {serial.bfloat16().item()}"
    )


def _compare_bytes(actual, expected, names, *, b_weights=None):
    for name, got, want in zip(names, actual, expected, strict=True):
        error = f"projection chain differs at {name}"
        if got.dtype != want.dtype or got.shape != want.shape:
            raise AssertionError(
                f"{error}: {got.dtype} {got.shape} != {want.dtype} {want.shape}"
            )
        a = got.contiguous().view(torch.uint8).flatten()
        b = want.contiguous().view(torch.uint8).flatten()
        if torch.equal(a, b):
            continue
        # A prompt tensor can exceed two billion bytes. Bound failure scratch.
        for start in range(0, a.numel(), 1 << 20):
            end = start + (1 << 20)
            diff = a[start:end] != b[start:end]
            if diff.any():
                offset = start + int(diff.byte().argmax())
                break
        index, byte = divmod(offset, got.element_size())
        row, col = divmod(index, got.shape[-1])
        detail = (
            f"{error}: flat_row={row} col={col} byte={byte}"
            f" got={got.flatten()[index].item()} (0x{int(a[offset]):02x})"
            f" expected={want.flatten()[index].item()} (0x{int(b[offset]):02x})"
        )
        if name == "B" and b_weights is not None:
            detail += " " + _b_rounding(*expected[2:4], *b_weights, row, col)
        raise AssertionError(detail)


def _check_b_layout(b, bs, canonical, scales, packed, shuffled):
    """Invert the layouts used by the two launches against checkpoint bytes."""
    n, k = b.shape
    unpacked = (
        packed.view(n // 16, k // 64, 4, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)
    )
    restored = shuffled.view(n, -1, 8)[:, :, [0, 4, 1, 5, 2, 6, 3, 7]]
    expanded = bs.repeat_interleave(32, 0)
    _compare_bytes(
        (canonical, scales, unpacked, restored.reshape_as(scales)),
        (b, expanded, b, expanded),
        ("B weight", "B scales", "packed B weight", "shuffled B scales"),
    )


@contextlib.contextmanager
def _observe_launches(*extra):
    """Record launch arguments outside the timed samples."""
    calls = []
    with contextlib.ExitStack() as stack:
        for kernel in (
            selected_waves.gluon_dsv41_selected_attention_waves_gfx950,
            decode.gluon_mm_mxfp8_decode_gfx950,
            mm.gluon_mm_mxfp8_gfx950,
            mm.gluon_mm_mxfp8_reduce_gfx950,
            mhc.gluon_mega_mhc_gfx950,
            *extra,
        ):

            def record(*args, op=kernel, **kwargs):
                calls.append((op, dict(zip(op.arg_names, args)) | kwargs))

            kernel.add_pre_run_hook(record)
            stack.callback(kernel.pre_run_hooks.remove, record)
        yield calls


def _projection_observer(record, *, arm, wo_b96, nt_store):
    @contextlib.contextmanager
    def observe(phase):
        with _observe_launches() as calls:
            yield
        projections = [
            (op, args)
            for op, args in calls
            if op in (mm.gluon_mm_mxfp8_gfx950, decode.gluon_mm_mxfp8_decode_gfx950)
            and not args.get("GROUP_N", 0)
        ]
        ((op, launch),) = projections
        reduced = any(kernel is mm.gluon_mm_mxfp8_reduce_gfx950 for kernel, _ in calls)
        splits = launch.get("SPLITS", launch.get("SPLIT_K"))
        selected = launch["BLOCK_M"] == 96 and launch.get("B_PRESHUFFLED", False)
        store = launch.get("NT_STORE_ALLOWED", False)
        if selected != wo_b96 or store != nt_store or reduced != (splits > 1):
            raise AssertionError(f"wrong measured projection during {phase}")
        record.update(
            phase=phase,
            arm=arm,
            kernel=op.__name__,
            rows=launch["M"],
            output_bytes=launch["M"] * launch["N"] * 2,
            tile=[launch["BLOCK_M"], launch["BLOCK_N"], launch["BLOCK_K"]],
            splits=splits,
            reduced=reduced,
            wo_b96=selected,
            nt_store=store,
            scale_chunks=[a["SCALE_CHUNK"] for _, a in calls if a.get("GROUP_N", 0)],
        )

    return observe


@dataclasses.dataclass(frozen=True)
class _OutputB:
    graph_rows: int | None
    preshuffled: torch.Tensor
    canonical: torch.Tensor
    scales: torch.Tensor
    shuffled: torch.Tensor
    project: Callable

    def __call__(self):
        return self.project()


def _captured_outputs(calls, outputs, rows, experiment):
    # The outside rows can use an unsplit B on the decode kernel.
    unsplit = experiment is not None and dep8_regions.uses_wo_b96(rows, 5120, 8192)
    split = 385 <= rows <= 512 and not unsplit
    grouped = decode.gluon_mm_mxfp8_decode_gfx950
    expected = [selected_waves.gluon_dsv41_selected_attention_waves_gfx950, grouped]
    expected += (
        [mm.gluon_mm_mxfp8_gfx950, mm.gluon_mm_mxfp8_reduce_gfx950]
        if split
        else [grouped]
    )
    expected.append(mhc.gluon_mega_mhc_gfx950)
    if [op for op, _ in calls] != expected:
        raise AssertionError(f"unexpected chain: {[op.__name__ for op, _ in calls]}")
    att, a, b, *rest = [args for _, args in calls]
    join = rest[-1]
    graph_rows = experiment.graph_rows if experiment is not None else None
    chunked = dep8_regions.uses_grouped_scales(
        rows, 8, 1024, 4096, global_decode_graph_rows=graph_rows
    )
    if not (
        not join["QUANT"]
        and a["GROUP_N"] == 1024
        and a["M"] == rows
        and att["q"].shape == (rows, 64, 512)
        and a["q_ptr"].shape == (rows, 8192)
        and a["qs_ptr"].shape == (rows, 256)
        and outputs[0].shape == (rows, 5120)
        and att["Q_ROPE"] == att["ROPE_DIM"] == 64
        and att["OUT_GROUP32"]
        and att["num_warps"] == 8
        and a["B_PRESHUFFLED"]
        and a["QUANT"]
        and a["SCALE_CHUNK"] == (4 if chunked else 1)
        and a["LDS_SCALES"] == chunked
    ):
        raise AssertionError("wrong rotation, quantizer or grouped scale path")
    if rows in dep8_regions.GROUPED_SCALE_ROWS:
        tile = tuple(
            a[k]
            for k in (
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_K",
                "WARPS_M",
                "WARPS_N",
                "NUM_BUFFERS",
                "SPLIT_K",
                "NUM_XCDS",
            )
        )
        if tile != decode._GROUPED_SCALE_TILE or (
            experiment is None and chunked != dep8_regions.GROUPED_SCALE_FORCED
        ):
            raise AssertionError("wrong grouped decode policy")
    pairs = [
        (att["out"], a["a_ptr"]),
        (att["out_scales"], a["a_scales_ptr"]),
        (a["q_ptr"], b["a_ptr"]),
        (a["qs_ptr"], b["a_scales_ptr"]),
        (outputs[0], join["hidden_states"]),
    ]
    pairs.extend(
        zip(
            outputs[1:],
            (
                join[k]
                for k in ("residual_out", "next_pre", "next_post", "next_comb", "x")
            ),
            strict=True,
        )
    )
    if unsplit:
        config = tuple(
            b[k]
            for k in (
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_K",
                "WARPS_M",
                "WARPS_N",
                "NUM_BUFFERS",
                "SPLIT_K",
                "NUM_XCDS",
            )
        )
        if (
            config != decode.WO_B96_TILE
            or not b["B_PRESHUFFLED"]
            or b["QUANT"]
            or b["GROUP_N"]
        ):
            raise AssertionError("unexpected wo_b96 specialization")
    if experiment is not None:
        pairs.append(
            (b["b_ptr"], experiment.preshuffled if unsplit else experiment.canonical)
        )
        pairs.append(
            (b["b_scales_ptr"], experiment.shuffled if split else experiment.scales)
        )
    if experiment is not None and not unsplit:
        if split:
            if not b["SHUFFLED_B_SCALES"] or b.get("NT_STORE_ALLOWED", False):
                raise AssertionError("unexpected canonical large output route")
        elif b["B_PRESHUFFLED"] or b["SPLIT_K"] != 1:
            raise AssertionError("unexpected canonical decode bypass")
    if split:
        reduce = rest[0]
        if (b["BLOCK_M"], b["BLOCK_N"], b["SPLITS"], reduce["SPLITS"]) != (
            128,
            256,
            3,
            3,
        ):
            raise AssertionError("wrong wo_b split")
        pairs.extend(
            ((b["c_ptr"], reduce["partials_ptr"]), (reduce["c_ptr"], outputs[0]))
        )
    else:
        pairs.append((b["c_ptr"], outputs[0]))
    if any(x.data_ptr() != y.data_ptr() for x, y in pairs):
        raise AssertionError("producer storage did not reach the next consumer")
    return (att["out"], att["out_scales"], a["q_ptr"], a["qs_ptr"], *outputs)


# As in GraphTimer, keep per-stream workspaces bounded across cases.
_validation_backend = _TorchCudaBackend()


@contextlib.contextmanager
def _arm(wo_b, forced):
    previous_b = dep8_regions.WO_B96_FORCED
    previous_a = dep8_regions.GROUPED_SCALE_FORCED
    try:
        if wo_b:
            dep8_regions.WO_B96_FORCED = forced
        else:
            dep8_regions.GROUPED_SCALE_FORCED = forced
        yield
    finally:
        dep8_regions.WO_B96_FORCED = previous_b
        dep8_regions.GROUPED_SCALE_FORCED = previous_a


@contextlib.contextmanager
def _capture(invoke, rows, forced):
    experiment = invoke if isinstance(invoke, _OutputB) else None
    backend = _validation_backend
    stream = backend.measurement_stream()
    stream.wait_stream(backend.current_stream())
    graph = backend.new_graph()
    try:
        with _arm(experiment is not None, forced), backend.use_stream(stream):
            invoke()
            stream.synchronize()
            with _observe_launches() as calls, backend.capture(
                graph, stream, capture_error_mode="global"
            ):
                outputs = invoke()
            tensors = _captured_outputs(calls, outputs, rows, experiment)

            def replay():
                backend.replay(graph)
                return tensors

            try:
                yield replay, calls[0][1]
            finally:
                stream.synchronize()
    finally:
        backend.cleanup_graph(graph)


def _replay(invoke, rows, forced):
    with _capture(invoke, rows, forced) as (replay, _):
        snapshot = tuple(t.clone() for t in replay())
        _check_bytes(replay(), snapshot)
        return snapshot


def _eager(invoke, rows, forced):
    experiment = invoke if isinstance(invoke, _OutputB) else None
    with _arm(experiment is not None, forced):

        def once():
            with _observe_launches() as calls:
                outputs = invoke()
            return _captured_outputs(calls, outputs, rows, experiment)

        snapshot = tuple(t.clone() for t in once())
        _check_bytes(once(), snapshot)
        return snapshot


def _validation(attention, invoke, rows, inputs, weights, config, timing_mode):
    from tokenspeed.runtime.models.deepseek_v41 import v41_quantize_fp8

    live = attention.parameters["live_rows"]
    a, b, bs = weights
    a_tol = gemm._grouped_mxfp8_validation_config({})
    b_tol = gemm._parse_validation({}, dtype=torch.bfloat16, K=b.shape[1])
    hc_tol = residual._mhc_validation_config({})

    def close(tol):
        return OutputValidationSpec("close", {k: tol[k] for k in ("atol", "rtol")})

    def run(index):
        execute = _eager if timing_mode == "eager" else _replay
        control = execute(invoke, rows, False)
        trial = execute(invoke, rows, True)
        _check_bytes(
            trial, control, b_weights=(b, bs) if isinstance(invoke, _OutputB) else None
        )
        att_codes, att_scales, codes, scales, projected, *joined = control
        x = dequantize_fp8_groups(att_codes.view(rows, -1), att_scales, 32)
        y = dequantize_fp8_groups(codes, scales, 32)
        if live < rows and torch.count_nonzero(x[live:]):
            raise AssertionError("masked attention rows must decode to zero")

        def reference():
            (expected,) = attention.validation.prepare_run(index).reference()
            product = torch.einsum(
                "mgk,gnk->mgn", x.view(rows, 8, 4096), a.float().view(8, 1024, 4096)
            ).flatten(1)
            _, exponents = v41_quantize_fp8(product.bfloat16())
            dense = torch_mm_fp8_blockscale(
                codes, b, scales, bs, torch.bfloat16, block_size=[32, 32]
            )
            hc = residual._mhc_seam_reference(
                (projected, *inputs),
                config.rms_norm_eps,
                config.hc_eps,
                config.hc_sinkhorn_iters,
            )
            return expected, product, exponents.view(torch.uint8).float(), dense, *hc

        return ValidationInvocation(
            candidate=lambda: (
                x.view_as(att_codes)[:live],
                y,
                scales.float(),
                projected,
                *joined,
            ),
            reference=reference,
        )

    return PreparedValidation(
        output_specs=(
            *attention.validation.output_specs,
            close(a_tol),
            OutputValidationSpec("close", {"atol": a_tol["scale_atol"], "rtol": 0.0}),
            close(b_tol),
            *([close(hc_tol)] * 5),
        ),
        runs=1,
        prepare_run=run,
    )


def _join(inputs, config, rows):
    from tokenspeed.runtime.models import deepseek_v41 as model

    skip, post, comb, pre, mixer, scale, base, norm_weight = inputs
    shifted = model.prepare_mhc_shifted_weight(mixer)
    if shifted is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE, "no shifted mHC weight"
        )
    norm = model.RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(norm_weight)
    norm.weight.copy_(norm_weight)

    def consume(projected):
        updated, x, mixes, quantized = model._v41_hc_post_pre(
            skip,
            pre,
            model.V41HCPost(projected, post.flatten(1), comb, None),
            hc_weights=(shifted, scale, base),
            packed_weight=None,
            norm=norm,
            hc_norm_eps=config.rms_norm_eps,
            hc_eps=config.hc_eps,
            sinkhorn_iters=config.hc_sinkhorn_iters,
            prefer_overlap=False,
            quantize_fp8=False,
            fp8_staging=None,
        )
        if mixes is None or x is None or quantized is not None:
            raise RuntimeError("mHC fell back from the shifted FFN join")
        new_pre, new_post, new_comb = mixes
        return projected, updated, new_pre, new_post.view(rows, 4), new_comb, x

    return consume


@torch.no_grad()
def prepare(request, platform):
    from tokenspeed.runtime.models import deepseek_v41 as model

    gemm._reject_unknown_parameters(
        request,
        {
            "model_profile",
            "local_heads",
            "swa_window",
            "index_topk",
            "index_heads",
            "candidate_block_size",
            "candidate_topk_blocks",
            "batch",
            "q_len_per_req",
            "graph_batch",
            "context_lengths",
            "compress_ratio",
            "output_rope",
            "query_rope",
            "cache_format",
            "mxfp8_out",
            "weights",
            "layer",
            "validation",
        },
    )
    params = dict(request.parameters)
    source, layer = params.pop("weights"), params.pop("layer")
    if (
        request.selection_mode != "normal"
        or source not in ("generated", "checkpoint")
        or params.get("validation") != {"runs": 1}
        or params["q_len_per_req"] != 6
        or params["local_heads"] != 64
        or not params["output_rope"]
        or not params["mxfp8_out"]
        or params["query_rope"] != "prologue"
        or params["cache_format"] != "e4m3"
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "requires the served paired decode graph"
        )
    wo_b = request.mode == "dsv41_wo_b_chain"
    if wo_b and (
        source != "checkpoint"
        or dep8_regions.WO_B96_FORCED is None
        or dep8_regions.GROUPED_SCALE_FORCED is not None
        or dep8_regions.DECODE_EXT_FORCED
        or dep8_regions.NT_STORE_FORCED
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            "requires explicit wo_b96 arm and automatic upstream selection",
        )
    if request.timing_mode == "eager" and (
        source != "checkpoint"
        or params["batch"] != params["graph_batch"]
        or (not wo_b and params["batch"] not in (71, 78))
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "requires an unpadded local decode peer"
        )
    root = Path(os.environ["TOKENSPEED_DSV41_CHECKPOINT"])
    raw = json.loads((root / "config.json").read_text())
    text = raw["text_config"]
    if (
        not 0 <= layer < text["num_hidden_layers"]
        or text["compress_ratios"][layer] != params["compress_ratio"]
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "layer and attention type disagree"
        )
    rows = params["graph_batch"] * params["q_len_per_req"]
    if (rows not in (150, 420, 516, 594, 636) and rows not in range(426, 511, 6)) or (
        params["swa_window"],
        params["index_topk"],
    ) != (text["sliding_window"], text["index_topk"]):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "outside decode chain coverage"
        )
    config, attn = _attention_layer(raw, layer, "cuda")
    if not (
        attn._wo_a_mxfp8_rows(rows)
        and not attn.wo_a_fp8
        and model.has_grouped_mxfp8_projection(rows, 8, 1024, 4096)
        and isinstance(attn.wo_b.quant_method, model._ReferenceFp8LinearMethod)
    ):
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE, "outside model MXFP8 decode route"
        )
    # Prepare both copies through the real loader for either timed arm.
    with _arm(wo_b=True, forced=True) if wo_b else contextlib.nullcontext():
        tables, inputs, weights = _inputs(
            root, config, attn, source, rows, request.seed
        )
    attention = dsv41.prepare_dsv41_selected_attention(
        dataclasses.replace(
            request,
            family="attention",
            mode="dsv41_selected_attention",
            parameters=params,
        ),
        platform,
        layer_inputs=tables,
    )
    join = _join(inputs, config, rows)
    graph_rows = rows if wo_b and request.timing_mode == "graph_replay" else None

    def invoke():
        encoded = attention.invocation.invoke()
        if encoded is None:
            raise RuntimeError("attention did not provide group-32 output")
        if not wo_b:
            projected = attn._project_output_mxfp8(*encoded, reduce_output=True)
        else:
            # Supply the runner's qualified extent at the grouped op boundary.
            # A local single-rank module has no global ForwardContext.
            codes, scales = encoded
            codes, scales = model.grouped_mxfp8_projection_quantize_fp8(
                codes.reshape(rows, attn.n_local_groups, -1),
                scales,
                attn.wo_a_decode_weight,
                attn.wo_a_decode_scales,
                global_decode_graph_rows=graph_rows,
            )
            projected, _ = attn.wo_b(codes, scale=scales, out=None)
        return join(projected)

    observed = {}
    observe = None
    if wo_b:
        observe = _projection_observer(
            observed,
            arm=dep8_regions.WO_B96_FORCED,
            wo_b96=dep8_regions.uses_wo_b96(rows, 5120, 8192),
            nt_store=False,
        )
        linear = attn.wo_b
        weight = linear.quant_method.decode_weight
        shuffled = linear.quant_method.shuffled_weight_scales
        if weight is None or shuffled is None:
            raise AssertionError("missing preshuffled output weight or shuffled scales")
        _check_b_layout(
            *weights[1:], linear.weight, linear.weight_scale_inv, weight, shuffled
        )
        invoke = _OutputB(
            graph_rows, weight, linear.weight, linear.weight_scale_inv, shuffled, invoke
        )

    return PreparedBenchmark(
        registration=KernelSpec(
            name="dsv41_decode_through_mhc_gfx950",
            family=request.family,
            mode=request.mode,
            solution="gluon",
        ),
        invocation=PreparedInvocation(invoke=invoke, observe_launch=observe),
        parameters={
            **attention.parameters,
            "layer": layer,
            "weights": source,
            "experiment": "EXPERIMENT" if wo_b else True,
            **(
                {
                    "observed_launch": observed,
                    "wo_b96": dep8_regions.uses_wo_b96(rows, 5120, 8192),
                    "graph_rows": graph_rows,
                    "arm": dep8_regions.WO_B96_FORCED,
                }
                if wo_b
                else {}
            ),
            "chunked": dep8_regions.uses_grouped_scales(
                rows, 8, 1024, 4096, global_decode_graph_rows=graph_rows
            ),
        },
        validation=_validation(
            attention, invoke, rows, inputs, weights, config, request.timing_mode
        ),
    )
