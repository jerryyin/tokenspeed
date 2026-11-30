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

"""DeepSeek V4.1 decode monokernel layers (gfx950, TP4 and TP2).

With ``--decode-monokernel``, ``DeepseekV41Model`` builds its decoder layers
from :class:`DeepseekV41MonokernelLayer`: the regular
``DeepseekV41DecoderLayer`` with :class:`MonokernelLayer` in front. Such a
layer runs a decode or DSpark verify step of at most :data:`SERVED_MAX_ROWS`
token rows with the kernels of
``tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41`` (design and
stage table in its ``README.md``), and every other forward (prefill, mixed
batches, larger steps, steps with image rows) with the regular code.

A served step of one layer runs:

1. **K1** (``k1.k1_kernel``): the attention mHC seam (the pending post folded
   into the residual, ``mhc_apply_pre`` + ``attn_norm`` + group-32 E4M3, the
   attention seam's pre / post / comb), ``wq_a_wkv``, ``q_norm``, the SWA
   record of every row into its slot of the layer's SWA pages, and ``wq_b``
   with RoPE into the padded query. A layer whose input is already settled
   (layer 0, an Engram layer: the model finishes the post before Engram)
   runs the regular seam kernels and then ``k1.front_kernel``.
2. Between K1 and K2, TokenSpeed's regular code: the compressor's global KV
   write on the KV owners (``DeepseekV41Attention._write_global_kv``), the
   indexer chain on the index sources (``DeepseekV41Indexer`` +
   ``backend.select_global``), and the backend's global selection on the
   other compressed layers. With ``TOKENSPEED_DSV41_MONOKERNEL_K2I=1``
   (default off; TP4 and TP2) the index sources' score and selection run as
   one K2i launch (``k2i.k2i_kernel``, build step 6) in place of the regular
   query pack, scorer and select launches (:func:`k2i_index_topk`); the
   compressor and the index query projection keep the regular kernels.
3. **K2** (``k2.attn_wo_kernel`` with ``world`` the attention TP, 4 or 2,
   and ``ffn_seam=True``): the
   selected attention over the SWA window and the selection, inverse RoPE,
   ``wo_a`` + its quantization, ``wo_b``, the attention all-reduce over peer
   puts on the Iris heap in the producer all-reduce's order, and the FFN mHC
   seam (settled residual, ``mhc_apply_pre`` + ``ffn_norm``, the shared
   expert's E4M3 codes, the FFN seam's pre / post / comb).
4. The MoE: the regular ``DeepseekV41DecoderLayer._forward_ffn`` (router,
   shared expert, routed MXFP4 experts, the MoE all-reduce) on K2's FFN input.
   With ``TOKENSPEED_DSV41_MONOKERNEL_MOE=1`` (default off; TP4 and TP2) K2
   runs the MoE itself instead (``k2.attn_wo_plan(moe=True)``, build step
   5): the router and route, the shared expert, the routed MXFP4 experts
   with the shared join and the MoE all-reduce over peer puts, after the
   FFN seam in the same launch, on the layer's loaded gate, shared-expert
   and prepared expert tensors (``bind_layer``'s ``moe``); the layer then
   returns K2's all-reduced MoE output.

A layer step takes and returns the regular layer's boundary, ``(residual,
pre_mix, V41HCPost, tap)``, with the MoE output already reduced
(``reduce_group`` None), so launches and regular forwards follow each other
on one request, and Engram, the DSpark taps and the final head are unchanged.

Graph capture: every buffer a launch reads or writes besides the step's own
metadata is allocated once by :class:`DeepseekV41MonokernelState` at
``MAX_ROWS`` rows (a launch of ``R`` rows uses the leading ``R`` rows of a
flat buffer, so its address is fixed), each layer's K2 seam operand table is
built once before capture, and the launch tags come from a device table that
``finish_step`` advances inside the graph. The mailbox scratch is on the Iris
symmetric heap (K2's peers write it), reserved at packing and allocated in
``prepare_communication_runtime``, before cache sizing and capture.
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass

import torch

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.models.monokernel import (
    NO_KERNEL,
    MonokernelLayer,
    MonokernelState,
    NoMonokernel,
    unserved_error,
)

logger = logging.getLogger(__name__)

# The most token rows a rank of a step the monokernel layer is built for:
# the state's buffers, mailbox scratch and launch plans cover this many. The
# kernels' launches serve 48 rows (dims.MAX_ROWS), but the regular MXFP4
# expert dispatch the K2 expert stages reproduce changes kernel above 32
# rows (experts.regular_config), so this is 32 until that is matched.
MAX_ROWS = 32
# Decode / verify steps of up to this many token rows a rank take the
# monokernels; larger steps keep the regular path. It is the largest row
# count whose served decode round is no slower with the monokernels than
# without (decode_step_bench.py, with k2_bench.py / k1_bench.py per layer):
# above it K2 costs more than the regular chain, as its fused all-reduces no
# longer pay for it. Raise it, up to MAX_ROWS, when the same benches show
# faster kernels there. Plain decode steps take the same cap.
SERVED_MAX_ROWS = 12
# The layouts the kernels are built for: attention TP4 (16 heads a rank, 2
# wo_a groups, wo_b K 2048) or TP2 (32 heads, 4 groups, K 4096), MoE TP over
# the same ranks (no expert parallelism). Every kernel builds at both
# (tokenspeed-kernel/test/amd/gfx950/ops/monokernel/*_compile.py).
SERVED_TP = (4, 2)
TOTAL_HEADS = 64  # num_attention_heads (dims.Q_HEADS)
# Tokens a request a DSpark verify step carries (5 drafts + 1), dims.VERIFY_CHAIN.
VERIFY_CHAIN = 6
# K1 and K2 of each layer take one launch-tag slot each.
LAUNCHES_A_LAYER = 2
HIDDEN = 5120
HC = 4
HEAD_DIM = 512
Q_RANK = 1280
QKV_N = Q_RANK + HEAD_DIM
HEADS_PADDED = 64  # rope_pad_query's query heads (attention's n_kernel_heads)
SWA_RECORD = 528  # bytes of an SWA row (512 E4M3 + 16 UE8M0)
GLOBAL_RECORD = 288  # bytes of a compressed row (256 B E2M1 + 32 E4M3 scales)
PAGE_ROWS = 64
# The most attention splits of a launch (attn.selected_attention_grid's cap).
MAX_ATTN_SPLITS = 16
# K2's decode-shaped attention variant (k2.attn_wo_plan(fused_attn=True)):
# off unless TOKENSPEED_DSV41_MONOKERNEL_FUSED_ATTN=1. It is held to a stated
# tolerance, not to the regular attention's bits.
FUSED_ATTN = os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_FUSED_ATTN", "0") == "1"
# The MoE chained into K2 (k2.attn_wo_plan(moe=True), build step 5): off
# unless TOKENSPEED_DSV41_MONOKERNEL_MOE=1, at TP4 and TP2 (every chained K2
# builds at both: test_deepseek_v41_attn_compile.py). Held to the regular
# MoE block's bits (test_deepseek_v41_k2_gfx950.py
# test_attn_wo_moe_equals_regular{,_tp2}).
CHAINED_MOE = os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_MOE", "0") == "1"
CHAINED_MOE_TP = (4, 2)
# K2i (k2i.k2i_kernel, build step 6): the index sources' score and selection
# (layers 2, 8, 14, 20 Full, 20's candidate blocks, 24-36 Reindex) as one
# persistent launch instead of the regular query pack, scorer and select
# launches: off
# unless TOKENSPEED_DSV41_MONOKERNEL_K2I=1. The index heads are replicated
# on every rank, so the one build serves TP4 and TP2. Held to the regular
# path's logits bits and selections
# (test_deepseek_v41_k2i_gfx950.py test_k2i_equals_regular_*).
K2I = os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_K2I", "0") == "1"


def _config_dict(config) -> dict:
    """The model's text config as a mapping (an HF config or a namespace)."""
    if isinstance(config, MappingABC):
        return dict(config)
    to_dict = getattr(config, "to_dict", None)
    return dict(to_dict()) if callable(to_dict) else dict(vars(config))


def model_reasons(config, mapping, *, is_gfx950: bool) -> list[str]:
    """Why no layer of a model of ``config`` under ``mapping`` can take the
    monokernels (empty when the layout and checkpoint geometry are the
    kernels'). The server-args check refuses the same layouts before
    startup (``decode_monokernel_layout_refusal``)."""
    if not is_gfx950:
        return [NO_KERNEL]
    out = []
    attn, moe = mapping.attn, mapping.moe
    served = " or ".join(f"TP{tp}" for tp in SERVED_TP)
    if attn.tp_size not in SERVED_TP or attn.head_tp_size != attn.tp_size:
        out.append(f"attention TP {attn.tp_size} (the kernels serve {served})")
    if attn.has_dp:
        out.append("attention DP (the kernels serve attention TP)")
    if attn.kvp_size != 1 or attn.qcp_size != 1:
        out.append("KV or query context parallelism")
    if moe.ep_size != 1 or moe.tp_size != attn.tp_size:
        out.append(
            f"MoE EP {moe.ep_size} x TP {moe.tp_size} (the kernels serve MoE TP "
            "over the attention TP ranks; expert parallelism keeps the regular "
            "path)"
        )
    if getattr(mapping, "pp_size", 1) != 1:
        out.append("pipeline parallelism")
    if CHAINED_MOE and attn.tp_size not in CHAINED_MOE_TP:
        out.append(
            f"TOKENSPEED_DSV41_MONOKERNEL_MOE=1 at attention TP {attn.tp_size} "
            "(the chained MoE builds at TP4 and TP2)"
        )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims

    out += [f"checkpoint {m}" for m in dims.config_mismatches(_config_dict(config))]
    return out


def layer_tp(heads: int) -> int | None:
    """The attention TP of a layer of ``heads`` query heads a rank, when the
    kernels serve it (``SERVED_TP``), else None."""
    if heads < 1 or TOTAL_HEADS % heads or TOTAL_HEADS // heads not in SERVED_TP:
        return None
    return TOTAL_HEADS // heads


def k2i_index_topk(
    scratch,
    step,
    chain,
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    solution,
    index_metadata=None,
    slots=None,
):
    """``dsv41.index_topk`` (same arguments and contract after ``scratch``,
    ``step`` and ``chain``) with the gfx950 path's query pack, scorer and
    select launches replaced by one K2i launch
    (``run_dsv41_csa2_index_topk_k2i``) on K2i's mailbox ``scratch``,
    tagged by the device word ``step`` (the layer's K1 tag: one K2i launch a
    layer and step); ``chain`` is the step's tokens a request
    (``forward_chain``: request-major rows whose page-table rows are their
    request's, so a Full layer scores a request's rows from one key load). Inputs K2i does not serve
    (``k2i_serves``, a head process group, a solution restriction) take
    ``dsv41.index_topk`` unchanged. Like the regular gfx950 kernel, K2i takes
    post-RoPE queries, so an ``IndexQueryInput`` is rotated first as the
    dispatch does, and the slots are resolved after selecting."""
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (
        k2i_serves,
        run_dsv41_csa2_index_topk_k2i,
    )

    args = (
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
        solution,
        index_metadata,
    )
    values = index_q.values if isinstance(index_q, dsv41.IndexQueryInput) else index_q
    if (
        solution is not None
        or process_group is not None
        or values.shape[1] > 32
        or not k2i_serves(values, index_cache, page_table, candidate_blocks, topk, out)
    ):
        return dsv41.index_topk(*args, slots=slots)
    if index_metadata is not None:
        index_metadata.validate(page_table, visible_lens)
    if isinstance(index_q, dsv41.IndexQueryInput):
        index_q, weights = dsv41.index_query_rope_weights(
            values.clone(),
            weights,
            index_q.positions,
            index_q.cos_sin_cache,
            index_q.weight_scale,
        )
    result = run_dsv41_csa2_index_topk_k2i(
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
        index_metadata,
        scratch,
        step,
        chain,
    )
    if slots is not None:
        slots.out.copy_(
            dsv41.global_slots(
                result[0],
                slots.positions,
                slots.requests,
                slots.table,
                slots.ratio,
                slots.pages,
            )
        )
    return result


def _fp8_projection(proj, rows: int, cols: int, name: str, out: list[str]):
    """``(weight, scales)`` of an FP8 projection the kernels read in place:
    E4M3 ``[rows, cols]`` and canonical UE8M0 ``[rows, cols / 32]``."""
    weight = getattr(proj, "weight", None)
    scales = getattr(proj, "weight_scale_inv", None)
    if (
        weight is None
        or weight.dtype != torch.float8_e4m3fn
        or tuple(weight.shape) != (rows, cols)
        or not weight.is_contiguous()
    ):
        out.append(f"{name} is not E4M3 [{rows}, {cols}]")
        return None
    if (
        scales is None
        or scales.dtype != torch.uint8
        or tuple(scales.shape) != (rows, cols // 32)
        or not scales.is_contiguous()
    ):
        out.append(f"{name} scales are not canonical UE8M0 [{rows}, {cols // 32}]")
        return None
    return weight, scales


@dataclass(frozen=True)
class V41LayerWeights:
    """One layer's tensors the launches read, all TokenSpeed's own loaded
    parameters read in place (no copies)."""

    attn_norm: torch.Tensor  # BF16 [5120]
    hc_attn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # fn, scale, base
    wqkv: torch.Tensor  # E4M3 [1792, 5120]: wq_a_wkv
    wqkv_scales: torch.Tensor  # UE8M0 [1792, 160]
    q_norm: torch.Tensor  # BF16 [1280]
    kv_norm: torch.Tensor  # BF16 [512]
    wq_b: torch.Tensor  # E4M3 [heads x 512, 1280]: the rank's heads
    wq_b_scales: torch.Tensor  # UE8M0 [heads x 512, 40]
    wo_a: torch.Tensor  # BF16 [groups, 1024, 4096]: the rank's groups
    wo_b: torch.Tensor  # E4M3 [5120, groups x 1024]
    wo_b_scales: torch.Tensor  # UE8M0 [5120, groups x 32]
    ffn_norm: torch.Tensor  # BF16 [5120]
    hc_ffn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    rope: torch.Tensor  # FP32 [positions, 64]: the layer's RoPE table
    inverse_rope: torch.Tensor  # FP32 [positions, 64]: its inverse
    # The chained MoE's tensors (CHAINED_MOE; else None): bind_moe's.
    moe: V41MoeWeights | None = None


@dataclass(frozen=True)
class V41MoeWeights:
    """One layer's MoE tensors the chained K2 reads in place."""

    gate: torch.Tensor  # BF16 [384, 5120]: the router gate
    bias: torch.Tensor  # FP32 [384]: its correction bias
    w_gu: torch.Tensor  # E4M3 [2 inter, 5120]: the shared gate rows, up rows
    w_gu_scales: torch.Tensor  # UE8M0 [2 inter, 160]
    w_down: torch.Tensor  # E4M3 [5120, inter]
    w_down_scales: torch.Tensor  # UE8M0 [5120, inter / 32]
    w13: torch.Tensor  # uint8 [384, 2560, 2 inter]: prepared MXFP4 gate/up
    w13_scale: torch.Tensor  # uint8 CDNA4-swizzled
    w2: torch.Tensor  # uint8 [384, inter / 2, 5120]: prepared MXFP4 down
    w2_scale: torch.Tensor  # uint8 CDNA4-swizzled


def bind_moe(ffn, tp: int, out: list[str]) -> V41MoeWeights | None:
    """The tensors of ``ffn`` (a loaded ``DeepseekV41MoE`` at MoE TP ``tp``)
    the chained K2 reads, appending to ``out`` why it cannot (then None):
    the BF16 gate with its correction bias and no hash table (the regular
    path's fused router GEMV + sqrt-softplus top-6), the shared expert's FP8
    gate/up and down with canonical scales, and the routed experts as the
    regular gfx950 MXFP4 MoE prepared them (finalized direct decode joined
    with ``torch.add``: no MegaMoE, Petit or deferred finalize)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims

    width = dims.inter(tp)
    before = len(out)
    gate = getattr(ffn, "gate", None)
    weight = getattr(gate, "weight", None)
    if weight is None or weight.dtype != torch.bfloat16:
        out.append("the router gate is not BF16 (the chained router reads BF16)")
    elif tuple(weight.shape) != (dims.ROUTED, HIDDEN) or not weight.is_contiguous():
        out.append(f"the router gate is not [{dims.ROUTED}, {HIDDEN}]")
    bias = getattr(gate, "e_score_correction_bias", None)
    if getattr(gate, "tid2eid", None) is not None:
        out.append("hash routing (the chained route is the learned gate's)")
    if bias is None or bias.dtype != torch.float32 or bias.numel() != dims.ROUTED:
        out.append("the router has no FP32 correction bias")
    for name in ("use_mega_moe", "use_gluon_petit", "petit_tp_attention"):
        if getattr(ffn, name, False):
            out.append(f"the MoE runs {name} (the chained MoE reproduces MoE TP)")
    shared = getattr(ffn, "shared_experts", None)
    gu = down = None
    if shared is None:
        out.append("no shared expert (the chained K2 joins one)")
    else:
        for name, proj in (
            ("gate_up", shared.gate_up_proj),
            ("down", shared.down_proj),
        ):
            method = getattr(proj, "quant_method", None)
            if (
                getattr(method, "prepared_weight_scales", None) is not None
                or getattr(method, "projection_weight_scales", None) is not None
            ):
                out.append(f"shared {name} holds prepared FP8 scales (another GEMM)")
        gu = _fp8_projection(
            shared.gate_up_proj, 2 * width, HIDDEN, "shared gate_up", out
        )
        down = _fp8_projection(shared.down_proj, HIDDEN, width, "shared down", out)
    experts = getattr(ffn, "experts", None)
    raw = None
    if experts is None or not hasattr(experts, "w13_weight_triton_tensor"):
        out.append("the routed experts are not the prepared gfx950 MXFP4 MoE")
    elif getattr(experts, "supports_deferred_cuda_finalize", False):
        out.append("the routed experts defer their finalize (another join)")
    else:
        from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import (
            _extract_gluon_raw_s,
            _extract_gluon_raw_w,
        )

        raw = (
            _extract_gluon_raw_w(experts.w13_weight_triton_tensor),
            _extract_gluon_raw_s(experts.w13_precision_config.b_mx_scale),
            _extract_gluon_raw_w(experts.w2_weight_triton_tensor),
            _extract_gluon_raw_s(experts.w2_precision_config.b_mx_scale),
        )
        if raw[0].shape[0] != dims.ROUTED or raw[0].shape[2] != 2 * width:
            out.append(f"the expert gate/up is not [{dims.ROUTED}, *, {2 * width}]")
        if raw[2].shape[0] != dims.ROUTED or raw[2].shape[2] != HIDDEN:
            out.append(f"the expert down is not [{dims.ROUTED}, *, {HIDDEN}]")
    if len(out) > before:
        return None
    return V41MoeWeights(
        gate=weight,
        bias=bias,
        w_gu=gu[0],
        w_gu_scales=gu[1],
        w_down=down[0],
        w_down_scales=down[1],
        w13=raw[0],
        w13_scale=raw[1],
        w2=raw[2],
        w2_scale=raw[3],
    )


def bind_layer(layer) -> V41LayerWeights:
    """The tensors of ``layer`` (a loaded ``DeepseekV41DecoderLayer`` at
    TP4 or TP2) that the launches read.

    Raises:
        NoMonokernel: A tensor is not in the layout the kernels read.
    """
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims

    attn = layer.attn
    tp = layer_tp(attn.n_local_heads)
    if tp is None:
        served = " or ".join(str(TOTAL_HEADS // t) for t in SERVED_TP)
        raise NoMonokernel(f"{attn.n_local_heads} heads a rank (the kernels: {served})")
    d = dims.tp(tp)
    out: list[str] = []
    if attn.n_kernel_heads != HEADS_PADDED:
        out.append(
            f"{attn.n_kernel_heads} padded query heads (the kernels: {HEADS_PADDED})"
        )
    if attn.fused_q_weight is not None:
        out.append("the fused-decode attention weights are prepared")
    if attn.wo_a_fp8:
        out.append("wo_a is FP8 (K2's wo_a stage reads the BF16 wo_a)")
    # The front's and wo_b's GEMVs reproduce the regular decode GEMM on
    # canonical scales; a projection holding prepared (swizzled or packed)
    # scales runs another GEMM on the regular path.
    projections = [("wq_a_wkv", attn.wq_a_wkv), ("wq_b", attn.wq_b)]
    projections.append(("wo_b", attn.wo_b))
    if attn.indexer is not None:
        projections.append(("indexer wq_b", attn.indexer.wq_b))
    for name, proj in projections:
        method = proj.quant_method
        if (
            getattr(method, "prepared_weight_scales", None) is not None
            or getattr(method, "projection_weight_scales", None) is not None
        ):
            out.append(f"{name} holds prepared FP8 scales (another GEMM)")
    if getattr(layer.ffn, "owns_ep_communication", False):
        out.append("the MoE owns its EP communication")
    qkv = _fp8_projection(attn.wq_a_wkv, QKV_N, HIDDEN, "wq_a_wkv", out)
    wq_b = _fp8_projection(attn.wq_b, d.q_rows, Q_RANK, "wq_b", out)
    wo_b = _fp8_projection(attn.wo_b, HIDDEN, d.o_rows, "wo_b", out)
    wo_a = attn.wo_a.weight
    if wo_a.dtype != torch.bfloat16 or tuple(wo_a.shape) != (d.o_rows, d.group_k):
        out.append(f"wo_a is not BF16 [{d.o_rows}, {d.group_k}]")
    moe = bind_moe(layer.ffn, tp, out) if CHAINED_MOE else None
    if out:
        raise NoMonokernel(*out)
    attn.rotary_emb._prepare_cache(wo_a.device)
    return V41LayerWeights(
        attn_norm=layer.attn_norm.weight,
        hc_attn=(layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base),
        wqkv=qkv[0],
        wqkv_scales=qkv[1],
        q_norm=attn.q_norm.weight,
        kv_norm=attn.kv_norm.weight,
        wq_b=wq_b[0],
        wq_b_scales=wq_b[1],
        wo_a=wo_a.view(d.groups, d.o_rows // d.groups, d.group_k),
        wo_b=wo_b[0],
        wo_b_scales=wo_b[1],
        ffn_norm=layer.ffn_norm.weight,
        hc_ffn=(layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base),
        rope=attn.rotary_emb.cos_sin_cache,
        inverse_rope=attn.rotary_emb.inverse_cos_sin_cache,
        moe=moe,
    )


def paged(cache: torch.Tensor, record: int) -> torch.Tensor:
    """``[pages, 64, record]`` view of a cache field that the pool may give
    with its page axis folded into rows (then dense) or as pages, which may
    be padded: the K1 front writes SWA records at the view's page stride
    (``stride(0)``)."""
    if cache.dim() == 2 and cache.shape[1] == record and cache.is_contiguous():
        return cache.view(-1, PAGE_ROWS, record)
    if cache.dim() == 3 and tuple(cache.shape[1:]) == (PAGE_ROWS, record):
        return cache
    raise RuntimeError(
        f"a DeepSeek V4.1 cache field of shape {tuple(cache.shape)} is not "
        f"{PAGE_ROWS}-row pages of {record} B records"
    )


def forward_chain(rows: int, ctx: ForwardContext) -> int | None:
    """The tokens a request (``Plan.chain``) of a forward of ``rows`` token
    rows a rank that the monokernels serve, else None (fixed per graph).

    Served: decode (one token a request) and DSpark verify (``VERIFY_CHAIN``
    tokens a request, request-major) steps of at most ``SERVED_MAX_ROWS``
    rows, padded graph rows included, without a model query shard.
    """
    mode = ctx.forward_mode
    if (
        mode is None
        or not mode.is_decode()
        or ctx.query_shard is not None
        or ctx.bs < 1
        or not 1 <= rows <= SERVED_MAX_ROWS
        or rows % ctx.bs
    ):
        return None
    chain = rows // ctx.bs
    return chain if chain in (1, VERIFY_CHAIN) else None


class _Buffers:
    """The launches' outputs and scratch at ``MAX_ROWS`` rows, shared by every
    layer (the layers run one after another). Two copies of the residual
    and of the seam mixes alternate: K1 reads K2's (the previous layer's)
    and writes its own, K2 the reverse, so no launch writes what it reads.
    Each buffer is flat; :meth:`rows` views its leading rows."""

    def __init__(self, device: torch.device, tp: int) -> None:
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
            dims,
            front,
            seam,
            wo,
        )

        R = MAX_ROWS
        o_rows = dims.tp(tp).o_rows  # wo_a's columns (wo_b's K) a rank
        bf16, f32, u8 = torch.bfloat16, torch.float32, torch.uint8

        def make(numel, dtype):
            return torch.zeros(numel, dtype=dtype, device=device)

        self.mix_splits = int(seam.MIX_SPLITS)
        self.flat = {
            # K1 seam (attention) and K2 seam (FFN) outputs.
            "res_attn": make(R * HC * HIDDEN, bf16),
            "res_ffn": make(R * HC * HIDDEN, bf16),
            "lin": make(R * HIDDEN, bf16),
            "attn_in": make(R * HIDDEN, bf16),
            "attn_codes": make(R * HIDDEN, u8),
            "attn_scales": make(R * HIDDEN // 32, u8),
            "ffn_in": make(R * HIDDEN, bf16),
            "ffn_codes": make(R * HIDDEN, u8),
            "ffn_scales": make(R * HIDDEN // 32, u8),
            "projection": make(self.mix_splits * R * 24, f32),
            "square_sum": make(self.mix_splits * R, f32),
            "attn_pre": make(R * HC, f32),
            "attn_post": make(R * HC, f32),
            "attn_comb": make(R * HC * HC, f32),
            "ffn_pre": make(R * HC, f32),
            "ffn_post": make(R * HC, f32),
            "ffn_comb": make(R * HC * HC, f32),
            # K1 front.
            "qkv_partial": make(front.MAX_SPLITS * R * QKV_N, f32),
            "qr": make(R * Q_RANK, bf16),
            "q_codes": make(R * Q_RANK, u8),
            "q_scales": make(R * Q_RANK // 32, u8),
            # Padded heads are never written: they stay zero, as the regular
            # rope_pad_query leaves them.
            "q": make(R * HEADS_PADDED * HEAD_DIM, bf16),
            # K2.
            "attn_out": make(R * HEADS_PADDED * HEAD_DIM, bf16),
            "attn_lse": make(R * MAX_ATTN_SPLITS * HEADS_PADDED * 2, f32),
            "attn_acc": make(R * MAX_ATTN_SPLITS * HEADS_PADDED * HEAD_DIM, f32),
            "attn_max": make(R * MAX_ATTN_SPLITS * HEAD_DIM, f32),
            "attn_split_flags": make(R * MAX_ATTN_SPLITS, torch.int32),
            "attn_block_flags": make(R * HEADS_PADDED, torch.int32),
            "woa_partial": make(wo.WOA_MAX_SPLITS * R * o_rows, f32),
            "woa_codes": make(R * o_rows, u8),
            "woa_scales": make(R * o_rows // 32, u8),
            "wob_partial": make(wo.MAX_SPLITS * R * HIDDEN, f32),
            "wob_out": make(R * HIDDEN, bf16),
            "reduced": make(R * HIDDEN, bf16),
        }
        if CHAINED_MOE:
            self.flat.update(_moe_flat(device, tp, make))
            from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
                empty_swizzled_cdna4_mxfp4_scale,
            )

            width = dims.inter(tp)
            # The CDNA4-swizzled activation scales at MAX_ROWS rows: a launch
            # of fewer rows writes and reads them with these strides
            # (experts.stride_table), within the one launch.
            self.q_hidden_scale = empty_swizzled_cdna4_mxfp4_scale(
                R, HIDDEN // 32, device=device
            )
            self.q_inter_scale = empty_swizzled_cdna4_mxfp4_scale(
                R * dims.TOPK, width // 32, device=device
            )

    def view(self, name: str, *shape: int) -> torch.Tensor:
        n = 1
        for s in shape:
            n *= s
        return self.flat[name][:n].view(*shape)


class DeepseekV41MonokernelState(MonokernelState):
    """:class:`MonokernelState` for DeepSeek V4.1: the mailbox scratch on the
    Iris heap and the peers' heap bases (K2's attention all-reduce), the
    shared launch buffers, the launch-tag table, each layer's K2 seam
    operand table, and the step's decode window (made once a step).

    Args:
        layers: The packed layers (``DeepseekV41MonokernelLayer`` with
            ``weights`` bound).
        group: The attention TP device process group (``tp`` ranks).
        rank: This process's rank in it.
        tp: The attention TP (``SERVED_TP``), the all-reduces' ranks.
    """

    def __init__(self, layers, group, rank: int, tp: int) -> None:
        from tokenspeed_kernel.ops.communication.iris import iris_symmetric_heap

        if tp not in SERVED_TP:
            raise ValueError(f"no DeepSeek V4.1 monokernel at TP{tp}")
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        context, iris_group = iris_symmetric_heap(group, rank, device)
        # Nothing clears the scratch: the tags make old pairs stale.
        super().__init__(context.zeros((scratch_pairs(tp),), dtype=torch.int64))
        self.rank = rank
        self.tp = tp
        self.bases = iris_group.bases.to(device)
        iris_group.finish_prepare()
        self.buffers = _Buffers(device, tp)
        slots = LAUNCHES_A_LAYER * len(layers)
        # A launch's tag is launch_tag(tags[slot]) = tags[slot] * LAYER_SLOTS
        # + 1: unique over the step's launches, and finish_step moves every
        # slot by ``slots`` inside the graph, so no tag repeats in 2**32 /
        # LAYER_SLOTS launches.
        self.tag_slots = slots
        self.tags = torch.arange(slots, dtype=torch.int32, device=device)
        self.seam_tables = {
            layer.layer_id: self.ffn_seam_table(layer.weights) for layer in layers
        }
        # The chained MoE's operand tables (CHAINED_MOE), one a layer.
        self.moe_tables = {
            layer.layer_id: self.moe_table(layer.weights)
            for layer in layers
            if layer.weights.moe is not None
        }
        # The step's decode window (SWA write slots, read slots and lengths),
        # made by the first launching layer; start_step resets it.
        self.window: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        # K2i's mailbox scratch (K2I): local (K2i makes no peer traffic),
        # shared by the index sources, whose launches carry their layer's
        # K1 tag; nothing clears it.
        self.k2i_scratch = k2i_scratch(device) if K2I else None

    def start_step(self) -> None:
        super().start_step()
        self.window = None

    def finish_step(self) -> torch.Tensor | None:
        if self.launched:
            self.tags.add_(self.tag_slots)
        return super().finish_step()

    def tag(self, layer_id: int, launch: int) -> torch.Tensor:
        """The device step word of launch ``launch`` (0: K1, 1: K2) of layer
        ``layer_id`` (a view: graph safe)."""
        slot = LAUNCHES_A_LAYER * layer_id + launch
        return self.tags[slot : slot + 1]

    def ffn_seam_table(self, w: V41LayerWeights) -> torch.Tensor:
        """K2's FFN seam operands (``seam.SeamOperands``) of a layer as the
        device address table the launch reads. Every entry is a fixed
        address (a flat buffer or a weight), so one table serves every row
        count and every graph."""
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import seam

        b = self.buffers.flat
        return seam.operand_table(
            (
                b["reduced"],
                b["res_attn"],
                b["attn_post"],
                b["attn_comb"],
                b["attn_pre"],
                w.ffn_norm,
                b["res_ffn"],
                b["lin"],
                b["ffn_in"],
                b["ffn_codes"],
                b["ffn_scales"],
                *w.hc_ffn,
                b["projection"],
                b["square_sum"],
                b["ffn_pre"],
                b["ffn_post"],
                b["ffn_comb"],
            )
        )

    def moe_table(self, w: V41LayerWeights) -> torch.Tensor:
        """K2's chained-MoE operands (``k2.MOE_OPERANDS``) of a layer as the
        device address table the launch reads: the FFN seam's outputs, the
        layer's MoE weights and the state's MoE buffers, all fixed
        addresses, so one table serves every row count and every graph."""
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
            experts,
            k2,
        )

        b = self.buffers
        f = b.flat
        m = w.moe
        strides = torch.tensor(
            experts.stride_table(
                b.q_hidden_scale, m.w13, m.w13_scale, b.q_inter_scale, m.w2, m.w2_scale
            ),
            dtype=torch.int32,
            device=f["moe_out"].device,
        )
        # The table holds the address only: keep the stride table alive.
        self.moe_strides = getattr(self, "moe_strides", []) + [strides]
        return k2.moe_operand_table(
            (
                f["ffn_in"],
                f["ffn_codes"],
                f["ffn_scales"],
                m.gate,
                f["router_partial"],
                m.bias,
                f["topk_weights"],
                f["topk_ids"],
                m.w_gu,
                m.w_gu_scales,
                f["gu_partial"],
                f["act_codes"],
                f["act_scales"],
                m.w_down,
                m.w_down_scales,
                f["shared_out"],
                f["q_hidden"],
                b.q_hidden_scale,
                m.w13,
                m.w13_scale,
                f["q_inter"],
                b.q_inter_scale,
                m.w2,
                m.w2_scale,
                f["moe_out"],
                strides,
                f["moe_reduced"],
            )
        )

    def decode_window(self, backend, positions, requests, mode):
        """The step's ``(swa_write_slots int64 [R], swa_read_slots,
        swa_read_lens)``, made once a step."""
        if self.window is None:
            window = backend.monokernel_decode_window(positions, requests, mode)
            if window is None:
                raise RuntimeError(
                    "a DeepSeek V4.1 monokernel step without the canonical "
                    "decode window"
                )
            write, read, lens = window
            self.window = (write.to(torch.int64), read, lens)
        return self.window


def k2i_scratch(device) -> torch.Tensor:
    """K2i's mailbox scratch for every launch of up to ``MAX_ROWS`` rows."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2i

    return torch.zeros(k2i.scratch_pairs(MAX_ROWS), dtype=torch.int64, device=device)


def _moe_flat(device, tp: int, make) -> dict:
    """The chained MoE's flat buffers at ``MAX_ROWS`` rows (``k2.MOE_OPERANDS``'
    launch scratch and outputs)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        dims,
        route,
        shared,
    )

    R = MAX_ROWS
    width = dims.inter(tp)
    bf16, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    sh_splits = max(shared.gate_up_splits(r, width) for r in range(1, R + 1))
    return {
        "router_partial": make(route.SPLITS * R * dims.ROUTED, f32),
        "topk_weights": make(R * dims.TOPK, f32),
        "topk_ids": make(R * dims.TOPK, torch.int32),
        "gu_partial": make(sh_splits * R * 2 * width, f32),
        "act_codes": make(R * width, u8),
        "act_scales": make(R * width // 32, u8),
        "shared_out": make(R * HIDDEN, bf16),
        "q_hidden": make(R * HIDDEN // 2, u8),
        "q_inter": make(R * dims.TOPK * width // 2, u8),
        "moe_out": make(R * HIDDEN, bf16),
        "moe_reduced": make(R * HIDDEN, bf16),
    }


def _k2_plans(rows: int, tp: int):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims, k2

    d = dims.tp(tp)
    plans = []
    for global_width in (0, 512):
        try:
            plans.append(
                k2.attn_wo_plan(
                    rows,
                    HEADS_PADDED,
                    128,
                    global_width,
                    d.groups,
                    d.o_rows,
                    world=tp,
                    ffn_seam=True,
                    live_heads=d.heads,
                    fused_attn=FUSED_ATTN,
                    **_moe_args(tp),
                )
            )
        except ValueError:
            pass
    return plans


def _moe_args(tp: int) -> dict:
    """``k2.attn_wo_plan`` / ``attn_wo_constants``' chained-MoE arguments
    (none when ``CHAINED_MOE`` is off)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims

    return dict(moe=True, inter=dims.inter(tp)) if CHAINED_MOE else {}


def scratch_pairs(tp: int) -> int:
    """The int64 mailbox pairs the largest launch of up to ``MAX_ROWS`` rows
    uses at attention TP ``tp`` (K1 and K2 share one scratch: they never run
    at once)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import dims, k1

    d = dims.tp(tp)
    pairs = 0
    for rows in range(1, MAX_ROWS + 1):
        pairs = max(pairs, k1.k1_plan(rows, d.heads).scratch_pairs)
        pairs = max(pairs, k1.front_plan(rows, d.heads).scratch_pairs)
        for plan in _k2_plans(rows, tp):
            pairs = max(pairs, plan.scratch_pairs)
    return pairs


def heap_bytes(tp: int) -> int:
    """The Iris heap bytes the state allocates at attention TP ``tp`` (the
    scratch)."""
    from tokenspeed_kernel.ops.communication.iris import iris_heap_bytes

    return iris_heap_bytes((scratch_pairs(tp),), torch.int64)


class DeepseekV41MonokernelLayer(MonokernelLayer):
    """A DeepSeek V4.1 decoder layer that runs a decode / verify step of at
    most ``SERVED_MAX_ROWS`` rows with the monokernels (module docstring) and every
    other forward with the regular ``DeepseekV41DecoderLayer`` code. Put it
    before ``DeepseekV41DecoderLayer`` in the bases."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Set by enable_decode_monokernels after loading.
        self.weights: V41LayerWeights | None = None

    def prepare_monokernel(self) -> None:
        """Bind the layer's tensors (``weights``). Raises NoMonokernel."""
        self.weights = bind_layer(self)
        # The 64-head sink K2 reads, made now: it cannot be made in a capture.
        self.attn._kernel_attn_sink()

    def launch_chain(self, rows: int, ctx: ForwardContext) -> int | None:
        chain = forward_chain(rows, ctx)
        if chain is None:
            return None
        from tokenspeed.runtime.models.deepseek_v41 import _row_plan

        plan = _row_plan(self.layer_id, self.ced_decoder_start, ctx)
        # The launches read a position and an SWA slot for every row, so the
        # backend's rows must be the forward's (graph padding included).
        if (
            plan.keep_rows is not None
            or plan.source_shard is not None
            or plan.source is not plan.query
            or plan.source.positions.numel() != rows
        ):
            return None
        return chain

    def forward(
        self,
        hidden_states,
        pre_mix,
        positions,
        image_mask,
        ctx,
        *,
        pending_post,
        allow_ffn_reduce_fusion: bool,
        capture_input: bool,
    ):
        chain = (
            self.launch_chain(hidden_states.shape[0], ctx)
            if image_mask is None and ctx.forward_mode is not None
            else None
        )
        if chain is None:
            return super(MonokernelLayer, self).forward(
                hidden_states,
                pre_mix,
                positions,
                image_mask,
                ctx,
                pending_post=pending_post,
                allow_ffn_reduce_fusion=allow_ffn_reduce_fusion,
                capture_input=capture_input,
            )
        if self.monokernel_state is None:
            raise RuntimeError(
                f"{type(self).__name__} {self.layer_id}: a decode step before "
                "prepare_communication_runtime made the monokernel state"
            )
        self.monokernel_state.launched = True
        return self._decode(
            chain,
            hidden_states=hidden_states,
            pre_mix=pre_mix,
            pending_post=pending_post,
            ctx=ctx,
            capture_input=capture_input,
        )

    def _settle(self, hidden_states, pre_mix, pending_post, rows: int):
        """The attention seam with the regular kernels, for an input whose
        post is settled already or still owes its reduction: the settled
        streams, the normed input's codes and scales, and the seam's mixes,
        written into the K1 buffers."""
        from tokenspeed.runtime.models.deepseek_v41 import (
            _v41_hc_input_fp8,
            v41_hc_mixes,
        )

        b = self.monokernel_state.buffers
        if pending_post is None:
            residual = hidden_states
        elif pending_post.reduce_group is not None:
            raise RuntimeError(
                "a monokernel layer got an unreduced pending post: every layer "
                "of a step launches, and launches reduce their MoE output"
            )
        else:
            residual = pending_post.finish(hidden_states)
        pre, post, comb = v41_hc_mixes(
            residual,
            *self.weights.hc_attn,
            self.norm_eps,
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )
        x, codes, scales = _v41_hc_input_fp8(residual, pre_mix, self.attn_norm)
        b.view("res_attn", rows, HC, HIDDEN).copy_(residual)
        b.view("attn_in", rows, HIDDEN).copy_(x)
        b.view("attn_codes", rows, HIDDEN).copy_(codes.view(torch.uint8))
        b.view("attn_scales", rows, HIDDEN // 32).copy_(scales.view(torch.uint8))
        b.view("attn_pre", rows, HC).copy_(pre)
        b.view("attn_post", rows, HC).copy_(post.reshape(rows, HC))
        b.view("attn_comb", rows, HC, HC).copy_(comb.reshape(rows, HC, HC))

    def _front_operands(self, rows: int, positions, slots, swa_cache):
        b = self.monokernel_state.buffers
        w = self.weights
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front

        return (
            b.view("attn_codes", rows, HIDDEN).view(torch.float8_e4m3fn),
            b.view("attn_scales", rows, HIDDEN // 32),
            w.wqkv,
            w.wqkv_scales,
            b.view("qkv_partial", front.qkv_splits(rows), rows, QKV_N),
            w.q_norm,
            b.view("qr", rows, Q_RANK),
            b.view("q_codes", rows, Q_RANK).view(torch.float8_e4m3fn),
            b.view("q_scales", rows, Q_RANK // 32),
            w.kv_norm,
            positions,
            w.rope,
            swa_cache.view(swa_cache.shape[0], -1),
            slots,
            w.wq_b,
            w.wq_b_scales,
            b.view("q", rows, HEADS_PADDED, HEAD_DIM),
        )

    def _k1(self, rows, hidden_states, pre_mix, pending_post, positions, slots, cache):
        """K1: the seam (or the regular seam on a settled input) and the
        attention front."""
        from tokenspeed_kernel_amd._extern import extern_compile_options
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
            front,
            k1,
            seam,
        )

        state = self.monokernel_state
        b = state.buffers
        heads = self.attn.n_local_heads
        eps = self.norm_eps
        operands = self._front_operands(rows, positions, slots, cache)
        num_pages = cache.shape[0]
        step = state.tag(self.layer_id, 0)
        if pending_post is None or pending_post.reduce_group is not None:
            self._settle(hidden_states, pre_mix, pending_post, rows)
            plan = k1.front_plan(rows, heads)
            k1.front_kernel[(plan.grid,)](
                state.scratch,
                step,
                operands,
                num_pages,
                cache.stride(0),
                None,
                plan.key,
                self.attn.q_norm.variance_epsilon,
                self.attn.kv_norm.variance_epsilon,
                front.qkv_splits(rows),
                HEADS_PADDED,
                num_warps=front.NUM_WARPS,
                **extern_compile_options(),
            )
            return
        splits = int(seam.MIX_SPLITS)
        seam_operands = (
            pending_post.x,
            hidden_states,
            pending_post.post.reshape(rows, HC),
            pending_post.comb.reshape(rows, HC, HC),
            pre_mix,
            self.weights.attn_norm,
            b.view("res_attn", rows, HC, HIDDEN),
            b.view("lin", rows, HIDDEN),
            b.view("attn_in", rows, HIDDEN),
            b.view("attn_codes", rows, HIDDEN).view(torch.float8_e4m3fn),
            b.view("attn_scales", rows, HIDDEN // 32),
            *self.weights.hc_attn,
            b.view("projection", splits, rows, 24),
            b.view("square_sum", splits, rows),
            b.view("attn_pre", rows, HC),
            b.view("attn_post", rows, HC),
            b.view("attn_comb", rows, HC, HC),
        )
        plan = k1.k1_plan(rows, heads)
        k1.k1_kernel[(plan.grid,)](
            state.scratch,
            step,
            seam_operands,
            operands,
            num_pages,
            cache.stride(0),
            None,
            plan.key,
            eps,
            self.hc_eps,
            self.hc_sinkhorn_iters,
            front.qkv_splits(rows),
            HEADS_PADDED,
            num_warps=front.NUM_WARPS,
            **extern_compile_options(),
        )

    def _selection(self, rows, positions, requests, ctx, backend):
        """Between K1 and K2, the regular code: the KV owner's compressor
        write, the indexer on an index source, and the global selection
        ``(global_slots, global_lens)`` (None on an SWA-only layer)."""
        attn = self.attn
        mode = ctx.forward_mode
        b = self.monokernel_state.buffers
        x = b.view("attn_in", rows, HIDDEN)
        if attn.is_kv_source:
            attn._write_global_kv(x, positions, requests, backend, mode, key_rows=None)
        if attn.compress_ratio == 0:
            return None
        index_q = index_weights = None
        if attn.indexer is not None and backend.indexer_needs_scores(
            self.layer_id, positions, requests, mode
        ):
            from tokenspeed.runtime.models.deepseek_v41 import (
                _ReferenceFp8LinearMethod,
            )

            # As the regular attention: the indexer's FP8 up-projection
            # shares wq_b's quantized q latent, else it takes the BF16 one.
            if isinstance(attn.indexer.wq_b.quant_method, _ReferenceFp8LinearMethod):
                q_input = b.view("q_codes", rows, Q_RANK).view(torch.float8_e4m3fn)
                q_scale = b.view("q_scales", rows, Q_RANK // 32)
            else:
                q_input, q_scale = b.view("qr", rows, Q_RANK), None
            index_q, index_weights = attn.indexer(
                x, q_input, q_scale, positions, attn.rotary_emb
            )
        extra = {}
        if K2I and index_q is not None:
            state = self.monokernel_state
            extra["index_topk"] = functools.partial(
                k2i_index_topk,
                state.k2i_scratch,
                state.tag(self.layer_id, 0),
                forward_chain(rows, ctx) or 1,
            )
        return backend.select_global(
            self.layer_id,
            index_q,
            index_weights,
            positions,
            requests,
            mode,
            None,
            projected_partition=None,
            query_shard=None,
            **extra,
        )

    def _k2(self, rows, positions, swa_cache, read_slots, read_lens, selection, glob):
        """K2: attention, wo_a, wo_b, the attention all-reduce and the FFN
        seam, on the attention TP ranks."""
        from tokenspeed_kernel_amd._extern import extern_compile_options
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
            attn,
            dims,
            k2,
        )

        state = self.monokernel_state
        b = state.buffers
        w = self.weights
        d = dims.tp(state.tp)
        with_global = selection is not None
        global_slots, global_lens = selection if with_global else (None, None)
        swa_width = read_slots.shape[1]
        global_width = global_slots.shape[1] if with_global else 0
        constants = k2.attn_wo_constants(
            rows,
            HEADS_PADDED,
            swa_width,
            global_width,
            d.groups,
            d.o_rows,
            state.rank,
            state.tp,
            True,
            self.norm_eps,
            self.hc_eps,
            live_heads=d.heads,
            fused_attn=FUSED_ATTN,
            **_moe_args(state.tp),
        )
        splits, head_blocks = constants["SPLITS"], constants["HEAD_BLOCKS"]
        plan = k2.attn_wo_plan(
            rows,
            HEADS_PADDED,
            swa_width,
            global_width,
            d.groups,
            d.o_rows,
            world=state.tp,
            ffn_seam=True,
            live_heads=d.heads,
            fused_attn=FUSED_ATTN,
            **_moe_args(state.tp),
        )
        q = b.view("q", rows, HEADS_PADDED, HEAD_DIM)
        out = b.view("attn_out", rows, HEADS_PADDED, HEAD_DIM)
        if not with_global:
            glob, global_slots, global_lens = swa_cache, read_slots, read_lens
        operands = (
            q,
            swa_cache,
            read_slots,
            read_lens,
            glob,
            global_slots,
            global_lens,
            self.attn._kernel_attn_sink(),
            out,
            b.view("attn_lse", rows, splits, HEADS_PADDED, 2),
            b.view("attn_acc", rows, splits, HEADS_PADDED, HEAD_DIM),
            b.view("attn_max", rows, splits, HEAD_DIM),
            b.view("attn_split_flags", rows, splits),
            b.view("attn_block_flags", rows, head_blocks),
            positions,
            w.inverse_rope,
        )
        cols = d.o_rows
        codes = b.view("woa_codes", rows, cols).view(torch.float8_e4m3fn)
        scales = b.view("woa_scales", rows, cols // 32)
        woa_operands = (
            out,
            w.wo_a,
            b.view("woa_partial", constants["WOA_SPLITS"], rows, cols),
            codes,
            scales,
        )
        wo_operands = (
            codes,
            scales,
            w.wo_b,
            w.wo_b_scales,
            b.view("wob_partial", constants["WO_SPLITS"], rows, HIDDEN),
            b.view("wob_out", rows, HIDDEN),
        )
        k2.attn_wo_kernel[(plan.grid,)](
            state.scratch,
            state.tag(self.layer_id, 1),
            operands,
            woa_operands,
            wo_operands,
            state.bases,
            b.view("reduced", rows, HIDDEN),
            state.seam_tables[self.layer_id],
            None,
            q.stride(0),
            q.stride(1),
            swa_cache.stride(0),
            read_slots.stride(0),
            swa_width,
            glob.stride(0) if with_global else 0,
            global_slots.stride(0) if with_global else 0,
            global_width,
            out.stride(0),
            out.stride(1),
            HEAD_DIM**-0.5,
            swa_cache.shape[0] * PAGE_ROWS,
            glob.shape[0] * PAGE_ROWS if with_global else 0,
            HEADS_PADDED,
            w.inverse_rope.stride(0),
            PLAN=plan.key,
            **constants,
            moe_table=state.moe_tables.get(self.layer_id),
            num_warps=attn.NUM_WARPS,
            **extern_compile_options(),
        )

    def _decode(
        self, chain, *, hidden_states, pre_mix, pending_post, ctx, capture_input
    ):
        from tokenspeed.runtime.models.deepseek_v41 import V41HCPost, _row_plan

        del chain  # rows are request-major; the kernels need only the rows
        state = self.monokernel_state
        b = state.buffers
        rows = hidden_states.shape[0]
        backend = ctx.attn_backend
        meta = _row_plan(self.layer_id, self.ced_decoder_start, ctx).source
        positions, requests = meta.positions, meta.request_indices
        write_slots, read_slots, read_lens = state.decode_window(
            backend, positions, requests, ctx.forward_mode
        )
        swa_cache, global_cache = backend.monokernel_layer_caches(self.layer_id)
        swa_cache = paged(swa_cache, SWA_RECORD)
        if global_cache is not None:
            global_cache = paged(global_cache, GLOBAL_RECORD)
        self._k1(
            rows,
            hidden_states,
            pre_mix,
            pending_post,
            positions,
            write_slots,
            swa_cache,
        )
        residual = b.view("res_attn", rows, HC, HIDDEN)
        captured = residual.mean(dim=1) if capture_input else None
        selection = self._selection(rows, positions, requests, ctx, backend)
        self._k2(
            rows, positions, swa_cache, read_slots, read_lens, selection, global_cache
        )
        if CHAINED_MOE:
            # K2 ran the MoE and its all-reduce (k2.attn_wo_plan(moe=True)).
            moe = b.view("moe_reduced", rows, HIDDEN)
        else:
            # The regular MoE on K2's FFN input, reduced over the MoE group.
            moe = self._forward_ffn(
                b.view("ffn_in", rows, HIDDEN), None, ctx, defer_reduce=False
            )
        return (
            b.view("res_ffn", rows, HC, HIDDEN),
            b.view("ffn_pre", rows, HC),
            V41HCPost(
                moe,
                b.view("ffn_post", rows, HC),
                b.view("ffn_comb", rows, HC, HC),
                None,
            ),
            captured,
        )


def enable_decode_monokernels(model) -> None:
    """Pack the monokernel layers of ``model`` (a ``DeepseekV41Model`` built
    with :class:`DeepseekV41MonokernelLayer`) after loading, and reserve the
    state's Iris heap bytes. Without monokernel layers this does nothing.

    Raises:
        ValueError: The layout or a layer cannot be served; the error names
            every layer with its reasons.
    """
    from tokenspeed_kernel.platform import current_platform

    layers = model.layers
    if not any(isinstance(layer, MonokernelLayer) for layer in layers):
        return
    common = model_reasons(
        model.config, model.mapping, is_gfx950=current_platform().is_cdna4
    )
    unserved: dict[int, list[str]] = {}
    for index, layer in enumerate(layers):
        if common:
            unserved[index] = common
            continue
        try:
            layer.prepare_monokernel()
        except NoMonokernel as error:
            unserved[index] = error.reasons
    if unserved:
        raise ValueError(unserved_error(type(model).__name__, unserved))
    from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap

    reserve_iris_heap("deepseek_v41_monokernel", heap_bytes(model.mapping.attn.tp_size))
    logger.info(
        f"Decode monokernel: all {len(layers)} {type(model).__name__} layers "
        + (
            "(K1 + K2 a layer, the MoE chained into K2; "
            if CHAINED_MOE
            else "(K1 + K2 a layer, the MoE on the regular kernels; "
        )
        + (
            "K2i scores and selects on the index sources)"
            if K2I
            else "the indexer keeps the regular kernels)"
        )
    )


def prepare_monokernel_state(model, group, rank: int) -> None:
    """Give ``model``'s packed layers and the model one
    :class:`DeepseekV41MonokernelState` on the Iris heap of ``group`` (the
    attention TP device process group, ``rank`` this process's rank in it).
    Call once the Iris heap exists and before graph capture."""
    if model.monokernel_state is not None:
        return
    layers = [layer for layer in model.layers if isinstance(layer, MonokernelLayer)]
    if not layers:
        return
    state = DeepseekV41MonokernelState(
        layers, group, rank, layer_tp(layers[0].attn.n_local_heads)
    )
    for layer in layers:
        layer.monokernel_state = state
    model.monokernel_state = state


__all__ = [
    "CHAINED_MOE",
    "K2I",
    "MAX_ROWS",
    "SERVED_MAX_ROWS",
    "DeepseekV41MonokernelLayer",
    "DeepseekV41MonokernelState",
    "V41LayerWeights",
    "V41MoeWeights",
    "bind_layer",
    "bind_moe",
    "enable_decode_monokernels",
    "forward_chain",
    "k2i_index_topk",
    "k2i_scratch",
    "layer_tp",
    "model_reasons",
    "prepare_monokernel_state",
]
