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

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32, mm_mxfp8_swiglu_quantize_fp8
from tokenspeed_kernel.ops.moe import (
    EplbDispatch,
    ExpertDispatch,
    MaskedGateRouting,
    MegaMoEStagingBuffers,
)
from tokenspeed_kernel.ops.moe import amd_reference_decode as reference_decode
from tokenspeed_kernel.ops.moe import (
    dispatch_topk_ids_hashed,
    joint_decode,
    joint_prompt,
    moe_topk,
    replica_hash_salt,
)
from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import pdl_enabled
from torch import nn
from transformers import PretrainedConfig

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_step import get_is_capture_mode
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.topk import (
    ExpertLocationDispatchInfo,
    StandardTopKOutput,
    TopK,
    TopKOutput,
    record_expert_load,
    simulated_router_logits,
    topk_ids_logical_to_physical,
)
from tokenspeed.runtime.layers.moe.utils import RoutingMethodType, get_moe_backend
from tokenspeed.runtime.layers.quantization import Fp8Config, Mxfp4Config
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask, LayerExpertLoad
from tokenspeed.runtime.moe.expert_location import get_global_expert_location_metadata
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

logger = logging.getLogger(__name__)


def _deepseek_v4_mega_moe_max_num_tokens() -> int:
    override = int(
        global_server_args_dict.get("deepseek_v4_mega_moe_max_num_tokens", 0) or 0
    )
    if override > 0:
        return override

    candidates = [
        global_server_args_dict.get("chunked_prefill_size", 0),
        global_server_args_dict.get("prefill_graph_max_tokens", 0),
        global_server_args_dict.get("max_cudagraph_capture_size", 0),
        global_server_args_dict.get("max_num_seqs", 0),
    ]
    return max([int(value or 0) for value in candidates] + [1])


def _random_expert_ids(
    param: torch.Tensor, generator: torch.Generator, num_experts: int
) -> None:
    """Give each token distinct experts, chosen uniformly at random."""
    scores = torch.rand(
        param.shape[0], num_experts, generator=generator, device=param.device
    )
    param.data.copy_(scores.topk(param.shape[1], dim=1).indices)


@dataclass(frozen=True)
class V41GateRows:
    """Per-stage inputs shared by the V4.1 layers using masked MegaGate."""

    valid: torch.Tensor
    random_rank: int | None
    single_replica_counts: torch.Tensor | None

    def routing(
        self, placement: ExpertLocationDispatchInfo | None
    ) -> MaskedGateRouting:
        dispatch = None
        if placement is not None:
            if self.random_rank is not None:
                # Native random MegaGate draws uniformly across [0, sum(num_valid)),
                # so pass the full replica counts (sum == num_physical_experts) to
                # balance load uniformly across all physical experts and EP ranks.
                dispatch = ExpertDispatch(
                    placement.partial_logical_to_all_physical_map,
                    placement.partial_logical_to_all_physical_map_num_valid,
                )
            else:
                # Static EP dispatch has already chosen the nearest physical copy for
                # this rank. Expose exactly one choice, including for redundant experts.
                physical = placement.partial_logical_to_rank_dispatch_physical_map
                assert physical is not None and self.single_replica_counts is not None
                dispatch = ExpertDispatch(
                    physical.unsqueeze(1), self.single_replica_counts
                )
        return MaskedGateRouting(self.valid, self.random_rank, dispatch)


class DeepseekV4MoEGate(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_index: int,
        hash_indices_dtype: torch.dtype = torch.int32,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.hidden_size)
        )
        self.is_hash_moe = layer_index < config.num_hash_layers
        if self.is_hash_moe:
            self.tid2eid = nn.Parameter(
                torch.empty(
                    config.vocab_size,
                    config.num_experts_per_tok,
                    dtype=hash_indices_dtype,
                ),
                requires_grad=False,
            )
            self.tid2eid.dummy_initializer = functools.partial(
                _random_expert_ids, num_experts=config.n_routed_experts
            )
            self.e_score_correction_bias = None
        elif getattr(config, "topk_method", None) == "noaux_tc":
            self.register_parameter("tid2eid", None)
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.register_parameter("tid2eid", None)
            self.e_score_correction_bias = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return dsv4_linear_fp32(
            hidden_states,
            self.weight,
        )


class DeepseekV4TopK(TopK):
    def __init__(
        self,
        top_k: int,
        renormalize: bool,
        correction_bias: torch.Tensor | None,
        routed_scaling_factor: float,
        hash_routing: bool,
        weights_dtype: torch.dtype,
    ) -> None:
        super().__init__(
            top_k=top_k,
            renormalize=renormalize,
            correction_bias=correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            # The correction bias is added to the sqrt-softplus scores.
            router_bias_space="score",
        )
        self.hash_routing = hash_routing
        self.weights_dtype = weights_dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        routing_correction_bias: torch.Tensor | None = None,
        hash_indices_table: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> TopKOutput:
        correction_bias = (
            self.topk_config.correction_bias
            if routing_correction_bias is None
            else routing_correction_bias
        )
        if self.simulate_routing:
            router_logits = simulated_router_logits(router_logits)
        topk_weights, topk_ids = moe_topk(
            router_logits,
            self.topk_config.top_k,
            "sqrt_softplus",
            "hash" if self.hash_routing else "topk",
            self.topk_config.renormalize,
            self.topk_config.routed_scaling_factor,
            correction_bias=correction_bias,
            hash_indices_table=hash_indices_table,
            input_ids=input_ids,
            topk_weights_dtype=self.weights_dtype,
        )
        return StandardTopKOutput(topk_weights, topk_ids, router_logits)


def _takes_shared_rows(out: torch.Tensor | None, *inputs: torch.Tensor) -> bool:
    """Whether the shared expert can write its rows into out first.

    The routed kernel's BF16 output and the shared expert's down projection
    need a contiguous destination, and out must overlap none of the experts'
    inputs (the rows, and the shared expert's FP8 codes and scales), since the
    routed rows can land before the shared expert reads them.
    """
    if out is None or out.dtype != torch.bfloat16 or not out.is_contiguous():
        return False
    out_start, out_end = _byte_span(out)
    for tensor in inputs:
        start, end = _byte_span(tensor)
        if start < out_end and out_start < end:
            return False
    return True


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    """The device byte range a strided tensor covers; empty for no elements."""
    start = tensor.data_ptr()
    if tensor.numel() == 0:
        return start, start
    last = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return start, start + (last + 1) * tensor.element_size()


def _is_group32_fp8_projection(proj: nn.Module) -> bool:
    """Whether a projection holds E4M3 weights with UE8M0 [N, K / 32] scales."""
    method = proj.quant_method
    if not (
        isinstance(method, Fp8LinearMethod)
        and method.block_quant
        and method.quant_config.is_checkpoint_fp8_serialized
    ):
        return False
    weight = proj.weight
    scales = proj.weight_scale_inv
    return (
        weight.dtype == torch.float8_e4m3fn
        and scales.dtype == torch.uint8
        and scales.shape == (weight.shape[0], weight.shape[1] // 32)
    )


@contextmanager
def joint_decode_experiment(arm, rows, shared_experts):
    """Prepare exclusive TP1 fixtures for one EXPERIMENT arm outside capture.

    Enter again for replay. Every rank uses the same padded decode bucket.
    Synchronize between arms and keep all other users off these weights.
    """
    packed = (
        tuple(shared_experts)
        if arm in ("joint", "shared") and rows in joint_decode.ROWS
        else ()
    )
    with joint_decode.force(arm, rows, packed=packed) as mode, ExitStack() as stack:
        if mode in ("shared", "joint"):
            _pack_shared_fixtures(stack, packed)
        yield mode


_SHARED_PACKED = ContextVar("shared_experiment_packed", default=False)


def _pack_shared_fixtures(stack, packed):
    if _SHARED_PACKED.get():
        raise RuntimeError("Cannot nest packed prompt and decode EXPERIMENTs")
    stack.callback(_SHARED_PACKED.reset, _SHARED_PACKED.set(True))
    if not packed:
        raise ValueError("EXPERIMENT requires the shared expert fixtures")
    from tokenspeed_kernel.platform import Platform
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.joint_decode import (
        packed_projection,
    )

    if not Platform.get().is_cdna4 or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare the EXPERIMENT on gfx950 before capture")
    seen = set()
    with torch.no_grad():
        for mlp in packed:
            if (
                not isinstance(mlp.act_fn, SiluAndMul)
                or mlp.act_fn.swiglu_limit != 10.0
            ):
                raise ValueError("Expected the clamped Flash shared expert")
            for proj, shape in (
                (mlp.gate_up_proj, (4608, 5120)),
                (mlp.down_proj, (5120, 2304)),
            ):
                if (
                    not _is_group32_fp8_projection(proj)
                    or proj.weight.shape != shape
                    or proj.bias is not None
                    or proj.weight.data_ptr() in seen
                    or proj.quant_method.prepared_weight_scales is not None
                ):
                    raise ValueError(
                        "Expected exclusive TP1 group-32 Flash projections"
                    )
                seen.add(proj.weight.data_ptr())
                stack.enter_context(packed_projection(proj.weight.detach()))


@contextmanager
def joint_prompt_experiment(
    arm, config, rows, minimum, maximum, shared_experts, *, common
):
    """Prepare one exclusive Petit prompt EXPERIMENT round outside capture.

    Pass the workspace config, this rank's padded rows and the gathered
    bounds used by the model. Synchronize before leaving. Re-enter with the
    same arguments for replay. The yielded arm accounts for eligibility.
    """
    enabled = joint_prompt.eligible(config, rows, minimum, maximum, common)
    packed = ()
    if enabled and arm in ("shared", "joint"):
        packed = ((rows, minimum, maximum), tuple(shared_experts))
    with joint_prompt.force(
        arm, rows, common=common, packed=packed
    ), ExitStack() as stack:
        if packed:
            _pack_shared_fixtures(stack, packed[1])
        yield arm if enabled else "unchanged"


def joint_prompt_shared(mlp, x, x_quantized, routed, out):
    """Return the BF16 sum and the shared codec intermediates for qualification."""
    # This fixture calls the preshuffled kernels directly. The ordinary
    # registry expects canonical weights and cannot consume routed rows.
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.joint_prompt import project

    gate, down = mlp.gate_up_proj, mlp.down_proj
    if x_quantized is None:
        x_quantized = _quantize_joint_rows(x)
    gate_up = project(
        *x_quantized, gate.weight, gate.weight_scale_inv, routed=None, out=None
    )
    activated = _activate_joint_rows(gate_up, mlp)
    result = project(
        *activated, down.weight, down.weight_scale_inv, routed=routed, out=out
    )
    return result, (*x_quantized, gate_up, *activated)


def _quantize_joint_rows(x):
    return quantize_fp8(
        x,
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
    )


def _activate_joint_rows(gate_up, mlp):
    from tokenspeed_kernel.ops.quantization import silu_and_mul_quantize_fp8_group32

    return silu_and_mul_quantize_fp8_group32(gate_up, mlp.act_fn.swiglu_limit)


def joint_decode_shared(mlp, x, x_quantized):
    """Return shared output and codec intermediates for a packed EXPERIMENT arm."""
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.joint_decode import project

    if not joint_decode.packed_for(mlp, len(x)) or x.dtype != torch.bfloat16:
        raise ValueError("Expected a packed BF16 joint decode EXPERIMENT")
    if x_quantized is None:
        x_quantized = _quantize_joint_rows(x)
    gate, down = mlp.gate_up_proj, mlp.down_proj
    gate_up = project(*x_quantized, gate.weight, gate.weight_scale_inv)
    activated = _activate_joint_rows(gate_up, mlp)
    result = project(*activated, down.weight, down.weight_scale_inv)
    return result, (*x_quantized, gate_up, *activated)


def _deepseek_v4_routed_expert_quant_config(
    config: PretrainedConfig,
    quant_config: QuantizationConfig,
) -> tuple[QuantizationConfig, bool]:
    # ``quant_method=fp8`` describes the model-wide quantization, but DeepSeek
    # V4 can still serialize routed experts as packed MXFP4. Prefer the explicit
    # expert contract so packed FP4 tensors are never allocated as block FP8.
    is_block_fp8 = isinstance(quant_config, Fp8Config) and (
        getattr(config, "expert_dtype", None) != "fp4"
    )
    if is_block_fp8:
        return quant_config, True
    return (
        Mxfp4Config(
            ignored_layers=quant_config.ignored_layers,
            is_checkpoint_mxfp4_serialized=True,
        ),
        False,
    )


# Gluon Petit's registered geometries with redundant experts: (routed
# experts, EP size) -> physical slots. Its solution id encodes the slot count
# as num_experts // 32 - 1, so 32 replicas (416 slots, 52 a rank) is the one
# replicated count it holds for the 384 experts at EP8.
PETIT_REPLICATED_SLOTS = {(384, 8): 416}


def check_v41_expert_placement(
    placement,
    *,
    mega_moe: bool,
    gluon_petit: bool,
    attention_tp_size: int,
    ep_dispatch_algorithm: str | None,
    enable_eplb: bool,
    num_routed_experts: int,
    ep_size: int,
) -> None:
    """Refuse an expert placement a V4.1 MoE layer cannot serve.

    The layer maps the router's logical ids to the placement's slots
    (``static_dispatch``, or under online EPLB MegaMoE's staging kernel's
    per-row hash) and counts the routes, so it needs attention TP1 (each rank
    routes its own rows) and the static replica choice. MegaMoE serves any
    placement, replicas and online EPLB included. Gluon Petit owns
    ``num_physical_experts / ep_size`` contiguous slots per rank and takes
    global slot ids, so it serves a permutation of the routed experts (the
    trivial one included, which load recording builds) and, where it
    registers the slot count, redundant experts (``PETIT_REPLICATED_SLOTS``:
    416 slots for 384 experts at EP8; under a static placement each route
    chooses a replica by ``dispatch_topk_ids_hashed``), static or rebalanced
    online (``--enable-eplb``: the routing launch before Petit maps each
    route to a live replica by the per-route hash and counts it,
    ``petit_eplb_route_hash``, and the expert mover moves Petit's repacked
    slots).

    Args:
        placement: The ``ExpertLocationMetadata`` the layer is built under.
        mega_moe: The MoE backend is MegaMoE.
        gluon_petit: The MoE backend is Gluon Petit.
        attention_tp_size: The attention tensor-parallel size.
        ep_dispatch_algorithm: ``--ep-dispatch-algorithm``.
        enable_eplb: ``--enable-eplb``.
        num_routed_experts: The model's routed experts per layer.
        ep_size: The MoE expert-parallel size.

    Raises:
        ValueError: The placement cannot be served; the message names why.
    """
    if (
        not (mega_moe or gluon_petit)
        or attention_tp_size != 1
        or ep_dispatch_algorithm != "static"
    ):
        raise ValueError(
            "V4.1 expert placement requires MegaMoE or Gluon Petit, attention "
            "TP1 and static replica dispatch"
        )
    if (
        placement.num_logical_experts != num_routed_experts
        or placement.ep_size != ep_size
    ):
        raise ValueError(
            "V4.1 expert placement does not match the routed expert geometry"
        )
    if gluon_petit:
        replicated = PETIT_REPLICATED_SLOTS.get((num_routed_experts, ep_size))
        if placement.num_physical_experts not in (num_routed_experts, replicated):
            raise ValueError(
                "Gluon Petit serves a permutation of the routed experts only "
                f"({num_routed_experts // ep_size} slots per rank)"
                + (
                    f" or {replicated} slots with redundant experts "
                    "(--ep-num-redundant-experts "
                    f"{replicated - num_routed_experts})"
                    if replicated
                    else ""
                )
                + f"; {placement.num_physical_experts} slots have no Petit solution"
            )


def petit_replica_dispatch(
    static_dispatch: ExpertLocationDispatchInfo,
    *,
    num_routed_experts: int,
    layer_index: int,
    ep_rank: int,
) -> tuple[ExpertDispatch, int] | None:
    """Gluon Petit's per-route replica choice for a placement with replicas.

    The static all-to-all map sends all of a rank's routes of an expert to
    one replica (its own, else the node's first: on one node most ranks send
    a hot expert's routes to the same replica). Petit instead gives each
    route a replica by vLLM's hash (``dispatch_topk_ids_hashed``), salted by
    the layer and this source rank, so a hot expert's routes spread evenly
    over its replicas.

    Returns:
        The layer's replica tables and this rank's salt, or None for a
        permutation (no replicas: the static map is exact).
    """
    if static_dispatch.num_physical_experts == num_routed_experts:
        return None
    return (
        ExpertDispatch(
            static_dispatch.partial_logical_to_all_physical_map,
            static_dispatch.partial_logical_to_all_physical_map_num_valid,
        ),
        replica_hash_salt(layer_index, ep_rank),
    )


def petit_eplb_route_hash(
    dispatch: EplbDispatch, row_mask: ExpertLoadRowMask, *, layer_index: int
) -> tuple[ExpertDispatch, int, LayerExpertLoad]:
    """Gluon Petit's per-route replica choice under online EPLB.

    Under ``--enable-eplb`` every Gluon Petit layer (built with this) gives
    each route a replica of the live placement by vLLM's per-route hash
    (``dispatch_topk_ids_hashed``, as ``petit_replica_dispatch`` for a static
    placement), and counts it once at that slot. The per-row hash MegaMoE's
    staging kernel uses sends all of a rank's routes of a hot expert in one
    row parity to one replica; the per-route hash spreads them over the
    replicas (r2c-eplb-hash), and the DEP8 C=1024 screens served it
    (``l2``). All three pieces are views of the
    layer's ``EplbDispatch``: the replica tables the expert mover rewrites in
    place (``ExpertLocationMetadata.switch_layer``), so a switch reaches the
    next call and captured graphs, the counters and recording gate of this
    layer's own placement (a DSpark draft's stay apart from the target's),
    and the live-row mask that keeps a padded replay's filler rows uncounted.

    Returns:
        The live replica tables, this layer's and rank's salt, and the
        layer's counters.
    """
    return (
        ExpertDispatch(dispatch.replicas, dispatch.num_replicas),
        replica_hash_salt(layer_index, dispatch.source_rank),
        LayerExpertLoad(dispatch.physical_load, row_mask),
    )


def _routable_logical_ids(topk_ids: torch.Tensor, num_logical: int) -> torch.Tensor:
    """The router's ids clamped into the placement's logical range.

    A padded prefill-graph replay under attention DP routes only its live
    rows (Gluon Petit's and MegaMoE's ``(live, padded)`` pair), so the filler
    rows past them are never dispatched, and the load counters skip them
    (``ExpertLoadRowMask``), but the router still selects experts for them.
    Their inputs are not real tokens (the previous layer's MoE leaves its
    filler output rows unwritten), and for a non-finite row the gfx950
    sqrt-softplus top-k writes ``n_routed_experts`` as every id. The static
    map gather would read past the map's end for such an id (a device-side
    index assert in ``index_elementwise_kernel`` that killed a DEP8 server's
    first replay with load recording on). Clamping keeps every real id and
    gives a filler row an id the gather can read; nothing consumes it.
    Since Petit zeroes a captured call's filler output rows (#5011) such ids
    are unlikely, not impossible. Online EPLB under Petit needs no clamp here:
    its per-route hash launch (``dispatch_topk_ids_hashed``) clamps the ids.
    """
    return topk_ids.clamp(0, num_logical - 1)


class DeepseekV4MoE(nn.Module):
    # Gluon Petit with redundant experts (petit_replica_dispatch), else None.
    replica_dispatch: tuple[ExpertDispatch, int] | None = None
    # Gluon Petit under online EPLB (petit_eplb_route_hash), else None.
    eplb_route_hash: tuple[ExpertDispatch, int, LayerExpertLoad] | None = None

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        layer_index: int,
        prefix: str,
        aux_stream: object | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.layer_index = layer_index
        self.n_shared_experts = config.n_shared_experts
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.scoring_func = getattr(config, "scoring_func", "sqrtsoftplus")
        if self.scoring_func != "sqrtsoftplus":
            raise ValueError(
                f"Unsupported DeepSeek V4 MoE scoring: {self.scoring_func}"
            )
        moe_backend = get_moe_backend()
        self.use_mega_moe = moe_backend.is_mega_moe()
        self.use_gluon_petit = moe_backend.is_gluon_petit()
        self.owns_ep_communication = self.use_mega_moe or self.use_gluon_petit
        self.stream_fork = StreamFork(aux_stream)
        placement = get_global_expert_location_metadata()
        self.eplb_routing: tuple[EplbDispatch, ExpertLoadRowMask] | None = None
        self.static_dispatch: ExpertLocationDispatchInfo | None = None
        physical_experts = config.n_routed_experts
        if placement is not None:
            check_v41_expert_placement(
                placement,
                mega_moe=self.use_mega_moe,
                gluon_petit=self.use_gluon_petit,
                attention_tp_size=mapping.attn.tp_size,
                ep_dispatch_algorithm=global_server_args_dict["ep_dispatch_algorithm"],
                enable_eplb=global_server_args_dict["enable_eplb"],
                num_routed_experts=config.n_routed_experts,
                ep_size=mapping.moe.ep_size,
            )
            physical_experts = placement.num_physical_experts
            if global_server_args_dict["enable_eplb"]:
                row_mask = placement.load_rows
                assert row_mask is not None and placement.physical_load is not None
                dispatch = EplbDispatch(
                    placement.logical_to_all_physical_map[layer_index],
                    placement.logical_to_all_physical_map_num_valid[layer_index],
                    placement.physical_load[layer_index],
                    row_mask.recording_enabled,
                    mapping.moe.ep_rank,
                )
                self.eplb_routing = dispatch, row_mask
                if self.use_gluon_petit:
                    self.eplb_route_hash = petit_eplb_route_hash(
                        dispatch, row_mask, layer_index=layer_index
                    )
            else:
                self.static_dispatch = ExpertLocationDispatchInfo.init_new(
                    layer_id=layer_index,
                    ep_dispatch_algorithm="static",
                    expert_location_metadata=placement,
                    all_to_all_ep=True,
                )
                if self.use_gluon_petit:
                    self.replica_dispatch = petit_replica_dispatch(
                        self.static_dispatch,
                        num_routed_experts=config.n_routed_experts,
                        layer_index=layer_index,
                        ep_rank=mapping.moe.ep_rank,
                    )
        if self.use_mega_moe:
            if mapping.moe.ep_size <= 1:
                raise ValueError("DeepSeek V4 MegaMoE requires expert parallelism.")
            if mapping.moe.tp_size != 1:
                raise ValueError("DeepSeek V4 MegaMoE does not support mixed TP/EP.")
            if physical_experts % mapping.moe.ep_size != 0:
                raise ValueError(
                    "DeepSeek V4 MegaMoE requires its expert slots divisible by EP size."
                )
        elif mapping.moe.ep_size > 1:
            if mapping.attn.tp_size not in (1, mapping.moe.tp_ep_size):
                raise ValueError(
                    "DeepSeek V4 normal EP requires attention TP size 1 or "
                    "attention TP size equal to the MoE TPxEP size."
                )
            if config.hidden_size % 256:
                raise ValueError(
                    "DeepSeek V4 normal EP requires hidden_size divisible by 256."
                )
        self.hash_indices_dtype = torch.int32
        self.gate = DeepseekV4MoEGate(
            config,
            layer_index,
            hash_indices_dtype=self.hash_indices_dtype,
        )

        if config.n_shared_experts is not None:
            # MegaMoE outputs are complete, so its shared expert stays dense and local.
            if self.use_mega_moe or self.use_gluon_petit:
                shared_tp_rank = mapping.dense.tp_rank
                shared_tp_size = mapping.dense.tp_size
                shared_tp_group = mapping.dense.tp_group
            else:
                shared_tp_rank = mapping.moe.tp_ep_rank
                shared_tp_size = mapping.moe.tp_ep_size
                shared_tp_group = mapping.moe.tp_ep_group
            self.shared_experts = GatedMLP.tensor_parallel(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size
                * config.n_shared_experts,
                activation=gated_activation(
                    config.hidden_act, getattr(config, "swiglu_limit", None)
                ),
                tp_rank=shared_tp_rank,
                tp_size=shared_tp_size,
                tp_group=shared_tp_group,
                reduce_results=False,
                fusions=(),
                quant_config=quant_config,
                prefix=add_prefix("shared_experts", prefix),
            )
        else:
            self.shared_experts = None
        # Set once MegaMoE runs the shared expert inside its own launch.
        self.shared_expert_fused = False

        if self.use_mega_moe and global_server_args_dict["moe_mxfp4_fp8_activation"]:
            raise ValueError(
                "--moe-mxfp4-fp8-activation selects the FlashInfer cutlass W4A8 "
                "MoE; it does not apply to MegaMoE"
            )
        routed_quant_config, _ = _deepseek_v4_routed_expert_quant_config(
            config, quant_config
        )
        self.experts = MoELayer(
            top_k=config.num_experts_per_tok,
            num_experts=physical_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=routed_quant_config,
            layer_index=layer_index,
            prefix=prefix,
            tp_rank=mapping.moe.tp_rank,
            tp_size=mapping.moe.tp_size,
            ep_rank=mapping.moe.ep_rank,
            ep_size=mapping.moe.ep_size,
            activation="swiglu",
            swiglu_limit=getattr(config, "swiglu_limit", None),
            with_bias=False,
            routing_mode="precomputed_topk",
            routing_config={
                "routed_scaling_factor": 1.0,
                "normalize_topk_weights": config.norm_topk_prob,
                "correction_bias": self.gate.e_score_correction_bias,
                "routing_method_type": RoutingMethodType.Renormalize,
            },
            persistent_max_num_tokens_per_gpu=(
                _deepseek_v4_mega_moe_max_num_tokens() if self.use_mega_moe else None
            ),
            # The routes reach the experts as the placement's slot ids
            # (``_forward_routed_experts``).
            routes_physical_experts=placement is not None,
        )
        self.topk = DeepseekV4TopK(
            top_k=config.num_experts_per_tok,
            renormalize=self._renormalize_routing_weights(),
            correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            hash_routing=self.gate.tid2eid is not None,
            weights_dtype=self.experts.topk_weights_dtype,
        )

    def process_weights_after_loading(self, module: nn.Module) -> None:
        # Loaders call this once per module. The sharded-state loader calls it
        # before copying a saved state in, which then holds the fused layout,
        # as the routed experts' processing expects too.
        self.fuse_shared_expert()

    def fuse_shared_expert(self) -> None:
        """Hand the shared expert to MegaMoE when its kernel can run it.

        The shared expert's weights are then laid out in place for MegaMoE and
        its own forward is no longer used.
        """
        shared = self.shared_experts
        if not self.use_mega_moe or shared is None or self.shared_expert_fused:
            return
        gate_up, down = shared.gate_up_proj, shared.down_proj
        if (
            gate_up.weight.dtype != torch.float8_e4m3fn
            or down.weight.dtype != torch.float8_e4m3fn
        ):
            reason = (
                f"its weights are {gate_up.weight.dtype} and {down.weight.dtype}, "
                "not torch.float8_e4m3fn"
            )
        # MegaMoE clamps every expert with the routed experts' limit.
        elif shared.act_fn.swiglu_limit != self.experts.swiglu_arg.limit:
            reason = (
                f"its SwiGLU limit {shared.act_fn.swiglu_limit} differs from the "
                f"routed experts' {self.experts.swiglu_arg.limit}"
            )
        else:
            self.experts.process_weights_after_loading(self.experts)
            self.shared_expert_fused = self.experts.fuse_shared_expert(
                gate_up.weight.data,
                gate_up.weight_scale_inv.data,
                down.weight.data,
                down.weight_scale_inv.data,
            )
            if self.shared_expert_fused:
                return
            reason = (
                "the MegaMoE kernel does not take its weight shapes "
                f"{tuple(gate_up.weight.shape)} and {tuple(down.weight.shape)}"
            )
        logger.info(
            f"Layer {self.layer_index} runs its shared expert outside MegaMoE: {reason}"
        )

    def warmup(self) -> None:
        warmup = self.experts.plan.get("warmup")
        if warmup is not None:
            if not self.experts._weights_processed:
                raise RuntimeError("MoE weights must be processed before warmup")
            if self.eplb_routing is None:
                warmup(self.experts.plan, self.experts)
            else:
                dispatch, _ = self.eplb_routing
                warmup(self.experts.plan, self.experts, eplb_dispatch=dispatch)

    def _routing_inputs(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if hidden_states.shape[0] == 0:
            router_logits = hidden_states.new_empty(
                (0, self.config.n_routed_experts), dtype=torch.float32
            )
        else:
            router_logits = self.gate(hidden_states)
        hash_indices_table = self.gate.tid2eid
        return (
            router_logits,
            self.gate.e_score_correction_bias,
            hash_indices_table,
            input_ids if hash_indices_table is not None else None,
        )

    def _renormalize_routing_weights(self) -> bool:
        return self.config.norm_topk_prob

    def mega_moe_staging_buffers(self, num_tokens: int) -> MegaMoEStagingBuffers | None:
        """MegaMoE's input views for a ``num_tokens``-row forward, or None.

        The producer that writes the FP8 codes also writes the fused shared
        expert's scales, so direct staging needs that expert in the launch.
        """
        if not self.use_mega_moe or not self.shared_expert_fused or num_tokens <= 0:
            return None
        return self.experts.mega_moe_staging_buffers(num_tokens)

    def _compute_topk_output(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        *,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> TopKOutput:
        router_logits, correction_bias, hash_indices_table, routing_input_ids = (
            self._routing_inputs(hidden_states, input_ids)
        )
        result = self.topk(
            hidden_states,
            router_logits,
            routing_correction_bias=correction_bias,
            hash_indices_table=hash_indices_table,
            input_ids=routing_input_ids,
        )
        if out is None:
            return result
        weights, ids = out
        weights.copy_(result.topk_weights)
        ids.copy_(result.topk_ids)
        return result._replace(topk_weights=weights, topk_ids=ids)

    def _compute_staged_topk_output(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        routing_out: tuple[torch.Tensor, torch.Tensor],
    ) -> TopKOutput | None:
        """The top-k a fused router wrote into ``routing_out``, or None.

        ``routing_out`` is MegaMoE's ``(topk_weights, topk_idx)`` views
        (``MegaMoEStagingBuffers.routing_out``). V4 routes through separate
        logits and top-k, so nothing fills them; V4.1 overrides this.
        """
        return None

    def _live_expert_ids(self, logical_ids):
        replicas, salt, load = self.eplb_route_hash
        ids = dispatch_topk_ids_hashed(logical_ids, replicas, salt)
        record_expert_load(load, ids)
        return ids

    def _reference_routes(self, weights, logical, pad):
        # Hashing clamps invalid IDs. Exclude padding after it, using the
        # graph's live mask even while recording of expert loads is disabled.
        ids = self._live_expert_ids(logical)
        ids.masked_fill_(pad[:, None], -1)
        weights.masked_fill_(pad[:, None], 0)
        return weights, ids

    def forward_reference_mixed(self, mixed, x, image_mask, maximum, inputs):
        """Join the large-input collective even with no local source rows."""
        if not len(x):
            ids = x.new_empty((0, self.experts.top_k), dtype=torch.int32)
            weights = x.new_empty(ids.shape, dtype=torch.float32)
            return mixed.routed(x, weights, ids, maximum)

        pad = ~self.eplb_routing[1].rows(len(x))
        if (
            len(x) <= reference_decode.CAPACITY
            and (image_mask is None or self.gate.bias_vl is None)
            and mixed.router.blocker(x) is None
        ):
            weights, logical = mixed.router(
                x, self.routed_scaling_factor, is_padding=pad
            )
        else:
            topk = self._compute_topk_output(x, image_mask)
            weights, logical = topk.topk_weights, topk.topk_ids
        weights, ids = self._reference_routes(weights, logical, pad)
        routed = mixed.routed(x, weights, ids, maximum)
        # The served serial path consumes BF16 rows with a separate shared
        # gate/up, clamped SwiGLU and down projection on the same stream.
        return routed + self._forward_shared_experts(x, x_quantized=inputs)

    def forward_reference_decode(
        self, decode, x, image_mask, maximum, inputs, *, allow_local_post
    ):
        """Run one EP8 collective per layer, including on an idle source."""
        rows = len(x)
        if not rows:
            ids = x.new_empty((0, self.experts.top_k), dtype=torch.int32)
            weights = x.new_empty(ids.shape, dtype=torch.float32)
            return decode.ep(x, None, decode.weights, weights, ids, rows_hint=maximum)

        if inputs is None:
            inputs = _quantize_joint_rows(x)
        activation = (
            decode.shared_activation(inputs, self.shared_experts.gate_up_proj)
            if allow_local_post
            else None
        )
        pad = ~self.eplb_routing[1].rows(rows)
        if image_mask is not None and self.gate.bias_vl is not None:
            topk = self._compute_topk_output(x, image_mask)
            weights, logical = topk.topk_weights, topk.topk_ids
        else:
            weights, logical = decode.router(
                x, self.routed_scaling_factor, is_padding=pad
            )
        weights, ids = self._reference_routes(weights, logical, pad)
        routed = decode.ep(*inputs, decode.weights, weights, ids, rows_hint=maximum)
        if activation is not None:
            return reference_decode.DecodePost(decode.down, activation, routed)
        # Do not issue gate/up beside the persistent, peer-waiting launch.
        if decode.serial_shared is not None:
            shared = decode.serial_shared(*inputs)
            if shared is not None:
                return routed + shared
        return routed + self._forward_shared_experts(x, x_quantized=inputs)

    def _forward_routed_experts(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool,
        *,
        min_num_tokens_per_gpu: int | None = None,
        low_latency: bool | None,
        x_quantized: tuple[torch.Tensor, ...] | None,
        routing_staged: bool,
        out: torch.Tensor | None = None,
        out_addend: Callable[[torch.Tensor | None], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the routed experts with optional pre-staged MegaMoE inputs.

        See ``forward_mega_moe`` for the ``x_quantized`` and ``routing_staged``
        staging contract, and ``MoELayer.forward`` for ``out`` and
        ``out_addend``.
        """
        routing_prepared = None
        if getattr(self, "eplb_route_hash", None) is not None:
            # Gluon Petit under online EPLB: one launch clamps the filler rows' ids and gives each route a
            # replica of the live tables by the per-route hash, a second counts
            # the live rows' routes once at their slots.
            topk_output = topk_output._replace(
                topk_ids=self._live_expert_ids(topk_output.topk_ids)
            )
        elif self.eplb_routing is not None:
            dispatch, row_mask = self.eplb_routing
            routing_prepared = dispatch, row_mask.rows(topk_output.topk_ids.shape[0])
        elif (replica := getattr(self, "replica_dispatch", None)) is not None:
            # One launch: the filler rows' clamp and the per-route replica.
            ids = dispatch_topk_ids_hashed(topk_output.topk_ids, *replica)
            record_expert_load(self.static_dispatch.load, ids)
            topk_output = topk_output._replace(topk_ids=ids)
        elif self.static_dispatch is not None:
            if not routing_staged:
                table = self.static_dispatch.partial_logical_to_all_physical_map
                ids = topk_ids_logical_to_physical(
                    _routable_logical_ids(topk_output.topk_ids, table.shape[0]),
                    self.static_dispatch,
                )
                topk_output = topk_output._replace(topk_ids=ids)
            record_expert_load(self.static_dispatch.load, topk_output.topk_ids)
        return self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            **(
                {"min_num_tokens_per_gpu": min_num_tokens_per_gpu}
                if min_num_tokens_per_gpu is not None
                else {}
            ),
            do_finalize=do_finalize,
            low_latency=low_latency,
            routing_prepared=routing_prepared,
            x_quantized=x_quantized,
            routing_staged=routing_staged,
            **({"out": out} if out is not None else {}),
            **({"out_addend": out_addend} if out_addend is not None else {}),
        )

    def _forward_shared_experts(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext | None = None,
        comm_manager: CommManager | None = None,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run the shared expert, from producer-quantized rows when supplied.

        ``x_quantized`` is the gate/up projection's input when the producer
        quantized ``hidden_states`` (E4M3 codes and their block scales).
        ``out`` is a destination for the shared expert's rows; it then
        quantizes ``hidden_states`` itself when the projections take group-32
        FP8 rows, so its gate/up GEMM applies SwiGLU in the epilogue.
        """
        if self.shared_experts is None:
            return None
        if comm_manager is not None:
            hidden_states = comm_manager.pre_dense_comm(hidden_states, ctx)
        if hidden_states.shape[0] == 0:
            return None
        with nvtx_range("moe_shared_experts"):
            if joint_decode.packed_for(self.shared_experts, hidden_states.shape[0]):
                if comm_manager is not None or out is not None:
                    raise ValueError("EXPERIMENT requires local shared expert rows")
                return joint_decode_shared(
                    self.shared_experts, hidden_states, x_quantized
                )[0]
            if (
                out is not None
                and x_quantized is None
                and comm_manager is None
                and self._shared_takes_group32_fp8(hidden_states)
            ):
                x_quantized = quantize_fp8(
                    hidden_states,
                    granularity="token_group",
                    group_size=32,
                    scale_encoding="ue8m0",
                )
            if x_quantized is None or comm_manager is not None:
                shared = self.shared_experts(hidden_states)
            else:
                shared = self._forward_shared_experts_fp8(
                    x_quantized, hidden_states, out
                )
        if comm_manager is not None:
            shared, _ = comm_manager.post_dense_comm(shared, None, ctx)
        if out is not None and shared is not out:
            shared = out.copy_(shared)
        return shared

    def _shared_takes_group32_fp8(self, hidden_states: torch.Tensor) -> bool:
        """Whether the shared expert's fused SwiGLU path serves these rows."""
        return (
            isinstance(self.shared_experts.act_fn, SiluAndMul)
            and hidden_states.dtype == torch.bfloat16
            and _is_group32_fp8_projection(self.shared_experts.gate_up_proj)
            and _is_group32_fp8_projection(self.shared_experts.down_proj)
        )

    def _forward_shared_experts_fp8(
        self,
        x_quantized: tuple[torch.Tensor, torch.Tensor],
        hidden_states,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The shared expert from its input's group-32 FP8 rows.

        The gate/up GEMM applies SwiGLU and quantizes for the down projection
        in its epilogue when a kernel serves the shape. The down projection
        writes ``out`` when given.
        """
        gate_up_proj = self.shared_experts.gate_up_proj
        down_proj = self.shared_experts.down_proj
        activated = None
        if self._shared_takes_group32_fp8(hidden_states):
            activated = mm_mxfp8_swiglu_quantize_fp8(
                *x_quantized,
                gate_up_proj.weight,
                gate_up_proj.weight_scale_inv,
                self.shared_experts.act_fn.swiglu_limit,
                gate_up_proj.quant_method.decode_weight,
            )
        if activated is not None:
            shared, _ = down_proj(
                *activated, **({"out": out} if out is not None else {})
            )
            return shared
        gate_up, _ = gate_up_proj(*x_quantized, hidden_states.dtype)
        shared, _ = down_proj.forward_with_activation(
            gate_up, self.shared_experts.act_fn
        )
        return shared

    def forward_mega_moe(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        ctx: ForwardContext,
        comm_manager: CommManager,
        staging: MegaMoEStagingBuffers | None,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        gate_rows: V41GateRows | None = None,
    ) -> torch.Tensor:
        """MegaMoE over ``hidden_states``, the shared expert included.

        ``staging`` holds this forward's ``mega_moe_staging_buffers`` when
        the producer of ``hidden_states`` already wrote their FP8 codes and
        scales there. The masked gate can write physical IDs directly into
        the routing buffers for static placement. EPLB handles its own
        replica selection and load counts.
        """
        if staging is not None and not self.shared_expert_fused:
            raise ValueError("Pre-staged MegaMoE inputs require a fused shared expert")
        # Padded CUDA-graph replays must stage routing through the kernel so
        # filler rows are masked via mega_moe_live_requests.
        capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
        routing_out = (
            staging.routing_out
            if staging is not None
            and not capturing
            and self.eplb_routing is None
            and self.static_dispatch is None
            else None
        )
        with nvtx_range("moe_select_experts"):
            if (
                (x_quantized is not None or gate_rows is not None)
                and (self.static_dispatch is None or gate_rows is not None)
                and self.eplb_routing is None
            ):
                _, _, ids, weights = self.experts.input_buffers(
                    hidden_states.shape[0], max_num_tokens_per_gpu
                )
                routing_out = weights, ids
            topk_output = None
            if gate_rows is not None:
                config = self.topk.topk_config
                weights, ids = moe_topk(
                    None,
                    config.top_k,
                    "sqrt_softplus",
                    "topk",
                    config.renormalize,
                    config.routed_scaling_factor,
                    correction_bias=self.gate.e_score_correction_bias,
                    hidden_states=hidden_states,
                    gate_weight=self.gate.weight,
                    prepared_routing=gate_rows.routing(self.static_dispatch),
                    topk_indices_dtype=torch.int64,
                    topk_weights_dtype=torch.float32,
                    out=routing_out,
                )
                topk_output = StandardTopKOutput(weights, ids, None)
            elif routing_out is not None:
                topk_output = self._compute_staged_topk_output(
                    hidden_states, input_ids, routing_out
                )
            routing_staged = topk_output is not None and routing_out is not None
            if topk_output is None:
                topk_output = self._compute_topk_output(hidden_states, input_ids)
        decode = ctx is not None and (
            ctx.all_decode_or_idle
            if self.mapping.attn.has_dp
            else ctx.forward_mode is not None and ctx.forward_mode.is_decode_or_idle()
        )
        row_limit = self.experts.plan["decode_low_latency_rows"]
        low_latency = (
            max_num_tokens_per_gpu <= row_limit
            if decode and row_limit is not None
            else None
        )
        if self.shared_expert_fused:
            # The routed output already includes the shared expert.
            with nvtx_range("moe_mega_experts"):
                return self._forward_routed_experts(
                    hidden_states,
                    topk_output,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=True,
                    low_latency=low_latency,
                    x_quantized=x_quantized if staging is None else staging.x_quantized,
                    routing_staged=routing_staged,
                )
        shared = None
        with self.stream_fork.scope(enable=get_is_capture_mode()) as fork:
            with nvtx_range("moe_mega_experts"):
                routed = self._forward_routed_experts(
                    hidden_states,
                    topk_output,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=True,
                    low_latency=low_latency,
                    x_quantized=x_quantized,
                    routing_staged=routing_staged,
                )
            with fork.branch():
                shared = self._forward_shared_experts(
                    hidden_states,
                    ctx=ctx,
                    comm_manager=comm_manager,
                )
        return routed + shared if shared is not None else routed

    def forward_normal(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        out: torch.Tensor | None = None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        min_num_tokens_per_gpu: int | None = None,
    ) -> torch.Tensor:
        """Write the routed + shared sum into out when supplied.

        The following all-reduce can read this memory in place.
        ``shared_x_quantized`` is ``_forward_shared_experts``'s ``x_quantized``.
        """
        output, _ = self._forward_normal(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            False,
            out,
            shared_x_quantized,
            min_num_tokens_per_gpu=min_num_tokens_per_gpu,
        )
        return output

    def forward_normal_split(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        min_num_tokens_per_gpu: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """forward_normal's routed and shared outputs, unsummed.

        For a reduction or local post that adds them itself. The shared output is None for
        a layer without a separate one. ``shared_x_quantized`` is
        ``forward_normal``'s.
        """
        return self._forward_normal(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            True,
            None,
            shared_x_quantized,
            min_num_tokens_per_gpu=min_num_tokens_per_gpu,
        )

    def _normal_expert_rows(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        *,
        deferred_finalize: bool,
        split_shared: bool,
        out: torch.Tensor | None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
        min_num_tokens_per_gpu: int | None = None,
    ):
        # On ROCm, a kernel that does not overlap shared experts opens the fork
        # before the router. In a CUDA graph the shared expert then runs beside
        # the router, top-k and sorting, whose small grids leave CUs idle.
        # Captured after the routed experts, it leaves them and the join on the
        # capturing stream's queue. Eager forwards take the same path inline.
        router_fork = (
            not graph_branches_overlap()
            and self.shared_experts is not None
            and not self.experts.overlaps_shared_experts
        )
        if not router_fork:
            with nvtx_range("moe_select_experts"):
                topk_output = self._compute_topk_output(hidden_states, input_ids)
        shared = None
        # A routed-expert kernel that overlaps shared experts (Gluon Petit)
        # leaves this rank waiting for its EP peers: issue the shared expert on
        # the auxiliary stream before it in every forward, eager and captured
        # (HIP graphs included). Such a kernel runs with dense TP1, so the
        # branch has no collective, and it reads nothing the kernel writes; the
        # scope joins it once, before the sum. Other kernels fork under capture
        # only, after the routed experts.
        early_fork = self.experts.overlaps_shared_experts
        packed = joint_decode.packed_for(self.shared_experts, hidden_states.shape[0])
        if packed and not (
            self.use_gluon_petit
            and early_fork
            and not deferred_finalize
            and min_num_tokens_per_gpu == max_num_tokens_per_gpu == len(hidden_states)
            and num_global_tokens == len(hidden_states) * 8
        ):
            raise ValueError("EXPERIMENT requires uniform padded EP8 decode")
        # The single changes retain the original overlap for comparison.
        joint = packed and joint_decode.selected(len(hidden_states)) == "joint"
        prompt = joint_prompt.packed_for(
            self.shared_experts,
            hidden_states.shape[0],
            min_num_tokens_per_gpu,
            max_num_tokens_per_gpu,
        )
        if prompt and not (
            self.use_gluon_petit
            and early_fork
            and not packed
            and not split_shared
            and not deferred_finalize
            and hidden_states.dtype == torch.bfloat16
        ):
            raise ValueError("EXPERIMENT requires local BF16 Petit prompt addition")
        joint = joint or prompt
        early_fork = early_fork and not joint
        with self.stream_fork.scope(
            enable=not joint and (early_fork or get_is_capture_mode()),
            fork_in_hip_graph=early_fork or router_fork,
        ) as fork:
            if router_fork:
                with nvtx_range("moe_select_experts"):
                    topk_output = self._compute_topk_output(hidden_states, input_ids)
            if early_fork:
                with fork.branch():
                    shared = self._forward_shared_experts(
                        hidden_states, None, None, shared_x_quantized
                    )
            if (
                router_fork
                and _takes_shared_rows(out, hidden_states, *(shared_x_quantized or ()))
                and not split_shared
                and not deferred_finalize
                and self.experts.supports_out_addend
            ):
                # The routed experts add onto the shared expert's rows in out,
                # so no separate add runs. The shared expert is captured and
                # joined between the routed GEMMs.

                def shared_addend(dst: torch.Tensor | None) -> torch.Tensor:
                    with fork.branch():
                        addend = self._forward_shared_experts(
                            hidden_states, None, None, shared_x_quantized, dst
                        )
                    fork.join()
                    return addend

                with nvtx_range("moe_experts"):
                    routed = self._forward_routed_experts(
                        hidden_states,
                        topk_output,
                        num_global_tokens,
                        max_num_tokens_per_gpu,
                        do_finalize=True,
                        low_latency=None,
                        x_quantized=None,
                        routing_staged=False,
                        out=out,
                        out_addend=shared_addend,
                    )
                return routed, None
            with nvtx_range("moe_experts"):
                routed = self._forward_routed_experts(
                    hidden_states,
                    topk_output,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=not deferred_finalize,
                    min_num_tokens_per_gpu=min_num_tokens_per_gpu,
                    low_latency=None,
                    x_quantized=None,
                    routing_staged=False,
                )
            if prompt:
                with nvtx_range("moe_shared_experts"):
                    result, _ = joint_prompt_shared(
                        self.shared_experts,
                        hidden_states,
                        shared_x_quantized,
                        routed,
                        out,
                    )
                return result, None
            if not early_fork:
                with fork.branch():
                    shared = self._forward_shared_experts(
                        hidden_states, None, None, shared_x_quantized
                    )
        return routed, shared

    def forward_uncombined(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        *,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> DeferredExpertRows:
        """Retain the per-route GEMM rows for an admitted mHC reduction."""
        routed, shared = self._normal_expert_rows(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            deferred_finalize=True,
            split_shared=False,
            out=None,
            shared_x_quantized=shared_x_quantized,
        )
        values, weights, index = routed
        return DeferredExpertRows(values, weights, index, shared)

    def _forward_normal(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        split_shared: bool,
        out: torch.Tensor | None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        min_num_tokens_per_gpu: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (routed, shared) with ``split_shared``, else (sum, None)."""
        if hidden_states.shape[0] == 0 and not self.use_gluon_petit:
            return (hidden_states if out is None else out.copy_(hidden_states)), None
        # The deferred finalize adds the shared expert, which split_shared keeps apart.
        deferred_finalize = (
            not split_shared
            and hidden_states.dtype == torch.bfloat16
            and self.experts.supports_deferred_cuda_finalize
        )
        routed, shared = self._normal_expert_rows(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            deferred_finalize=deferred_finalize,
            split_shared=split_shared,
            out=out,
            shared_x_quantized=shared_x_quantized,
            min_num_tokens_per_gpu=min_num_tokens_per_gpu,
        )
        if deferred_finalize:
            # Reduce routed rows and add the shared expert in one finalize.
            gemm2_out, expert_weights, expanded_idx = routed
            result = moe_finalize_fuse_shared(
                gemm2_out,
                expanded_idx,
                expert_weights,
                shared,
                top_k=expert_weights.shape[1],
                enable_pdl=pdl_enabled(),
                hidden_dim=hidden_states.shape[-1],
            )
            return (result if out is None else out.copy_(result)), None
        if shared is None or split_shared:
            return (
                routed if out is None or routed is out else out.copy_(routed)
            ), shared
        return torch.add(routed, shared, out=out), None

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        ctx: ForwardContext | None = None,
        comm_manager: CommManager | None = None,
        out: torch.Tensor | None = None,
        staging: MegaMoEStagingBuffers | None = None,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        gate_rows: V41GateRows | None = None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        min_num_tokens_per_gpu: int | None = None,
    ) -> torch.Tensor:
        """Return the MoE output.

        ``staging`` is ``forward_mega_moe``'s and ``shared_x_quantized`` is
        ``forward_normal``'s.
        """
        if self.use_mega_moe:
            if out is not None:
                raise ValueError("DeepSeek V4 MegaMoE does not support out")
            if shared_x_quantized is not None:
                raise ValueError(
                    "DeepSeek V4 MegaMoE does not support shared_x_quantized"
                )
            return self.forward_mega_moe(
                hidden_states,
                input_ids,
                num_global_tokens,
                max_num_tokens_per_gpu,
                ctx,
                comm_manager,
                staging,
                x_quantized=x_quantized,
                gate_rows=gate_rows,
            )
        if staging is not None or x_quantized is not None or gate_rows is not None:
            raise ValueError("Pre-staged MoE inputs require MegaMoE")
        return self.forward_normal(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            out,
            shared_x_quantized,
            min_num_tokens_per_gpu=min_num_tokens_per_gpu,
        )
