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
import os

import torch
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
from tokenspeed_kernel.ops.moe import (
    EplbDispatch,
    ExpertDispatch,
    MegaMoEStagingBuffers,
    dispatch_topk_ids_hashed,
    moe_topk,
    replica_hash_salt,
)
from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
from tokenspeed_kernel.platform import pdl_enabled
from torch import nn
from transformers import PretrainedConfig

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_step import get_is_capture_mode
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
from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask
from tokenspeed.runtime.moe.expert_location import get_global_expert_location_metadata
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import StreamFork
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
        route_remap: tuple[ExpertDispatch, int] | None = None,
    ) -> TopKOutput:
        """The routing; with ``route_remap`` the ids are its expert slots
        (``moe_topk``'s, written by the top-k launch)."""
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
            **({} if route_remap is None else {"route_remap": route_remap}),
        )
        return StandardTopKOutput(topk_weights, topk_ids, router_logits)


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
    (``static_dispatch``, or MegaMoE's EPLB staging) and counts the routes, so
    it needs attention TP1 (each rank routes its own rows) and the static
    replica choice. MegaMoE serves any placement, replicas and online EPLB
    included. Gluon Petit owns ``num_physical_experts / ep_size`` contiguous
    slots per rank and takes global slot ids, so it serves a permutation of
    the routed experts (the trivial one included, which load recording
    builds) and, where it registers the slot count, redundant experts
    (``PETIT_REPLICATED_SLOTS``: 416 slots for 384 experts at EP8, each
    route choosing a replica by ``dispatch_topk_ids_hashed``); no online
    EPLB, whose replica dispatch and weight moves are wired for MegaMoE only.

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
        if enable_eplb:
            raise ValueError(
                "Gluon Petit serves a static V4.1 expert placement only: online "
                "EPLB (--enable-eplb) moves experts through MegaMoE's replica "
                "dispatch, which Petit does not have"
            )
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


ROUTER_FUSED_REMAP_ENV = "TOKENSPEED_DSV41_ROUTER_FUSED_REMAP"


def router_fused_remap_enabled() -> bool:
    """Whether ``TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1`` (off unless set to
    "1"; read when a layer is built) shortens a Gluon Petit layer's path from
    the router to the launch, as vLLM's ``_remap_kernel`` right after its
    top-k does (``akr_eplb.py``), one step further:

    - the router's top-k writes the placement's slot ids in its own launch
      (``moe_topk``'s ``route_remap``: the replica choice of
      ``petit_replica_dispatch``, or the static map of a permutation as a
      one-column table), so no clamp, gather or replica-choice launch runs
      between the top-k and Petit (with replicas the default does this too,
      ``petit_route_remap``);
    - the shared expert's branch forks before the router instead of after
      it, so nothing forks between the top-k and Petit: a HIP graph keeps the
      routed path on the top-k's queue, with no cross-queue wait before the
      launch, and the shared expert still overlaps the router and the launch.

    Petit receives the same slot ids and weights bit for bit.

    Measured on DeepSeek V4.1 Flash at DP8 attention with EP8 Petit on eight
    MI355X (AgentX at concurrency 1,024, a traced 40-minute start of all 8
    ranks, the fused combine ``TOKENSPEED_PETIT_FUSED_COMBINE=2``, 32 hashed
    replicas and min-load routing), against the same settings without this
    switch:

    - the gap from the top-k's end to the Petit launch is 0.00 us (23.91 us
      without); the router, the top-k and Petit ran on one hardware queue in
      8,069 of 8,069 launches;
    - the decode-only step is 39.95 ms (40.69 ms without), and the shared
      expert's exposed time 1.717 ms a decode-only rank-step (2.397 ms);
    - the fused launch's arrival wait on uneven decode rows does not fall
      (1.024 against 1.083 ms a decode-only rank-step), and decode MoE plus
      peer wait at equal rows rises to +1.878 ms per 1k output tokens above
      vLLM's traced reference (+1.148 ms without): it shortens the step and
      does not close the MoE exchange's wait for the other GPUs;
    - GSM8K agrees with the baseline (1,172 and 1,164 of 1,319).

    It stays off by default: no full serving hour has run it, and a trace
    decomposition that books kernels by position needs the shared expert
    issued before the router booked as the shared expert's (the toolkit's
    parts rules from ``jerryyin/scripts``
    7d8ae2bc28674e990869e20f4b4585cdcfdb276d on)."""
    return os.environ.get(ROUTER_FUSED_REMAP_ENV, "0") == "1"


SHARED_EXPERT_SERIAL_ENV = "TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL"


def shared_expert_serial_enabled() -> bool:
    """Whether ``TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1`` (off unless set to
    "1"; read when a layer is built) runs a Gluon Petit layer's shared expert
    on the main stream after the routed experts, in every forward, eager and
    captured, as vLLM's DeepSeek V4.1 ROCm model runs it (its MXFP8 gate_up,
    ``_silu_and_mul_mxfp8_kernel`` and down after the fused MoE, on one
    stream).

    By default Petit forks the shared expert onto the auxiliary stream before
    the routed experts (``overlaps_shared_experts``), so its GEMMs overlap
    Petit's EP wait, but its split-K reduce can queue behind the persistent
    combine (round 1 of the dep8 token-time campaign: 337.9 us beside it
    against 8.2 us alone). This switch tests the serial order; the sum is the
    same (routed + shared, the same kernels on the same inputs). With
    ``TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1`` the router stays on main before
    Petit and nothing forks. Other MoE backends are unchanged."""
    return os.environ.get(SHARED_EXPERT_SERIAL_ENV, "0") == "1"


SHARED_JOIN_MAIN_ENV = "TOKENSPEED_DSV41_SHARED_JOIN_MAIN"


def shared_join_main_enabled() -> bool:
    """Whether a Gluon Petit layer forks its shared expert before the router
    instead of after it: on unless ``TOKENSPEED_DSV41_SHARED_JOIN_MAIN=0``
    (read when a layer is built; ``=0`` restores the order after the router),
    in every forward, eager and captured: the router's top-k is issued on
    main inside the fork's scope, then the shared expert's branch on the
    auxiliary stream, then Petit on main, as
    ``TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1`` orders them, without its slot
    remap (the top-k and the routed path map ids as by default).

    The fork stays, and so does the sum (routed + shared, the same kernels on
    the same inputs). What changes is where the HIP runtime (7.17's segmented
    graph executor) replays the graph's two joins. It builds a replay's
    linear segments from the graph's paths, a node's first successor
    continuing its path on its hardware queue, and a join belongs to the
    path that reaches it first. Forked after the router, the top-k's first
    successor is the shared expert's branch (issued first): the shared
    expert continues the top-k's queue and reaches the add first, so Petit
    starts each layer on another queue behind the top-k's completion signal,
    and the add and the rest of the layer replay back on the shared
    expert's queue behind the combine's completion signal (the dep8
    token-time campaign, round 2: 13.56 us after each ``MegaMoECombine`` in
    93 % of a decode pass's layer launches). Forked before the router, the
    fork point's first successor is the router on main: the router, Petit,
    the combine and the add stay on one queue, and the add waits only on the
    shared expert's completion signal; the shared expert starts on the other
    queue while the router runs, still ahead of Petit's persistent launch.

    Measured with the toolkit's ``petit_layer.py`` (``--shared-expert
    fork-before-router`` against ``fork --router-standin``: DeepSeek V4.1
    Flash's MXFP8 shared expert and a router stand-in beside 40 Petit calls
    a graph replay, 451 rows a GPU, EP8 on eight MI355X): Petit followed the
    router in its graph segment with no gap (14.8 us from the top-k's end on
    another queue before), the add resumed on the combine's queue 6.4 us
    after it (11.2 us on the shared expert's queue before), and a call took
    0.3525 against 0.3731 ms (median of 9 repetitions each, ranges
    disjoint), every replay's sum equal to one stream's bit for bit. Issuing
    the branch after Petit instead (the router before the fork) also moves
    the add to Petit's queue, but Petit's persistent launch then takes the
    GPU before the shared expert's first kernel: the add waited 37.6 us and
    a call took 0.3349 against 0.3260 ms (both without the router stand-in).

    On by default since a served same-lease pair measured it (the dep8
    token-time campaign, round 3, r3-pair: DEP8 C=1024 AgentX, the switch
    alone on one build): the decode-only pass -0.432 ms time-binned at equal
    rows (largest rank 81.8 against 81.9 requests), by request bin -0.349 ms
    at 85-128 requests, -0.212 at 77-84 and -0.036 at 17-48 (inside that
    bin's spread), the Mix pass unchanged (+1.97 ms, inside its 3.06 ms
    repeat RMS), and two hours at 20.738 ms per output token against
    20.741 without it; no worse at any point it acts on. Ignored with
    ``TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1`` (nothing forks); with
    ``TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1`` the order is this one whatever
    the switch. Other MoE backends are unchanged."""
    return os.environ.get(SHARED_JOIN_MAIN_ENV) != "0"


def static_route_remap(
    static_dispatch: ExpertLocationDispatchInfo,
    replica_dispatch: tuple[ExpertDispatch, int] | None,
) -> tuple[ExpertDispatch, int]:
    """``moe_topk``'s ``route_remap`` for a Petit layer's static placement.

    With replicas, the per-route replica choice (``petit_replica_dispatch``).
    A permutation's static map becomes a one-column table: a view of the
    placement's map, so an in-place placement update still reaches captured
    graphs, which ``dispatch_topk_ids_hashed`` reads as ``map[clamp(id)]``,
    the same slot ``_routable_logical_ids`` and the static gather give.
    """
    if replica_dispatch is not None:
        return replica_dispatch
    slots = static_dispatch.partial_logical_to_rank_dispatch_physical_map
    return (
        ExpertDispatch(
            slots.unsqueeze(1),
            torch.ones(slots.shape[0], dtype=torch.int32, device=slots.device),
        ),
        0,
    )


ROUTER_REMAP_LAUNCH_ENV = "TOKENSPEED_DSV41_ROUTER_REMAP_LAUNCH"


def router_remap_launch_enabled() -> bool:
    """Whether ``TOKENSPEED_DSV41_ROUTER_REMAP_LAUNCH=1`` (off unless set to
    "1"; read when a layer is built) keeps a replicated Gluon Petit layer's
    per-route replica choice in its own launch after the router's top-k
    (``dispatch_topk_ids_hashed``, ``_dispatch_topk_ids_hashed_kernel``), as
    before the dep8 token-time campaign's round 3.

    By default the top-k writes the replica slots itself (``moe_topk``'s
    ``route_remap`` with the layer's ``petit_replica_dispatch`` tables and
    salt: ``hashed_replica_slots`` in its epilogue), the same slots bit for
    bit, one launch fewer between the router and Petit: in the dep8
    token-time campaign's traced DEP8 pass (r2-trace) the separate launch
    took 6.5 us at decode rows (40 a pass, 0.262 ms; vLLM's own
    ``_remap_kernel`` 5.0 us, 0.196 ms) and 8.9 us at Mix rows (0.355 ms a
    Mix pass). The fork order is the switches' (the shared expert's fork
    before the router by default, ``TOKENSPEED_DSV41_SHARED_JOIN_MAIN``;
    after it with ``TOKENSPEED_DSV41_SHARED_JOIN_MAIN=0`` unless
    ``TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1``)."""
    return os.environ.get(ROUTER_REMAP_LAUNCH_ENV, "0") == "1"


def petit_route_remap(
    static_dispatch: ExpertLocationDispatchInfo,
    replica_dispatch: tuple[ExpertDispatch, int] | None,
    *,
    fused_remap: bool,
) -> tuple[ExpertDispatch, int] | None:
    """A Gluon Petit layer's ``route_remap`` under a static placement.

    With ``TOKENSPEED_DSV41_ROUTER_FUSED_REMAP`` (``fused_remap``) the
    placement's ``static_route_remap``, a permutation's map included. Else,
    with replicas, the per-route replica choice in the top-k's launch unless
    ``TOKENSPEED_DSV41_ROUTER_REMAP_LAUNCH=1`` (``router_remap_launch_
    enabled``); a permutation keeps the static map after the top-k.
    """
    if fused_remap:
        return static_route_remap(static_dispatch, replica_dispatch)
    if replica_dispatch is None or router_remap_launch_enabled():
        return None
    return replica_dispatch


def _routable_logical_ids(
    topk_ids: torch.Tensor, dispatch: ExpertLocationDispatchInfo
) -> torch.Tensor:
    """The router's ids clamped into the static map's logical range.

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
    """
    num_logical = dispatch.partial_logical_to_all_physical_map.shape[0]
    return topk_ids.clamp(0, num_logical - 1)


class DeepseekV4MoE(nn.Module):
    # Gluon Petit with redundant experts (petit_replica_dispatch), else None.
    replica_dispatch: tuple[ExpertDispatch, int] | None = None
    # TOKENSPEED_DSV41_ROUTER_FUSED_REMAP on a Gluon Petit layer
    # (router_fused_remap_enabled), and its placement's route_remap
    # (petit_route_remap: the replica tables by default, static_route_remap
    # with the switch; None without a static placement).
    router_fused_remap: bool = False
    route_remap: tuple[ExpertDispatch, int] | None = None
    # TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL on a Gluon Petit layer
    # (shared_expert_serial_enabled): the shared expert runs on main after
    # the routed experts instead of forking before them.
    shared_expert_serial: bool = False
    # TOKENSPEED_DSV41_SHARED_JOIN_MAIN (on unless "0") on a Gluon Petit layer
    # (shared_join_main_enabled): the shared expert's branch forks before the
    # router, as with the fused remap, without the remap. False on a layer
    # that is not Petit's, and on one built with the switch at "0".
    shared_join_main: bool = False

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
        if self.use_gluon_petit and shared_expert_serial_enabled():
            self.shared_expert_serial = True
        if self.use_gluon_petit and shared_join_main_enabled():
            self.shared_join_main = True
        if self.use_gluon_petit and router_fused_remap_enabled():
            self.router_fused_remap = True
        if self.use_gluon_petit and self.static_dispatch is not None:
            self.route_remap = petit_route_remap(
                self.static_dispatch,
                self.replica_dispatch,
                fused_remap=self.router_fused_remap,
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
    ) -> TopKOutput:
        router_logits, correction_bias, hash_indices_table, routing_input_ids = (
            self._routing_inputs(hidden_states, input_ids)
        )
        # The placement's slot ids from the top-k itself (route_remap).
        remap = getattr(self, "route_remap", None)
        return self.topk(
            hidden_states,
            router_logits,
            routing_correction_bias=correction_bias,
            hash_indices_table=hash_indices_table,
            input_ids=routing_input_ids,
            **({} if remap is None else {"route_remap": remap}),
        )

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

    def _forward_routed_experts(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool,
        *,
        x_quantized: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        routing_staged: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the routed experts with optional pre-staged MegaMoE inputs.

        See ``forward_mega_moe`` for the ``x_quantized`` and ``routing_staged``
        staging contract.
        """
        routing_prepared = None
        if self.eplb_routing is not None:
            dispatch, row_mask = self.eplb_routing
            routing_prepared = dispatch, row_mask.rows(topk_output.topk_ids.shape[0])
        elif getattr(self, "route_remap", None) is not None:
            # The router's top-k wrote the slot ids (route_remap).
            record_expert_load(self.static_dispatch.load, topk_output.topk_ids)
        elif (replica := getattr(self, "replica_dispatch", None)) is not None:
            # One launch: the filler rows' clamp and the per-route replica.
            ids = dispatch_topk_ids_hashed(topk_output.topk_ids, *replica)
            record_expert_load(self.static_dispatch.load, ids)
            topk_output = topk_output._replace(topk_ids=ids)
        elif self.static_dispatch is not None:
            ids = topk_ids_logical_to_physical(
                _routable_logical_ids(topk_output.topk_ids, self.static_dispatch),
                self.static_dispatch,
            )
            record_expert_load(self.static_dispatch.load, ids)
            topk_output = topk_output._replace(topk_ids=ids)
        return self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=do_finalize,
            routing_prepared=routing_prepared,
            x_quantized=x_quantized,
            routing_staged=routing_staged,
        )

    def _forward_shared_experts(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext | None = None,
        comm_manager: CommManager | None = None,
    ) -> torch.Tensor | None:
        if self.shared_experts is None:
            return None
        if comm_manager is not None:
            hidden_states = comm_manager.pre_dense_comm(hidden_states, ctx)
        if hidden_states.shape[0] == 0:
            return None
        with nvtx_range("moe_shared_experts"):
            shared = self.shared_experts(hidden_states)
        if comm_manager is not None:
            shared, _ = comm_manager.post_dense_comm(shared, None, ctx)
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
    ) -> torch.Tensor:
        """MegaMoE over ``hidden_states``, the shared expert included.

        ``staging`` holds this forward's ``mega_moe_staging_buffers`` when
        the producer of ``hidden_states`` already wrote their FP8 codes and
        scales there. A fused router then writes the routing there too,
        unless an expert placement maps the router's logical ids afterwards:
        EPLB staging and static dispatch map and count them as without
        staging.
        """
        if staging is not None and not self.shared_expert_fused:
            raise ValueError("Pre-staged MegaMoE inputs require a fused shared expert")
        routing_out = (
            staging.routing_out
            if staging is not None
            and self.eplb_routing is None
            and self.static_dispatch is None
            else None
        )
        with nvtx_range("moe_select_experts"):
            topk_output = (
                None
                if routing_out is None
                else self._compute_staged_topk_output(
                    hidden_states, input_ids, routing_out
                )
            )
            routing_staged = topk_output is not None
            if topk_output is None:
                topk_output = self._compute_topk_output(hidden_states, input_ids)
        if self.shared_expert_fused:
            # The routed output already includes the shared expert.
            with nvtx_range("moe_mega_experts"):
                return self._forward_routed_experts(
                    hidden_states,
                    topk_output,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=True,
                    x_quantized=None if staging is None else staging.x_quantized,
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
                    x_quantized=None,
                    routing_staged=False,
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
    ) -> torch.Tensor:
        """Write the routed + shared sum into out when supplied.

        The following all-reduce can read this memory in place.
        """
        if hidden_states.shape[0] == 0 and not self.use_gluon_petit:
            return hidden_states if out is None else out.copy_(hidden_states)
        # TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL: no fork at all; the shared
        # expert follows the routed experts on this stream.
        serial = getattr(self, "shared_expert_serial", False)
        early_fork = self.experts.overlaps_shared_experts and not serial
        # TOKENSPEED_DSV41_ROUTER_FUSED_REMAP: the router runs inside the
        # fork's scope, issued before the shared expert's branch, so the fork
        # sits before the router and the top-k's only successor is the routed
        # path (router_fused_remap_enabled).
        # TOKENSPEED_DSV41_SHARED_JOIN_MAIN orders them so too, so that a HIP
        # graph replays the add after the join on Petit's queue
        # (shared_join_main_enabled).
        route_in_fork = early_fork and (
            getattr(self, "router_fused_remap", False)
            or getattr(self, "shared_join_main", False)
        )
        topk_output = None
        if not route_in_fork:
            with nvtx_range("moe_select_experts"):
                topk_output = self._compute_topk_output(hidden_states, input_ids)
        deferred_finalize = (
            hidden_states.dtype == torch.bfloat16
            and self.experts.supports_deferred_cuda_finalize
        )
        shared = None
        # A routed-expert kernel that overlaps shared experts (Gluon Petit)
        # leaves this rank waiting for its EP peers: issue the shared expert on
        # the auxiliary stream before it in every forward, eager and captured
        # (HIP graphs included). Such a kernel runs with dense TP1, so the
        # branch has no collective, and it reads nothing the kernel writes; the
        # scope joins it once, before the sum. Other kernels fork under capture
        # only, after the routed experts.
        with self.stream_fork.scope(
            enable=not serial and (early_fork or get_is_capture_mode()),
            fork_in_hip_graph=early_fork,
        ) as fork:
            if route_in_fork:
                with nvtx_range("moe_select_experts"):
                    topk_output = self._compute_topk_output(hidden_states, input_ids)
            if early_fork:
                with fork.branch():
                    shared = self._forward_shared_experts(hidden_states)
            with nvtx_range("moe_experts"):
                routed = self._forward_routed_experts(
                    hidden_states,
                    topk_output,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=not deferred_finalize,
                    x_quantized=None,
                    routing_staged=False,
                )
            if not early_fork:
                with fork.branch():
                    shared = self._forward_shared_experts(hidden_states)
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
            return result if out is None else out.copy_(result)
        if shared is None:
            return routed if out is None else out.copy_(routed)
        return torch.add(routed, shared, out=out)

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
    ) -> torch.Tensor:
        """The MoE output; ``staging`` is ``forward_mega_moe``'s."""
        if self.use_mega_moe:
            if out is not None:
                raise ValueError("DeepSeek V4 MegaMoE does not support out")
            return self.forward_mega_moe(
                hidden_states,
                input_ids,
                num_global_tokens,
                max_num_tokens_per_gpu,
                ctx,
                comm_manager,
                staging,
            )
        if staging is not None:
            raise ValueError("Pre-staged MoE inputs require MegaMoE")
        return self.forward_normal(
            hidden_states, input_ids, num_global_tokens, max_num_tokens_per_gpu, out
        )
