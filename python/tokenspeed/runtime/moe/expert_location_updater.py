# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
#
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

"""Executes a committed expert placement: move slot weights, switch the tables.

Runs on the forward thread (``DeviceHandle.apply_expert_placement``), inside
the execution stream, one chunk of layers per call. Per layer:

1. P2P: receive every incoming slot into the **staging buffer** and send
   every outgoing slot from its live tensor, in one ``batch_isend_irecv``
   over the EP device group, then wait. The plan orders both ends by logical
   expert id, so the pairs match without any further agreement. Live slots
   are not written until every P2P completed, so the sends need no clone.
2. Same-GPU copies live -> staging (an expert moving between two local slots
   may be part of a cycle).
3. Live writes: staging -> live for the received and same-GPU slots, then
   free-riders live -> live in slot order (the source landed first).
4. The layer's routing tables switch in place
   (``ExpertLocationMetadata.switch_layer``; the host rows of the whole chunk
   were prepared once up front), so a forward never sees a layer whose
   tables and slots disagree.

The staging buffer is one layer's worth of slot tensors, reserved at startup
before the KV arena is sized (a transient allocation inside the op could not
be guaranteed under a cache-first memory budget). Slot tensors are the
*processed* parameters (quantized weights and scales included): the rebalance
moves bytes between identical slots and never re-runs weight processing.

Each rebalance's cost is logged where it runs (``note_snapshot``,
``log_chunk``): the snapshot's group load (summed over the EP group's gloo
group when each rank counted its own tokens), then per applied chunk one line
a rank with its slots and bytes and the apply's milliseconds, and on EP rank 0
one line of each chunk layer's busiest rank over the mean rank, observed in
the snapshot and expected under the committed rows, per step kind when the
counters keep them apart. The Python logger stamps whole seconds, so the
lines carry their own UTC time to the microsecond.

Steady stride (``TOKENSPEED_EPLB_STEADY_STRIDE`` = N >= 2, off by default):
the first ``STEADY_AFTER_REBALANCES`` rebalances run as the controller
schedules them (the placement converges from its seed while the load moves
from the warm-up's to the steady one), then only every N-th is planned and
moved. A declined rebalance's snapshot neither reads nor resets the counters
(``ExpertLocationMetadata.empty_load_snapshot``): the controller keeps every
row of a layer without traffic, commits no move, and each of its chunks
returns at once, with no device work and no host wait
(``skips_chunk``). The counters keep counting, so the next planned snapshot
covers every forward since the last planned one. Every rank declines the same
rebalances: the decision depends only on the rebalance's index.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

import torch
import torch.distributed as dist

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.moe.expert_load_rows import EXPERT_LOAD_STEP_KINDS
from tokenspeed.runtime.moe.expert_location import (
    ExpertLoadSnapshot,
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    get_global_expert_location_metadata,
)
from tokenspeed.runtime.moe.expert_rebalance import ExpertRebalanceSpecs, SlotMoves
from tokenspeed.runtime.utils.env import envs

__all__ = [
    "STEADY_AFTER_REBALANCES",
    "ExpertLocationUpdater",
    "build_expert_location_updater",
    "busiest_over_mean",
    "expected_rank_load",
    "steady_stride_declines",
]

logger = logging.getLogger(__name__)

# Rebalances that always run under a steady stride: at DEP8 C=1024 AgentX the
# live placement converges from its trivial seed within about ten of them
# (dsv41-mi355-dep8-catch-up-vllm r3-e1: H6's observed decode busiest/mean
# 2.12, 1.06, 1.30, 1.08, 1.03, 1.03, 1.02, 1.02 at rebalances 1-8, 1.012 from
# 11 on), and the warm-up's load is not the steady one.
STEADY_AFTER_REBALANCES = 12


def steady_stride_declines(index: int, stride: int) -> bool:
    """Whether rebalance ``index`` (1-based, the controller's count) is
    declined under a steady stride of ``stride``: never with ``stride`` <= 1
    or within the first ``STEADY_AFTER_REBALANCES``; after them every
    ``stride``-th is planned (``STEADY_AFTER_REBALANCES + stride``,
    ``+ 2 stride``, ...) and the others are declined."""
    if stride <= 1 or index <= STEADY_AFTER_REBALANCES:
        return False
    return (index - STEADY_AFTER_REBALANCES) % stride != 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def busiest_over_mean(rank_load: torch.Tensor) -> list[float]:
    """Per layer, the busiest rank's load over the mean rank's, from
    ``[layers, ranks]`` loads (``nan`` for a layer with none): the inverse of
    ``load_balancedness``."""
    rank_load = rank_load.double()
    mean = rank_load.mean(-1)
    ratio = rank_load.max(-1).values / mean
    return [float(r) if m > 0 else float("nan") for r, m in zip(ratio, mean)]


def expected_rank_load(
    logical_count: torch.Tensor, physical_to_logical_map: torch.Tensor, ep_size: int
) -> torch.Tensor:
    """``[layers, ranks]`` loads a placement is expected to give each rank:
    every expert's ``[layers, logical]`` routes split evenly over its
    replicas in ``physical_to_logical_map`` ``[layers, physical]`` (the
    expectation of every hashed replica choice), slots owned contiguously."""
    rows = physical_to_logical_map.long()
    replicas = torch.zeros_like(logical_count, dtype=torch.float64)
    replicas.scatter_add_(1, rows, torch.ones_like(rows, dtype=torch.float64))
    per_slot = logical_count.double().gather(1, rows) / replicas.gather(1, rows)
    return per_slot.view(rows.shape[0], ep_size, -1).sum(-1)


class ExpertLocationUpdater:
    """Moves expert weights between slots and switches the routing tables in place.

    Args:
        placement: The live placement whose tables are rewritten.
        weights_of_layer: Each MoE layer's slot tensors, every one
            ``[num_local, ...]`` in slot order (the processed parameters). A
            layer absent from the mapping (a pipeline stage that does not hold
            it) still has its tables switched.
        process_group: The EP device process group the P2P rides; its issue
            order is one sequence on every rank (the MoE kernels' group).
        peer_ranks: The global rank of every EP rank, in EP-rank order.
        ep_rank: This rank's position among ``peer_ranks``.
        all_to_all_ep: Whether each rank routes only its own tokens (the load
            must then be summed over the EP group).
        num_groups: The model's expert groups, or None.
        num_nodes: Nodes the job spans.
        cpu_group: The EP group's gloo group, over which ``note_snapshot``
            sums the ranks' loads for the cost lines when each rank counted
            its own tokens; None leaves them rank-local (named so).
    """

    def __init__(
        self,
        placement: ExpertLocationMetadata,
        weights_of_layer: Mapping[int, Sequence[torch.Tensor]],
        *,
        process_group: dist.ProcessGroup,
        peer_ranks: Sequence[int],
        ep_rank: int,
        all_to_all_ep: bool,
        num_groups: int | None,
        num_nodes: int,
        cpu_group: dist.ProcessGroup | None = None,
    ) -> None:
        if len(peer_ranks) != placement.ep_size or ep_rank != placement.ep_rank:
            raise ValueError(
                f"EP group of {len(peer_ranks)} ranks (rank {ep_rank}) does not "
                f"match the placement's ep_size={placement.ep_size}, "
                f"ep_rank={placement.ep_rank}"
            )
        self._placement = placement
        self._weights_of_layer = {
            int(layer_id): tuple(tensors)
            for layer_id, tensors in weights_of_layer.items()
        }
        self._process_group = process_group
        self._peer_ranks = tuple(int(rank) for rank in peer_ranks)
        self._ep_rank = ep_rank
        self.specs = ExpertRebalanceSpecs(
            num_layers=placement.num_layers,
            num_logical_experts=placement.num_logical_experts,
            num_physical_experts=placement.num_physical_experts,
            ep_size=placement.ep_size,
            ep_rank=placement.ep_rank,
            ep_rank_nodes=placement.ep_rank_nodes,
            all_to_all_ep=all_to_all_ep,
            num_groups=num_groups,
            num_nodes=num_nodes,
        )
        self._staging = self._reserve_staging()
        self._cpu_group = cpu_group
        # The cost lines' state: rebalances snapshotted so far (the Rust
        # controller's "Expert rebalance <k> applied" count once applied),
        # chunks applied of the current one, and its snapshot's group load.
        self.rebalance_index = 0
        self._chunk_index = 0
        self._snapshot_load: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._snapshot_reduced = False
        # TOKENSPEED_EPLB_STEADY_STRIDE, read once: every rank of the server
        # sees the same environment, so every rank declines the same ones.
        self.steady_stride = int(envs.TOKENSPEED_EPLB_STEADY_STRIDE.get() or 0)
        self._declined = False

    def _reserve_staging(self) -> tuple[torch.Tensor, ...]:
        """One layer's worth of slot tensors; every layer must share their layout."""
        if not self._weights_of_layer:
            raise ValueError("the model exposes no routed expert weights to rebalance")
        num_local = self._placement.num_local_physical_experts
        reference: tuple[torch.Tensor, ...] | None = None
        for layer_id, tensors in sorted(self._weights_of_layer.items()):
            if not 0 <= layer_id < self._placement.num_layers:
                raise ValueError(
                    f"layer {layer_id} is outside the placement's "
                    f"{self._placement.num_layers} layers"
                )
            for index, tensor in enumerate(tensors):
                if tensor.ndim < 1 or tensor.shape[0] != num_local:
                    raise ValueError(
                        f"layer {layer_id} tensor {index} has shape "
                        f"{tuple(tensor.shape)}; slot tensors are "
                        f"[{num_local}, ...], one row per local slot"
                    )
                if not tensor[0].is_contiguous():
                    raise ValueError(
                        f"layer {layer_id} tensor {index} slots are not contiguous; "
                        "P2P moves whole slots"
                    )
            if reference is None:
                reference = tensors
                continue
            if len(tensors) != len(reference) or any(
                t.shape != r.shape or t.dtype != r.dtype or t.device != r.device
                for t, r in zip(tensors, reference)
            ):
                raise ValueError(
                    f"layer {layer_id}'s slot tensors differ in layout from the "
                    "first MoE layer's; the staging buffer is shared by every layer"
                )
        assert reference is not None
        return tuple(torch.empty_like(tensor) for tensor in reference)

    @property
    def staging_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._staging)

    @property
    def slot_bytes(self) -> int:
        """Bytes of one slot over every slot tensor of a layer."""
        return self.staging_bytes // self._placement.num_local_physical_experts

    def declines_next_snapshot(self) -> bool:
        """Whether the next rebalance is declined under the steady stride
        (``steady_stride_declines`` of its index); False when it is off."""
        return steady_stride_declines(self.rebalance_index + 1, self.steady_stride)

    def note_declined(self, *, model: str) -> None:
        """Count a declined rebalance (its snapshot was
        ``empty_load_snapshot``) and log it, so the cost lines' index stays
        the controller's 'applied' count; its chunks then move nothing."""
        self.rebalance_index += 1
        self._chunk_index = 0
        self._snapshot_load = {}
        self._declined = True
        logger.info(
            f"Expert rebalance {self.rebalance_index} {model} declined (steady stride "
            f"{self.steady_stride} after {STEADY_AFTER_REBALANCES}): counters kept, "
            f"no move; at {_utc_now()}"
        )

    def skips_chunk(
        self,
        layer_ids: Sequence[int],
        new_rows: torch.Tensor,
        moves_by_layer: Mapping[int, SlotMoves],
    ) -> bool:
        """Whether a chunk is the no-op of a declined rebalance: then it moves
        no slot and its rows are the live ones, so it needs no device work,
        no table switch and no host wait. False outside a declined rebalance.

        Raises:
            RuntimeError: A declined rebalance's chunk moves a slot or changes
                a row (the controller did not keep the live placement).
        """
        if not self._declined:
            return False
        live = self._placement.physical_to_logical_map_cpu[list(layer_ids)]
        if any(not moves_by_layer[layer_id].is_empty for layer_id in layer_ids) or (
            not torch.equal(live.to(torch.int64), new_rows.to(torch.int64))
        ):
            raise RuntimeError(
                f"Expert rebalance {self.rebalance_index}: a declined rebalance's chunk "
                f"{list(layer_ids)} moves slots or changes rows"
            )
        self._chunk_index += 1
        return True

    def note_snapshot(self, snapshot: ExpertLoadSnapshot, *, model: str) -> None:
        """Start a rebalance's cost lines from the snapshot its plan comes from.

        Keeps the group's load, physical ``[layers, physical]`` under the
        snapshot's placement and logical ``[layers, logical]``, in total and
        per step kind when the snapshot splits them, for ``log_chunk``'s
        balance line. When each rank counted only its own tokens they are
        summed over the EP group's gloo group: one CPU all-reduce, run by every
        EP rank inside the snapshot's gated round, and timed on the line.

        Args:
            snapshot: This rank's snapshot (``ExpertLocationMetadata.snapshot_load``).
            model: ``target`` or ``draft``, as the controller names it.
        """
        self.rebalance_index += 1
        self._chunk_index = 0
        self._declined = False
        loads = {"total": (snapshot.physical_count, snapshot.logical_count)}
        if snapshot.logical_count_by_step_kind is not None:
            for kind, name in enumerate(EXPERT_LOAD_STEP_KINDS):
                loads[name] = (
                    snapshot.physical_count_by_step_kind[kind],
                    snapshot.logical_count_by_step_kind[kind],
                )
        local_routes = {
            name: int(physical.sum()) for name, (physical, _) in loads.items()
        }
        reduce = (
            self.specs.all_to_all_ep
            and self.specs.ep_size > 1
            and self._cpu_group is not None
        )
        start = time.perf_counter()
        if reduce:
            flat = torch.cat(
                [t.reshape(-1).to(torch.int64) for pair in loads.values() for t in pair]
            )
            dist.all_reduce(flat, group=self._cpu_group)
            offset, reduced = 0, {}
            for name, pair in loads.items():
                parts = []
                for t in pair:
                    parts.append(flat[offset : offset + t.numel()].view(t.shape))
                    offset += t.numel()
                reduced[name] = tuple(parts)
            loads = reduced
        reduce_ms = (time.perf_counter() - start) * 1e3
        self._snapshot_load = loads
        self._snapshot_reduced = reduce or not self.specs.all_to_all_ep
        split = ", ".join(
            f"{name} {routes}"
            for name, routes in local_routes.items()
            if name != "total"
        )
        group = (
            f"summed over {self.specs.ep_size} EP ranks in {reduce_ms:.3f} ms"
            if reduce
            else (
                "the group's (every rank counts every token)"
                if not self.specs.all_to_all_ep
                else "rank-local (no EP gloo group)"
            )
        )
        logger.info(
            f"Expert rebalance {self.rebalance_index} {model} snapshot: EP rank "
            f"{self._ep_rank} counted {local_routes['total']} routes"
            f"{f' ({split})' if split else ''}; load {group}; at {_utc_now()}"
        )

    def log_chunk(
        self,
        layer_ids: Sequence[int],
        new_rows: torch.Tensor,
        moves_by_layer: Mapping[int, SlotMoves],
        *,
        model: str,
        started: str,
        host_ms: float,
        device_ms: float | None,
    ) -> None:
        """Log an applied chunk's cost and its layers' balance.

        Every rank: its slots received, sent, copied on the GPU and
        free-riding, the bytes written into its slots (received + same-GPU +
        free-riders, each ``slot_bytes``) and sent, and the apply's
        milliseconds (host: from the call to the execution stream's
        synchronize; device: between events around the apply on that stream,
        when the device has them). EP rank 0: per layer the busiest rank over
        the mean rank, observed in the snapshot (``note_snapshot``) under the
        placement it was counted on and expected under ``new_rows`` (each
        expert's load split evenly over its replicas), in total and per step
        kind when the snapshot splits them. Call after ``apply``.

        Args:
            layer_ids: The chunk's layers.
            new_rows: Their committed rows ``[len(layer_ids), physical]``.
            moves_by_layer: This rank's ``SlotMoves`` per layer.
            model: ``target`` or ``draft``.
            started: UTC time the apply was called (ISO 8601, microseconds).
            host_ms: Milliseconds from the call to the synchronize.
            device_ms: Milliseconds between the device events, or None.
        """
        self._chunk_index += 1
        moves = [moves_by_layer[layer_id] for layer_id in layer_ids]
        held = [layer_id in self._weights_of_layer for layer_id in layer_ids]
        received = sum(len(m.recv) for m, h in zip(moves, held) if h)
        sent = sum(len(m.send) for m, h in zip(moves, held) if h)
        same_gpu = sum(len(m.local_copy) for m, h in zip(moves, held) if h)
        free_riders = sum(len(m.free_rider) for m, h in zip(moves, held) if h)
        slot_bytes = self.slot_bytes
        layers = ",".join(str(layer_id) for layer_id in layer_ids)
        device = "-" if device_ms is None else f"{device_ms:.3f}"
        logger.info(
            f"Expert rebalance {self.rebalance_index} {model} chunk "
            f"{self._chunk_index} layers {layers}: EP rank {self._ep_rank} "
            f"received {received} slots, sent {sent}, same-GPU {same_gpu}, "
            f"free-riders {free_riders}; wrote "
            f"{(received + same_gpu + free_riders) * slot_bytes} bytes, sent "
            f"{sent * slot_bytes} bytes ({slot_bytes} a slot); apply {host_ms:.3f} "
            f"ms host, {device} ms device; started {started}"
        )
        if self._ep_rank != 0 or not self._snapshot_load:
            return
        index = torch.tensor(list(layer_ids), dtype=torch.long)
        ep_size = self.specs.ep_size
        parts = []
        for name, (physical, logical) in self._snapshot_load.items():
            observed = physical.index_select(0, index).view(len(layer_ids), ep_size, -1)
            expected = expected_rank_load(
                logical.index_select(0, index), new_rows, ep_size
            )
            for when, rank_load in (
                ("observed", observed.sum(-1)),
                ("expected", expected),
            ):
                values = ",".join(f"{v:.4f}" for v in busiest_over_mean(rank_load))
                parts.append(f"{when} {name} {values}")
        scope = "" if self._snapshot_reduced else " (rank-local load)"
        logger.info(
            f"Expert rebalance {self.rebalance_index} {model} chunk "
            f"{self._chunk_index} balance{scope}, busiest/mean per layer "
            f"{layers}: " + "; ".join(parts)
        )

    def prewarm(self) -> None:
        """Exchange one element with every peer so the first rebalance pays no channel setup."""
        ep_size = len(self._peer_ranks)
        if ep_size == 1:
            return
        device = self._staging[0].device
        send = torch.zeros(ep_size, dtype=torch.int32, device=device)
        recv = torch.empty(ep_size, dtype=torch.int32, device=device)
        ops = []
        for rank in range(ep_size):
            if rank == self._ep_rank:
                continue
            ops.append(self._p2p(dist.isend, send[rank], rank))
            ops.append(self._p2p(dist.irecv, recv[rank], rank))
        for work in dist.batch_isend_irecv(ops):
            work.wait()

    def _p2p(self, op, tensor: torch.Tensor, ep_rank: int) -> dist.P2POp:
        return dist.P2POp(
            op, tensor, peer=self._peer_ranks[ep_rank], group=self._process_group
        )

    def apply(
        self,
        layer_ids: Sequence[int],
        new_rows: torch.Tensor,
        moves_by_layer: Mapping[int, SlotMoves],
    ) -> None:
        """Move the weights of ``layer_ids`` and switch each layer's tables.

        Args:
            layer_ids: The chunk's layers, in order.
            new_rows: ``[len(layer_ids), num_physical]`` host rows of the
                committed placement.
            moves_by_layer: This rank's ``SlotMoves`` per layer.
        """
        # The host side of the switch (inverse rows, valid counts, static map
        # rows) is derived once for the chunk; each layer then switches with
        # a few device copies right after its weights landed.
        prepared = self._placement.prepare_layers(layer_ids, new_rows)
        for index, layer_id in enumerate(prepared.layer_ids):
            moves = moves_by_layer[layer_id]
            tensors = self._weights_of_layer.get(layer_id)
            if tensors is not None and not moves.is_empty:
                self._move_weights(layer_id, tensors, moves)
            # The table switch follows the layer's weights on the same stream.
            self._placement.switch_layer(prepared, index)

    def _move_weights(
        self, layer_id: int, tensors: Sequence[torch.Tensor], moves: SlotMoves
    ) -> None:
        staging = self._staging
        ops: list[dist.P2POp] = []
        for dst_slot, src_rank in moves.recv:
            for buffer in staging:
                ops.append(self._p2p(dist.irecv, buffer[dst_slot], src_rank))
        for src_slot, dst_rank in moves.send:
            for tensor in tensors:
                ops.append(self._p2p(dist.isend, tensor[src_slot], dst_rank))
        if ops:
            # Watchdog line: a hang in the batch below names the plan it ran.
            digest = hashlib.blake2b(
                repr((moves.recv, moves.send)).encode(), digest_size=4
            ).hexdigest()
            logger.info(
                f"Expert rebalance layer {layer_id}: {len(moves.recv)} slots in, "
                f"{len(moves.send)} slots out, {len(moves.local_copy)} same-GPU, "
                f"{len(moves.free_rider)} free-riders (plan {digest})"
            )
            for work in dist.batch_isend_irecv(ops):
                work.wait()
        for dst_slot, src_slot in moves.local_copy:
            for tensor, buffer in zip(tensors, staging):
                buffer[dst_slot].copy_(tensor[src_slot])
        for dst_slot, _ in (*moves.recv, *moves.local_copy):
            for tensor, buffer in zip(tensors, staging):
                tensor[dst_slot].copy_(buffer[dst_slot])
        for dst_slot, src_slot in moves.free_rider:
            for tensor in tensors:
                tensor[dst_slot].copy_(tensor[src_slot])


def _all_to_all_ep(model: torch.nn.Module) -> bool:
    """Whether the model's MoE layers own all-to-all dispatch (uniform over layers)."""
    flags = {
        flag
        for module in model.modules()
        if (flag := getattr(module, "supports_all_to_all_ep", None)) is not None
    }
    if len(flags) != 1:
        raise ValueError(
            "the model's MoE layers disagree on all-to-all EP"
            if flags
            else "the model has no MoE layers to rebalance"
        )
    return flags.pop()


def build_expert_location_updater(
    model: torch.nn.Module, model_config, server_args
) -> ExpertLocationUpdater:
    """Reserve the staging buffer and warm the P2P channels for ``--enable-eplb``.

    Called by the target ``ModelRunner`` right after ``load_model`` and before
    the cache profile sizes the KV arena. The EP device and gloo groups are
    created here if the MoE mapping did not already (idempotent).
    """
    placement = get_global_expert_location_metadata()
    if placement is None or placement.physical_load is None:
        raise ValueError(
            "--enable-eplb needs the expert placement with load recording "
            "(--expert-distribution-recorder-mode stat)"
        )
    mapping = server_args.mapping
    pg_manager.init_process_group(mapping.moe.ep_group)
    cpu_group = (
        pg_manager.get_process_group("gloo", mapping.moe.ep_group)
        if pg_manager.has_process_group("gloo", mapping.moe.ep_group)
        else None
    )
    updater = ExpertLocationUpdater(
        placement,
        model.routed_experts_weights_of_layer,
        process_group=pg_manager.get_device_process_group(mapping.moe.ep_group),
        peer_ranks=mapping.moe.ep_group,
        ep_rank=mapping.moe.ep_rank,
        all_to_all_ep=placement.load_rows.local_rows or _all_to_all_ep(model),
        num_groups=ModelConfigForExpertLocation.from_model_config(
            model_config
        ).num_groups,
        num_nodes=mapping.nnodes,
        cpu_group=cpu_group,
    )
    updater.prewarm()
    logger.info(
        f"Expert rebalance: staging buffer of {updater.staging_bytes / 2**20:.1f} MiB "
        f"reserved; P2P channels warmed over {len(mapping.moe.ep_group)} EP ranks"
    )
    return updater
