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

"""Vector LPT: a static placement that balances several loads at once.

A layer's experts can be loaded differently by different kinds of steps: at
attention DP the decode-only steps and the steps that carry prefill route to
different hot experts, and every EP rank of a step waits for that step's
busiest rank. Balancing their sum can leave one kind's busiest rank where it
was. This algorithm takes ``K`` loads per layer as ``K`` objectives (each
normalised to sum 1, an empty one counting as uniform) and, per layer:

1. Replicas (when there are more slots than experts): every expert gets one
   slot; each extra slot goes to the expert with the largest per-replica
   load ``max_k V[k, e] / nrep[e]``, at most one replica per rank (ties:
   lower expert id), D'Hondt style.
2. Placement: replicas in descending per-replica load (longest processing
   time first; ties: lower expert id), each to the rank with a free slot and
   no replica of that expert that minimises ``max_k (load[rank, k] +
   V[k, e] / nrep[e])`` (ties: smaller sum over k, lower rank).
3. A rank's slots hold their experts in ascending logical id.

It is the objective of vLLM's static DeepSeek V4.1 plan (``akr_eplb_plan``,
mode ``2d``: decode and prefill counts as two objectives), which assumes, as
this does, that an expert's load splits evenly over its replicas. With one
objective it is plain LPT on the summed load.
"""

from __future__ import annotations

import torch

__all__ = ["normalised_objectives", "place", "rebalance_experts", "replicate"]


def normalised_objectives(load: torch.Tensor) -> list[list[float]]:
    """``[K][E]`` shares of one layer's ``[K, E]`` loads, an empty one uniform."""
    rows = []
    for row in load.double().tolist():
        total = sum(row)
        rows.append(
            [v / total for v in row] if total > 0 else [1.0 / len(row)] * len(row)
        )
    return rows


def replicate(
    objectives: list[list[float]], num_slots: int, num_ranks: int
) -> list[int]:
    """Replicas per expert for ``num_slots`` slots (step 1)."""
    num_experts = len(objectives[0])
    if not num_experts <= num_slots <= num_ranks * num_experts:
        raise ValueError(
            f"{num_slots} slots cannot hold {num_experts} experts on {num_ranks} ranks"
        )
    peak = [max(column) for column in zip(*objectives)]
    nrep = [1] * num_experts
    for _ in range(num_slots - num_experts):
        best, best_load = -1, -1.0
        for expert in range(num_experts):
            if nrep[expert] < num_ranks and peak[expert] / nrep[expert] > best_load:
                best, best_load = expert, peak[expert] / nrep[expert]
        nrep[best] += 1
    return nrep


def place(objectives: list[list[float]], nrep: list[int], num_ranks: int) -> list[int]:
    """The logical expert of every slot, ``num_ranks`` contiguous runs (steps 2-3)."""
    num_kinds, num_experts = len(objectives), len(objectives[0])
    slots_per_rank = sum(nrep) // num_ranks
    peak = [max(column) for column in zip(*objectives)]
    order = sorted(
        (-peak[expert] / nrep[expert], expert)
        for expert in range(num_experts)
        for _ in range(nrep[expert])
    )
    load = [[0.0] * num_kinds for _ in range(num_ranks)]
    held: list[set[int]] = [set() for _ in range(num_ranks)]
    for _, expert in order:
        share = [objectives[k][expert] / nrep[expert] for k in range(num_kinds)]
        best_key, best = None, -1
        for rank in range(num_ranks):
            if len(held[rank]) >= slots_per_rank or expert in held[rank]:
                continue
            after = [load[rank][k] + share[k] for k in range(num_kinds)]
            key = (max(after), sum(after), rank)
            if best_key is None or key < best_key:
                best_key, best = key, rank
        held[best].add(expert)
        for k in range(num_kinds):
            load[best][k] += share[k]
    return [expert for rank in held for expert in sorted(rank)]


def rebalance_experts(
    objectives: torch.Tensor, num_replicas: int, num_gpus: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place every layer's slots by vector LPT over its ``K`` loads.

    Args:
        objectives: ``[K, layers, logical]`` loads, one per objective (for
            example the routes of decode-only and of prefill-carrying steps).
        num_replicas: Physical slots per layer, a multiple of ``num_gpus``.
        num_gpus: Ranks the slots are spread over, contiguously.

    Returns:
        ``physical_to_logical_map [layers, num_replicas]``,
        ``logical_to_physical_map [layers, logical, X]`` (-1 padded, X the
        most replicas of one expert) and ``expert_count [layers, logical]``,
        int64 host tensors.
    """
    if objectives.ndim != 3:
        raise ValueError(
            f"objectives must be [K, layers, logical], got {tuple(objectives.shape)}"
        )
    if num_gpus <= 0 or num_replicas % num_gpus:
        raise ValueError(f"{num_replicas} slots do not divide over {num_gpus} ranks")
    _, num_layers, num_logical = objectives.shape
    rows, counts = [], []
    for layer in range(num_layers):
        shares = normalised_objectives(objectives[:, layer])
        nrep = replicate(shares, num_replicas, num_gpus)
        rows.append(place(shares, nrep, num_gpus))
        counts.append(nrep)
    phy2log = torch.tensor(rows, dtype=torch.int64)
    logcnt = torch.tensor(counts, dtype=torch.int64)
    width = int(logcnt.max())
    log2phy = torch.full((num_layers, num_logical, width), -1, dtype=torch.int64)
    for layer, row in enumerate(rows):
        filled = [0] * num_logical
        for slot, expert in enumerate(row):
            log2phy[layer, expert, filled[expert]] = slot
            filled[expert] += 1
    return phy2log, log2phy, logcnt
