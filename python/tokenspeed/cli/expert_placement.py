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

"""``ts expert-placement``: preview, and pin, the expert placement a recorded load gives.

A server started with ``--expert-distribution-recorder-mode stat`` writes one
``*.expert-load.pt`` record per rank when an ``EXPERT_LOAD`` profile stops.
This command merges them exactly as ``--init-expert-location`` does, derives
the placement with the chosen EPLB algorithm, and prints, per MoE layer, how
far the busiest rank's routed rows sit above the mean rank's under the
placement the records were counted with and under the derived one -- the
expert-load part of the wait at an EP collective is that excess on the
critical path. ``--out`` writes the derived ``physical_to_logical_map``,
which ``--init-expert-location`` then pins exactly; planned from a DSpark
draft's ``*.draft-expert-load.pt`` records (given as files), it is the
draft's plan, which ``--init-draft-expert-location`` pins.

Records split by step kind (decode-only and prefill-carrying steps, as the
recorder writes them without online EPLB) are previewed per objective too:
per layer, each kind's busiest rank over its mean rank before and after.
``--objectives 2d --algorithm vector_lpt`` plans with the two kinds as two
objectives, as vLLM's static DeepSeek V4.1 plan does (``akr_eplb_plan --mode
2d``); ``all`` plans their sum and ``decode`` the decode steps alone.

``--synthetic-lognormal SIGMA`` plans a lognormal per-expert load instead, to
size a placement's effect before any load is recorded. ``--evaluate PLAN.pt``
weighs a given placement (an ``--out`` file, e.g. one planned from another
load) on the load instead of deriving one. ``--compare-records DIR`` sets a
second record set beside the first: per layer whether both name the same
busiest rank under the placements they were counted with, and the correlation
of their rank loads (how well one load stands for the other).

    ts expert-placement --records /tmp/expert-load --algorithm deepseek_refined \\
        --out /tmp/plan.pt
    ts expert-placement --records /tmp/expert-load --algorithm vector_lpt \\
        --objectives 2d --out /tmp/plan.pt
    ts expert-placement --synthetic-lognormal 1.5 --layers 40 --experts 384 \\
        --ep-size 8 --seed 0 --algorithm deepseek_refined
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from tokenspeed.runtime.moe.eplb_algorithms import EplbAlgorithm
from tokenspeed.runtime.moe.placement_maps import compute_placement_maps


# --objectives, as vLLM's akr_eplb_plan names its modes.
OBJECTIVES = ("all", "2d", "decode")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the command's flags on ``parser``."""
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--records",
        nargs="+",
        help="Per-rank *.expert-load.pt records, or directories holding them "
        "(every rank's record of one profile).",
    )
    source.add_argument(
        "--synthetic-lognormal",
        type=float,
        metavar="SIGMA",
        help="Plan exp(SIGMA * N(0, 1)) routes per expert instead of records.",
    )
    parser.add_argument(
        "--algorithm",
        choices=[algorithm.name for algorithm in EplbAlgorithm],
        help="The EPLB algorithm (--eplb-algorithm) deriving the placement; "
        "required unless --evaluate gives one.",
    )
    parser.add_argument(
        "--evaluate",
        type=Path,
        metavar="PLAN.pt",
        help="Weigh this physical_to_logical_map (an --out file) on the load "
        "instead of deriving one with --algorithm.",
    )
    parser.add_argument(
        "--compare-records",
        nargs="+",
        metavar="RECORD",
        help="A second record set (files or directories) of the same layers "
        "and ranks: per layer, the same busiest rank or not and the correlation "
        "of the two sets' rank loads.",
    )
    parser.add_argument(
        "--objectives",
        choices=OBJECTIVES,
        default="all",
        help="The load the placement is derived from: all (the records' "
        "total), 2d (decode-only and prefill-carrying steps as two objectives; "
        "records split by step kind; vector_lpt balances both, the deepseek "
        "variants their sum) or decode (decode-only steps).",
    )
    parser.add_argument(
        "--redundant-experts",
        type=int,
        default=0,
        help="Extra slots per layer (--ep-num-redundant-experts); 0 permutes.",
    )
    parser.add_argument(
        "--ep-size",
        type=int,
        help="Ranks the slots span; required with --synthetic-lognormal "
        "(records carry their own).",
    )
    parser.add_argument("--layers", type=int, help="Synthetic MoE layers.")
    parser.add_argument("--experts", type=int, help="Synthetic routed experts.")
    parser.add_argument("--seed", type=int, help="Seed of the synthetic load.")
    parser.add_argument(
        "--out",
        type=Path,
        help="Write the derived physical_to_logical_map here (.pt) for "
        "--init-expert-location.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the per-layer rows and the summary as one JSON object.",
    )


@dataclass(frozen=True)
class LayerBalance:
    """One layer's busiest-rank load over the mean rank load.

    Attributes:
        layer: The MoE layer (row of the placement tables).
        before: Under the placement the load was counted with (trivial for a
            synthetic load).
        after: Under the derived placement.
        bound: The least any permutation can reach: the mean, or the hottest
            expert sharing its rank with the coldest; 1.0 with replicas.
        hottest_share: The hottest expert's share of the layer's routes.
        busiest_before: The busiest rank under the counted placement (the
            rank whose experts' rows end an EP collective last; lowest on ties).
        busiest_after: The busiest rank under the derived placement.
        routes: The layer's routed rows counted (top-k per token): equal in
            every layer of one record set, top_k x the tokens forwarded.
    """

    layer: int
    before: float
    after: float
    bound: float
    hottest_share: float
    busiest_before: int = 0
    busiest_after: int = 0
    routes: int = 0


def rank_loads(
    logical_count: torch.Tensor, physical_to_logical: torch.Tensor, ep_size: int
) -> torch.Tensor:
    """``[layers, ep_size]`` routes per rank, each expert's split evenly over its slots."""
    logical = logical_count.double()
    replicas = torch.zeros_like(logical).scatter_add_(
        1, physical_to_logical.long(), torch.ones_like(physical_to_logical).double()
    )
    per_slot = (logical / replicas.clamp_min(1)).gather(1, physical_to_logical.long())
    return per_slot.view(logical.shape[0], ep_size, -1).sum(-1)


def permutation_bound(logical_count: torch.Tensor, ep_size: int) -> torch.Tensor:
    """``[layers]`` least busiest-rank load of any permutation, over the mean rank load."""
    ordered = logical_count.double().sort(-1).values
    per_rank = ordered.shape[1] // ep_size
    mean = ordered.sum(-1) / ep_size
    hottest = ordered[:, -1] + ordered[:, : per_rank - 1].sum(-1)
    return torch.maximum(mean, hottest) / mean.clamp_min(1e-30)


def balance(
    logical_count: torch.Tensor,
    before: torch.Tensor,
    after: torch.Tensor,
    ep_size: int,
) -> list[LayerBalance]:
    """Per-layer busiest-over-mean rank load before and after a placement."""

    def busiest_over_mean(physical_to_logical):
        loads = rank_loads(logical_count, physical_to_logical, ep_size)
        top = loads.max(-1)
        return top.values / loads.mean(-1).clamp_min(1e-30), top.indices

    before_ratio, before_rank = busiest_over_mean(before)
    after_ratio, after_rank = busiest_over_mean(after)

    permutes = after.shape[1] == logical_count.shape[1]
    bound = (
        permutation_bound(logical_count, ep_size)
        if permutes
        else torch.ones(logical_count.shape[0], dtype=torch.float64)
    )
    total = logical_count.double().sum(-1).clamp_min(1e-30)
    hottest = logical_count.double().max(-1).values / total
    routes = logical_count.sum(-1).tolist()
    return [
        LayerBalance(
            layer, float(b), float(a), float(lb), float(h), int(rb), int(ra), int(n)
        )
        for layer, (b, a, lb, h, rb, ra, n) in enumerate(
            zip(
                before_ratio.tolist(),
                after_ratio.tolist(),
                bound.tolist(),
                hottest.tolist(),
                before_rank.tolist(),
                after_rank.tolist(),
                routes,
            )
        )
    ]


def summarize(rows: list[LayerBalance]) -> dict[str, float]:
    """Mean busiest-over-mean before and after, and the share of the excess removed."""
    before = sum(row.before - 1 for row in rows)
    after = sum(row.after - 1 for row in rows)
    return {
        "layers": len(rows),
        "mean_before": 1 + before / len(rows),
        "mean_after": 1 + after / len(rows),
        "mean_bound": sum(row.bound for row in rows) / len(rows),
        "max_before": max(row.before for row in rows),
        "max_after": max(row.after for row in rows),
        "excess_removed": 1 - after / before if before > 0 else 0.0,
        "routes_min": min(row.routes for row in rows),
        "routes_max": max(row.routes for row in rows),
    }


def synthetic_load(sigma: float, layers: int, experts: int, seed: int) -> torch.Tensor:
    """``[layers, experts]`` int64 routes, ``round(1000 * exp(sigma * N(0, 1)))``."""
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randn(layers, experts, generator=generator, dtype=torch.float64)
    return (1000 * torch.exp(sigma * draws)).round().long()


def _pinning_flag(paths: list[str] | None) -> str:
    """The server flag that pins a plan of these records: the draft's for a
    draft's records (every file a ``*.draft-expert-load.pt``)."""
    from tokenspeed.runtime.moe.expert_location import DRAFT_EXPERT_LOAD_RECORD_SUFFIX

    if paths and all(
        str(path).endswith(DRAFT_EXPERT_LOAD_RECORD_SUFFIX) for path in paths
    ):
        return "--init-draft-expert-location"
    return "--init-expert-location"


def _records(paths: list[str]) -> dict:
    # Deferred: the record format lives with the runtime's placement tables.
    from tokenspeed.runtime.moe.expert_location import (
        EXPERT_LOAD_RECORD_SUFFIX,
        merge_expert_load_records,
    )

    files: list[str] = []
    for path in map(Path, paths):
        if path.is_dir():
            found = sorted(str(p) for p in path.glob(f"*{EXPERT_LOAD_RECORD_SUFFIX}"))
            if not found:
                raise SystemExit(
                    f"{path} holds no *{EXPERT_LOAD_RECORD_SUFFIX} records"
                )
            files += found
        else:
            files.append(str(path))
    return merge_expert_load_records(files)


@dataclass(frozen=True)
class LayerAgreement:
    """One layer of two record sets, each under the placement it was counted with.

    Attributes:
        layer: The MoE layer.
        busiest: The busiest rank of the first set and of the second.
        same_busiest: Whether they are one rank.
        correlation: Pearson's r of the two sets' rank loads (0 when either
            is flat).
    """

    layer: int
    busiest: tuple[int, int]
    same_busiest: bool
    correlation: float


def agreement(first: dict, second: dict) -> list[LayerAgreement]:
    """Per-layer busiest-rank agreement and rank-load correlation of two merged record sets."""
    if (
        first["ep_size"] != second["ep_size"]
        or first["logical_count"].shape != second["logical_count"].shape
    ):
        raise SystemExit(
            "--compare-records: the record sets differ in ranks, layers or experts"
        )
    ep_size = first["ep_size"]
    loads = [
        rank_loads(m["logical_count"], m["physical_to_logical_map"], ep_size)
        for m in (first, second)
    ]
    rows = []
    for layer in range(loads[0].shape[0]):
        a, b = loads[0][layer], loads[1][layer]
        da, db = a - a.mean(), b - b.mean()
        norm = float(da.norm() * db.norm())
        r = float((da * db).sum()) / norm if norm > 0 else 0.0
        busiest = (int(a.argmax()), int(b.argmax()))
        rows.append(LayerAgreement(layer, busiest, busiest[0] == busiest[1], r))
    return rows


def planned_load(merged: dict, objectives: str) -> torch.Tensor:
    """The load ``--objectives`` plans: ``[layers, E]``, or ``[2, layers, E]`` for 2d."""
    if objectives == "all":
        return merged["logical_count"]
    by_kind = merged.get("logical_count_by_step_kind")
    if by_kind is None:
        raise SystemExit(
            f"--objectives {objectives} needs records split by step kind "
            "(logical_count_by_step_kind: a recorder without --enable-eplb "
            "writes them); these records hold only their total"
        )
    return by_kind if objectives == "2d" else by_kind[0]


def objective_balance(
    merged: dict, before: torch.Tensor, after: torch.Tensor, ep_size: int
) -> dict[str, list[LayerBalance]]:
    """Per step kind of split records, the per-layer balance; empty without a split."""
    by_kind = merged.get("logical_count_by_step_kind")
    if by_kind is None:
        return {}
    return {
        kind: balance(count, before, after, ep_size)
        for kind, count in zip(merged["step_kinds"], by_kind)
    }


def run(args: argparse.Namespace) -> int:
    """Derive (or take) the placement, print its balance and write it with ``--out``."""
    if (args.algorithm is None) == (args.evaluate is None):
        raise SystemExit(
            "give --algorithm to derive a placement or --evaluate PLAN.pt to weigh one"
        )
    if args.compare_records is not None and args.records is None:
        raise SystemExit("--compare-records sets a record set beside --records")
    if args.records is not None:
        if any(v is not None for v in (args.layers, args.experts, args.seed)):
            raise SystemExit("--layers, --experts and --seed describe a synthetic load")
        merged = _records(args.records)
        logical_count = merged["logical_count"]
        planned = planned_load(merged, args.objectives)
        before = merged["physical_to_logical_map"]
        ep_size = merged["ep_size"]
        if args.ep_size is not None and args.ep_size != ep_size:
            raise SystemExit(f"the records were counted at ep_size={ep_size}")
    else:
        if None in (args.ep_size, args.layers, args.experts, args.seed):
            raise SystemExit(
                "--synthetic-lognormal needs --ep-size, --layers, --experts, --seed"
            )
        if args.objectives != "all":
            raise SystemExit("a synthetic load has one objective: --objectives all")
        merged = {}
        logical_count = synthetic_load(
            args.synthetic_lognormal, args.layers, args.experts, args.seed
        )
        planned = logical_count
        ep_size = args.ep_size
        before = torch.arange(args.experts).repeat(args.layers, 1)
    num_physical = logical_count.shape[-1] + args.redundant_experts
    start = time.perf_counter()
    if args.evaluate is not None:
        after = torch.load(args.evaluate, weights_only=True)["physical_to_logical_map"]
        if after.shape[0] != logical_count.shape[0] or after.shape[1] % ep_size:
            raise SystemExit(
                f"{args.evaluate}: a [{after.shape[0]}, {after.shape[1]}] map does not fit "
                f"{logical_count.shape[0]} layers on {ep_size} ranks"
            )
    else:
        after, _ = compute_placement_maps(
            planned,
            num_physical_experts=num_physical,
            ep_size=ep_size,
            num_groups=None,
            num_nodes=1,
            algorithm=EplbAlgorithm[args.algorithm],
        )
    seconds = time.perf_counter() - start
    rows = balance(logical_count, before, after, ep_size)
    summary = summarize(rows) | {
        "plan_seconds": seconds,
        "objectives": args.objectives,
    }
    per_kind = objective_balance(merged, before, after, ep_size)
    agreeing = None
    if args.compare_records is not None:
        agreeing = agreement(merged, _records(args.compare_records))
        correlations = sorted(row.correlation for row in agreeing)
        summary |= {
            "same_busiest_layers": sum(row.same_busiest for row in agreeing),
            "correlation_median": correlations[len(correlations) // 2],
        }
    if args.out is not None:
        torch.save({"physical_to_logical_map": after.to(torch.int64)}, args.out)
    if args.json:
        doc = {"rows": [asdict(row) for row in rows], "summary": summary}
        if agreeing is not None:
            doc["agreement"] = [asdict(row) for row in agreeing]
        if per_kind:
            doc["step_kinds"] = {
                kind: {
                    "rows": [asdict(row) for row in kind_rows],
                    "summary": summarize(kind_rows),
                    "forwards": int(merged["forwards_by_step_kind"][index]),
                }
                for index, (kind, kind_rows) in enumerate(per_kind.items())
            }
        print(json.dumps(doc))
        return 0
    print("layer  before   after   bound  hottest  busiest rank before/after")
    for row in rows:
        print(
            f"{row.layer:5d}  {row.before:6.4f}  {row.after:6.4f}  {row.bound:6.4f}"
            f"  {row.hottest_share:7.4f}  {row.busiest_before:d}/{row.busiest_after:d}"
        )
    print(
        f"busiest/mean rank load, mean over {summary['layers']} layers: "
        f"{summary['mean_before']:.4f} -> {summary['mean_after']:.4f} "
        f"(bound {summary['mean_bound']:.4f}; max {summary['max_before']:.4f} -> "
        f"{summary['max_after']:.4f}); excess removed "
        f"{summary['excess_removed']:.4f}; planned in {seconds:.2f} s"
    )
    print(f"routes per layer: min {summary['routes_min']} max {summary['routes_max']}")
    if per_kind:
        kinds = list(per_kind)
        print(
            "per step kind, busiest/mean rank load before -> after "
            f"(planned on --objectives {args.objectives}):"
        )
        print("layer  " + "  ".join(f"{kind:>17s}" for kind in kinds))
        for layer, kind_rows in enumerate(zip(*per_kind.values())):
            print(
                f"{layer:5d}  "
                + "  ".join(f"{r.before:6.4f} -> {r.after:6.4f}" for r in kind_rows)
            )
        for index, (kind, kind_rows) in enumerate(per_kind.items()):
            kind_summary = summarize(kind_rows)
            print(
                f"{kind} steps ({int(merged['forwards_by_step_kind'][index])} "
                f"forwards, {sum(r.routes for r in kind_rows)} routes): "
                f"busiest/mean mean over {kind_summary['layers']} layers "
                f"{kind_summary['mean_before']:.4f} -> {kind_summary['mean_after']:.4f} "
                f"(bound {kind_summary['mean_bound']:.4f}; max "
                f"{kind_summary['max_before']:.4f} -> {kind_summary['max_after']:.4f}); "
                f"excess removed {kind_summary['excess_removed']:.4f}"
            )
    if agreeing is not None:
        print(
            f"against --compare-records: same busiest rank in "
            f"{summary['same_busiest_layers']}/{len(agreeing)} layers; rank-load "
            f"correlation median {summary['correlation_median']:.3f}"
        )
    if args.out is not None:
        print(f"wrote {args.out}: pass it to {_pinning_flag(args.records)}")
    return 0


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="tokenspeed expert-placement",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_arguments(parser)
    sys.exit(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main(sys.argv[1:])
