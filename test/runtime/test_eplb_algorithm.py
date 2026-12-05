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

"""The EPLB placement algorithm is deterministic and exact on the host.

Online rebalancing derives the placement on one rank and broadcasts it, but
the same inputs must still give the same maps on every run: equal loads tie
in index order (stable sort), and counts are kept in double precision so a
long window cannot be rounded by float32.
"""

from __future__ import annotations

import torch

from tokenspeed.runtime.moe.eplb_algorithms import EplbAlgorithm, deepseek
from tokenspeed.runtime.moe.expert_location import compute_placement_maps


def _maps(load, **kwargs):
    return compute_placement_maps(
        load,
        num_groups=None,
        num_nodes=1,
        algorithm=EplbAlgorithm.deepseek,
        **kwargs,
    )


def test_two_calls_on_the_same_load_give_the_same_maps():
    torch.manual_seed(3)
    load = torch.randint(0, 1000, (4, 64))
    first = _maps(load, num_physical_experts=96, ep_size=8)
    second = _maps(load.clone(), num_physical_experts=96, ep_size=8)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert first[0].shape == (4, 96) and first[1].shape == (4, 64, 33)


def test_ties_resolve_in_index_order():
    # Every expert equally loaded: the packing must not depend on sort
    # instability; the hot replicas go to the lowest ids first.
    load = torch.full((2, 8), 10)
    phy2log, _ = _maps(load, num_physical_experts=12, ep_size=4)
    for layer in range(2):
        counts = torch.bincount(phy2log[layer].long(), minlength=8).tolist()
        # Four extra slots: experts 0..3 get the replicas, in order.
        assert counts == [2, 2, 2, 2, 1, 1, 1, 1]
    # Equal weights pack round-robin: the first pack with the least weight.
    packing, _ = deepseek.balanced_packing(torch.full((1, 8), 1.0), 4)
    assert packing.tolist() == [[0, 1, 2, 3, 0, 1, 2, 3]]


def test_every_expert_keeps_a_replica_and_counts_stay_exact_past_two_to_24():
    # Counts past 2^24 collapse to one value in float32 (the spacing at 2^26
    # is 8), which would hand the replicas to experts 0 and 1 by tie order;
    # in double the two hottest experts, 1 and 2, get them.
    big = torch.tensor([[2**26, 2**26 + 3, 2**26 + 2, 2**26 + 1]])
    assert big.float().unique().numel() == 1
    phy2log, _ = _maps(big, num_physical_experts=6, ep_size=2)
    assert torch.bincount(phy2log[0].long(), minlength=4).tolist() == [1, 2, 2, 1]
    torch.manual_seed(7)
    load = torch.randint(0, 50, (3, 16))
    load[:, 5] = 0  # a cold expert still gets exactly one slot
    phy2log, log2phy = _maps(load, num_physical_experts=24, ep_size=4)
    for layer in range(3):
        assert set(phy2log[layer].tolist()) == set(range(16))
    assert ((log2phy >= 0).sum(-1) >= 1).all()
    assert (log2phy[:, 5] >= 0).sum(-1).tolist() == [1, 1, 1]


# ----------------------------------------------------------------------
# deepseek_refined: a permutation plan for a fixed number of slots per rank.
# ----------------------------------------------------------------------


def _rank_loads(load: torch.Tensor, phy2log: torch.Tensor, ep_size: int):
    """[layers, ep_size] routes each rank receives under a permutation plan."""
    return (
        load.double().gather(1, phy2log.long()).view(load.shape[0], ep_size, -1).sum(-1)
    )


def _skewed_load(layers: int, experts: int, sigma: float, seed: int):
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randn(layers, experts, generator=generator, dtype=torch.float64)
    return (1000 * torch.exp(sigma * draws)).round().long()


def test_refined_plan_is_a_permutation_no_worse_than_the_greedy_packing():
    # 384 experts over EP8 (48 slots per rank, no replicas), as DeepSeek V4.1
    # Flash serves them under Gluon Petit, at three lognormal skews.
    for sigma, seed in ((0.5, 0), (1.0, 1), (1.5, 2)):
        load = _skewed_load(8, 384, sigma, seed)
        greedy, _ = _maps(load, num_physical_experts=384, ep_size=8)
        refined, _ = compute_placement_maps(
            load,
            num_physical_experts=384,
            ep_size=8,
            num_groups=None,
            num_nodes=1,
            algorithm=EplbAlgorithm.deepseek_refined,
        )
        for layer in range(load.shape[0]):
            assert sorted(refined[layer].tolist()) == list(range(384))
        trivial = torch.arange(384).repeat(load.shape[0], 1)
        # No plan beats the mean rank load, nor the hottest expert sharing its
        # rank with the 47 coldest.
        ordered = load.double().sort(-1).values
        bound = torch.maximum(
            ordered.sum(-1) / 8, ordered[:, -1] + ordered[:, :47].sum(-1)
        )
        busiest = {
            name: _rank_loads(load, plan, 8).max(-1).values
            for name, plan in (
                ("trivial", trivial),
                ("greedy", greedy),
                ("refined", refined),
            )
        }
        assert (busiest["refined"] <= busiest["greedy"]).all()
        assert (busiest["greedy"] < busiest["trivial"]).all()
        # Within 0.1 % of that lower bound on every layer.
        assert (busiest["refined"] <= bound * 1.001).all(), (sigma, busiest, bound)


def test_refinement_lowers_a_packing_the_greedy_step_leaves_uneven():
    # Zipf(0.6) loads: the greedy packing leaves its busiest rank about 3 %
    # above the mean; exchanges bring it to the mean within one route.
    load = (1e6 / torch.arange(1, 385, dtype=torch.float64) ** 0.6).round().long()
    load = load[torch.randperm(384, generator=torch.Generator().manual_seed(5))]
    load = load.unsqueeze(0)
    pack, rank = deepseek.balanced_packing(load.double(), 8)
    refined_pack, refined_rank = deepseek.refine_packing(load, pack, rank, 8)

    def busiest_over_mean(pack_index):
        loads = torch.zeros(8, dtype=torch.float64).scatter_add_(
            0, pack_index[0], load[0].double()
        )
        return (loads.max() / loads.mean()).item()

    assert busiest_over_mean(pack) > 1.02
    assert busiest_over_mean(refined_pack) < 1.0001
    # Still 48 items a pack, each at a distinct position.
    assert torch.bincount(refined_pack[0], minlength=8).tolist() == [48] * 8
    slots = refined_pack[0] * 48 + refined_rank[0]
    assert sorted(slots.tolist()) == list(range(384))


def test_refined_plan_is_deterministic_and_keeps_an_already_balanced_packing():
    load = _skewed_load(4, 384, 1.2, 9)
    kwargs = dict(
        num_physical_experts=384,
        ep_size=8,
        num_groups=None,
        num_nodes=1,
        algorithm=EplbAlgorithm.deepseek_refined,
    )
    first, _ = compute_placement_maps(load, **kwargs)
    second, _ = compute_placement_maps(load.clone(), **kwargs)
    assert torch.equal(first, second)
    # Equal loads: the greedy round-robin is already optimal, nothing moves.
    flat = torch.full((1, 16), 5)
    pack, rank = deepseek.balanced_packing(flat.double(), 4)
    assert all(
        torch.equal(x, y)
        for x, y in zip((pack, rank), deepseek.refine_packing(flat, pack, rank, 4))
    )
