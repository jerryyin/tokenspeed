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

"""Expert placement dispatch tables: the token-pure replica choice."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe import (
    ExpertDispatch,
    dispatch_topk_ids,
    dispatch_topk_ids_hashed,
    replica_hash_salt,
)


def _dispatch() -> ExpertDispatch:
    # Three logical experts: 0 on slots 0 and 3, 1 on slot 1, 2 on 2, 4, 5.
    return ExpertDispatch(
        replicas=torch.tensor([[0, 3, -1], [1, -1, -1], [2, 4, 5]], dtype=torch.int32),
        num_replicas=torch.tensor([2, 1, 3], dtype=torch.int32),
    )


def test_replica_is_a_pure_function_of_row_and_route_rank():
    dispatch = _dispatch()
    assert dispatch.max_replicas == 3
    ids = torch.tensor([[2, 0], [2, 0], [2, 1]], dtype=torch.int64)
    physical = dispatch_topk_ids(ids, dispatch)
    # Row r, route rank k picks replicas[logical, (r + k) % count].
    assert physical.tolist() == [[2, 3], [4, 0], [5, 1]]
    assert physical.dtype == torch.int64
    # Every rank running the same routing over the same rows agrees.
    assert torch.equal(physical, dispatch_topk_ids(ids, dispatch))


def test_dispatch_tables_are_validated():
    good = _dispatch()
    with pytest.raises(ValueError, match="int32"):
        ExpertDispatch(good.replicas.long(), good.num_replicas)
    with pytest.raises(ValueError, match="num_replicas"):
        ExpertDispatch(good.replicas, good.num_replicas[:2])
    with pytest.raises(ValueError, match="contiguous"):
        ExpertDispatch(good.replicas.t().contiguous().t(), good.num_replicas)


# vLLM's replica choice as served (image deepseek-v41-flash-8a13616,
# vllm/models/deepseek_v41/amd/akr_eplb.py: hash32 148-153, the salt 178,
# remap_reference 225-235): route i = token * top_k + k of layer L on source
# rank R takes column (hash32(i, salt(L, R)) >> 8) % count. These columns
# were computed with that file's own hash32 for i = 0..11.
_VLLM_COLUMNS = {
    (0, 0): (668265263, [0, 0, 1, 2, 2, 0, 2, 1, 2, 2, 1, 2]),
    (10, 3): (3888319358, [1, 2, 1, 2, 1, 2, 1, 0, 0, 2, 2, 2]),
    (39, 7): (3954900583, [1, 1, 0, 2, 2, 1, 1, 2, 2, 0, 0, 0]),
}


@pytest.mark.parametrize("layer,rank", sorted(_VLLM_COLUMNS))
def test_hashed_replica_choice_is_vllms(layer, rank):
    salt, columns = _VLLM_COLUMNS[(layer, rank)]
    assert replica_hash_salt(layer, rank) == salt
    dispatch = _dispatch()
    # Logical expert 2 everywhere (three replicas: slots 2, 4, 5), 6 rows x 2.
    ids = torch.full((6, 2), 2, dtype=torch.int32)
    physical = dispatch_topk_ids_hashed(ids, dispatch, salt)
    assert physical.dtype == torch.int32
    assert physical.flatten().tolist() == [(2, 4, 5)[c] for c in columns]
    # Deterministic, and a function of the route's flat index only.
    assert torch.equal(physical, dispatch_topk_ids_hashed(ids, dispatch, salt))


def test_hashed_replica_choice_keeps_single_replicas_and_clamps_filler_ids():
    dispatch = _dispatch()
    ids = torch.tensor([[1, 1], [-1, 3], [7, 1]], dtype=torch.int64)
    physical = dispatch_topk_ids_hashed(ids, dispatch, replica_hash_salt(4, 2))
    # Logical 1 has one replica (slot 1); -1 clamps to logical 0 and 3 and 7
    # to logical 2, so a filler row still reads a real slot.
    assert physical[0].tolist() == [1, 1] and physical[2, 1].item() == 1
    assert physical[1, 0].item() in (0, 3)
    assert physical[1, 1].item() in (2, 4, 5) and physical[2, 0].item() in (2, 4, 5)
    single = ExpertDispatch(
        replicas=torch.tensor([[2], [0], [1]], dtype=torch.int32),
        num_replicas=torch.ones(3, dtype=torch.int32),
    )
    perm = torch.tensor([[0, 1], [2, 0]], dtype=torch.int32)
    assert dispatch_topk_ids_hashed(perm, single, 123).tolist() == [[2, 0], [1, 2]]


def test_hashed_replica_choice_spreads_a_hot_experts_routes_evenly():
    """Every route of a 8,192-row step on one hot expert of each replica count:
    each replica takes its 1/count share within 5 % of it, on every source rank."""
    for count in range(2, 9):
        replicas = torch.full((1, 8), -1, dtype=torch.int32)
        replicas[0, :count] = torch.arange(count, dtype=torch.int32) * 52
        dispatch = ExpertDispatch(
            replicas=replicas, num_replicas=torch.tensor([count], dtype=torch.int32)
        )
        ids = torch.zeros((8192, 6), dtype=torch.int32)
        for rank in range(8):
            physical = dispatch_topk_ids_hashed(
                ids, dispatch, replica_hash_salt(9, rank)
            )
            share = torch.bincount(physical.flatten().long() // 52, minlength=count)
            share = share[:count].double() / ids.numel()
            assert (share - 1 / count).abs().max() < 0.05 / count, (count, rank, share)


def _route_remaps() -> dict:
    """A replicated placement's tables and a static map's one-column table."""
    single = ExpertDispatch(
        replicas=torch.tensor([[2], [0], [1]], dtype=torch.int32),
        num_replicas=torch.ones(3, dtype=torch.int32),
    )
    return {"replicated": (_dispatch(), replica_hash_salt(39, 7)), "map": (single, 0)}


@pytest.mark.parametrize("remap", ["replicated", "map"])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_moe_topk_route_remap_gives_the_hashed_slots_and_the_same_weights(
    remap, ids_dtype
):
    """moe_topk's route_remap: the ids are dispatch_topk_ids_hashed's slots of
    the plain top-k's ids, bit for bit, and the weights are the plain top-k's.
    The reference kernel maps after its launch (the fallback of a kernel that
    does not map in its epilogue)."""
    from tokenspeed_kernel.ops.moe import moe_topk

    dispatch, salt = _route_remaps()[remap]
    generator = torch.Generator().manual_seed(20261215)
    logits = torch.randn((9, 3), generator=generator)
    bias = torch.randn(3, generator=generator)
    kwargs = dict(
        correction_bias=bias,
        topk_indices_dtype=ids_dtype,
        override="torch_sqrt_softplus_topk",
    )
    weights, ids = moe_topk(logits, 2, "sqrt_softplus", "topk", True, 1.0, **kwargs)
    remap = (dispatch, salt)
    mapped_weights, slots = moe_topk(
        logits, 2, "sqrt_softplus", "topk", True, 1.0, route_remap=remap, **kwargs
    )
    assert slots.dtype == ids_dtype
    assert torch.equal(slots, dispatch_topk_ids_hashed(ids, dispatch, salt))
    assert torch.equal(mapped_weights, weights)
    empty_weights, empty = moe_topk(
        logits[:0], 2, "sqrt_softplus", "topk", True, 1.0, route_remap=remap, **kwargs
    )
    assert empty.shape == (0, 2) and empty_weights.shape == (0, 2)


def test_moe_topk_route_remap_is_refused_where_it_cannot_apply():
    from tokenspeed_kernel.ops.moe import moe_topk

    remap = _route_remaps()["replicated"]
    logits = torch.randn((4, 3))
    with pytest.raises(ValueError, match="route_remap requires sqrt_softplus"):
        moe_topk(logits, 2, "softmax", "topk", True, 1.0, route_remap=remap)
    with pytest.raises(TypeError, match="ExpertDispatch"):
        moe_topk(
            logits,
            2,
            "sqrt_softplus",
            "topk",
            True,
            1.0,
            route_remap=(remap[0].replicas, remap[1]),
            override="torch_sqrt_softplus_topk",
        )
    with pytest.raises(ValueError, match="output buffers"):
        moe_topk(
            None,
            2,
            "sqrt_softplus",
            "topk",
            True,
            1.0,
            hidden_states=torch.randn((4, 8)),
            gate_weight=torch.randn((3, 8)),
            out=(torch.empty(4, 2), torch.empty(4, 2, dtype=torch.int32)),
            route_remap=remap,
        )


def test_route_remap_kernels_take_the_remap_in_their_launch():
    """Every kernel moe_topk hands route_remap to is a registered sqrt-softplus
    top-k whose implementation takes it (the rest map after their launch)."""
    import inspect

    from tokenspeed_kernel.ops import moe
    from tokenspeed_kernel.registry import KernelRegistry

    registry = KernelRegistry.get()
    for name in sorted(moe._ROUTE_REMAP_TOPK_KERNELS):
        spec = registry.get_by_name(name)
        if spec is None:  # a platform without it (e.g. the gfx950 Gluon kernels)
            continue
        assert spec.family == "moe" and spec.mode in ("topk", "router_topk"), name
        assert "sqrt_softplus" in spec.traits["score_function"], name
        impl = registry.get_impl(name)
        assert "route_remap" in inspect.signature(impl).parameters, name
