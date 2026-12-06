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

"""DeepSeek V4.1 serves a static expert permutation under Gluon Petit.

The router's logical expert ids are mapped to the placement's slots, each
rank's slots are loaded from the logical experts the placement assigns them,
and so every route reaches the weights of the expert the router chose: the
MoE output equals the trivial placement's. Only a permutation fits Petit's
fixed shard of ``n_routed_experts / ep_size`` slots per rank; replicas,
online rebalancing and other MoE backends are refused.
"""

import os
import sys
from test.runtime.test_deepseek_v41_model import (
    _bind_engram_tables,
    _checkpoint,
    _loader_config,
    _mapping,
    _mock_loader_hardware,
    _quant,
)

import pytest
import torch

from tokenspeed.runtime.layers.moe import expert as expert_module
from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import deepseek_v41 as v41
from tokenspeed.runtime.models import deepseek_v41_moe as v4
from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM
from tokenspeed.runtime.models.deepseek_v41_moe import (
    check_deepseek_v4_expert_placement,
)
from tokenspeed.runtime.moe.expert_location import (
    ExpertLocationMetadata,
    logical_count_of,
    set_global_expert_location_metadata,
)
from tokenspeed.runtime.utils.env import global_server_args_dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

_EP = 4
_EXPERTS = 16
_LAYERS = 3  # _loader_config's decoder layers


def _permutation() -> torch.Tensor:
    """[layers, slots] logical expert per slot: a different shuffle per layer."""
    generator = torch.Generator().manual_seed(11)
    return torch.stack(
        [torch.randperm(_EXPERTS, generator=generator) for _ in range(_LAYERS)]
    )


def _placement(physical_to_logical: torch.Tensor, ep_rank: int):
    return ExpertLocationMetadata.from_physical_to_logical_map(
        physical_to_logical,
        _EXPERTS,
        ep_size=_EP,
        ep_rank=ep_rank,
        ep_rank_nodes=(0,) * _EP,
    )


def _petit(monkeypatch):
    """Gluon Petit as the MoE backend; its kernels stay mocked."""
    for module in (v4, v41, expert_module):
        monkeypatch.setattr(module, "get_moe_backend", lambda: MoeBackend.GLUON_PETIT)
    monkeypatch.setattr(
        expert_module, "get_all2all_backend", lambda: All2AllBackend.GLUON_PETIT
    )
    cdna4 = type("Cdna4", (), {"is_cdna4": True})
    monkeypatch.setattr(expert_module, "current_platform", lambda: cdna4)
    for key, value in (
        ("enable_eplb", False),
        ("ep_dispatch_algorithm", "static"),
        ("init_expert_location", "placement.pt"),
        ("moe_mxfp4_fp8_activation", False),
    ):
        monkeypatch.setitem(global_server_args_dict, key, value)


def _model(monkeypatch, rank, placement):
    config = _loader_config()
    config.n_routed_experts = _EXPERTS
    # Petit's EP path needs a hidden size divisible by 256.
    config.hidden_size = 256
    mapping = _mapping(rank, 4, _EP)
    _mock_loader_hardware(monkeypatch, mapping)
    _petit(monkeypatch)
    set_global_expert_location_metadata(placement)
    try:
        with set_default_torch_dtype(torch.bfloat16):
            model = DeepseekV41ForCausalLM(
                type("Config", (), {"text_config": config})(),
                mapping,
                _quant(),
                is_multimodal_active=False,
                mm_attention_backend=None,
            )
    finally:
        set_global_expert_location_metadata(None)
    return model, config


def _loaded(monkeypatch, tmp_path, rank, placement):
    model, config = _model(monkeypatch, rank, placement)
    weights = _checkpoint(config)
    rest = _bind_engram_tables(model, weights, tmp_path)
    model.load_weights(rest.items())
    return model, config, weights


def _slot_expert(layer, slot: int, config) -> int:
    """The logical expert whose checkpoint bytes this rank's slot holds.

    ``_checkpoint`` fills expert e's w1 with 129 + 3e, its w3 with 131 + 3e
    and its w2 with 130 + 3e (uint8), so each slot names its expert.
    """
    experts = layer.ffn.experts
    w1, w3 = experts.w13_weight[slot].chunk(2, 0)
    found = {
        (int(w1.flatten()[0]) - 129) // 3,
        (int(w3.flatten()[0]) - 131) // 3,
        (int(experts.w2_weight[slot].flatten()[0]) - 130) // 3,
    }
    assert len(found) == 1 and w1.unique().numel() == 1
    return found.pop()


@pytest.mark.parametrize("rank", range(_EP))
def test_each_slot_loads_the_expert_the_placement_assigns_it(
    monkeypatch, tmp_path, rank
):
    physical_to_logical = _permutation()
    model, config, weights = _loaded(
        monkeypatch, tmp_path, rank, _placement(physical_to_logical, rank)
    )
    per_rank = _EXPERTS // _EP
    for layer_id, layer in enumerate(model.model.layers):
        expected = physical_to_logical[
            layer_id, rank * per_rank : (rank + 1) * per_rank
        ].tolist()
        assert [
            _slot_expert(layer, slot, config) for slot in range(per_rank)
        ] == expected
    # Every expert not held here is skipped as remote, none is missing.
    skipped = model.checkpoint_load_report["skipped"]
    assert skipped["remote_expert"] == _LAYERS * (_EXPERTS - per_rank) * 6


def test_routes_reach_the_routed_experts_weights_as_under_trivial_placement(
    monkeypatch, tmp_path
):
    """Route every (token, choice) through the plan and back to the weights.

    Each rank's model is built and loaded under the permutation (and under
    the trivial placement); a token's logical id, mapped by the router's
    slot map, names a rank and a slot whose loaded bytes must be that
    expert's. A stand-in expert reading those bytes then gives a MoE output
    equal to the trivial placement's, route weights and slot order kept.
    """
    physical_to_logical = _permutation()
    trivial = torch.arange(_EXPERTS).repeat(_LAYERS, 1)
    per_rank = _EXPERTS // _EP
    placed, plain = [], []
    for rank in range(_EP):
        placed.append(
            _loaded(monkeypatch, tmp_path, rank, _placement(physical_to_logical, rank))[
                0
            ]
        )
        plain.append(_loaded(monkeypatch, tmp_path, rank, None)[0])

    generator = torch.Generator().manual_seed(3)
    tokens, top_k = 32, 2
    logical = torch.stack(
        [torch.randperm(_EXPERTS, generator=generator)[:top_k] for _ in range(tokens)]
    ).to(torch.int32)
    route_weights = torch.rand(tokens, top_k, generator=generator)
    x = torch.randn(tokens, generator=generator)

    def stand_in_expert(models, layer_id, slot_id, rows):
        rank, slot = divmod(int(slot_id), per_rank)
        experts = models[rank].model.layers[layer_id].ffn.experts
        scale = (
            experts.w13_weight[slot].float().mean()
            - experts.w2_weight[slot].float().mean()
        )
        return rows * scale

    for layer_id in range(_LAYERS):
        source = placed[0].model.layers[layer_id].ffn
        topk = v4.StandardTopKOutput(route_weights, logical, None)
        slots = source._placed_routes(topk).topk_ids
        assert slots.dtype == logical.dtype
        assert torch.equal(physical_to_logical[layer_id][slots.long()], logical.long())
        # Without a placement the router's ids are the slots.
        assert plain[0].model.layers[layer_id].ffn._placed_routes(topk) is topk
        assert torch.equal(trivial[layer_id][logical.long()], logical.long())
        for token in range(tokens):
            for k in range(top_k):
                assert (
                    _slot_expert(
                        placed[int(slots[token, k]) // per_rank].model.layers[layer_id],
                        int(slots[token, k]) % per_rank,
                        None,
                    )
                    == logical[token, k]
                )
        out_placed = sum(
            route_weights[:, k]
            * torch.stack(
                [
                    stand_in_expert(placed, layer_id, slots[t, k], x[t])
                    for t in range(tokens)
                ]
            )
            for k in range(top_k)
        )
        out_plain = sum(
            route_weights[:, k]
            * torch.stack(
                [
                    stand_in_expert(plain, layer_id, logical[t, k], x[t])
                    for t in range(tokens)
                ]
            )
            for k in range(top_k)
        )
        assert torch.equal(out_placed, out_plain)


def test_recording_counts_each_ranks_own_routes_at_their_slots(monkeypatch):
    physical_to_logical = _permutation()
    placement = _placement(physical_to_logical, 1)
    placement.enable_load_recording(_mapping(1, 1, _EP))
    placement.reserve_load_rows(16)
    model, _ = _model(monkeypatch, 1, placement)
    logical = torch.tensor([[3, 5], [5, 0], [7, 3]], dtype=torch.int32)
    weights = torch.ones(3, 2)
    for layer_id, layer in enumerate(model.model.layers):
        layer.ffn._placed_routes(v4.StandardTopKOutput(weights, logical, None))
    counted = logical_count_of(
        placement.physical_load.cpu(), physical_to_logical, _EXPERTS
    )
    expected = torch.bincount(logical.flatten().long(), minlength=_EXPERTS)
    assert torch.equal(counted, expected.repeat(_LAYERS, 1))
    # A padded decode replay: rank 1's 4 rows hold 2 real ones; the filler
    # rows' routes are not counted.
    placement.reset_load()
    placement.load_rows.mark_padded(
        padded_global_num_tokens=[4] * _EP, live_global_num_tokens=[4, 2, 4, 4]
    )
    padded = torch.tensor([[3, 5], [5, 0], [7, 3], [1, 2]], dtype=torch.int32)
    model.model.layers[0].ffn._placed_routes(
        v4.StandardTopKOutput(torch.ones(4, 2), padded, None)
    )
    placement.load_rows.clear()
    counted = logical_count_of(
        placement.physical_load.cpu(), physical_to_logical, _EXPERTS
    )[0]
    assert (
        counted.tolist()
        == torch.bincount(padded[:2].flatten().long(), minlength=_EXPERTS).tolist()
    )


def _check(placement, *, use_gluon_petit=True, experts=_EXPERTS, ep=_EP, layer=0):
    config = type("Config", (), {"n_routed_experts": experts})()
    mapping = _mapping(0, 1, ep)
    check_deepseek_v4_expert_placement(
        placement, config, mapping, layer, use_gluon_petit=use_gluon_petit
    )


def test_placement_refusals(monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "ep_dispatch_algorithm", "static")
    permutation = _placement(_permutation(), 0)
    _check(permutation)
    with pytest.raises(ValueError, match="only under --moe-backend gluon_petit"):
        _check(permutation, use_gluon_petit=False)
    with pytest.raises(ValueError, match="routes 32"):
        _check(permutation, experts=32)
    with pytest.raises(ValueError, match="outside the placement's 3 layers"):
        _check(permutation, layer=3)
    # Four redundant slots (20 over EP4): Petit holds 4 slots a rank.
    redundant = ExpertLocationMetadata.from_physical_to_logical_map(
        torch.cat([torch.arange(_EXPERTS), torch.arange(4)]).repeat(_LAYERS, 1),
        _EXPERTS,
        ep_size=_EP,
        ep_rank=0,
        ep_rank_nodes=(0,) * _EP,
    )
    with pytest.raises(ValueError, match="4 redundant experts"):
        _check(redundant)
    monkeypatch.setitem(global_server_args_dict, "ep_dispatch_algorithm", "dynamic")
    with pytest.raises(ValueError, match="ep-dispatch-algorithm static"):
        _check(permutation)


def test_online_rebalancing_is_refused_and_drafts_route_trivially(monkeypatch):
    config = _loader_config()
    config.n_routed_experts = _EXPERTS
    config.hidden_size = 256
    mapping = _mapping(0, 4, _EP)
    _mock_loader_hardware(monkeypatch, mapping)
    _petit(monkeypatch)
    monkeypatch.setitem(global_server_args_dict, "enable_eplb", True)
    with pytest.raises(ValueError, match="online EPLB"):
        v41.DeepseekV41MoE(config, mapping, _quant(), 0, "ffn", None)
    # A draft is built with the target's placement hidden: a non-trivial
    # --init-expert-location leaves its layers on trivial routing.
    monkeypatch.setitem(global_server_args_dict, "enable_eplb", False)
    moe = v41.DeepseekV41MoE(config, mapping, _quant(), 0, "ffn", None)
    assert moe.expert_placement is None and moe.expert_dispatch_info is None
