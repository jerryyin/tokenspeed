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

"""DeepSeek V4.1 monokernel dimensions and layer launch map (CPU only)."""

from __future__ import annotations

import pytest

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.monokernel import plan  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    dims,
    layers,
)

# The architecture fields of DeepSeek-V4.1-Flash-1017's config.json text_config
# (HF deepseek-ai/DeepSeek-V4.1-Flash-1017, revision
# 1bae0e1088993b9b82de08f59de5be5a34e42170) that the kernels and the layer map
# read.
FLASH_TEXT_CONFIG = {
    "candidate_block_size": 8,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
    "dspark_block_size": 5,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
    "dspark_target_layer_ids": [37, 38, 39],
    "engram_layer_ids": [1, 14],
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "head_dim": 512,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "index_topk": 512,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "moe_intermediate_size": 2304,
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 64,
    "num_experts_per_tok": 6,
    "num_hidden_layers": 40,
    "num_key_value_heads": 1,
    "num_nextn_predict_layers": 3,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "q_lora_rank": 1280,
    "qk_rope_head_dim": 64,
    "routed_scaling_factor": 1.5,
    "scoring_func": "sqrtsoftplus",
    "sliding_window": 128,
    "swiglu_limit": 10.0,
    "topk_method": "noaux_tc",
}


def _mapping(cfg):
    """v41_layer_mapping's rule (``deepseek_v41_geometry.py``): the latest
    owner / source at or before each compressed layer, -1 on SWA layers."""
    owners, sources = cfg["kv_source_layer_ids"], cfg["index_source_layer_ids"]
    ratios = cfg["compress_ratios"][: cfg["num_hidden_layers"]]
    kv = [
        max((o for o in owners if o <= i), default=-1) if r else -1
        for i, r in enumerate(ratios)
    ]
    ix = [
        max((s for s in sources if s <= i), default=-1) if r else -1
        for i, r in enumerate(ratios)
    ]
    return kv, ix


def test_flash_config_has_no_mismatch():
    assert dims.config_mismatches(FLASH_TEXT_CONFIG) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_size", 4096),
        ("n_routed_experts", 256),
        ("scoring_func", "sigmoid"),
        ("o_groups", 16),
    ],
)
def test_config_mismatch_is_named(field, value):
    cfg = dict(FLASH_TEXT_CONFIG, **{field: value})
    (msg,) = dims.config_mismatches(cfg)
    assert msg.startswith(f"{field}: got {value!r}")


def test_missing_field_and_hash_layers_are_mismatches():
    cfg = dict(FLASH_TEXT_CONFIG)
    del cfg["swiglu_limit"]
    assert dims.config_mismatches(cfg) == [
        "swiglu_limit: got '<missing>', kernels 10.0"
    ]
    cfg = dict(FLASH_TEXT_CONFIG, num_hash_layers=3)
    assert dims.config_mismatches(cfg) == [
        "num_hash_layers: got 3, kernels 0 (no hash routing)"
    ]
    assert dims.config_mismatches(dict(FLASH_TEXT_CONFIG, num_hash_layers=0)) == []


# Per-rank widths at TP2 / TP4 / TP8, from the checkpoint's tensor shapes:
# wq_b [32768, 1280], wo_a [8192, 4096], wo_b [5120, 8192], experts' w1
# [2304, 2560 packed FP4], shared w1 [2304, 5120], indexer wq_b [4096, 1280].
@pytest.mark.parametrize(
    "world,heads,groups,q_rows,o_rows,inter,ug_parts",
    [
        (2, 32, 4, 16384, 4096, 1152, 36),
        (4, 16, 2, 8192, 2048, 576, 18),
        (8, 8, 1, 4096, 1024, 288, 9),
    ],
)
def test_tp_dims(world, heads, groups, q_rows, o_rows, inter, ug_parts):
    d = dims.tp(world)
    assert (d.heads, d.groups, d.q_rows, d.o_rows) == (heads, groups, q_rows, o_rows)
    assert (d.inter, d.ug_parts, d.shared_inter) == (inter, ug_parts, inter)
    assert d.attn_dp == 1 and d.head_tiles == max(1, heads // 16)
    assert d.group_k == 4096 and d.qkv_a_rows == 1792 and d.index_q_rows == 4096
    assert d.wqb_tasks * dims.GEMV_ROWS == q_rows
    assert d.woa_tasks * dims.WOA_ROWS == o_rows
    # wo_b's K over the ranks covers its 8192 columns.
    assert d.o_rows * world == dims.O_GROUPS * dims.O_RANK
    assert d.heads * world == dims.Q_HEADS


def test_rows_bound_and_reduce_payload():
    d = dims.tp(4)
    assert dims.MAX_ROWS == 48 and dims.VERIFY_CHAIN == 6
    assert d.expert_picks(1) == 6 and d.expert_picks(48) == 288
    assert d.attn_reduce_words(48) == 48 * 5120 // 2
    for bad in (0, 49):
        with pytest.raises(ValueError, match="rows"):
            d.check_rows(bad)
    dp = dims.dp_attention(2)
    assert (dp.tp, dp.moe_tp, dp.attn_dp, dp.heads) == (1, 2, 2, 64)
    assert dp.moe_rows(48) == 96 and dp.expert_picks(48) == 384
    assert dp.moe_reduce_words(8) == 2 * dp.attn_reduce_words(8)


def test_draft_dims():
    d = dims.draft(4)
    assert (d.routed, d.topk, d.router_tasks, d.expert_picks(48)) == (128, 3, 8, 128)


@pytest.mark.parametrize("tp,moe_tp", [(3, 3), (16, 16), (4, 2), (2, 3), (1, 128)])
def test_geometry_refused(tp, moe_tp):
    with pytest.raises(ValueError, match="no DeepSeek V4.1 monokernel geometry"):
        dims.Dims(tp, moe_tp)


def test_layer_specs_flash():
    kv, ix = _mapping(FLASH_TEXT_CONFIG)
    specs = layers.layer_specs(FLASH_TEXT_CONFIG, kv, ix)
    assert len(specs) == 40
    assert [s.index for s in specs if s.compressor] == [2, 8, 14, 20]
    assert [s.index for s in specs if s.index_source] == [2, 8, 14, 20, 24, 28, 32, 36]
    assert [s.index for s in specs if s.reindex] == [24, 28, 32, 36]
    assert [s.index for s in specs if s.candidate_producer] == [20]
    assert [s.index for s in specs if s.engram] == [1, 14]
    assert [s.index for s in specs if s.settled_input] == [0, 1, 14]
    assert [s.index for s in specs if s.dspark_tap] == [37, 38, 39]
    assert [s.index for s in specs if not s.selected] == [0, 1]
    assert specs[2].ratio == 2 and specs[20].ratio == 1 and specs[39].ratio == 1
    assert specs[2].launches == (layers.K1, layers.K2I, layers.K2)
    assert specs[3].launches == (layers.K1, layers.K2)
    assert sum(len(s.launches) for s in specs) == 40 * 2 + 8


def test_layer_specs_match_tokenspeed_mapping():
    geometry = pytest.importorskip(
        "tokenspeed.runtime.layers.attention.deepseek_v41_geometry"
    )
    cfg = FLASH_TEXT_CONFIG
    kv, ix = geometry.v41_layer_mapping(
        tuple(cfg["compress_ratios"][: cfg["num_hidden_layers"]]),
        tuple(cfg["kv_source_layer_ids"]),
        tuple(cfg["index_source_layer_ids"]),
        cfg["candidate_source_layer_id"],
    )
    assert [list(kv), list(ix)] == list(map(list, _mapping(cfg)))
    assert layers.layer_specs(cfg, kv, ix) == layers.layer_specs(cfg, *_mapping(cfg))


def test_layer_specs_refuse_inconsistent_mapping():
    kv, ix = _mapping(FLASH_TEXT_CONFIG)
    kv[0] = 0  # an SWA-only layer cannot own compressed KV
    with pytest.raises(ValueError, match="layer 0"):
        layers.layer_specs(FLASH_TEXT_CONFIG, kv, ix)
    kv, ix = _mapping(FLASH_TEXT_CONFIG)
    ix[5] = 8  # a source after its consumer
    with pytest.raises(ValueError, match="layer 5"):
        layers.layer_specs(FLASH_TEXT_CONFIG, kv, ix)
    with pytest.raises(ValueError, match="40 layers"):
        layers.layer_specs(FLASH_TEXT_CONFIG, kv[:39], ix[:39])


def test_draft_specs_and_slots():
    drafts = layers.draft_layer_specs(FLASH_TEXT_CONFIG)
    assert [s.index for s in drafts] == [40, 41, 42]
    assert all(
        s.draft and not s.selected and s.launches == (layers.K1, layers.K2)
        for s in drafts
    )
    assert [s.settled_input for s in drafts] == [True, False, False]
    assert [layers.launch_slot(s, first_draft=40) for s in drafts] == [0, 1, 2]
    kv, ix = _mapping(FLASH_TEXT_CONFIG)
    specs = layers.layer_specs(FLASH_TEXT_CONFIG, kv, ix)
    assert [layers.launch_slot(s) for s in specs] == list(range(40))
    # Tags of distinct (step, slot) never collide within the framework's window.
    tags = {
        plan.launch_tag(step, layers.launch_slot(s)) for step in range(3) for s in specs
    }
    assert len(tags) == 3 * 40
    bad = dict(
        FLASH_TEXT_CONFIG,
        compress_ratios=FLASH_TEXT_CONFIG["compress_ratios"][:40] + [0, 2, 0],
    )
    with pytest.raises(ValueError, match="SWA only"):
        layers.draft_layer_specs(bad)


def test_scratch_areas_disjoint_and_aligned():
    bases = layers.scratch_bases({layers.K1: 100, layers.K2I: 0, layers.K2: 33})
    a = plan.REGION_ALIGN_PAIRS
    assert bases == {layers.K1: 0, layers.K2I: 4 * a, layers.K2: 4 * a, "total": 6 * a}
