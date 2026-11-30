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

"""The DeepSeek V4.1 decode monokernel seam (``models/deepseek_v41_monokernel.py``):
which forwards take the kernels, which layouts the switch admits, which
layer tensors the kernels read, and the layer class the switch builds.
CPU only (imports ``tokenspeed``, so it runs where the runtime imports)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    dims,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.models import deepseek_v41 as v41  # noqa: E402
from tokenspeed.runtime.models import deepseek_v41_monokernel as mk  # noqa: E402
from tokenspeed.runtime.models.monokernel import (  # noqa: E402
    NO_KERNEL,
    MonokernelLayer,
    NoMonokernel,
)
from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    DECODE_MONOKERNEL_ARCHITECTURES,
    decode_monokernel_layout_refusal,
    decode_monokernel_refusal,
)

V41 = "DeepseekV41ForCausalLM"


def _mapping(tp=4, head_tp=4, attn_dp=False, kvp=1, qcp=1, moe_tp=4, ep=1, pp=1):
    return SimpleNamespace(
        attn=SimpleNamespace(
            tp_size=tp,
            head_tp_size=head_tp,
            has_dp=attn_dp,
            kvp_size=kvp,
            qcp_size=qcp,
        ),
        moe=SimpleNamespace(tp_size=moe_tp, ep_size=ep),
        pp_size=pp,
    )


def _ctx(mode, bs, query_shard=None):
    return SimpleNamespace(forward_mode=mode, bs=bs, query_shard=query_shard)


def test_the_switch_admits_deepseek_v41() -> None:
    assert V41 in DECODE_MONOKERNEL_ARCHITECTURES
    assert decode_monokernel_refusal([V41]) is None


def test_tp4_on_gfx950_is_admitted() -> None:
    assert decode_monokernel_layout_refusal([V41], _mapping(), True) is None
    assert mk.model_reasons(_arch_config(), _mapping(), is_gfx950=True) == []


def test_tp2_on_gfx950_is_admitted() -> None:
    """Attention TP2 over MoE TP2, EP 1: every K1 / K2 launch builds at TP2
    (the monokernel compile tests' TP2 cases)."""
    tp2 = _mapping(tp=2, head_tp=2, moe_tp=2)
    assert decode_monokernel_layout_refusal([V41], tp2, True) is None
    assert mk.model_reasons(_arch_config(), tp2, is_gfx950=True) == []
    assert mk.SERVED_TP == (4, 2)
    assert [mk.layer_tp(h) for h in (16, 32, 8, 64, 0, 24)] == [
        4,
        2,
        None,
        None,
        None,
        None,
    ]


@pytest.mark.parametrize(
    "mapping, gfx950, words",
    [
        (_mapping(), False, "needs gfx950"),
        (_mapping(tp=8, head_tp=8, moe_tp=8), True, "TP8"),
        (_mapping(tp=1, head_tp=1, moe_tp=1), True, "TP1"),
        (_mapping(tp=2, head_tp=2, moe_tp=4), True, "MoE TP4"),
        (_mapping(tp=2, head_tp=2, moe_tp=1, ep=2), True, "EP2"),
        (_mapping(tp=1, head_tp=1, attn_dp=True), True, "attention DP"),
        (_mapping(moe_tp=1, ep=4), True, "EP4"),
        (_mapping(kvp=2), True, "context parallelism"),
        (_mapping(pp=2), True, "pipeline"),
    ],
)
def test_other_layouts_are_refused_with_the_reason(mapping, gfx950, words) -> None:
    refusal = decode_monokernel_layout_refusal([V41], mapping, gfx950)
    assert refusal is not None and refusal.startswith("--decode-monokernel")
    assert words in refusal, refusal
    # The model's packing refuses the same layout (startup error per layer).
    assert mk.model_reasons(_arch_config(), mapping, is_gfx950=gfx950)


def test_layouts_of_other_architectures_are_not_judged_here() -> None:
    for architecture in DECODE_MONOKERNEL_ARCHITECTURES:
        if architecture != V41:
            assert (
                decode_monokernel_layout_refusal(
                    [architecture], _mapping(tp=8, head_tp=8, moe_tp=8), False
                )
                is None
            )


def _arch_config(**changes):
    config = dict(dims.ARCHITECTURE)
    config.update(changes)
    return SimpleNamespace(**config)


def test_a_checkpoint_of_other_geometry_is_refused() -> None:
    reasons = mk.model_reasons(
        _arch_config(hidden_size=4096), _mapping(), is_gfx950=True
    )
    assert any("hidden_size" in r for r in reasons), reasons
    assert mk.model_reasons(_arch_config(), _mapping(), is_gfx950=False) == [NO_KERNEL]


def test_the_served_cap_is_within_the_buffers() -> None:
    assert 1 <= mk.SERVED_MAX_ROWS <= mk.MAX_ROWS
    # The served cap is a deliberate choice (deepseek_v41_monokernel.py):
    # changing it is a reviewed change of this pin, not a side effect.
    assert mk.SERVED_MAX_ROWS == 12


@pytest.mark.parametrize("bs", [1, 2, 8, mk.SERVED_MAX_ROWS])
def test_decode_steps_up_to_the_cap_take_the_kernels(bs) -> None:
    assert mk.forward_chain(bs, _ctx(ForwardMode.DECODE, bs)) == 1


@pytest.mark.parametrize("bs", [1, 2])
def test_dspark_verify_steps_take_the_kernels(bs) -> None:
    rows = bs * mk.VERIFY_CHAIN
    assert mk.forward_chain(rows, _ctx(ForwardMode.DECODE, bs)) == mk.VERIFY_CHAIN


@pytest.mark.parametrize(
    "rows, ctx",
    [
        (mk.SERVED_MAX_ROWS + 1, _ctx(ForwardMode.DECODE, mk.SERVED_MAX_ROWS + 1)),
        (mk.MAX_ROWS, _ctx(ForwardMode.DECODE, mk.MAX_ROWS)),  # buffers, not served
        (mk.MAX_ROWS + 1, _ctx(ForwardMode.DECODE, mk.MAX_ROWS + 1)),
        (18, _ctx(ForwardMode.DECODE, 3)),  # a 3-request verify: 18 rows
        (24, _ctx(ForwardMode.DECODE, 4)),  # a 4-request verify: 24 rows
        (36, _ctx(ForwardMode.DECODE, 6)),  # a 6-request verify: 36 rows
        (0, _ctx(ForwardMode.DECODE, 1)),
        (8, _ctx(ForwardMode.EXTEND, 1)),  # prefill
        (8, _ctx(ForwardMode.MIXED, 2)),
        (4, _ctx(ForwardMode.IDLE, 4)),
        (3, _ctx(ForwardMode.DECODE, 1)),  # a 3-token chain is no V4.1 step
        (7, _ctx(ForwardMode.DECODE, 2)),  # rows not whole requests
        (2, _ctx(ForwardMode.DECODE, 2, query_shard=object())),
    ],
)
def test_other_forwards_keep_the_regular_path(rows, ctx) -> None:
    assert mk.forward_chain(rows, ctx) is None


def test_the_switch_builds_the_monokernel_layer_class(monkeypatch) -> None:
    assert issubclass(v41.DeepseekV41MonokernelDecoderLayer, MonokernelLayer)
    assert issubclass(
        v41.DeepseekV41MonokernelDecoderLayer, v41.DeepseekV41DecoderLayer
    )
    assert v41._decode_monokernel(SimpleNamespace(decode_monokernel=True))
    # A draft's config carries its own answer (rank setup sets it; the V4.1
    # DSpark draft is not in DRAFT_MONOKERNEL_TARGETS yet, so False).
    monkeypatch.setitem(v41.global_server_args_dict, "decode_monokernel", True)
    assert not v41._decode_monokernel(SimpleNamespace(decode_monokernel=False))
    assert v41._decode_monokernel(SimpleNamespace())
    monkeypatch.setitem(v41.global_server_args_dict, "decode_monokernel", False)
    assert not v41._decode_monokernel(SimpleNamespace())


def _fp8(rows, cols, prepared=None):
    return SimpleNamespace(
        weight=torch.zeros(rows, cols, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.zeros(rows, cols // 32, dtype=torch.uint8),
        quant_method=SimpleNamespace(
            prepared_weight_scales=prepared, projection_weight_scales=None
        ),
    )


def _layer(tp=4, **attn_changes):
    """A TP``tp`` layer's tensors at the checkpoint's shapes (meta-free CPU)."""
    d = dims.tp(tp)
    norm = SimpleNamespace(weight=torch.zeros(dims.HIDDEN, dtype=torch.bfloat16))
    rotary = SimpleNamespace(
        cos_sin_cache=torch.zeros(8, 64),
        inverse_cos_sin_cache=torch.zeros(8, 64),
        _prepare_cache=lambda device: None,
    )
    attn = SimpleNamespace(
        n_local_heads=d.heads,
        n_kernel_heads=64,
        fused_q_weight=None,
        wo_a_fp8=False,
        wq_a_wkv=_fp8(1792, dims.HIDDEN),
        wq_b=_fp8(d.q_rows, 1280),
        wo_b=_fp8(dims.HIDDEN, d.o_rows),
        wo_a=SimpleNamespace(
            weight=torch.zeros(d.o_rows, d.group_k, dtype=torch.bfloat16)
        ),
        indexer=None,
        q_norm=SimpleNamespace(weight=torch.zeros(1280, dtype=torch.bfloat16)),
        kv_norm=SimpleNamespace(weight=torch.zeros(512, dtype=torch.bfloat16)),
        rotary_emb=rotary,
    )
    for key, value in attn_changes.items():
        setattr(attn, key, value)
    hc = [torch.zeros(24, 4 * dims.HIDDEN), torch.zeros(3), torch.zeros(24)]
    return SimpleNamespace(
        attn=attn,
        ffn=SimpleNamespace(owns_ep_communication=False),
        attn_norm=norm,
        ffn_norm=norm,
        hc_attn_fn=hc[0],
        hc_attn_scale=hc[1],
        hc_attn_base=hc[2],
        hc_ffn_fn=hc[0],
        hc_ffn_scale=hc[1],
        hc_ffn_base=hc[2],
    )


def test_binding_reads_the_layer_tensors_in_place() -> None:
    layer = _layer()
    w = mk.bind_layer(layer)
    assert w.wqkv is layer.attn.wq_a_wkv.weight
    assert w.wq_b_scales is layer.attn.wq_b.weight_scale_inv
    assert w.wo_b is layer.attn.wo_b.weight
    assert w.wo_a.data_ptr() == layer.attn.wo_a.weight.data_ptr()
    assert tuple(w.wo_a.shape) == (2, 1024, 4096)
    assert w.hc_ffn[0] is layer.hc_ffn_fn
    assert w.inverse_rope is layer.attn.rotary_emb.inverse_cos_sin_cache


def test_binding_reads_a_tp2_layer() -> None:
    """TP2: 32 heads (wq_b 16384 rows), 4 wo_a groups, wo_b K 4096."""
    layer = _layer(tp=2)
    w = mk.bind_layer(layer)
    assert w.wo_a.data_ptr() == layer.attn.wo_a.weight.data_ptr()
    assert tuple(w.wo_a.shape) == (4, 1024, 4096)
    assert tuple(w.wq_b.shape) == (16384, 1280)
    assert tuple(w.wo_b.shape) == (5120, 4096)
    # TP4-shaped tensors under 32 heads are refused, naming the tensors.
    with pytest.raises(NoMonokernel) as error:
        mk.bind_layer(_layer(n_local_heads=32))
    assert any("wq_b is not E4M3 [16384, 1280]" in r for r in error.value.reasons)


@pytest.mark.parametrize(
    "changes, words",
    [
        ({"wo_a_fp8": True}, "wo_a is FP8"),
        ({"n_local_heads": 8}, "8 heads"),
        ({"n_kernel_heads": 128}, "128 padded query heads"),
        ({"fused_q_weight": torch.zeros(1)}, "fused-decode"),
        ({"wq_b": _fp8(8192, 1280, prepared=torch.zeros(1))}, "prepared FP8"),
        ({"wq_a_wkv": _fp8(1792, 4096)}, "wq_a_wkv is not E4M3"),
    ],
)
def test_binding_refuses_layouts_the_kernels_do_not_read(changes, words) -> None:
    with pytest.raises(NoMonokernel) as error:
        mk.bind_layer(_layer(**changes))
    assert any(words in r for r in error.value.reasons), error.value.reasons


@pytest.mark.parametrize("tp", mk.SERVED_TP)
def test_the_buffers_and_scratch_hold_every_served_k2(tp) -> None:
    """The state's flat K2 buffers (sized at MAX_ROWS for the layout's
    widths) and its mailbox scratch hold every K2 launch the layer serves at
    TP``tp``: wo_a's and wo_b's split partials at the regular splits (wo_b
    4 ways at TP2), wo_a's codes and the plans' scratch pairs."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2

    d = dims.tp(tp)
    buffers = mk._Buffers(torch.device("cpu"), tp)
    pairs = mk.scratch_pairs(tp)
    for rows in range(1, mk.SERVED_MAX_ROWS + 1):
        for global_width in (0, 512):
            c = k2.attn_wo_constants(
                rows,
                64,
                128,
                global_width,
                d.groups,
                d.o_rows,
                1,
                tp,
                True,
                live_heads=d.heads,
            )
            assert c["WORLD"] == tp and c["GROUPS"] == d.groups
            need = {
                "woa_partial": c["WOA_SPLITS"] * rows * d.o_rows,
                "woa_codes": rows * d.o_rows,
                "woa_scales": rows * d.o_rows // 32,
                "wob_partial": c["WO_SPLITS"] * rows * dims.HIDDEN,
            }
            for name, numel in need.items():
                assert numel <= buffers.flat[name].numel(), (tp, rows, name)
        for plan in mk._k2_plans(rows, tp):
            assert plan.world == tp and plan.scratch_pairs <= pairs


def test_binding_refuses_an_ep_owning_moe() -> None:
    layer = _layer()
    layer.ffn.owns_ep_communication = True
    with pytest.raises(NoMonokernel, match="EP communication"):
        mk.bind_layer(layer)


def _bare_layer():
    layer = v41.DeepseekV41MonokernelDecoderLayer.__new__(
        v41.DeepseekV41MonokernelDecoderLayer
    )
    torch.nn.Module.__init__(layer)
    layer.layer_id = 3
    layer.ced_decoder_start = 40
    layer.monokernel_state = None
    layer.weights = None
    return layer


def test_unserved_forwards_run_the_regular_layer(monkeypatch) -> None:
    calls = []

    def regular(self, *args, **kwargs):
        calls.append(args[4].forward_mode)
        return "regular"

    monkeypatch.setattr(v41.DeepseekV41DecoderLayer, "forward", regular)
    layer = _bare_layer()
    hidden = torch.zeros(4, 4, 8)
    kwargs = dict(pending_post=None, allow_ffn_reduce_fusion=False, capture_input=False)
    for ctx in (_ctx(ForwardMode.EXTEND, 1), _ctx(ForwardMode.DECODE, 1)):
        rows = hidden if ctx.forward_mode.is_extend() else hidden[:3]  # 3: no chain
        assert layer(rows, None, None, None, ctx, **kwargs) == "regular"
    # A decode step with image rows keeps the regular path too.
    assert (
        layer(
            hidden[:1], None, None, torch.ones(1), _ctx(ForwardMode.DECODE, 1), **kwargs
        )
        == "regular"
    )
    assert calls == [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.DECODE]


def test_a_served_step_before_the_state_exists_fails(monkeypatch) -> None:
    layer = _bare_layer()
    monkeypatch.setattr(
        mk.DeepseekV41MonokernelLayer, "launch_chain", lambda self, rows, ctx: 1
    )
    with pytest.raises(RuntimeError, match="before prepare_communication_runtime"):
        layer(
            torch.zeros(1, 4, 8),
            None,
            None,
            None,
            _ctx(ForwardMode.DECODE, 1),
            pending_post=None,
            allow_ffn_reduce_fusion=False,
            capture_input=False,
        )


def test_each_launch_has_its_own_tag_and_a_step_moves_all_of_them() -> None:
    state = mk.DeepseekV41MonokernelState.__new__(mk.DeepseekV41MonokernelState)
    mk.MonokernelState.__init__(state, torch.zeros(4, dtype=torch.int64))
    state.tag_slots = 2 * 40
    state.tags = torch.arange(state.tag_slots, dtype=torch.int32)
    state.window = None
    seen = {int(state.tag(layer, k)) for layer in range(40) for k in (0, 1)}
    assert len(seen) == 80
    state.start_step()
    state.finish_step()  # no launch: nothing moves
    assert int(state.tag(0, 0)) == 0
    state.start_step()
    state.launched = True
    state.finish_step()
    assert int(state.tag(0, 0)) == 80 and int(state.tag(39, 1)) == 159
    assert int(state.step[0]) == 1


# --- the chained MoE (TOKENSPEED_DSV41_MONOKERNEL_MOE=1, build step 5) -------


def test_the_chained_moe_is_off_by_default() -> None:
    """Without the switch K2's plans have no MoE stage and a bound layer has
    no MoE tensors: the served K2 is the step-4 launch."""
    if os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_MOE", "0") == "1":
        pytest.skip("the switch is on in this environment")
    assert not mk.CHAINED_MOE
    assert mk.bind_layer(_layer()).moe is None
    for plan in mk._k2_plans(6, 4):
        assert "router" not in [s.name for s in plan.stages]


def _moe_ffn(tp=4, **changes):
    """A loaded MoE's tensors at the checkpoint's shapes (CPU), its routed
    experts as their raw prepared storage (``bind_moe`` extracts it)."""
    width = dims.inter(tp)
    ffn = SimpleNamespace(
        gate=SimpleNamespace(
            weight=torch.zeros(dims.ROUTED, dims.HIDDEN, dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros(dims.ROUTED),
            tid2eid=None,
        ),
        use_mega_moe=False,
        use_gluon_petit=False,
        petit_tp_attention=False,
        owns_ep_communication=False,
        shared_experts=SimpleNamespace(
            gate_up_proj=_fp8(2 * width, dims.HIDDEN),
            down_proj=_fp8(dims.HIDDEN, width),
        ),
        experts=SimpleNamespace(
            w13_weight_triton_tensor=torch.zeros(
                dims.ROUTED, dims.HIDDEN // 2, 2 * width, dtype=torch.uint8
            ),
            w2_weight_triton_tensor=torch.zeros(
                dims.ROUTED, width // 2, dims.HIDDEN, dtype=torch.uint8
            ),
            w13_precision_config=SimpleNamespace(b_mx_scale=torch.zeros(1)),
            w2_precision_config=SimpleNamespace(b_mx_scale=torch.zeros(2)),
            supports_deferred_cuda_finalize=False,
        ),
    )
    for key, value in changes.items():
        setattr(ffn, key, value)
    return ffn


@pytest.fixture
def raw_experts(monkeypatch):
    """``bind_moe``'s extraction of the prepared experts' storage as the
    identity (the CPU stand-ins are the raw tensors already)."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import fused

    monkeypatch.setattr(fused, "_extract_gluon_raw_w", lambda t: t)
    monkeypatch.setattr(fused, "_extract_gluon_raw_s", lambda t: t)


def test_the_chained_moe_binds_the_moe_tensors_in_place(raw_experts) -> None:
    ffn = _moe_ffn()
    out: list[str] = []
    m = mk.bind_moe(ffn, 4, out)
    assert out == []
    assert m.gate is ffn.gate.weight
    assert m.bias is ffn.gate.e_score_correction_bias
    assert m.w_gu is ffn.shared_experts.gate_up_proj.weight
    assert m.w_down_scales is ffn.shared_experts.down_proj.weight_scale_inv
    assert m.w13 is ffn.experts.w13_weight_triton_tensor
    assert m.w2_scale is ffn.experts.w2_precision_config.b_mx_scale


@pytest.mark.parametrize(
    "changes, words",
    [
        ({"use_mega_moe": True}, "use_mega_moe"),
        ({"use_gluon_petit": True}, "use_gluon_petit"),
        ({"shared_experts": None}, "no shared expert"),
        (
            {"gate": SimpleNamespace(weight=torch.zeros(384, 5120), tid2eid=None)},
            "not BF16",
        ),
        (
            {
                "gate": SimpleNamespace(
                    weight=torch.zeros(384, 5120, dtype=torch.bfloat16),
                    e_score_correction_bias=None,
                    tid2eid=torch.zeros(1),
                )
            },
            "hash routing",
        ),
        ({"experts": SimpleNamespace()}, "not the prepared gfx950 MXFP4"),
    ],
)
def test_the_chained_moe_refuses_moe_layouts_it_does_not_read(
    raw_experts, changes, words
) -> None:
    out: list[str] = []
    assert mk.bind_moe(_moe_ffn(**changes), 4, out) is None
    assert any(words in r for r in out), out


def test_the_chained_moe_serves_tp4_and_tp2(monkeypatch, raw_experts) -> None:
    """The switch admits both served layouts and binds a TP2 MoE (1152
    columns a rank); a layout outside CHAINED_MOE_TP fails startup naming
    the switch."""
    monkeypatch.setattr(mk, "CHAINED_MOE", True)
    tp2 = _mapping(tp=2, head_tp=2, moe_tp=2)
    assert mk.model_reasons(_arch_config(), tp2, is_gfx950=True) == []
    assert mk.model_reasons(_arch_config(), _mapping(), is_gfx950=True) == []
    out: list[str] = []
    assert mk.bind_moe(_moe_ffn(tp=2), 2, out) is not None and out == []
    assert mk.bind_moe(_moe_ffn(tp=4), 2, out) is None
    assert any("shared gate_up is not E4M3 [2304, 5120]" in r for r in out), out
    monkeypatch.setattr(mk, "CHAINED_MOE_TP", (4,))
    reasons = mk.model_reasons(_arch_config(), tp2, is_gfx950=True)
    assert any("TOKENSPEED_DSV41_MONOKERNEL_MOE" in r for r in reasons), reasons


@pytest.mark.parametrize("tp", mk.CHAINED_MOE_TP)
def test_the_buffers_and_scratch_hold_every_chained_k2(monkeypatch, tp) -> None:
    """With the switch the state's MoE buffers and its mailbox scratch hold
    every served K2 with the MoE at TP``tp``: the router's and the shared
    expert's split partials, the routed experts' scratch and the plans'
    scratch pairs (the MoE regions and peers beside the attention's)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        k2,
        route,
        shared,
    )

    monkeypatch.setattr(mk, "CHAINED_MOE", True)
    d = dims.tp(tp)
    width = dims.inter(tp)
    buffers = mk._Buffers(torch.device("cpu"), tp)
    pairs = mk.scratch_pairs(tp)
    for rows in range(1, mk.SERVED_MAX_ROWS + 1):
        need = {
            "router_partial": route.SPLITS * rows * dims.ROUTED,
            "gu_partial": shared.gate_up_splits(rows, width) * rows * 2 * width,
            "q_inter": rows * dims.TOPK * width // 2,
            "moe_reduced": rows * dims.HIDDEN,
        }
        for name, numel in need.items():
            assert numel <= buffers.flat[name].numel(), (rows, name)
        plans = mk._k2_plans(rows, tp)
        assert plans
        for plan in plans:
            assert [s.name for s in plan.stages][-1] == "moe_reduce"
            assert "moe_red" in plan.peers and plan.scratch_pairs <= pairs
        c = k2.attn_wo_constants(
            rows, 64, 128, 512, d.groups, d.o_rows, 1, tp, True, **mk._moe_args(tp)
        )
        assert c["MOE"] and c["INTER"] == width and c["WORLD"] == tp


# --- K2i (TOKENSPEED_DSV41_MONOKERNEL_K2I=1, build step 6) -------------------


def test_k2i_is_off_by_default() -> None:
    """Without the switch the index sources keep the regular index_topk."""
    if os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_K2I", "0") == "1":
        pytest.skip("the switch is on in this environment")
    assert not mk.K2I


def _selection_layer(layer_id: int, indexer: bool):
    """A layer as ``_selection`` reads it: an index source (or a layer
    without an indexer) whose regular code is recorded, not run."""
    rows = 6
    calls = {}

    def select_global(*args, **kwargs):
        calls["select_global"] = (args, kwargs)
        return "slots", "lens"

    state = SimpleNamespace(
        buffers=SimpleNamespace(view=lambda name, *shape: torch.zeros(*shape)),
        k2i_scratch=torch.zeros(4, dtype=torch.int64),
        tags=torch.arange(80, dtype=torch.int32),
    )
    state.tag = lambda layer, launch: state.tags[2 * layer + launch :][:1]
    attn = SimpleNamespace(
        is_kv_source=False,
        compress_ratio=2,
        indexer=(
            SimpleNamespace(wq_b=SimpleNamespace(quant_method=None))
            if indexer
            else None
        ),
        rotary_emb=None,
    )
    if indexer:
        attn.indexer = _Indexer(attn.indexer.wq_b)
    layer = SimpleNamespace(attn=attn, layer_id=layer_id, monokernel_state=state)
    backend = SimpleNamespace(
        indexer_needs_scores=lambda *a: True, select_global=select_global
    )
    ctx = _ctx(ForwardMode.DECODE, rows)
    positions = torch.arange(rows)
    out = mk.DeepseekV41MonokernelLayer._selection(
        layer, rows, positions, positions, ctx, backend
    )
    assert out == ("slots", "lens")
    return calls["select_global"], state


class _Indexer:
    def __init__(self, wq_b):
        self.wq_b = wq_b

    def __call__(self, x, q_input, q_scale, positions, rope):
        return torch.zeros(x.shape[0], 32, 128), torch.zeros(x.shape[0], 32)


def test_k2i_binds_the_index_sources_selection(monkeypatch) -> None:
    """With the switch an index source's select_global gets K2i's
    index_topk on the state's K2i scratch, tagged with the layer's K1 tag;
    a layer without an indexer (Reuse) and the switch off get none."""
    monkeypatch.setattr(mk, "K2I", True)
    (args, kwargs), state = _selection_layer(8, indexer=True)
    op = kwargs["index_topk"]
    assert op.func is mk.k2i_index_topk
    assert op.args[0] is state.k2i_scratch
    assert int(op.args[1]) == int(state.tag(8, 0)) == 16
    assert op.args[1].data_ptr() == state.tags[16:].data_ptr()
    # A decode step of 6 requests: one token a request.
    assert op.args[2] == mk.forward_chain(6, _ctx(ForwardMode.DECODE, 6)) == 1
    (_, kwargs), _ = _selection_layer(9, indexer=False)
    assert "index_topk" not in kwargs
    monkeypatch.setattr(mk, "K2I", False)
    (_, kwargs), _ = _selection_layer(8, indexer=True)
    assert "index_topk" not in kwargs


def test_k2i_index_topk_keeps_the_regular_op_for_unserved_inputs(
    monkeypatch,
) -> None:
    """A head process group, a solution restriction, more rows than a K2i
    launch takes, another top-k or a non-MXFP4 index plane run
    dsv41.index_topk with the same arguments and slots."""
    from tokenspeed_kernel.ops.attention import dsv41

    calls = []

    def regular(*args, slots=None):
        calls.append((args, slots))
        return "regular"

    monkeypatch.setattr(dsv41, "index_topk", regular)

    def args(rows=6, topk=512, row_bytes=68):
        return (
            torch.zeros(rows, 32, 128, dtype=torch.bfloat16),
            torch.zeros(rows, 32),
            torch.zeros(4, 64, row_bytes, dtype=torch.uint8),
            torch.zeros(rows, 3, dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
            None,
            topk,
            0,
            8,
            rows,
            256,
        )

    scratch, step = torch.zeros(4, dtype=torch.int64), torch.zeros(1)
    chain = 1
    cases = [
        (*args(), object(), None, None),
        (*args(), None, None, "triton"),
        (*args(rows=49), None, None, None),
        (*args(topk=256), None, None, None),
        (*args(row_bytes=132), None, None, None),
    ]
    for case in cases:
        assert (
            mk.k2i_index_topk(scratch, step, chain, *case, None, slots="s") == "regular"
        )
        assert calls.pop() == (case + (None,), "s")
