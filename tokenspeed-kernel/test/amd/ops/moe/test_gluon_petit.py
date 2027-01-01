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

import importlib
from functools import partial
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_plan
from tokenspeed_kernel.ops.moe.gluon import (
    _DSV4_PROFILE,
    _DSV41_FLASH_DSPARK_PROFILE,
    _DSV41_FLASH_PROFILE,
    _DSV41_FLASH_R32_PROFILE,
    _GPT_OSS_120B_PROFILE,
    _KIMI_K3_PROFILE,
    _MUSE_SPARK_PROFILE,
    _build_workspace,
    _GluonPetitState,
    _import_petit_kernel,
    _largest_max_tokens_per_rank,
    _megamoe_config,
    _Profile,
    _validate_layer,
    gluon_petit_capacity,
    gluon_petit_mxfp4_megamoe_apply,
    gluon_petit_mxfp4_megamoe_weights,
)
from tokenspeed_kernel.selection import NoKernelFoundError


@pytest.mark.parametrize(
    "profile",
    [_GPT_OSS_120B_PROFILE, _DSV4_PROFILE, _KIMI_K3_PROFILE, _MUSE_SPARK_PROFILE],
)
def test_petit_plan_selects_gluon_registration(profile, mi350_platform) -> None:
    with mock.patch(
        "tokenspeed_kernel.selection.current_platform", return_value=mi350_platform
    ):
        plan = moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation=profile.activation,
            requires_deferred_finalize=True,
            routing_mode="precomputed_topk",
            a2a_backend="gluon_petit",
            ep_size=8,
            persistent_max_num_tokens_per_gpu=8192,
            ispp=profile.logical_intermediate,
            hidden=profile.model_dim,
            swiglu_form="generalized" if profile.has_bias else None,
            activation_clamped=profile.has_bias,
            expert_id_repeats=False,
            internal_activation_dtype="mxfp4",
            with_bias=profile.has_bias,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
            solution="gluon",
        )

    assert plan["solution"] == "gluon"
    assert plan["apply_kernel_name"] == "gluon_petit_mxfp4_megamoe_apply"
    assert plan["weight_preprocessor"] is gluon_petit_mxfp4_megamoe_weights
    assert plan["a2a_backend"] == "gluon_petit"
    # Per-route consumers take the unsummed routes.
    assert plan["supports_deferred_finalize"]
    assert plan["overlaps_shared_experts"]


def test_petit_cannot_replace_explicit_deepep(mi350_platform) -> None:
    with mock.patch(
        "tokenspeed_kernel.selection.current_platform", return_value=mi350_platform
    ), pytest.raises(NoKernelFoundError):
        moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            a2a_backend="deepep",
            ep_size=8,
            ispp=2880,
            hidden=2880,
            swiglu_form="generalized",
            activation_clamped=True,
            expert_id_repeats=False,
            internal_activation_dtype="mxfp4",
            with_bias=True,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
            solution="gluon",
        )


@pytest.mark.parametrize("ep_size,selected", [(4, True), (8, True), (2, False)])
def test_petit_plan_ep_sizes(ep_size, selected, mi350_platform) -> None:
    profile = _DSV41_FLASH_PROFILE
    with mock.patch(
        "tokenspeed_kernel.selection.current_platform", return_value=mi350_platform
    ):
        try:
            plan = moe_plan(
                "mxfp4",
                input_dtype=torch.bfloat16,
                activation="swiglu",
                routing_mode="precomputed_topk",
                a2a_backend="gluon_petit",
                ep_size=ep_size,
                persistent_max_num_tokens_per_gpu=8192,
                ispp=profile.logical_intermediate,
                hidden=profile.model_dim,
                swiglu_form="standard",
                activation_clamped=True,
                expert_id_repeats=False,
                internal_activation_dtype="mxfp4",
                with_bias=False,
                fast_math=True,
                combine_order="rank",
                features=frozenset(),
                solution="gluon",
            )
        except NoKernelFoundError:
            plan = None
    assert (plan is not None) == selected


def _gpt_oss_layer(ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=128,
        top_k=4,
        hidden_size=2880,
        intermediate_size=2880,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=128 // ep_size,
        activation="swiglu",
        swiglu_beta=1.0,
        swiglu_arg=SimpleNamespace(alpha=1.702, limit=7.0),
        w13_input_layout="interleaved",
        w13_weight_bias=object(),
        w2_weight_bias=object(),
    )


def _dsv4_layer(limit: float | None, ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=384,
        top_k=6,
        hidden_size=7168,
        intermediate_size=3072,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=384 // ep_size,
        activation="swiglu",
        swiglu_beta=None,
        swiglu_arg=SimpleNamespace(alpha=None, limit=limit),
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


def _muse_spark_layer(ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=256,
        top_k=8,
        hidden_size=4096,
        intermediate_size=4096,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=256 // ep_size,
        activation="silu",
        swiglu_beta=None,
        swiglu_arg=None,
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


def test_validate_layer_selects_muse_spark_profile() -> None:
    assert _validate_layer(_muse_spark_layer()) == _MUSE_SPARK_PROFILE


def test_validate_layer_selects_gpt_oss_120b_profile() -> None:
    assert _validate_layer(_gpt_oss_layer()) == _GPT_OSS_120B_PROFILE


def test_validate_layer_preserves_dsv4_activation_contract() -> None:
    assert _validate_layer(_dsv4_layer(None)) == _DSV4_PROFILE
    with pytest.raises(ValueError, match="does not support an activation clamp"):
        _validate_layer(_dsv4_layer(10.0))


def _dsv41_layer(profile: _Profile, ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=profile.num_experts,
        top_k=profile.top_k,
        hidden_size=profile.model_dim,
        intermediate_size=profile.logical_intermediate,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=profile.num_experts // ep_size,
        activation="swiglu",
        swiglu_beta=None,
        swiglu_arg=SimpleNamespace(alpha=None, limit=10.0),
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


def _kimi_k3_layer(ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=896,
        top_k=16,
        hidden_size=3584,
        intermediate_size=3072,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=896 // ep_size,
        activation="situ",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        swiglu_beta=None,
        swiglu_arg=None,
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


@pytest.mark.parametrize(
    "profile", [_DSV41_FLASH_PROFILE, _DSV41_FLASH_DSPARK_PROFILE], ids=lambda p: p.name
)
@pytest.mark.parametrize("ep_size", [4, 8])
def test_validate_layer_accepts_dsv41_at_ep4_and_ep8(profile, ep_size) -> None:
    layer = _dsv41_layer(profile, ep_size)
    assert _validate_layer(layer) == profile


# One profile that supports only EP8 and one that also supports EP4.
@pytest.mark.parametrize(
    "build,ep_size,error",
    [
        (_gpt_oss_layer, 4, "supports EP8 for gpt_oss_120b; got EP4"),
        (
            partial(_dsv41_layer, _DSV41_FLASH_PROFILE),
            2,
            "supports EP4/8 for dsv41_flash; got EP2",
        ),
    ],
    ids=["gpt_oss_120b-ep4", "dsv41_flash-ep2"],
)
def test_validate_layer_rejects_ep_sizes_outside_the_profile(
    build, ep_size, error
) -> None:
    # Each layer is valid at the default EP8, so only the EP size can trigger the error.
    _validate_layer(build())
    with pytest.raises(ValueError, match=error):
        _validate_layer(build(ep_size=ep_size))


@pytest.mark.parametrize(
    "profile,world_size,error",
    [
        (_DSV4_PROFILE, 4, "world size of 8 for dsv4; got 4"),
        (_DSV41_FLASH_PROFILE, 2, "world size of 4/8 for dsv41_flash; got 2"),
    ],
    ids=["dsv4-ws4", "dsv41_flash-ws2"],
)
def test_workspace_rejects_world_size_outside_the_profile(
    profile, world_size, error
) -> None:
    # The workspace is sized from the process group, which _validate_layer never
    # sees; only the missing process group is faked.
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.is_initialized", return_value=True
        ),
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.get_world_size",
            return_value=world_size,
        ),
        pytest.raises(RuntimeError, match=error),
    ):
        _build_workspace(torch.device("cuda", 0), profile, 8192)


def test_megamoe_config_sizes_the_workspace_for_its_capacity() -> None:
    # A 32,768-token step at EP8 makes each rank's receive slot, and with it the
    # heap's offsets, pass 2^32 bytes.
    config = _megamoe_config(_DSV41_FLASH_PROFILE, 8, 32768)
    info = _import_petit_kernel().ops.mega_moe_workspace_info(0, config._solution_id)
    assert config.max_tokens_per_rank == info.max_tokens_per_rank == 32768
    assert info.rank_slot_bytes > 1 << 32
    assert info.input_tokens_offset > info.local_offset > 8 * info.rank_slot_bytes


@pytest.mark.parametrize("ep_size", [4, 8])
@pytest.mark.parametrize(
    "profile",
    [_DSV41_FLASH_PROFILE, _DSV41_FLASH_DSPARK_PROFILE],
    ids=["dsv41_flash", "dsv41_flash_dspark"],
)
def test_capacity_holds_a_32k_token_prefill_step(profile, ep_size) -> None:
    # A rank's 32,768-token prefill step fits the workspace.
    assert _largest_max_tokens_per_rank(profile, ep_size) >= 32768


def test_replicated_dsv41_geometry_is_registered_at_ep8_only(monkeypatch) -> None:
    """DeepSeek V4.1 Flash's 384 experts with 32 redundant slots: 416 slots,
    52 a rank, registered at EP8 beside the 384-expert geometry.

    Petit's solution id encodes the expert count as ``num_experts // 32 - 1``
    (four bits at 26, the fifth at 50), so 416 is the smallest replicated
    count above 384 it can name. Nothing else of the geometry changes: the
    same top-k, widths and activation, so a rank's launches take the same
    producer geometries, tiles and variants as at 384 slots, and its
    workspace still holds a 32,768-token prefill step. A region table keyed by
    the geometry may hold rows for one of the two only
    (PETIT_PROMPT_STAGE2_REGIONS', PETIT_PROMPT_COMBINE_REGIONS' and
    PETIT_FUSED_PROMPT_REGIONS' 416-slot rows, the last a variant only the
    replicated geometry has): their own tests check their rows, so they are
    forced off for the comparison here.
    """
    profile = _DSV41_FLASH_R32_PROFILE
    assert (profile.num_experts, profile.top_k) == (416, 6)
    assert (profile.model_dim, profile.logical_intermediate, profile.inter_dim) == (
        _DSV41_FLASH_PROFILE.model_dim,
        _DSV41_FLASH_PROFILE.logical_intermediate,
        _DSV41_FLASH_PROFILE.inter_dim,
    )
    assert profile.activation == _DSV41_FLASH_PROFILE.activation
    layer = _dsv41_layer(profile, 8)
    assert layer.num_local_experts == 52
    assert _validate_layer(layer) == profile
    capacity = gluon_petit_capacity(416, 6, 5120, 2304, 8)
    assert capacity.profile == "dsv41_flash_r32"
    assert capacity.max_tokens_per_rank >= 32768
    # EP8 only: no EP4 geometry for the replicated slots.
    assert gluon_petit_capacity(416, 6, 5120, 2304, 4) is None
    with pytest.raises(ValueError, match="supports EP8 for dsv41_flash_r32; got EP4"):
        _validate_layer(_dsv41_layer(profile, 4))
    with pytest.raises(ValueError, match="unsupported registered MegaMoE"):
        _megamoe_config(profile, 4, 1024)
    # 392 slots (vLLM's one replica a rank) has no solution id.
    assert gluon_petit_capacity(392, 6, 5120, 2304, 8) is None

    replicated = _megamoe_config(profile, 8, 32768)
    plain = _megamoe_config(_DSV41_FLASH_PROFILE, 8, 32768)
    sid = replicated._solution_id
    assert ((sid >> 26) & 15) | (((sid >> 50) & 1) << 4) == 416 // 32 - 1
    mega_moe = importlib.import_module("lib.moe.rocm.mega_moe")
    assert all(
        mega_moe._MegaMoESolution(replicated._solution_id_for_tokens(n)) is not None
        for n in (1, 466, 582)
    )
    launch = importlib.import_module(mega_moe.MegaMoESolutionAdapter.__module__)
    monkeypatch.setattr(launch, "kPromptStage2Forced", False)
    monkeypatch.setattr(launch, "kPromptCombineForced", False)
    monkeypatch.setattr(launch, "kFusedPromptForced", False)
    # The same launch choices at every count a served rank sends.
    for reduce in (True, False):
        assert replicated.variant_token_counts(
            reduce_routes=reduce
        ) == plain.variant_token_counts(reduce_routes=reduce)
    for count in (0, 1, 2, 466, 511, 512, 582, 1024, 1025, 4096, 32768):
        for reduce in (True, False):
            assert replicated.variant_key(
                count, reduce_routes=reduce
            ) == plain.variant_key(count, reduce_routes=reduce)


def test_workspace_names_the_area_past_one_buffer_resource() -> None:
    # Above 61664 tokens per rank at EP8, DSv4.1 Flash's local area, which one
    # buffer resource addresses, reaches 2^32 bytes.
    _megamoe_config(_DSV41_FLASH_PROFILE, 8, 61664)
    with pytest.raises(
        _import_petit_kernel().ops.MegaMoeWorkspaceTooLarge,
        match=r"local area take \d+ bytes, past the 2\^32-byte range",
    ):
        _megamoe_config(_DSV41_FLASH_PROFILE, 8, 61696)


def test_kernels_specialize_for_one_expert_receiving_every_rank_step() -> None:
    # 4 ranks x 32,768 tokens may all route to one expert: its 131,072 rows
    # pass the 17-bit receive count Petit once packed beside each expert's
    # block base, which refused to specialize the kernels for this capacity.
    config = _megamoe_config(_DSV41_FLASH_PROFILE, 4, 32768)
    mega_moe = importlib.import_module("lib.moe.rocm.mega_moe")
    adapter = mega_moe._MegaMoESolution(config._solution_id_for_tokens(32768))
    for m64, w8 in ((False, False), (True, False), (True, True)):
        adapter.Kernels(True, m64, w8, True)


def test_megamoe_config_rejects_a_partial_token_block() -> None:
    with pytest.raises(ValueError, match="positive multiple of 32"):
        _megamoe_config(_DSV41_FLASH_PROFILE, 4, 1000)


def test_workspace_names_the_largest_capacity_that_fits() -> None:
    # DSv4.1 Flash's local area at EP8 reaches 2^32 bytes above 61664 rows.
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.is_initialized", return_value=True
        ),
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.get_world_size", return_value=8
        ),
        pytest.raises(
            ValueError,
            match="fits at most 61664 tokens per rank for dsv41_flash at EP8; "
            "got 61696",
        ),
    ):
        _build_workspace(torch.device("cuda", 0), _DSV41_FLASH_PROFILE, 61696)


def test_capacity_search_propagates_errors_other_than_the_heap_size() -> None:
    # Only a workspace area past one buffer resource's range means "does not fit".
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._megamoe_config",
            side_effect=ValueError("unsupported activation"),
        ),
        pytest.raises(ValueError, match="unsupported activation"),
    ):
        _largest_max_tokens_per_rank.__wrapped__(_DSV41_FLASH_PROFILE, 4)


def test_apply_refuses_more_rows_than_the_workspace_holds() -> None:
    profile = _DSV41_FLASH_PROFILE
    config = mock.Mock(max_tokens_per_rank=4)
    workspace = SimpleNamespace(config=config, heap=object(), inputs=None)
    state = _GluonPetitState(
        profile=profile,
        w13_weight=torch.empty(0),
        w2_weight=torch.empty(0),
        w13_scale=torch.empty(0),
        w2_scale=torch.empty(0),
        w13_bias=None,
        w2_bias=None,
    )
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._get_workspace", return_value=workspace
        ),
        pytest.raises(
            ValueError, match="received 5 tokens on one rank; its workspace holds 4"
        ),
    ):
        gluon_petit_mxfp4_megamoe_apply(
            plan={},
            x=torch.empty((5, profile.model_dim), dtype=torch.bfloat16),
            w=SimpleNamespace(_moe_backend_state=state),
            router_logits=torch.empty((0, 0), dtype=torch.bfloat16),
            topk_weights=torch.empty((5, profile.top_k), dtype=torch.float32),
            topk_ids=torch.empty((5, profile.top_k), dtype=torch.int32),
            num_tokens_global=5,
            max_num_tokens_per_gpu=5,
            do_finalize=True,
            enable_pdl=False,
            low_latency=None,
            overlap_fn=None,
        )
    config.quantize.assert_not_called()


def test_weight_preprocessor_requires_a_capacity() -> None:
    with pytest.raises(ValueError, match="persistent_max_num_tokens_per_gpu"):
        gluon_petit_mxfp4_megamoe_weights(plan={}, w=torch.nn.Module())


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({}, None),
        ({"activation": "silu"}, "SiTU"),
        ({"activation_situ_beta": 3.0}, "SiTU"),
        ({"activation_situ_linear_beta": 24.0}, "SiTU"),
        ({"swiglu_beta": 1.0}, "SiTU"),
        ({"swiglu_arg": SimpleNamespace(alpha=None, limit=7.0)}, "SiTU"),
        ({"w13_input_layout": "interleaved"}, "concatenated"),
        ({"w13_weight_bias": object()}, "bias"),
        ({"w2_weight_bias": object()}, "bias"),
    ],
)
def test_validate_layer_preserves_kimi_k3_activation_contract(overrides, error):
    layer = SimpleNamespace(**{**vars(_kimi_k3_layer()), **overrides})
    if error:
        with pytest.raises(ValueError, match=error):
            _validate_layer(layer)
    else:
        assert _validate_layer(layer) == _KIMI_K3_PROFILE


def _register_parameter(
    module: torch.nn.Module,
    name: str,
    shape: tuple[int, ...],
) -> None:
    module.register_parameter(
        name,
        torch.nn.Parameter(torch.ones(shape, dtype=torch.uint8), requires_grad=False),
    )


def test_weight_preprocessor_repacks_and_releases_source_parameters() -> None:
    module = torch.nn.Module()
    _register_parameter(module, "w13_weight", (2, 64, 32))
    _register_parameter(module, "w13_weight_scale", (2, 64, 2))
    _register_parameter(module, "w2_weight", (2, 64, 16))
    _register_parameter(module, "w2_weight_scale", (2, 64, 1))
    module.w13_weight_bias = None
    module.w2_weight_bias = None
    module._moe_backend_state = None
    profile = _Profile(
        name="test",
        num_experts=2,
        top_k=1,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    layouts = []

    def repack(
        data: torch.Tensor,
        scales: torch.Tensor | None,
        *,
        layout: object,
        petit_format: bool,
    ):
        assert petit_format
        layouts.append(layout)
        if scales is None:
            return data
        return data, scales

    workspace = mock.Mock()
    native_layout = object()
    petit_kernel = SimpleNamespace(
        MEGA_MOE_SORTED_TOKEN_BLOCK=32,
        MoeKernelLayout=SimpleNamespace(native_mxfp4=native_layout),
        repack_moe_kernel_layout=repack,
    )
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._validate_layer",
            return_value=profile,
        ),
        mock.patch("tokenspeed_kernel.ops.moe.gluon._build_workspace", workspace),
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._import_petit_kernel",
            return_value=petit_kernel,
        ),
        mock.patch("tokenspeed_kernel.ops.moe.gluon.torch.cuda.empty_cache"),
    ):
        gluon_petit_mxfp4_megamoe_weights(
            plan={"persistent_max_num_tokens_per_gpu": 1000}, w=module
        )

    state = module._moe_backend_state
    assert state.profile == profile
    # The capacity rounds up to Petit's 32-row sorted-token block.
    assert workspace.call_args.args[1:] == (profile, 1024)
    assert state.w13_weight.shape == (2, 64, 256)
    assert state.w13_scale.shape == (2, 64, 16)
    assert state.w2_weight.shape == (2, 512, 16)
    assert state.w2_scale.shape == (2, 512, 1)
    assert layouts == [native_layout, native_layout]
    for name in (
        "w13_weight",
        "w13_weight_scale",
        "w2_weight",
        "w2_weight_scale",
    ):
        assert getattr(module, name) is None


def test_apply_keeps_zero_token_rank_in_collective() -> None:
    profile = _Profile(
        name="test",
        num_experts=8,
        top_k=1,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    inputs = SimpleNamespace(
        tokens=torch.empty((4, 32), dtype=torch.uint8),
        scales=torch.empty((4, 2), dtype=torch.uint8),
        expert_ids=torch.empty((4, 1), dtype=torch.int32),
        expert_weights=torch.empty((4, 1), dtype=torch.float32),
    )
    config = mock.Mock(max_tokens_per_rank=4)
    config.run.side_effect = lambda *args, **kwargs: kwargs["out"]
    workspace = SimpleNamespace(config=config, heap=object(), inputs=inputs)
    layer = SimpleNamespace(
        _moe_backend_state=_GluonPetitState(
            profile=profile,
            w13_weight=torch.empty(0),
            w2_weight=torch.empty(0),
            w13_scale=torch.empty(0),
            w2_scale=torch.empty(0),
            w13_bias=None,
            w2_bias=None,
        )
    )
    overlap = mock.Mock()
    x = torch.empty((0, profile.model_dim), dtype=torch.bfloat16)

    with mock.patch(
        "tokenspeed_kernel.ops.moe.gluon._get_workspace",
        return_value=workspace,
    ):
        output = gluon_petit_mxfp4_megamoe_apply(
            plan={},
            x=x,
            w=layer,
            router_logits=torch.empty((0, 0), dtype=torch.bfloat16),
            topk_weights=torch.empty((0, 1), dtype=torch.float32),
            topk_ids=torch.empty((0, 1), dtype=torch.int32),
            num_tokens_global=1,
            max_num_tokens_per_gpu=1,
            do_finalize=True,
            enable_pdl=False,
            low_latency=None,
            overlap_fn=overlap,
        )

    assert output.shape == (0, profile.model_dim)
    config.quantize.assert_not_called()
    config.run.assert_called_once()
    assert config.run.call_args.args[5] == 0
    overlap.assert_called_once_with()


@pytest.mark.parametrize("decode_modes", [False, True])
@pytest.mark.parametrize(
    "ids_dtype,weights_dtype",
    [(torch.int32, torch.float32), (torch.int64, torch.float32)],
)
def test_apply_hands_router_routes_to_stage1_in_decode_modes(
    decode_modes, ids_dtype, weights_dtype
) -> None:
    """Petit's decode modes (``MegaMoeConfig.decode_modes``): a finalized
    call passes the router's ids and weights to Stage1 itself (no copies into
    the workspace rows) when they are in Stage1's layout; otherwise, or
    outside the decode modes, it copies them as main does. Rows Stage1 cannot
    quantize itself (FP32 here) are quantized first."""
    profile = _Profile(
        name="test",
        num_experts=8,
        top_k=2,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    rows = 3
    inputs = _import_petit_kernel().MegaMoeInputViews(
        tokens=torch.zeros((4, 32), dtype=torch.uint8),
        scales=torch.zeros((4, 2), dtype=torch.uint8),
        expert_ids=torch.zeros((4, 2), dtype=torch.int32),
        expert_weights=torch.zeros((4, 2), dtype=torch.float32),
    )
    config = mock.Mock(max_tokens_per_rank=4)
    config.run.side_effect = lambda *args, **kwargs: kwargs["out"]
    config.decode_modes.return_value = decode_modes
    workspace = SimpleNamespace(config=config, heap=object(), inputs=inputs)
    layer = SimpleNamespace(
        _moe_backend_state=_GluonPetitState(
            profile=profile,
            w13_weight=torch.empty(0),
            w2_weight=torch.empty(0),
            w13_scale=torch.empty(0),
            w2_scale=torch.empty(0),
            w13_bias=None,
            w2_bias=None,
        )
    )
    ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=ids_dtype)
    weights = torch.tensor([[0.5, 0.5], [0.25, 0.75], [1.0, 0.0]], dtype=weights_dtype)
    with mock.patch(
        "tokenspeed_kernel.ops.moe.gluon._get_workspace", return_value=workspace
    ):
        gluon_petit_mxfp4_megamoe_apply(
            plan={},
            x=torch.zeros((rows, profile.model_dim), dtype=torch.float32),
            w=layer,
            router_logits=torch.empty((0, 0), dtype=torch.bfloat16),
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=rows,
            max_num_tokens_per_gpu=rows,
            do_finalize=True,
            enable_pdl=False,
            low_latency=None,
            overlap_fn=None,
        )
    config.decode_modes.assert_called_once_with(rows)
    config.quantize.assert_called_once()
    assert config.quantize.call_args.kwargs["out"].tokens.data_ptr() == (
        inputs.tokens.data_ptr()
    )
    assert "input_bf16" not in config.run.call_args.kwargs
    passed = config.run.call_args.kwargs["inputs"]
    direct = decode_modes and ids_dtype == torch.int32
    assert (passed.expert_ids is ids) == direct
    assert (passed.expert_weights is weights) == direct
    assert passed.tokens.data_ptr() == inputs.tokens.data_ptr()
    copied = inputs.expert_ids[:rows].tolist() == ids.tolist()
    assert copied != direct
    assert torch.equal(passed.expert_ids.long(), ids.long())
    assert torch.equal(passed.expert_weights, weights)


def test_direct_route_inputs_take_only_the_layout_stage1_reads() -> None:
    from tokenspeed_kernel.ops.moe.gluon import _direct_route_inputs

    rows, k = 5, 6
    inputs = _import_petit_kernel().MegaMoeInputViews(
        tokens=torch.empty((rows, 2560), dtype=torch.uint8),
        scales=torch.empty((rows, 160), dtype=torch.uint8),
        expert_ids=torch.empty((rows, k), dtype=torch.int32),
        expert_weights=torch.empty((rows, k), dtype=torch.float32),
    )
    ids = torch.zeros((rows, k), dtype=torch.int32)
    weights = torch.zeros((rows, k), dtype=torch.float32)
    got = _direct_route_inputs(inputs, ids, weights)
    assert got.expert_ids is ids and got.expert_weights is weights
    assert got.tokens is inputs.tokens and got.scales is inputs.scales
    assert _direct_route_inputs(inputs, ids.long(), weights) is None
    assert _direct_route_inputs(inputs, ids, weights.double()) is None
    assert _direct_route_inputs(inputs, ids.t().contiguous().t(), weights) is None
    # A view 24 bytes into its storage is not 16-byte aligned.
    unaligned = torch.zeros((rows + 1, k), dtype=torch.int32)[1:]
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16
    assert _direct_route_inputs(inputs, unaligned, weights) is None
    assert _direct_route_inputs(inputs, ids[:, :3], weights) is None


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_apply_hands_bf16_rows_to_stage1_in_decode_modes(ids_dtype) -> None:
    """Petit's decode modes: a finalized call whose router ids and weights
    Stage1 can read directly launches no quantize and passes its BF16 rows
    and those tensors to Stage1 (``run(..., input_bf16=True)``); other ids
    (int64 here) quantize and copy as main does."""
    profile = _Profile(
        name="test",
        num_experts=8,
        top_k=2,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    rows = 3
    inputs = _import_petit_kernel().MegaMoeInputViews(
        tokens=torch.zeros((4, 32), dtype=torch.uint8),
        scales=torch.zeros((4, 2), dtype=torch.uint8),
        expert_ids=torch.zeros((4, 2), dtype=torch.int32),
        expert_weights=torch.zeros((4, 2), dtype=torch.float32),
    )
    config = mock.Mock(max_tokens_per_rank=4)
    config.run.side_effect = lambda *args, **kwargs: kwargs["out"]
    config.decode_modes.return_value = True
    workspace = SimpleNamespace(config=config, heap=object(), inputs=inputs)
    layer = SimpleNamespace(
        _moe_backend_state=_GluonPetitState(
            profile=profile,
            w13_weight=torch.empty(0),
            w2_weight=torch.empty(0),
            w13_scale=torch.empty(0),
            w2_scale=torch.empty(0),
            w13_bias=None,
            w2_bias=None,
        )
    )
    x = torch.randn((rows, profile.model_dim)).to(torch.bfloat16)
    ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=ids_dtype)
    weights = torch.tensor([[0.5, 0.5], [0.25, 0.75], [1.0, 0.0]])
    with mock.patch(
        "tokenspeed_kernel.ops.moe.gluon._get_workspace", return_value=workspace
    ):
        gluon_petit_mxfp4_megamoe_apply(
            plan={},
            x=x,
            w=layer,
            router_logits=torch.empty((0, 0), dtype=torch.bfloat16),
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=rows,
            max_num_tokens_per_gpu=rows,
            do_finalize=True,
            enable_pdl=False,
            low_latency=None,
            overlap_fn=None,
        )
    passed = config.run.call_args.kwargs["inputs"]
    assert torch.equal(passed.expert_ids.long(), ids.long())
    assert torch.equal(passed.expert_weights, weights)
    if ids_dtype == torch.int32:
        config.quantize.assert_not_called()
        assert config.run.call_args.kwargs["input_bf16"] is True
        assert passed.tokens is x and passed.scales is None
        assert passed.expert_ids is ids and passed.expert_weights is weights
    else:
        config.quantize.assert_called_once()
        assert "input_bf16" not in config.run.call_args.kwargs
        assert passed.tokens.data_ptr() == inputs.tokens.data_ptr()
        assert passed.expert_ids.data_ptr() == inputs.expert_ids.data_ptr()


@pytest.mark.parametrize("decode_modes", [False, True])
def test_startup_compiles_the_decode_modes_inputs_where_they_run(decode_modes) -> None:
    """Startup warm-up (``_compile_variants``) compiles the workspace's own
    inputs, and where the decode modes cover any count of this config the two
    input classes their calls hand Stage1: the router's own ids and weights
    with the quantized rows, and with the BF16 rows Stage1 quantizes."""
    from tokenspeed_kernel.ops.moe.gluon import _compile_variants

    profile = _Profile(
        name="test",
        num_experts=8,
        top_k=2,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    inputs = _import_petit_kernel().MegaMoeInputViews(
        tokens=torch.zeros((4, 32), dtype=torch.uint8),
        scales=torch.zeros((4, 2), dtype=torch.uint8),
        expert_ids=torch.zeros((4, 2), dtype=torch.int32),
        expert_weights=torch.zeros((4, 2), dtype=torch.float32),
    )
    config = mock.Mock(max_tokens_per_rank=4)
    config.variant_token_counts.return_value = (0, 1, 2)
    config.decode_modes.side_effect = lambda n: decode_modes and n > 0
    workspace = SimpleNamespace(
        config=config, heap=object(), inputs=inputs, variants_compiled=False
    )
    state = SimpleNamespace(
        profile=profile,
        w13_weight=torch.empty(0),
        w2_weight=torch.empty(0),
        w13_scale=torch.empty(0),
        w2_scale=torch.empty(0),
        w13_bias=None,
        w2_bias=None,
    )
    _compile_variants(state, workspace)
    assert workspace.variants_compiled
    calls = config.compile_variants.call_args_list
    assert len(calls) == (3 if decode_modes else 1)
    first = calls[0].kwargs["inputs"]
    assert first.tokens is inputs.tokens and first.expert_ids is inputs.expert_ids
    assert "input_bf16" not in calls[0].kwargs
    if decode_modes:
        routes, bf16 = calls[1].kwargs, calls[2].kwargs
        assert routes["inputs"].tokens is inputs.tokens
        assert routes["inputs"].expert_ids is not inputs.expert_ids
        assert routes["inputs"].expert_ids.dtype == torch.int32
        assert "input_bf16" not in routes
        assert bf16["input_bf16"] is True
        assert bf16["inputs"].tokens.dtype == torch.bfloat16
        assert bf16["inputs"].tokens.shape == (4, profile.model_dim)
        assert bf16["inputs"].scales is None


@pytest.mark.parametrize(
    "profile", [_DSV41_FLASH_PROFILE, _DSV41_FLASH_DSPARK_PROFILE], ids=lambda p: p.name
)
def test_n16_petit_single_bank(monkeypatch, profile):
    from tokenspeed_kernel.ops.moe import gluon

    monkeypatch.setattr(gluon, "_build_workspace", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    layer = torch.nn.Module()
    vars(layer).update(vars(_dsv41_layer(profile)))
    n = layer.num_local_experts
    shapes = {
        "w13_weight": (4608, 2560),
        "w2_weight": (5120, 1152),
        "w13_weight_scale": (4608, 160),
        "w2_weight_scale": (5120, 72),
    }
    for name, shape in shapes.items():
        t = torch.empty(n, *shape, device="meta", dtype=torch.uint8)
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    gluon_petit_mxfp4_megamoe_weights(
        dict(ep8_decode=True, persistent_max_num_tokens_per_gpu=4096), layer
    )
    state = layer._moe_backend_state
    assert all(getattr(layer, name) is None for name in shapes)
    assert len(state.slot_tensors()) == 4
    assert all(
        x is y for x, y in zip(state.slot_tensors(), state.decode_slots, strict=True)
    )
    assert sum(x.nbytes for x in state.slot_tensors()) == n * 18800640
