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

import argparse
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn
from transformers import GptOssConfig, PretrainedConfig

from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41TextConfig
from tokenspeed.runtime.configs.kimi_k3_config import KimiLinearConfig
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.engine.rank_setup import resolve_chunked_prefill_size
from tokenspeed.runtime.layers.moe import expert as expert_module
from tokenspeed.runtime.layers.moe import utils as moe_utils_module
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.utils import (
    All2AllBackend,
    MoeBackend,
    gluon_petit_model_capacity,
)
from tokenspeed.runtime.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.models.gpt_oss import GptOssDecoderLayer
from tokenspeed.runtime.utils.server_args import ServerArgs


def _compressed_mxfp4_config(quant_format: str) -> CompressedTensorsConfig:
    return CompressedTensorsConfig.from_config(
        {
            "format": quant_format,
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 32,
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": None,
                }
            },
        }
    )


def _mapping() -> SimpleNamespace:
    return SimpleNamespace(
        nnodes=1,
        world_size=8,
        moe=SimpleNamespace(ep_size=8, tp_size=1),
        attn=SimpleNamespace(tp_size=1, dp_size=8),
        dense=SimpleNamespace(tp_size=1),
    )


def _validation_args(
    *,
    moe_backend: str,
    draft_moe_backend: str | None,
    all2all_backend: str,
    speculative_algorithm: str | None,
    max_num_seqs: int,
    dtype: str,
    chunked_prefill_size: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        device="cuda",
        disable_prefill_graph=False,
        disable_pdl=False,
        moe_backend=moe_backend,
        draft_moe_backend=draft_moe_backend,
        all2all_backend=all2all_backend,
        mapping=_mapping(),
        enable_eplb=False,
        ep_num_redundant_experts=0,
        init_expert_location=None,
        speculative_algorithm=speculative_algorithm,
        speculative_num_draft_tokens=1,
        max_num_seqs=max_num_seqs,
        dtype=dtype,
        chunked_prefill_size=chunked_prefill_size,
        max_prefill_tokens=1024,
    )


def test_gluon_petit_backend_enums() -> None:
    assert All2AllBackend("gluon_petit").is_gluon_petit()
    assert MoeBackend("gluon_petit").is_gluon_petit()
    assert not MoeBackend("gluon_petit").is_mega_moe()


def test_gluon_petit_cli_backend_names() -> None:
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "openai/gpt-oss-120b",
            "--moe-backend",
            "gluon_petit",
            "--draft-moe-backend",
            "gluon_petit",
            "--all2all-backend",
            "gluon_petit",
        ]
    )
    assert MoeBackend(args.moe_backend) is MoeBackend.GLUON_PETIT
    assert MoeBackend(args.draft_moe_backend) is MoeBackend.GLUON_PETIT
    assert All2AllBackend(args.all2all_backend) is All2AllBackend.GLUON_PETIT


class _PetitMoE(nn.Module):
    """Stands in for Petit's MegaMoE, which needs gfx950 and process groups."""

    owns_ep_communication = True

    def forward(self, hidden_states, num_global_tokens, max_num_tokens_per_gpu):
        return hidden_states * num_global_tokens + max_num_tokens_per_gpu


def test_gluon_petit_gpt_oss_moe_takes_rank_local_rows() -> None:
    mapping = Mapping(
        rank=0, world_size=2, attn_tp_size=1, attn_dp_size=2, moe_ep_size=2
    )
    layer = GptOssDecoderLayer.__new__(GptOssDecoderLayer)
    nn.Module.__init__(layer)
    layer.mlp = _PetitMoE()
    layer.comm_manager = CommManager(
        mapping=mapping,
        layer_id=1,
        is_moe=True,
        prev_is_moe=True,
        dense_batch_invariant=False,
        query_sharded=False,
    )
    hidden_states = torch.randn(3, 8)

    # With no forward context or process group, any CommManager leg would raise.
    out = layer.forward_mlp(hidden_states, hidden_states, None, 8, 5)

    torch.testing.assert_close(out, hidden_states * 8 + 5, atol=0, rtol=0)


def test_petit_prompt_bounds_follow_current_ffn_rows():
    from tokenspeed.runtime.execution.context import (
        ForwardContext,
        report_collective_sizing,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41DecoderLayer
    from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE
    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    # Stop at the GPU kernel. Keep the actual DP mapping, router handoff,
    # MoELayer and planned apply so a dropped bound changes the result.
    def apply(
        *,
        x,
        num_tokens_global,
        max_num_tokens_per_gpu,
        min_num_tokens_per_gpu=None,
        **kwargs,
    ):
        return x.new_tensor(
            [
                num_tokens_global,
                max_num_tokens_per_gpu,
                -1 if min_num_tokens_per_gpu is None else min_num_tokens_per_gpu,
            ]
        )

    class Routed(DeepseekV4MoE):
        def _compute_topk_output(self, hidden_states, input_ids):
            return StandardTopKOutput(
                torch.ones(len(hidden_states), 1),
                torch.zeros(len(hidden_states), 1, dtype=torch.int32),
                None,
            )

    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.comm_manager = CommManager(
        mapping=Mapping(
            rank=1, world_size=8, attn_tp_size=1, attn_dp_size=8, moe_ep_size=8
        ),
        layer_id=0,
        is_moe=True,
        prev_is_moe=True,
        dense_batch_invariant=False,
        query_sharded=False,
    )
    ffn = Routed.__new__(Routed)
    nn.Module.__init__(ffn)
    layer.ffn = ffn
    ffn.owns_ep_communication = ffn.use_gluon_petit = True
    ffn.use_mega_moe = False
    ffn.stream_fork = StreamFork(None)
    ffn.shared_experts = ffn.static_dispatch = ffn.eplb_routing = None
    experts = MoELayer.__new__(MoELayer)
    nn.Module.__init__(experts)
    ffn.experts = experts
    experts.peer_weights = None
    experts.plan = dict(
        apply_kernel=apply,
        a2a_backend="gluon_petit",
        features=frozenset(),
        support_routing=False,
        overlaps_shared_experts=True,
    )
    counts = [26934, 30000] + [32768] * 6
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=30000,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        global_num_tokens=counts,
    )

    def run(n):
        return layer._forward_ffn(
            torch.empty(n, 1), None, ctx, defer_reduce=False, staging=None
        ).tolist()

    assert run(30000) == [sum(counts), 32768, 26934]
    assert run(28000) == [sum(counts), 32768, -1]
    with report_collective_sizing(ctx, 30000, None):
        assert run(30000) == [sum(counts), 32768, -1]
    with report_collective_sizing(ctx, 4, [7, 4] + [3] * 6):
        assert run(4) == [29, 7, 3]
    with report_collective_sizing(ctx, 0, [7, 0] + [3] * 6):
        assert run(0) == [25, 7, 0]
    assert run(30000) == [sum(counts), 32768, 26934]
    ctx.global_num_tokens = None
    assert run(30000) == [30000, -1, -1]


def test_gluon_petit_requires_matching_backend_pair() -> None:
    args = _validation_args(
        moe_backend="gluon_petit",
        draft_moe_backend=None,
        all2all_backend="none",
        speculative_algorithm=None,
        max_num_seqs=160,
        dtype="bfloat16",
        chunked_prefill_size=1024,
    )

    with pytest.raises(ValueError, match="--all2all-backend gluon_petit"):
        ServerArgs.validate_petit_moe_options(args)


def test_gluon_petit_rejects_mixed_draft_backend() -> None:
    args = _validation_args(
        moe_backend="gluon_petit",
        draft_moe_backend="triton",
        all2all_backend="gluon_petit",
        speculative_algorithm="MTP",
        max_num_seqs=160,
        dtype="bfloat16",
        chunked_prefill_size=1024,
    )

    with pytest.raises(ValueError, match="incompatible draft=triton"):
        ServerArgs.validate_petit_moe_options(args)


def test_gluon_petit_rejects_non_bfloat16_dtype() -> None:
    args = _validation_args(
        moe_backend="gluon_petit",
        draft_moe_backend=None,
        all2all_backend="gluon_petit",
        speculative_algorithm=None,
        max_num_seqs=160,
        dtype="float16",
        chunked_prefill_size=1024,
    )

    with pytest.raises(ValueError, match="requires --dtype bfloat16"):
        ServerArgs.validate_petit_moe_options(args)


def test_dsv4_gluon_petit_zero_token_routing_shapes() -> None:
    from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE

    layer = DeepseekV4MoE.__new__(DeepseekV4MoE)
    layer.config = SimpleNamespace(num_experts_per_tok=6, n_routed_experts=384)
    hidden_states = torch.empty((0, 7168), dtype=torch.bfloat16)

    layer.gate = SimpleNamespace(tid2eid=None, e_score_correction_bias=None)
    scores, correction, hashes, input_ids = layer._routing_inputs(
        hidden_states, input_ids=None
    )

    assert scores.shape == (0, 384)
    assert scores.dtype == torch.float32
    assert correction is None
    assert hashes is None
    assert input_ids is None


@pytest.fixture
def petit_args() -> SimpleNamespace:
    return _validation_args(
        moe_backend="gluon_petit",
        draft_moe_backend=None,
        all2all_backend="gluon_petit",
        speculative_algorithm=None,
        max_num_seqs=8192,
        dtype="bfloat16",
        chunked_prefill_size=1024,
    )


def test_validate_calls_petit_validation() -> None:
    # Construct real ServerArgs without model/device initialization, then check
    # that the public validation entry point reaches the backend-pair check.
    with mock.patch.object(ServerArgs, "__post_init__", return_value=None):
        args = ServerArgs(model="test")
    args.moe_backend = "gluon_petit"
    args.all2all_backend = "none"
    with pytest.raises(ValueError, match="--all2all-backend gluon_petit"):
        args.validate()


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({}, None),
        ({"draft_moe_backend": "triton"}, None),  # Inactive draft is ignored.
        ({"speculative_algorithm": "MTP"}, None),  # Draft inherits target.
        ({"speculative_algorithm": "MTP", "draft_moe_backend": "gluon_petit"}, None),
        ({"moe_backend": "triton"}, "incompatible target=triton"),
        (
            {"moe_backend": "triton", "all2all_backend": "none", "dtype": "float16"},
            None,
        ),
        # Token counts are checked against the model's capacity at rank startup.
        ({"max_num_seqs": 8200}, None),
        ({"chunked_prefill_size": 8192, "max_prefill_tokens": 8192}, None),
        ({"chunked_prefill_size": 0}, "sizes its workspace from --chunked-prefill"),
    ],
)
def test_petit_shared_options(petit_args, overrides, error) -> None:
    vars(petit_args).update(overrides)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        ServerArgs.validate_petit_moe_options(petit_args)


@pytest.mark.parametrize("attn_tp,dense_tp", [(2, 1), (1, 2)])
def test_petit_shared_parallelism(petit_args, attn_tp, dense_tp) -> None:
    petit_args.mapping.attn.tp_size = attn_tp
    petit_args.mapping.dense.tp_size = dense_tp
    with pytest.raises(ValueError, match="attention TP1 and dense TP1"):
        ServerArgs.validate_petit_moe_options(petit_args)


@pytest.mark.parametrize(
    "mapping_overrides,moe_overrides,options,layer_overrides,is_cdna4,error",
    [
        ({}, {}, {}, {}, True, None),
        # Around the decode batch of 8192 requests / 8 attention-DP ranks.
        ({}, {}, {"chunked_prefill_size": 256}, {}, True, None),
        ({}, {}, {"chunked_prefill_size": 2048}, {}, True, None),
        (
            {},
            {},
            {},
            {
                "top_k": 16,
                "num_experts": 896,
                "hidden_size": 3584,
                "intermediate_size": 3072,
                "activation": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "routing_mode": "precomputed_topk",
                "quant_config": _compressed_mxfp4_config("mxfp4-pack-quantized"),
            },
            True,
            None,
        ),
        (
            {},
            {},
            {},
            {"quant_config": _compressed_mxfp4_config("pack-quantized")},
            True,
            "serialized MXFP4 expert weights",
        ),
        (
            {},
            {},
            {},
            {
                "quant_config": Mxfp4Config(
                    ignored_layers=[], is_checkpoint_mxfp4_serialized=False
                )
            },
            True,
            "serialized MXFP4 expert weights",
        ),
        ({}, {}, {"init_expert_location": "trivial"}, {}, True, None),
        ({}, {}, {}, {}, False, "requires AMD CDNA4"),
        (
            {},
            {},
            {"moe_mxfp4_fp8_activation": True},
            {},
            True,
            "requested fp8 activations are unsupported",
        ),
        ({"nnodes": 2}, {}, {}, {}, True, "supports one node only"),
        ({"world_size": 4}, {}, {}, {}, True, "world_size=ep_size in"),
        ({}, {"ep_size": 4}, {}, {}, True, "world_size=ep_size in"),
        (
            {"world_size": 2},
            {"ep_size": 2},
            {},
            {"ep_size": 2},
            True,
            "world_size=ep_size in",
        ),
        (
            {"world_size": 16},
            {"ep_size": 16},
            {},
            {"ep_size": 16},
            True,
            "world_size=ep_size in",
        ),
        ({"world_size": 4}, {"ep_size": 4}, {}, {"ep_size": 4}, True, None),
        ({}, {"tp_size": 2}, {}, {}, True, "MoE tensor parallel size 1"),
        ({}, {}, {}, {"ep_size": 4}, True, "world_size=ep_size in"),
        ({}, {}, {}, {"ep_size": 1, "tp_size": 2}, True, "MoE tensor parallel size 1"),
        # Online EPLB and redundant experts are judged by the installed
        # placement too: the flags alone (a draft, built with the target's
        # placement hidden) leave the layer its own trivial layout
        # (test_petit_layer_serves_a_placement_only_for_a_slot_router judges
        # them under an installed placement).
        ({}, {}, {"enable_eplb": True}, {}, True, None),
        ({}, {}, {"ep_num_redundant_experts": 8}, {}, True, None),
        # The layer judges the installed placement, not the flag: a draft is
        # built with the target's placement hidden
        # (test_petit_layer_serves_a_placement_only_for_a_slot_router).
        ({}, {}, {"init_expert_location": "custom"}, {}, True, None),
        ({}, {}, {}, {"quant_config": None}, True, "serialized MXFP4 expert weights"),
        ({}, {}, {}, {"activation_alpha": 1.5}, True, "nonstandard SiLU alpha"),
    ],
)
def test_petit_layer_constraints(
    petit_args,
    mapping_overrides,
    moe_overrides,
    options,
    layer_overrides,
    is_cdna4,
    error,
) -> None:
    vars(petit_args.mapping).update(mapping_overrides)
    vars(petit_args.mapping.moe).update(moe_overrides)
    vars(petit_args).update(options)
    # These restrictions belong to the layer, so server validation accepts them.
    with mock.patch(
        "tokenspeed.runtime.utils.server_args.current_platform",
        return_value=SimpleNamespace(is_cdna4=is_cdna4),
    ):
        ServerArgs.validate_petit_moe_options(petit_args)
    layer_args = dict(
        top_k=4,
        num_experts=128,
        hidden_size=2880,
        intermediate_size=3072,
        quant_config=Mxfp4Config(
            ignored_layers=[], is_checkpoint_mxfp4_serialized=True
        ),
        layer_index=0,
        tp_rank=0,
        tp_size=1,
        ep_rank=0,
        ep_size=8,
    )
    layer_args.update(layer_overrides)
    with (
        mock.patch.dict(
            expert_module.global_server_args_dict,
            mapping=petit_args.mapping,
            enable_eplb=petit_args.enable_eplb,
            ep_num_redundant_experts=petit_args.ep_num_redundant_experts,
            init_expert_location=petit_args.init_expert_location,
            moe_mxfp4_fp8_activation=options.get("moe_mxfp4_fp8_activation", False),
            chunked_prefill_size=petit_args.chunked_prefill_size,
            max_num_seqs=petit_args.max_num_seqs,
            speculative_algorithm=petit_args.speculative_algorithm,
            speculative_num_draft_tokens=petit_args.speculative_num_draft_tokens,
        ),
        mock.patch.object(
            expert_module,
            "current_platform",
            return_value=SimpleNamespace(is_cdna4=is_cdna4),
        ),
        mock.patch.object(
            expert_module,
            "get_all2all_backend",
            return_value=All2AllBackend.GLUON_PETIT,
        ),
        mock.patch.object(
            expert_module, "get_moe_backend", return_value=MoeBackend.GLUON_PETIT
        ),
        mock.patch.object(
            expert_module,
            "kernel_moe_plan",
            return_value={"solution": "gluon"},
        ) as plan,
        mock.patch.object(expert_module, "create_layer_weights") as weights,
    ):
        with pytest.raises(ValueError, match=error) if error else nullcontext():
            MoELayer(**layer_args)
        if error:
            plan.assert_not_called()
            weights.assert_not_called()
        else:
            plan.assert_called_once()
            assert plan.call_args.kwargs["ep_size"] == layer_args["ep_size"]
            assert plan.call_args.kwargs["solution"] == "gluon"
            assert plan.call_args.kwargs["a2a_backend"] == "gluon_petit"
            assert plan.call_args.kwargs["activation"] == layer_args.get(
                "activation", "silu"
            )
            # The prefill chunk or the decode batch, whichever is larger.
            assert plan.call_args.kwargs["persistent_max_num_tokens_per_gpu"] == max(
                petit_args.chunked_prefill_size, 1024
            )
            weights.assert_called_once()


@pytest.mark.parametrize("redundant", [0, 32])
@pytest.mark.parametrize("enable_eplb", [False, True])
@pytest.mark.parametrize("routes_physical_experts", [False, True])
@pytest.mark.parametrize("installed", [False, True])
def test_petit_layer_serves_a_placement_only_for_a_slot_router(
    petit_args, installed, routes_physical_experts, enable_eplb, redundant
) -> None:
    """Verify Petit admits an installed placement only for a caller mapping ids.

    DeepSeek V4.1 maps the router's logical ids to the placement's slots
    (static dispatch, or online EPLB's routing launch), so Petit, which takes
    global slot ids, serves the permutation as is, static or rebalanced; a
    layer that routes logical ids keeps refusing it, and so does a layer
    whose expert count is not the placement's slot count. With redundant
    experts the layer is built with the placement's slot count (here 128 =
    96 routed + 32 replicas) and serves it under the same rule; a layer
    without an installed placement (the draft) keeps its own.
    """
    # 128 slots over EP8, every layer's slots in reverse order.
    placement = SimpleNamespace(
        physical_to_logical_map=torch.arange(127, -1, -1).repeat(2, 1),
        num_physical_experts=128,
    )
    with (
        mock.patch.dict(
            expert_module.global_server_args_dict,
            mapping=petit_args.mapping,
            enable_eplb=enable_eplb,
            ep_num_redundant_experts=redundant,
            init_expert_location="placement.pt" if installed else "trivial",
            moe_mxfp4_fp8_activation=False,
            chunked_prefill_size=petit_args.chunked_prefill_size,
            max_num_seqs=petit_args.max_num_seqs,
            speculative_algorithm=petit_args.speculative_algorithm,
            speculative_num_draft_tokens=petit_args.speculative_num_draft_tokens,
        ),
        mock.patch.object(
            expert_module,
            "_installed_expert_placement",
            return_value=placement if installed else None,
        ),
        mock.patch.object(
            expert_module,
            "current_platform",
            return_value=SimpleNamespace(is_cdna4=True),
        ),
        mock.patch.object(
            expert_module,
            "get_all2all_backend",
            return_value=All2AllBackend.GLUON_PETIT,
        ),
        mock.patch.object(
            expert_module, "get_moe_backend", return_value=MoeBackend.GLUON_PETIT
        ),
        mock.patch.object(
            expert_module, "kernel_moe_plan", return_value={"solution": "gluon"}
        ),
        mock.patch.object(expert_module, "create_layer_weights"),
    ):
        args = dict(
            top_k=4,
            num_experts=128,
            hidden_size=2880,
            intermediate_size=3072,
            quant_config=Mxfp4Config(
                ignored_layers=[], is_checkpoint_mxfp4_serialized=True
            ),
            layer_index=0,
            tp_rank=0,
            tp_size=1,
            ep_rank=0,
            ep_size=8,
            routes_physical_experts=routes_physical_experts,
        )
        if installed and not routes_physical_experts:
            with pytest.raises(ValueError, match="this layer routes logical ids"):
                MoELayer(**args)
        else:
            assert MoELayer(**args).num_experts == 128
        if installed and routes_physical_experts:
            with pytest.raises(ValueError, match="128 slots only on a layer"):
                MoELayer(**{**args, "num_experts": 96})


def _model_config(architecture: str, hf_config: PretrainedConfig) -> SimpleNamespace:
    # A ModelConfig needs the checkpoint; get_model_architecture reads only these.
    hf_config.architectures = [architecture]
    return SimpleNamespace(
        hf_config=hf_config, quantization=None, model_profile_architecture=None
    )


# DeepseekV41TextConfig has no defaults; these are the DeepSeek-V4.1-Flash
# checkpoint's text_config values.
_DSV41_FLASH_TEXT = DeepseekV41TextConfig(
    n_routed_experts=384,
    num_experts_per_tok=6,
    hidden_size=5120,
    moe_intermediate_size=2304,
    dspark_n_routed_experts=128,
    dspark_num_experts_per_tok=3,
)
_DSV41_FLASH = _model_config(
    "DeepseekV41ForCausalLM", PretrainedConfig(text_config=_DSV41_FLASH_TEXT)
)
# The draft worker's config names the DSpark class over the same text_config.
_DSV41_FLASH_DSPARK = _model_config(
    "DeepseekV41ForCausalLMDSpark", PretrainedConfig(text_config=_DSV41_FLASH_TEXT)
)


def _chunk_args(*, ep_size: int, chunk: int | None = None, **overrides):
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    argv = ["deepseek-ai/DeepSeek-V4.1-Flash", "--all2all-backend", "gluon_petit"]
    if chunk is not None:
        argv += ["--chunked-prefill-size", str(chunk)]
    # __post_init__ resolves the checkpoint and devices; the mapping stands in
    # for the parallel layout it would build.
    with mock.patch.object(ServerArgs, "__post_init__"):
        args = ServerArgs.from_cli_args(parser.parse_args(argv))
    args.mapping = SimpleNamespace(
        moe=SimpleNamespace(ep_size=ep_size),
        attn=SimpleNamespace(dp_size=ep_size),
        has_attn_dp=True,
    )
    args.speculative_algorithm = "DSPARK"
    args.speculative_num_draft_tokens = 6
    args.max_num_seqs = 128
    args.max_prefill_tokens = 8192
    vars(args).update(overrides)
    return args


@pytest.fixture
def cdna4():
    with mock.patch.object(
        moe_utils_module,
        "current_platform",
        return_value=SimpleNamespace(is_cdna4=True),
    ):
        yield


@pytest.mark.parametrize(
    "ep_size,overrides,expected",
    [
        # DSv4.1 Flash and its DSpark draft fit more than the default chunk at
        # both EP sizes (65504 and 61664 tokens per rank for the target).
        (4, {}, 8192),
        (8, {}, 8192),
        # A server without Petit keeps the default.
        (4, {"all2all_backend": "none"}, 8192),
    ],
)
def test_petit_caps_an_unset_chunk_at_its_capacity(cdna4, ep_size, overrides, expected):
    args = _chunk_args(ep_size=ep_size, **overrides)
    resolve_chunked_prefill_size(args, _DSV41_FLASH, _DSV41_FLASH_DSPARK)
    assert args.chunked_prefill_size == expected


def test_petit_validates_the_filled_chunk(cdna4) -> None:
    # The yield must be at most half the chunk Petit fills in: 4097 is not.
    args = _chunk_args(
        ep_size=4, disaggregation_mode="prefill", prefill_chunk_yield_tokens=4097
    )
    with pytest.raises(
        ValueError, match=r"at most half of --chunked-prefill-size \(8192\)"
    ):
        resolve_chunked_prefill_size(args, _DSV41_FLASH, None)


def test_petit_leaves_the_chunk_off_cdna4() -> None:
    # Off CDNA4 the MoE layer refuses Petit; the chunk does not consult it.
    args = _chunk_args(ep_size=4)
    with mock.patch.object(
        moe_utils_module,
        "current_platform",
        return_value=SimpleNamespace(is_cdna4=False),
    ):
        resolve_chunked_prefill_size(args, _DSV41_FLASH, None)
    assert args.chunked_prefill_size == 8192


@pytest.mark.parametrize("ep_size", [4, 8])
@pytest.mark.parametrize("chunk", [4096, 32768])
def test_petit_keeps_an_explicit_chunk_that_fits(cdna4, ep_size, chunk) -> None:
    args = _chunk_args(ep_size=ep_size, chunk=chunk)
    resolve_chunked_prefill_size(args, _DSV41_FLASH, None)
    assert args.chunked_prefill_size == chunk


def test_petit_refuses_an_explicit_chunk_above_its_capacity(cdna4) -> None:
    with pytest.raises(
        ValueError,
        match="--chunked-prefill-size 61696: Gluon Petit MegaMoE fits at most "
        "61664 tokens per rank for dsv41_flash at EP8",
    ):
        resolve_chunked_prefill_size(
            _chunk_args(ep_size=8, chunk=61696), _DSV41_FLASH, None
        )


def test_petit_refuses_a_decode_batch_above_its_capacity(cdna4) -> None:
    # 44000 requests over 4 ranks x 6 verify tokens = 66000 rows per rank.
    args = _chunk_args(ep_size=4, max_num_seqs=44000)
    with pytest.raises(ValueError, match="decode batch needs 66000.*--max-num-seqs"):
        resolve_chunked_prefill_size(args, _DSV41_FLASH, None)


@pytest.mark.parametrize(
    "model_config,ep_size,profile",
    [
        # The DSpark draft swaps in its own expert count and top-k.
        (_DSV41_FLASH_DSPARK, 4, "dsv41_flash_dspark"),
        # Kimi K3's and GPT-OSS's config classes default to their checkpoints;
        # K3's routed experts run at its latent routed_expert_hidden_size.
        (
            _model_config(
                "KimiK3ForConditionalGeneration",
                PretrainedConfig(text_config=KimiLinearConfig()),
            ),
            8,
            "kimi_k3",
        ),
        (_model_config("GptOssForCausalLM", GptOssConfig()), 8, "gpt_oss_120b"),
    ],
)
def test_petit_models_report_a_petit_profile(cdna4, model_config, ep_size, profile):
    capacity = gluon_petit_model_capacity(
        _chunk_args(ep_size=ep_size), model_config, None
    )
    assert capacity is not None and capacity.profile == profile


def test_petit_capacity_skips_a_draft_without_routed_experts(cdna4) -> None:
    # An EAGLE3 Llama draft has no MoE, so the target alone sets the capacity.
    eagle = _model_config("LlamaForCausalLMEagle3", PretrainedConfig())
    args = _chunk_args(ep_size=4)
    assert gluon_petit_model_capacity(
        args, _DSV41_FLASH, eagle
    ) == gluon_petit_model_capacity(args, _DSV41_FLASH, None)


def test_petit_capacity_is_the_smallest_among_the_served_models(cdna4) -> None:
    # The DSpark shape fits more rows than the DSv4.1 Flash shape at EP8, so
    # either one in the draft's place decides the capacity.
    args = _chunk_args(ep_size=8)
    assert (
        gluon_petit_model_capacity(args, _DSV41_FLASH, _DSV41_FLASH_DSPARK).profile
        == gluon_petit_model_capacity(args, _DSV41_FLASH_DSPARK, _DSV41_FLASH).profile
        == "dsv41_flash"
    )


def test_petit_refuses_a_model_that_reports_no_routed_experts(cdna4) -> None:
    llama = _model_config("LlamaForCausalLM", PretrainedConfig())
    with pytest.raises(
        ValueError,
        match="LlamaForCausalLM does not report them; implement "
        "LlamaForCausalLM.get_routed_expert_shape",
    ):
        resolve_chunked_prefill_size(_chunk_args(ep_size=4), llama, None)


def test_petit_refuses_a_shape_it_does_not_serve(cdna4) -> None:
    # Petit serves the DSv4.1 Flash geometry at EP4 and EP8 only.
    with pytest.raises(
        ValueError,
        match=r"no profile for RoutedExpertShape\(num_experts=384, top_k=6, "
        r"hidden_size=5120, intermediate_size=2304\) at EP2",
    ):
        resolve_chunked_prefill_size(_chunk_args(ep_size=2), _DSV41_FLASH, None)
