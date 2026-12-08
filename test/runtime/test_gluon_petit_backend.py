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

from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.moe import expert as expert_module
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend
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
        gluon_petit_sub_batch_tokens=0,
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


def test_gluon_petit_rejects_decode_capacity_above_workspace_limit() -> None:
    args = _validation_args(
        moe_backend="gluon_petit",
        draft_moe_backend=None,
        all2all_backend="gluon_petit",
        speculative_algorithm=None,
        max_num_seqs=8200,
        dtype="bfloat16",
        chunked_prefill_size=1024,
    )

    with pytest.raises(ValueError, match="1024 decode tokens per rank"):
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
        ({"max_num_seqs": 8200}, "1024 decode tokens per rank"),
        (
            {
                "speculative_algorithm": "MTP",
                "speculative_num_draft_tokens": 2,
                "max_num_seqs": 4096,
            },
            None,
        ),
        (
            {
                "speculative_algorithm": "MTP",
                "speculative_num_draft_tokens": 2,
                "max_num_seqs": 4104,
            },
            "1024 decode tokens per rank",
        ),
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


@pytest.mark.parametrize("routes_physical_experts", [False, True])
def test_petit_layer_serves_a_placement_only_for_a_placement_router(
    petit_args, routes_physical_experts
) -> None:
    from tokenspeed.runtime.moe.expert_location import (
        ExpertLocationMetadata,
        set_global_expert_location_metadata,
    )

    # 128 experts over EP8, every layer's experts in reverse order.
    placement = ExpertLocationMetadata.from_physical_to_logical_map(
        torch.arange(127, -1, -1).repeat(2, 1),
        128,
        ep_size=8,
        ep_rank=0,
        ep_rank_nodes=(0,) * 8,
    )
    set_global_expert_location_metadata(placement)
    try:
        with (
            mock.patch.dict(
                expert_module.global_server_args_dict,
                mapping=petit_args.mapping,
                enable_eplb=False,
                ep_num_redundant_experts=0,
                init_expert_location="placement.pt",
                moe_mxfp4_fp8_activation=False,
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
            if routes_physical_experts:
                assert MoELayer(**args).num_experts == 128
            else:
                with pytest.raises(ValueError, match="routes logical ids"):
                    MoELayer(**args)
    finally:
        set_global_expert_location_metadata(None)


@pytest.mark.parametrize(
    "mapping_overrides,moe_overrides,options,layer_overrides,is_cdna4,error",
    [
        ({}, {}, {}, {}, True, None),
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
        ({}, {}, {"enable_eplb": True}, {}, True, "neither online EPLB"),
        ({}, {}, {"ep_num_redundant_experts": 8}, {}, True, "nor redundant experts"),
        # The layer judges the installed placement, not the flag: a draft
        # is built with the target's placement hidden.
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
            weights.assert_called_once()


def _ep4_mapping() -> SimpleNamespace:
    mapping = _mapping()
    mapping.world_size = 4
    mapping.moe.ep_size = 4
    mapping.attn.dp_size = 4
    return mapping


@pytest.mark.parametrize(
    "overrides,error,capacity",
    [
        ({}, None, 1024),
        ({"chunked_prefill_size": 512, "max_prefill_tokens": 512}, None, 1024),
        ({"chunked_prefill_size": 2048, "max_prefill_tokens": 2048}, None, 2048),
        ({"chunked_prefill_size": 2048, "max_prefill_tokens": 1024}, None, 2048),
        ({"chunked_prefill_size": 3000, "max_prefill_tokens": 3000}, None, 3008),
        ({"chunked_prefill_size": 4096, "max_prefill_tokens": 4096}, None, 4096),
        # The DSpark draft shares the target's capacity.
        (
            {
                "chunked_prefill_size": 4096,
                "max_prefill_tokens": 4096,
                "speculative_algorithm": "DSPARK",
                "draft_moe_backend": "gluon_petit",
                "speculative_num_draft_tokens": 6,
                "max_num_seqs": 64,
            },
            None,
            4096,
        ),
        ({"chunked_prefill_size": 32768, "max_prefill_tokens": 32768}, None, 32768),
        ({"chunked_prefill_size": 65504, "max_prefill_tokens": 65504}, None, 65504),
        (
            {"chunked_prefill_size": 65505, "max_prefill_tokens": 1024},
            "at most 65504 prefill tokens per rank at EP4",
            None,
        ),
        (
            {"chunked_prefill_size": 4096, "max_prefill_tokens": 65536},
            "at most 65504 prefill tokens per rank at EP4",
            None,
        ),
        ({"chunked_prefill_size": 0}, "at most 65504 prefill tokens per rank", None),
        # The decode limit stays at 1024 tokens per rank.
        ({"max_num_seqs": 4100}, "1024 decode tokens per rank", None),
    ],
)
def test_petit_ep4_prefill_capacity(petit_args, overrides, error, capacity) -> None:
    petit_args.mapping = _ep4_mapping()
    petit_args.max_num_seqs = 4096
    vars(petit_args).update(overrides)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        ServerArgs.validate_petit_moe_options(petit_args)
    if capacity is not None:
        assert ServerArgs.gluon_petit_max_tokens_per_rank(petit_args) == capacity


@pytest.mark.parametrize(
    "overrides,error,capacity",
    [
        ({}, None, 1024),
        # EP8 raises Petit's capacity up to 61664 rows (where the DSv4.1 Flash
        # target's local area reaches 2**32 bytes).
        ({"chunked_prefill_size": 1025}, None, None),
        ({"max_prefill_tokens": 1025}, None, None),
        ({"chunked_prefill_size": 2048, "max_prefill_tokens": 2048}, None, 2048),
        ({"chunked_prefill_size": 2560, "max_prefill_tokens": 2560}, None, 2560),
        # The DSpark draft shares the target's capacity.
        (
            {
                "chunked_prefill_size": 2560,
                "max_prefill_tokens": 2560,
                "speculative_algorithm": "DSPARK",
                "draft_moe_backend": "gluon_petit",
                "speculative_num_draft_tokens": 6,
                "max_num_seqs": 64,
            },
            None,
            2560,
        ),
        ({"chunked_prefill_size": 32768, "max_prefill_tokens": 32768}, None, 32768),
        ({"chunked_prefill_size": 61664, "max_prefill_tokens": 61664}, None, 61664),
        ({"chunked_prefill_size": 0}, "61664 prefill tokens per rank at EP8", None),
        ({"chunked_prefill_size": 61665}, "61664 prefill tokens per rank at EP8", None),
        ({"max_prefill_tokens": 61665}, "61664 prefill tokens per rank at EP8", None),
        (
            {"chunked_prefill_size": 65504, "max_prefill_tokens": 65504},
            "would not fit Petit's workspace layout",
            None,
        ),
    ],
)
def test_petit_ep8_prefill_capacity(petit_args, overrides, error, capacity) -> None:
    assert petit_args.mapping.moe.ep_size == 8
    vars(petit_args).update(overrides)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        ServerArgs.validate_petit_moe_options(petit_args)
    if capacity is not None:
        assert ServerArgs.gluon_petit_max_tokens_per_rank(petit_args) == capacity


def _dep8_dspark(petit_args: SimpleNamespace, **overrides) -> SimpleNamespace:
    """A DEP8 Petit server: 1344 requests over DP8 (168 a rank)
    at 6 DSpark verify rows, so decode sends 1008 rows a rank."""
    vars(petit_args).update(
        speculative_algorithm="DSPARK",
        draft_moe_backend="gluon_petit",
        speculative_num_draft_tokens=6,
        max_num_seqs=1344,
        disable_prefill_graph=True,
    )
    vars(petit_args).update(overrides)
    return petit_args


@pytest.mark.parametrize(
    "chunk,capacity",
    [
        # The 2560-token step's capacity is unchanged.
        (2560, 2560),
        # vLLM's 32,768-token step at DEP8: one Petit call a layer, no
        # sub-batches, for the target and its DSpark draft alike.
        (32768, 32768),
    ],
)
def test_petit_dep8_dspark_serves_the_chunk_in_one_call(
    petit_args, chunk, capacity
) -> None:
    args = _dep8_dspark(
        petit_args,
        chunked_prefill_size=chunk,
        max_prefill_tokens=chunk,
        gluon_petit_sub_batch_tokens=0,
    )
    ServerArgs.validate_petit_moe_options(args)
    assert ServerArgs.gluon_petit_max_tokens_per_rank(args) == capacity


@pytest.mark.parametrize(
    "overrides,error,capacity",
    [
        # Sub-batches admit chunks above the 61664-row capacity; Petit is
        # sized for the sub-batch, not the chunk.
        ({"chunked_prefill_size": 4096, "max_prefill_tokens": 4096}, None, 2560),
        ({"chunked_prefill_size": 8192, "max_prefill_tokens": 8192}, None, 2560),
        ({"chunked_prefill_size": 16384, "max_prefill_tokens": 16384}, None, 2560),
        ({"chunked_prefill_size": 65536, "max_prefill_tokens": 65536}, None, 2560),
        ({"chunked_prefill_size": 2560, "max_prefill_tokens": 2560}, None, 2560),
        (
            {"gluon_petit_sub_batch_tokens": 61664, "chunked_prefill_size": 65536},
            None,
            61664,
        ),
        # A sub-batch of one decode step keeps the default 1024-row heap.
        (
            {"gluon_petit_sub_batch_tokens": 1008, "chunked_prefill_size": 8192},
            None,
            1024,
        ),
        (
            {"gluon_petit_sub_batch_tokens": 61665, "chunked_prefill_size": 65536},
            "between 1 and 61664",
            None,
        ),
        (
            {"gluon_petit_sub_batch_tokens": -1, "chunked_prefill_size": 8192},
            "between 1 and 61664",
            None,
        ),
        # Decode must stay one call (its captured graphs unchanged).
        (
            {"gluon_petit_sub_batch_tokens": 1000, "chunked_prefill_size": 8192},
            "below the 1008 decode tokens per rank",
            None,
        ),
        (
            {"disable_prefill_graph": False, "chunked_prefill_size": 8192},
            "requires --disable-prefill-graph",
            None,
        ),
        ({"chunked_prefill_size": 0}, "positive --chunked-prefill-size", None),
        # Off, the chunk is bounded by the capacity as before.
        (
            {
                "gluon_petit_sub_batch_tokens": 0,
                "chunked_prefill_size": 65536,
                "max_prefill_tokens": 65536,
            },
            "61664 prefill tokens per rank at EP8",
            None,
        ),
    ],
)
def test_petit_ep8_sub_batches_admit_chunks_above_capacity(
    petit_args, overrides, error, capacity
) -> None:
    args = _dep8_dspark(petit_args, gluon_petit_sub_batch_tokens=2560)
    vars(args).update(overrides)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        ServerArgs.validate_petit_moe_options(args)
    if capacity is not None:
        assert ServerArgs.gluon_petit_max_tokens_per_rank(args) == capacity


def test_petit_sub_batches_need_petit(petit_args) -> None:
    vars(petit_args).update(
        moe_backend="triton",
        all2all_backend="none",
        gluon_petit_sub_batch_tokens=2560,
    )
    with pytest.raises(ValueError, match="needs --moe-backend gluon_petit"):
        ServerArgs.validate_petit_moe_options(petit_args)


def test_petit_sub_batch_cli_flag() -> None:
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert parser.parse_args([]).gluon_petit_sub_batch_tokens == 0
    args = parser.parse_args(["--gluon-petit-sub-batch-tokens", "2560"])
    assert args.gluon_petit_sub_batch_tokens == 2560


@pytest.mark.parametrize("agreed", (True, False))
def test_petit_sub_batches_need_a_caller_with_agreed_counts(petit_args, agreed) -> None:
    """MoELayer hands the sub-batch to Petit's plan only for callers whose
    max_num_tokens_per_gpu every rank shares (DeepSeek V4.1); any other
    Petit layer refuses the switch instead of letting ranks disagree."""
    with (
        mock.patch.dict(
            expert_module.global_server_args_dict,
            mapping=petit_args.mapping,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
            moe_mxfp4_fp8_activation=False,
            gluon_petit_max_tokens_per_rank=2560,
            gluon_petit_sub_batch_tokens=2560,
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
            layer_index=3,
            tp_rank=0,
            tp_size=1,
            ep_rank=0,
            ep_size=8,
            agreed_max_num_tokens_per_gpu=agreed,
        )
        if agreed:
            plan = MoELayer(**args).plan
            assert plan["gluon_petit_sub_batch_tokens"] == 2560
            assert plan["gluon_petit_max_tokens_per_rank"] == 2560
        else:
            with pytest.raises(ValueError, match="layer 3 does not pass one"):
                MoELayer(**args)


def test_petit_capacity_is_none_without_petit(petit_args) -> None:
    petit_args.all2all_backend = "none"
    assert ServerArgs.gluon_petit_max_tokens_per_rank(petit_args) is None
    petit_args.all2all_backend = "gluon_petit"
    assert ServerArgs.gluon_petit_max_tokens_per_rank(petit_args) == 1024
