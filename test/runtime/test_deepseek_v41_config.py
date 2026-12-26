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

"""Config/cache setup checks with small CPU arenas; no weights or downloads.

Set DEEPSEEK_V41_REFERENCE_DIR to a local Flash snapshot to repeat the portable
fixture checks against its actual config.json. No snapshot path is assumed.
"""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from transformers import AutoConfig, PretrainedConfig

from tokenspeed.runtime.configs import DeepseekV41Config, DeepseekV41TextConfig
from tokenspeed.runtime.configs.model_config import (
    AttentionArch,
    ModelConfig,
    configure_deepseek_v41_attention,
)
from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
    DeepseekV41AttentionBackend,
)
from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import (
    DeepseekV41Config as DeepseekV41AttnConfig,
)
from tokenspeed.runtime.layers.attention.kv_cache.deepseek_v41 import (
    DeepseekV41CachePool,
)
from tokenspeed.runtime.layers.attention.kv_cache.factory import (
    create_cache_arena,
    create_cache_pool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.deepseek_v41 import (
    DeepseekV41Recipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import pack
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
    cache_recipe,
    prepare_cache_setup,
)
from tokenspeed.runtime.layers.attention.registry import (
    _create_attn_backend,
    _create_attn_config,
    _resolve_attn_side,
    _resolve_cache_family,
)
from tokenspeed.runtime.utils.hf_transformers_utils import _CONFIG_REGISTRY, get_config
from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=30,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*", "h100-*"],
    disabled_on_runners_reason="verified on Blackwell runners only",
)


@pytest.fixture
def raw_config():
    return {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": 129264,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "max_position_embeddings": 1048576,
            "rope_theta": 10000,
            "compress_rope_theta": 160000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 65536,
            },
            "sliding_window": 128,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "engram_layer_ids": [1, 14],
            "engram_max_ngram_size": 4,
            "num_nextn_predict_layers": 3,
        },
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "patch_size": 14,
            "downsample_ratio": 2,
            "rope_theta": 10000,
        },
    }


@pytest.fixture(params=("fixture", "reference"))
def config_dir(request, tmp_path, raw_config):
    if request.param == "reference":
        reference_dir = os.environ.get("DEEPSEEK_V41_REFERENCE_DIR")
        if not reference_dir:
            pytest.skip("set DEEPSEEK_V41_REFERENCE_DIR to a local Flash snapshot")
        path = Path(reference_dir)
        assert (path / "config.json").is_file(), "reference directory needs config.json"
        return path
    (tmp_path / "config.json").write_text(json.dumps(raw_config), encoding="utf-8")
    return tmp_path


def _load_config(path):
    return get_config(
        str(path),
        trust_remote_code=False,
        revision=None,
        model_override_args=None,
        is_draft_worker=False,
        speculative_algorithm=None,
        local_files_only=True,
    )


@pytest.fixture
def runtime_config(config_dir):
    args = ServerArgs(
        model=str(config_dir),
        device="cpu",
        dtype="bfloat16",
        trust_remote_code=False,
        revision=None,
        max_model_len=512,
        attention_backend=None,
        load_format="auto",
        speculative_algorithm=None,
        world_size=1,
        attn_tp_size=None,
        data_parallel_size=None,
        pipeline_parallel_size=1,
        max_num_seqs=2,
        chunked_prefill_size=384,
        max_total_tokens=512,
        kv_cache_quant_method="none",
        disaggregation_mode="null",
        enforce_eager=True,
        disable_prefill_graph=True,
        seed=0,
    )
    args.mapping.rank = 0
    model = ModelConfig(
        model_path=args.model,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
        context_length=args.max_model_len,
        model_override_args="{}",
        dtype=args.dtype,
        quantization=args.quantization,
        override_config_file=None,
        is_draft_worker=False,
        server_args=args,
    )
    return args, model


def test_registry_and_wrapper_roundtrip(config_dir, tmp_path):
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM
    from tokenspeed.runtime.models.registry import ModelRegistry

    assert _CONFIG_REGISTRY["deepseek_v41"] is DeepseekV41Config
    assert _CONFIG_REGISTRY["deepseek_v41_text"] is DeepseekV41TextConfig
    config = _load_config(config_dir)
    auto_config = AutoConfig.from_pretrained(
        str(config_dir), trust_remote_code=False, local_files_only=True
    )
    roundtrip = tmp_path / "roundtrip"
    config.save_pretrained(str(roundtrip), push_to_hub=False)
    restored = _load_config(roundtrip)
    raw = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
    model_cls, architecture = ModelRegistry.resolve_model_cls(raw["architectures"])
    assert model_cls is DeepseekV41ForCausalLM
    assert architecture == "DeepseekV41ForCausalLM"

    for loaded in (config, auto_config, restored):
        assert loaded.architectures == raw["architectures"]
        assert isinstance(loaded, DeepseekV41Config)
        assert isinstance(loaded.text_config, DeepseekV41TextConfig)
        assert loaded.hidden_size == loaded.text_config.hidden_size
        assert loaded.vocab_size == loaded.text_config.vocab_size
        assert not hasattr(loaded, "num_hidden_layers")
        assert loaded.model_type == "deepseek_v41"
        assert loaded.text_config.model_type == "deepseek_v41_text"
        for key, value in raw["vision_config"].items():
            assert getattr(loaded.vision_config, key) == value
        assert loaded.image_token_id == 129264
        assert loaded.quantization_config == raw["quantization_config"]
        assert loaded.text_config.expert_dtype == "fp4"
        assert str(loaded.dtype).removeprefix("torch.") == "bfloat16"
        assert str(loaded.text_config.dtype).removeprefix("torch.") == "bfloat16"
        for key, expected in (
            ("hidden_size", 5120),
            ("num_hidden_layers", 40),
            ("num_attention_heads", 64),
            ("num_key_value_heads", 1),
            ("head_dim", 512),
            ("qk_rope_head_dim", 64),
            ("q_lora_rank", 1280),
            ("o_lora_rank", 1024),
            ("o_groups", 8),
            ("index_head_dim", 128),
            ("max_position_embeddings", 1048576),
        ):
            assert getattr(loaded.text_config, key) == expected
        for key, expected in (
            ("bos_token_id", 0),
            ("eos_token_id", 1),
            ("pad_token_id", 2),
        ):
            assert getattr(loaded, key) == getattr(loaded.text_config, key) == expected
        text = loaded.text_config
        assert text.compress_ratios == [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
        assert text.num_nextn_predict_layers == 3
        assert text.kv_source_layers is text.kv_source_layer_ids
        assert text.kv_source_layers == [2, 8, 14, 20]
        assert text.index_source_layers is text.index_source_layer_ids
        assert text.index_source_layers == [2, 8, 14, 20, 24, 28, 32, 36]
        assert text.candidate_source_layer == text.candidate_source_layer_id == 20
        assert text.ngram_context_len == 3
        assert (text.num_hash_layers, text.n_group, text.topk_group) == (0, 1, 1)
        assert text.rope_scaling["factor"] == 16
        assert text.rope_scaling["original_max_position_embeddings"] == 65536
    assert restored.text_config.quantization_config == raw["quantization_config"]
    overridden = AutoConfig.from_pretrained(
        str(roundtrip),
        local_files_only=True,
        text_config={"hidden_size": 1024},
        vision_config={"patch_size": 16},
    )
    assert overridden.text_config.hidden_size == overridden.hidden_size == 1024
    assert overridden.vision_config.patch_size == 16


@pytest.mark.parametrize(
    "architectures",
    [None, ["DeepseekV41ForCausalLM"], ["DeepseekV41ForCausalLMDSpark"]],
)
def test_top_level_config_preserves_checkpoint_architecture(raw_config, architectures):
    raw_config["architectures"] = architectures
    raw_config["vision_config"] = None
    config = DeepseekV41Config(**raw_config)
    assert config.architectures == architectures


def test_vision_config_uses_checkpoint_overrides_and_defaults(raw_config):
    del raw_config["vision_config"]["patch_size"]
    config = DeepseekV41Config(**raw_config)
    assert config.vision_config.patch_size == 14
    assert config.vision_config.num_hidden_layers == 2


def test_text_config_sets_dimensions_before_hf_rope_setup(raw_config, monkeypatch):
    text = raw_config["text_config"]
    original = PretrainedConfig.convert_rope_params_to_dict
    calls = []

    def check_rope_inputs(config, **kwargs):
        for name in (
            "max_position_embeddings",
            "rope_theta",
            "head_dim",
            "hidden_size",
            "num_attention_heads",
            "rope_scaling",
        ):
            assert getattr(config, name) == text[name]
        calls.append(config)
        return original(config, **kwargs)

    monkeypatch.setattr(
        PretrainedConfig, "convert_rope_params_to_dict", check_rope_inputs
    )
    config = DeepseekV41TextConfig(**text)
    assert calls == [config]
    assert config.max_position_embeddings == 1048576


@pytest.mark.parametrize("engram_layers, expected", [([1, 14], 3), ([], 0)])
def test_text_only_roundtrip_and_engram_alias(
    raw_config, tmp_path, engram_layers, expected
):
    text = raw_config["text_config"]
    text["engram_layer_ids"] = engram_layers
    config = DeepseekV41TextConfig(**text)
    config.save_pretrained(str(tmp_path), push_to_hub=False)
    restored = _load_config(tmp_path)
    assert isinstance(restored, DeepseekV41TextConfig)
    assert restored.ngram_context_len == expected
    assert restored.engram_layer_ids == engram_layers
    assert restored.kv_source_layers == text["kv_source_layer_ids"]
    assert restored.num_hidden_layers == 40


def test_multimodal_checkpoint_keeps_the_default_utilization(runtime_config):
    args, model = runtime_config
    assert model.is_multimodal_active
    assert args.gpu_memory_utilization == 0.95


def test_model_config_uses_nested_mla_dims_without_yarn_scale(runtime_config):
    args, model = runtime_config
    assert isinstance(model.hf_config, DeepseekV41Config)
    assert model.hf_text_config is model.hf_config.text_config
    assert model.is_multimodal and model.is_multimodal_active
    assert model.attention_arch is AttentionArch.MLA
    assert args.attention_backend == "deepseek_v41"
    assert model.num_hidden_layers == model.num_attention_layers == 40
    assert len(model.hf_text_config.compress_ratios) == 43
    assert model.hidden_size == 5120
    assert model.num_attention_heads == 64
    assert model.num_key_value_heads == 1
    assert model.head_dim == model.kv_lora_rank == model.v_head_dim == 512
    assert model.qk_rope_head_dim == 64
    assert model.qk_nope_head_dim == 448
    assert model.index_head_dim == 128
    assert model.hf_text_config.rope_scaling["factor"] == 16
    assert model.scaling == pytest.approx(512**-0.5)
    # V4 would multiply the attention scale for this flag; V4.1 must not.
    model.hf_text_config.rope_scaling["mscale_all_dim"] = True
    configure_deepseek_v41_attention(model, ServerArgs(model="x"))
    assert model.scaling == pytest.approx(512**-0.5)
    assert model.quantization == "fp8"
    assert model.hf_text_config.quantization_config == {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }


@pytest.mark.parametrize("overlap_depth", [0, 1])
def test_config_selects_flash_recipe_and_checks_geometry(runtime_config, overlap_depth):
    args, model = runtime_config
    attn = _create_attn_config(args, model, is_draft=False)
    spec = attn.component(DeepseekV41AttnConfig)
    assert attn.device == "cpu"
    assert attn.kernel_page_size == 64
    assert spec.compress_ratios == (0, 0) + (2,) * 18 + (1,) * 20
    assert spec.kv_owners == (-1, -1) + (2,) * 6 + (8,) * 6 + (14,) * 6 + (20,) * 20
    assert spec.index_sources[20:] == tuple(
        source for source in (20, 24, 28, 32, 36) for _ in range(4)
    )
    assert (spec.index_topk, spec.candidate_topk, spec.candidate_block_size) == (
        512,
        2048,
        8,
    )
    profile = _resolve_attn_side(model, requested_backend=args.attention_backend)
    family = _resolve_cache_family(profile, attn)
    assert family == "deepseek_v41"
    recipe = cache_recipe(
        family,
        server_args=args,
        model_config=model,
        attn_config=attn,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=256 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=overlap_depth,
    )
    assert isinstance(recipe, DeepseekV41Recipe)
    assert recipe.prefix_granularity == 256
    groups = recipe.groups()
    layout = pack(
        groups,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=recipe.packing(groups),
        alignment=recipe.alignment,
        max_padding_fraction=recipe.max_padding_fraction,
    )
    recipe.check_layout(layout)
    # Row width decides the packing, so the plane follows the format this
    # target chose; test_deepseek_v41_cache pins what each format produces.
    rows = spec.row_layout()
    assert layout.lcm_block_bytes == rows.lcm_block_bytes
    assert layout.plane_bytes == (("flatkv", rows.lcm_block_bytes),)
    assert dict(layout.group_packing) == dict(rows.group_packing)
    assert [group.block_granularity for group, _ in groups] == [64, 128, 64, 2]
    assert [len(fields) for _, fields in groups] == [40, 6, 2, 3]
    assert [group.sliding_window_tokens for group, _ in groups] == [
        128,
        None,
        None,
        2,
    ]
    assert all(group.attn_kind != "state" for group, _ in groups)
    assert all(field.page_stride_bytes % 256 == 0 for field in layout.fields)
    with pytest.raises(ValueError, match="-byte plane"):
        recipe.check_layout(replace(layout, lcm_block_bytes=rows.lcm_block_bytes + 256))


@pytest.mark.parametrize("overlap_depth", [0, 1])
def test_real_server_args_prepare_cache_pool_and_backend(runtime_config, overlap_depth):
    args, model = runtime_config
    assert isinstance(args, ServerArgs)
    assert args.pipeline_parallel_size == model.mapping.pp_size == 1
    attn = _create_attn_config(args, model, is_draft=False)
    profile = _resolve_attn_side(model, requested_backend=args.attention_backend)
    setup = prepare_cache_setup(
        family=_resolve_cache_family(profile, attn),
        server_args=args,
        model_config=model,
        attn_config=attn,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=256 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=overlap_depth,
    )
    assert setup.spec.family == "deepseek_v41"
    assert setup.num_target_layers == 40
    assert setup.num_draft_layers == 0
    assert setup.spec.token_capacity == args.max_total_tokens
    plan = setup.spec.memory_plan
    assert 0 < plan.arena_bytes < 64 << 20
    assert plan.arena_bytes + setup.fixed_workspace_bytes <= setup.cache_budget_bytes
    arena = create_cache_arena(
        setup.spec, device=attn.device, enable_memory_saver=False
    )
    pool = create_cache_pool(
        setup.spec,
        attn,
        arena,
        num_layers=model.num_attention_layers,
        rank=0,
        field_layer_offset=0,
    )
    backend = _create_attn_backend(model.attention_arch, attn)
    assert isinstance(pool, DeepseekV41CachePool)
    assert isinstance(backend, DeepseekV41AttentionBackend)
    backend.set_cache_pool(pool)
    backend.init_cuda_graph_state(
        attn.max_bs, max_tokens_per_req=1, overlap_schedule_depth=overlap_depth
    )
    assert backend.cache_pool is pool
    assert pool.arena is arena
    assert arena.buffer.device.type == "cpu"
    assert arena.buffer.numel() == plan.arena_bytes
    assert arena.runtime_contract.token_capacity == args.max_total_tokens
    assert arena.runtime_contract.group_specs == setup.spec.cache_group_specs
    rows = attn.component(DeepseekV41AttnConfig).row_layout()
    for view, shape in (
        (pool.swa(39), (64, rows.swa_row_bytes)),
        (pool.global_kv(2), (64, rows.global_row_bytes)),
        (pool.index_k(20), (64, rows.index_row_bytes)),
        (pool.compressor_tail(14), (2, 2, 512)),
    ):
        assert tuple(view.shape[1:]) == shape
        assert (
            view.untyped_storage().data_ptr()
            == arena.buffer.untyped_storage().data_ptr()
        )
    assert backend.cuda_graph_support.decode_graph
    # The prefill graph captures the encoder and decoder stages around the
    # eager narrowing (NarrowingPrefillModel), so the backend allows it.
    assert backend.cuda_graph_support.prefill_graph


def _index_platform(vendor="amd", major=9, minor=5):
    from types import SimpleNamespace

    return SimpleNamespace(
        vendor=vendor,
        arch_version=SimpleNamespace(major=major, minor=minor),
        is_cdna4=(vendor, major, minor) == ("amd", 9, 5),
    )


def test_index_route_defaults_name_the_server(monkeypatch):
    """The server's part of the gfx950 indexer's region keys: its platform,
    the model, its KV-parallel layout and the tokens its decode tables hold
    (8,192 ratio-2 and 16,384 ratio-1 pages: 1,048,576 tokens at the served
    --max-model-len 1,048,558 with DSpark's 18-token pad). The ranges are the
    region tables' (indexer_route), not the server's: no batch decides here."""
    from types import SimpleNamespace

    from tokenspeed_kernel.regions import RegionKey

    from tokenspeed.runtime.layers.attention.configs import deepseek_v41 as config
    from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
        V41_GLOBAL_R1_GROUP_ID,
        V41_GLOBAL_R2_GROUP_ID,
        v41_table_widths,
    )

    args = SimpleNamespace(mapping=SimpleNamespace(attn=SimpleNamespace(kvp_size=1)))
    monkeypatch.setattr(config, "current_platform", _index_platform)
    served = 1_048_558 + 18
    widths = v41_table_widths(served, 0)
    assert (widths[V41_GLOBAL_R2_GROUP_ID], widths[V41_GLOBAL_R1_GROUP_ID]) == (
        8192,
        16384,
    )
    # the tables' tokens: the context rounded up to whole pages of each group
    for context, tokens in (
        (served, 1_048_576),
        (1_048_513, 1_048_576),
        (1_048_512, 1_048_512),
        (1_048_577, 1_048_640),
        (65_536 + 18, 65_600),
    ):
        for max_bs in (1, 160, 1280):
            assert config.v41_index_route_defaults(args, context, max_bs) == RegionKey(
                platform="gfx950", model="deepseek_v41", layout="kvp1", context=tokens
            )
    args.mapping.attn.kvp_size = 2
    assert config.v41_index_route_defaults(args, served, 160).layout == "kvp2"
    monkeypatch.setattr(
        config, "current_platform", lambda: _index_platform("nvidia", 9, 0)
    )
    assert config.v41_index_route_defaults(args, served, 160).platform == "sm90"
    # a config built without generate() keys nothing: main's path
    fields = DeepseekV41AttnConfig.__dataclass_fields__
    assert fields["index_route_defaults"].default is None


def _flash_index_spec(**overrides):
    """The V4.1 Flash checkpoint's index geometry, as
    test_config_selects_flash_recipe_and_checks_geometry asserts it: ratio-2
    owners 2, 8 and 14 (six layers each, one index call an owner) and the
    ratio-1 owner 20 (layers 20-39: the candidate source 20 and the Reindex
    consumers 24, 28, 32 and 36, each shared by four layers)."""
    from types import SimpleNamespace

    kv_owners = (-1, -1) + (2,) * 6 + (8,) * 6 + (14,) * 6 + (20,) * 20
    index_sources = (
        (-1, -1)
        + (2,) * 6
        + (8,) * 6
        + (14,) * 6
        + tuple(source for source in (20, 24, 28, 32, 36) for _ in range(4))
    )
    fields = dict(
        index_route_defaults=None,
        kv_owners=kv_owners,
        index_sources=index_sources,
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
        candidate_source=20,
        num_attention_heads=64,
        attn_tp_size=1,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_backend_index_calls_are_the_servers(monkeypatch):
    """The backend makes its index_topk calls inside its server's scope: the
    spec's key with this rank's attention heads and the compression ratio of
    each layer kind that makes index calls (the ratio-2 dense layers, the
    ratio-1 candidate source and its consumers)."""
    from types import SimpleNamespace

    ir = pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_route"
    )
    from tokenspeed.runtime.layers.attention.configs import deepseek_v41 as config

    monkeypatch.setattr(config, "current_platform", _index_platform)
    args = SimpleNamespace(mapping=SimpleNamespace(attn=SimpleNamespace(kvp_size=1)))
    served = config.v41_index_route_defaults(args, 1_048_558 + 18, 160)
    backend = object.__new__(DeepseekV41AttentionBackend)
    backend.spec = _flash_index_spec(index_route_defaults=served)
    key, ratios = backend._index_scope()
    assert key == replace(served, heads=64)
    assert (key.platform, key.model, key.layout, key.rows, key.context) == (
        "gfx950",
        "deepseek_v41",
        "kvp1",
        0,
        1_048_576,
    )
    assert ratios == ((ir.CONSUMER, 1), (ir.DENSE, 2), (ir.SOURCE, 1))
    assert backend._index_scope() is backend._index_scope()
    assert ir.current_scope() is None
    with backend._index_routes():
        assert ir.current_scope() == ir.IndexScope(key, ratios)
    assert ir.current_scope() is None
    # attention TP 2: 32 heads a rank, outside the tables' 64
    backend = object.__new__(DeepseekV41AttentionBackend)
    backend.spec = _flash_index_spec(index_route_defaults=served, attn_tp_size=2)
    assert backend._index_scope()[0].heads == 32
    # a kind whose layers differ in ratio gets none
    backend = object.__new__(DeepseekV41AttentionBackend)
    backend.spec = _flash_index_spec(
        index_route_defaults=served,
        compress_ratios=(0, 0) + (2,) * 6 + (4,) * 12 + (1,) * 20,
    )
    assert backend._index_scope()[1] == ((ir.CONSUMER, 1), (ir.SOURCE, 1))
    # a spec built without generate(): no scope, main's path
    backend = object.__new__(DeepseekV41AttentionBackend)
    backend.spec = _flash_index_spec(index_route_defaults=None)
    assert backend._index_scope() == (None, ())
    with backend._index_routes():
        assert ir.current_scope() is None


def _served_dep8_server_args(**overrides):
    """The traced starts' server arguments as far as the V4.1 attention
    config reads them: attention DP 8 (attention and dense TP 1) with MoE EP
    8, 1,280 requests (160 a rank), DSpark with five drafts (six verify rows,
    an 18-token context pad), 32,768-token chunks."""
    from tokenspeed.runtime.utils.server_args import ServerArgs

    kwargs = dict(
        model="x",
        device="cpu",
        attn_tp_size=1,
        data_parallel_size=8,
        dense_tp_size=1,
        moe_tp_size=1,
        ep_size=8,
        max_num_seqs=1280,
        chunked_prefill_size=32768,
        max_prefill_tokens=32768,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        speculative_num_steps=5,
        disaggregation_mode="null",
        pipeline_parallel_size=1,
        kv_cache_quant_method="none",
        deepseek_v41_attention_query_swa_min_tokens=4096,
        deepseek_v41_attention_query_min_tokens=1024,
        deepseek_v41_attention_query_parallel_size=1,
        deepseek_v41_indexer_query_parallel_size=1,
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


def test_served_dep8_server_takes_the_prefill_port(monkeypatch):
    """A gfx950 DEP8 server (attention TP 1 at 64 heads, KV parallelism 1)
    with nothing set runs the prefill indexer's port inside the rows its
    table holds only (dense windows of 1,024-8,192 rows after up to 238,080
    cached tokens, source windows of 4,096-8,192 rows after up to 238,080 and
    of 1,024-4,095 after 8,192-238,080, 8,192-row windows of both after up
    to 800,000; r2-scr's N4b rows: 1,024-8,191-row windows of both after
    238,081-800,000, dense 128-1,023 rows after 262,144-800,000 and 512-1,023
    after 65,536-262,143, source 128-1,023 after 65,536-800,000);
    TOKENSPEED_DSV41_PREFILL_INDEX=0 routes nothing, =1 every dense and
    source window the port's corners accept."""
    from dataclasses import replace

    ir = pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_route"
    )
    from tokenspeed.runtime.layers.attention.configs import deepseek_v41 as config

    monkeypatch.setattr(config, "current_platform", _index_platform)
    args = _served_dep8_server_args()
    assert args.mapping.attn.kvp_size == 1
    key = config.v41_index_route_defaults(args, 1_048_558 + 18, 160)
    key = replace(key, heads=64)
    ratios = ((ir.DENSE, 2), (ir.SOURCE, 1), (ir.CONSUMER, 1))

    def keys(kind, rows, prefix):
        ratio = dict(ratios)[kind]
        return -(-((prefix + rows) // ratio) // 64) * 64

    inside = [(8192, p) for p in (0, 24832, 67328, 133376, 238080, 597760, 800000)]
    inside += [(4096, 0), (1024, 8192), (2048, 238080), (4096, 133376)]
    inside += [(4096, 238208), (1023, 400000), (512, 800000)]
    outside = [(8192, 800128), (4096, 800128), (1023, 16384), (512, 0)]
    outside += [(64, 0)]
    # source windows of 1,024 / 2,048 rows after 0 cached: unresolved, main's
    by_kind = {ir.DENSE: ([(1024, 0), (2048, 0)], []), ir.SOURCE: ([], [(1024, 0)])}
    for forced in (None, False, True):
        monkeypatch.setattr(ir, "PREFILL_FORCED", forced)
        with ir.server_scope(key, ratios):
            for kind in (ir.DENSE, ir.SOURCE):
                for rows, prefix in inside + by_kind[kind][0]:
                    assert ir.prefill_port(kind, rows, keys(kind, rows, prefix)) == (
                        forced is not False
                    )
                for rows, prefix in outside + by_kind[kind][1]:
                    assert ir.prefill_port(kind, rows, keys(kind, rows, prefix)) == (
                        forced is True
                    ), (kind, rows, prefix)
            # consumers: main's path whatever the switch (the port's corners
            # never take them)
            for rows, prefix in inside:
                assert not ir.prefill_two_level(
                    ir.CONSUMER, rows, keys(ir.CONSUMER, rows, prefix)
                )


def test_served_dep8_server_takes_the_decode_port(monkeypatch):
    """A gfx950 DEP8 server at the served --max-model-len (1,048,576-token
    decode tables) with nothing set runs the decode indexer's port for the
    graphs of 276-762 rows (46-127 requests) only; at a 65,536-token context,
    or with TOKENSPEED_DSV41_DECODE_INDEX=0, for none; =1 for every call."""
    from dataclasses import replace

    ir = pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_route"
    )
    from tokenspeed.runtime.layers.attention.configs import deepseek_v41 as config

    monkeypatch.setattr(config, "current_platform", _index_platform)
    args = _served_dep8_server_args()
    max_bs = args.max_num_seqs // args.mapping.attn.dp_size
    assert max_bs == 160
    ratios = ((ir.DENSE, 2), (ir.SOURCE, 1), (ir.CONSUMER, 1))
    # the served tables with the overlap horizon's extra page
    pages = {ir.DENSE: 8193, ir.SOURCE: 16385, ir.CONSUMER: 16385}
    for context, region in ((1_048_558 + args.spec_context_pad, True), (65_554, False)):
        key = replace(config.v41_index_route_defaults(args, context, max_bs), heads=64)
        for forced in (None, False, True):
            monkeypatch.setattr(ir, "DECODE_FORCED", forced)
            with ir.server_scope(key, ratios):
                for kind, width in pages.items():
                    for requests in (
                        1,
                        24,
                        32,
                        45,
                        46,
                        71,
                        82,
                        95,
                        96,
                        100,
                        110,
                        127,
                        128,
                        160,
                    ):
                        rows = requests * 6
                        want = forced is True or (
                            forced is None and region and 276 <= rows <= 762
                        )
                        assert ir.decode_port(kind, rows, width * 64) == want


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def _platform(is_cdna4):
    """A gfx950 (CDNA4) or Hopper platform as v41_e4m3_cache_format reads it
    (the CDNA4 flag and platform_tag's vendor and architecture)."""
    from types import SimpleNamespace

    from tokenspeed_kernel.platform import ArchVersion

    return SimpleNamespace(
        is_cdna4=is_cdna4,
        vendor="amd" if is_cdna4 else "nvidia",
        arch_version=ArchVersion(9, 5) if is_cdna4 else ArchVersion(9, 0),
    )


def test_kv_e4m3_switch_selects_the_e4m3_rows(monkeypatch):
    """FP8 attention's forcing switch TOKENSPEED_DSV41_KV_E4M3 (the region
    table FP8_ATTENTION_REGIONS): unset, gfx950 at KV parallelism 1 and 64
    heads a rank stores E4M3 rows at unit scale (512 bytes, both KV caches;
    the index rows keep their format), elsewhere the platform's default;
    "0" keeps the default everywhere; "1" forces the E4M3 rows wherever a
    reader exists and refuses KV parallelism and other targets."""
    from types import SimpleNamespace

    from tokenspeed.runtime.layers.attention.configs import deepseek_v41 as config
    from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
        V41_CACHE_FORMATS,
    )

    assert config.V41_KV_E4M3_ENV == "TOKENSPEED_DSV41_KV_E4M3"
    args = SimpleNamespace(mapping=SimpleNamespace(attn=SimpleNamespace(kvp_size=1)))
    monkeypatch.setattr(config, "current_platform", lambda: _platform(True))
    monkeypatch.delenv(config.V41_KV_E4M3_ENV, raising=False)
    assert config.v41_e4m3_cache_format(args, 64) == "v41_e4m3"
    assert config.v41_e4m3_cache_format(args, 32) is None
    monkeypatch.setenv(config.V41_KV_E4M3_ENV, "0")
    assert config.v41_e4m3_cache_format(args, 64) is None
    monkeypatch.setenv(config.V41_KV_E4M3_ENV, "1")
    assert config.v41_e4m3_cache_format(args, 64) == "v41_e4m3"
    # Forced on, fewer heads read the rows through the portable gather.
    assert config.v41_e4m3_cache_format(args, 32) == "v41_e4m3"
    rows = V41_CACHE_FORMATS["v41_e4m3"]
    assert (rows.swa_kernel_format, rows.global_kernel_format) == (
        "swa_e4m3",
        "global_e4m3",
    )
    assert (rows.swa_row_bytes, rows.global_row_bytes, rows.index_row_bytes) == (
        512,
        512,
        V41_CACHE_FORMATS["v41"].index_row_bytes,
    )
    args.mapping.attn.kvp_size = 2
    with pytest.raises(ValueError, match="KV parallelism"):
        config.v41_e4m3_cache_format(args, 64)
    monkeypatch.delenv(config.V41_KV_E4M3_ENV)
    assert config.v41_e4m3_cache_format(args, 64) is None
    args.mapping.attn.kvp_size = 1
    monkeypatch.setattr(config, "current_platform", lambda: _platform(False))
    assert config.v41_e4m3_cache_format(args, 64) is None
    monkeypatch.setenv(config.V41_KV_E4M3_ENV, "1")
    with pytest.raises(ValueError, match="needs gfx950"):
        config.v41_e4m3_cache_format(args, 64)
    monkeypatch.setenv(config.V41_KV_E4M3_ENV, "on")
    with pytest.raises(ValueError, match=config.V41_KV_E4M3_ENV):
        config.v41_e4m3_cache_format(args, 64)
