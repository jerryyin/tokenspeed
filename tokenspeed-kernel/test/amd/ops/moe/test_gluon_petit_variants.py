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

"""CPU checks of the Gluon Petit kernel-variant enumeration startup compiles.

Imports only the vendored ``petit_kernel`` package (no device needed).
"""

import pytest
from tokenspeed_kernel.thirdparty.gluon_petit import petit_kernel as pk


@pytest.fixture(autouse=True)
def _decode_switches_off(monkeypatch):
    # The enumerations below are the old kernels': pin Petit's decode
    # switches to 0 whatever the environment or their default selects.
    monkeypatch.setattr(_launch_module(), "kFusedStage2MaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kSplitHotExpertsMaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kPipelinedDispatchMaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kLogicalInterMaxTokens", 0)


def _config(world_size: int, num_experts: int, top_k: int, capacity: int, **kwargs):
    # DSv4.1 Flash (384 experts, top 6) and its DSpark draft (128, top 3).
    return pk.MegaMoeConfig(
        world_size=world_size,
        num_experts=num_experts,
        topk=top_k,
        model_dim=5120,
        activation=pk.MegaMoeActivation.mxfp4,
        activation_function=pk.MegaMoeActivationFunction("silu_clamped"),
        stages=pk.MegaMoeStages.two_stage,
        inter_dim=2560,
        has_bias=False,
        max_tokens_per_rank=capacity,
        **kwargs,
    )


@pytest.mark.parametrize(
    "experts,top_k,expected",
    [
        # Target: m32 up to 479 rows, m64/w4 at 480-1007 (cta192 below 512),
        # m64/w8 from 1008, each in Triton's 1 / multiple-of-16 / other class.
        (384, 6, (0, 1, 2, 480, 481, 512, 513, 1008, 1009)),
        # Draft: cta128 below 12 rows, cta64 below 24, m64/w4 at 352-703,
        # m64/w8 from 704.
        (128, 3, (0, 1, 2, 12, 16, 24, 32, 352, 353, 704, 705)),
    ],
)
@pytest.mark.parametrize("capacity", [1024, 4096, 7808])
def test_ep4_dsv41_variant_counts(experts, top_k, expected, capacity) -> None:
    config = _config(4, experts, top_k, capacity)
    assert config.variant_token_counts(reduce_routes=True) == expected


def test_prefill_tail_variant_is_compiled() -> None:
    # A 50,000-token prompt leaves an 848-row prefill tail at 1,024, 2,048 and
    # 4,096-token chunks; its m64/w4 stage-1 variant compiled for 27-28 s
    # inside a serving step before startup compiled every variant.
    config = _config(4, 384, 6, 4096)
    assert config.variant_key(848, reduce_routes=True) == (
        "cta56",
        "m64_w4",
        "div16",
        "within_2gb",
    )
    assert config.variant_key(848, reduce_routes=True) in {
        config.variant_key(n, reduce_routes=True)
        for n in config.variant_token_counts(reduce_routes=True)
    }


def test_routes_beyond_2gb_are_compiled() -> None:
    # Routes are [num_tokens, 6, 5120] BF16, past 2^31 - 1 bytes from 34,953
    # rows, where Triton on AMD compiles a separate combine kernel. Reduced
    # rows stay within 2 GiB at this capacity.
    config = _config(4, 384, 6, 65504)
    counts = (0, 1, 2, 480, 481, 512, 513, 1008, 1009)
    assert config.variant_token_counts(reduce_routes=True) == counts
    assert config.variant_token_counts(reduce_routes=False) == (*counts, 34953, 34960)


def _launch_module():
    import sys

    import lib.moe.rocm.mega_moe as forwarding

    return sys.modules[forwarding.MegaMoESolutionAdapter.__module__]


def test_fused_stage2_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_FUSED_STAGE2=N: calls of 1..N rows a rank launch stage
    # one with stage two inside, a stage-1 kernel of its own that startup
    # must compile.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts(reduce_routes=True)
    base_keys = {
        n: config.variant_key(n, reduce_routes=True)
        for n in (0, 1, 466, 582, 1024, 1025)
    }
    assert all("f12" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/f12" if 0 < n <= 1024 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    assert {
        config.variant_key(n, reduce_routes=True) for n in range(0, 4097, 13)
    } <= keys


def test_fused_stage2_kernels_replace_stage1_only() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768)
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
        for m64, w8 in ((False, False), (True, False), (True, True)):
            b1, b2, bc = adapter.Kernels(True, m64, w8, True, False, False, False, 0)
            f1, f2, fc = adapter.Kernels(True, m64, w8, True, True, False, False, 0)
            assert f1.cache_key != b1.cache_key
            assert f2.cache_key == b2.cache_key and fc.cache_key == bc.cache_key
            assert f1.kFuseStage2 and not b1.kFuseStage2
            # Eight-wave stage-1 tiles run stage two as one block by two W2
            # tiles a ticket; four-wave ones run stage two's own ticket.
            assert f1.kStage2Wide == w8 and f1.kNumWarps == (8 if w8 else 4)
            assert f1.Stage2Epilogue.kTileCols == (512 if w8 else 256)
            assert f1.Scheduler.kLinear2Tiles % 2 == 0
            # Stage two's staging and epilogue fit stage one's LDS union.
            assert f1.kShmWords == b1.kShmWords
            assert f1.kComputeWords >= f1.Stage2Epilogue.kShmWords
            assert f1.kComputeWords >= f1.Stage2Input.kInputShmWords
            # It waits on the same arrival masks over the same 32-row pool.
            assert f1.kStage1TileCount == b2.kStage1TileCount
            assert f1.kSortedTokenBlock == b2.kSortedTokenBlock == 32
            # ... in 32-row blocks also where stage one's tile has 64 rows.
            assert f1.kStage2BlockRows == b2.kStage2BlockRows == 32
            assert f1.kRoutesPerBlock == (64 if m64 else 32)
            assert f1.Stage2Tiles.cache_key == b2.Stage2Tiles.cache_key


def test_device_views_name_callees_by_configuration() -> None:
    # The compiler names a called device method by its arguments; a
    # configuration's view must name it by the configuration, not by the
    # view's address (which a later view of another configuration can reuse
    # within one compile, making the module reuse the wrong function).
    module = _launch_module()
    from lib.tal.device import _CompileTimeView

    config = _config(8, 384, 6, 4096)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    m32, _, _ = adapter.Kernels(True, False, False, True, False, False, False, 0)
    w8, _, _ = adapter.Kernels(True, True, True, True, False, False, False, 0)
    first = _CompileTimeView(m32.Stage1Tiles).mangle()
    assert first == _CompileTimeView(m32.Stage1Tiles).mangle()
    assert first != _CompileTimeView(w8.Stage1Tiles).mangle()
    assert (
        _CompileTimeView(m32.Stage2Tiles).mangle()
        == _CompileTimeView(w8.Stage2Tiles).mangle()
    )


def test_split_hot_experts_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_SPLIT_HOT_EXPERTS=N: calls of 1..N rows a rank launch a
    # stage-1 kernel whose dispatch splits hot experts' lists over their
    # destination's producers, a variant of its own (with or without the
    # fused stage two) that startup must compile.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts(reduce_routes=True)
    base_keys = {
        n: config.variant_key(n, reduce_routes=True)
        for n in (0, 1, 466, 582, 1024, 1025)
    }
    assert all("/sh" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kSplitHotExpertsMaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/sh" if 0 < n <= 1024 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    assert {
        config.variant_key(n, reduce_routes=True) for n in range(0, 4097, 13)
    } <= keys
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/f12/sh" if 0 < n <= 1024 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )


def test_split_hot_experts_kernels_replace_stage1_dispatch_only() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for fused in (False, True):
                    b1, b2, bc = adapter.Kernels(
                        True, m64, w8, True, fused, False, False, 0
                    )
                    s1, s2, sc = adapter.Kernels(
                        True, m64, w8, True, fused, True, False, 0
                    )
                    assert s1.cache_key != b1.cache_key
                    assert s2.cache_key == b2.cache_key and sc.cache_key == bc.cache_key
                    sd, bd = s1.TokenDispatch, b1.TokenDispatch
                    assert sd.kSplitHotExperts and not bd.kSplitHotExperts
                    assert sd.cache_key != bd.cache_key
                    # Only which producer copies which rows changes: the same
                    # workspace, LDS and producer geometry.
                    assert s1.kShmWords == b1.kShmWords
                    assert sd.kShmWords == bd.kShmWords
                    assert sd.kProducerBlocks == bd.kProducerBlocks


def test_pipelined_dispatch_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_PIPELINED_DISPATCH=N: calls of 1..N rows a rank launch a
    # stage-1 kernel whose dispatch pushes pipelined rows, a variant of its
    # own (with or without the fused stage two) that startup must compile.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts(reduce_routes=True)
    base_keys = {
        n: config.variant_key(n, reduce_routes=True)
        for n in (0, 1, 466, 582, 1024, 1025)
    }
    assert all("/pd" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kPipelinedDispatchMaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/pd" if 0 < n <= 1024 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    assert {
        config.variant_key(n, reduce_routes=True) for n in range(0, 4097, 13)
    } <= keys
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/f12/pd" if 0 < n <= 1024 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )


def test_pipelined_dispatch_kernels_replace_stage1_dispatch_only() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for fused in (False, True):
                    b1, b2, bc = adapter.Kernels(
                        True, m64, w8, True, fused, False, False, 0
                    )
                    p1, p2, pc = adapter.Kernels(
                        True, m64, w8, True, fused, False, True, 0
                    )
                    assert p1.cache_key != b1.cache_key
                    assert p2.cache_key == b2.cache_key and pc.cache_key == bc.cache_key
                    pd, bd = p1.TokenDispatch, b1.TokenDispatch
                    assert pd.kPipelinedDispatch and not bd.kPipelinedDispatch
                    assert pd.cache_key != bd.cache_key
                    # Only the dispatch changes: the same workspace, LDS and
                    # producer geometry.
                    assert p1.kShmWords == b1.kShmWords
                    assert pd.kShmWords == bd.kShmWords
                    assert pd.kProducerBlocks == bd.kProducerBlocks
                    # A wave holds a whole row: kRowPasses 16-byte pieces a
                    # lane (DSv4.1: 2,560 + 160 bytes, 170 pieces, 3 passes).
                    assert pd.kRowPasses * 64 >= pd.kRowVecs > (pd.kRowPasses - 1) * 64
                    assert pd.kThreads % 64 == 0
                    # The owner block's loops load several routes a thread
                    # before counting (the plan's counts: every source's).
                    assert pd.kRouteLoadsAhead > 1


def test_logical_inter_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_LOGICAL_INTER=N: calls of 1..N rows a rank of a model
    # whose weights are padded past its logical width (DSv4.1: 2,304 of
    # 2,560) launch stage-1 and stage-2 kernels computing only the logical
    # columns, variants of their own that startup must compile. A config
    # without a narrower logical width keeps its keys.
    module = _launch_module()
    config = _config(8, 384, 6, 4096, logical_inter_dim=2304)
    padded = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts(reduce_routes=True)
    assert base_counts == padded.variant_token_counts(reduce_routes=True)
    base_keys = {
        n: config.variant_key(n, reduce_routes=True)
        for n in (0, 1, 466, 582, 1024, 1025)
    }
    assert base_keys == {
        n: padded.variant_key(n, reduce_routes=True) for n in base_keys
    }
    assert all("/li" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kLogicalInterMaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/li" if 0 < n <= 1024 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )
        assert padded.variant_key(n, reduce_routes=True) == key
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    assert {
        config.variant_key(n, reduce_routes=True) for n in range(0, 4097, 13)
    } <= keys
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    monkeypatch.setattr(module, "kPipelinedDispatchMaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/f12/pd/li" if 0 < n <= 1024 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )
    # The logical width rounds up to the 256-column tile; one at the padded
    # width, or past it, computes every column or is refused.
    solution = config._solution_id_for_tokens(466)
    for logical, expected in ((2304, 2304), (2200, 2304), (2305, 2560), (2560, 0)):
        computed = module.MegaMoEComputeInterDim(solution, 466, logical)
        assert computed == (0 if expected == 2560 else expected)
    assert module.MegaMoEComputeInterDim(solution, 0, 2304) == 0
    assert module.MegaMoEComputeInterDim(solution, 1025, 2304) == 0
    with pytest.raises(ValueError):
        _config(8, 384, 6, 4096, logical_inter_dim=2561)


def test_logical_inter_kernels_compute_the_logical_columns() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for fused, pipelined in ((False, False), (True, False), (True, True)):
                    b1, b2, bc = adapter.Kernels(
                        True, m64, w8, True, fused, False, pipelined, 0
                    )
                    l1, l2, lc = adapter.Kernels(
                        True, m64, w8, True, fused, False, pipelined, 2304
                    )
                    assert l1.cache_key != b1.cache_key
                    assert l2.cache_key != b2.cache_key
                    assert lc.cache_key == bc.cache_key
                    for base, narrow in ((b1, l1), (b2, l2)):
                        # 9 stage-1 tiles a block and 9 stage-2 K steps of
                        # 256 columns instead of 10, over the same layouts.
                        assert (base.kStage1TileCount, narrow.kStage1TileCount) == (
                            10,
                            9,
                        )
                        assert (base.kK256Tiles, narrow.kK256Tiles) == (10, 9)
                        assert narrow.Scheduler.kLinear1Tiles == 9
                        assert base.Scheduler.kLinear1Tiles == 10
                        assert narrow.kInterDim == base.kInterDim == 2560
                        assert narrow.Config.kComputeInterDim == 2304
                        assert not hasattr(base.Config, "kComputeInterDim")
                        assert (
                            narrow.Scheduler.kLinear2Tiles
                            == base.Scheduler.kLinear2Tiles
                        )
                        assert narrow.kShmWords == base.kShmWords
                        assert (
                            narrow.Stage2Tiles.cache_key == base.Stage2Tiles.cache_key
                        )
                        assert (
                            narrow.Workspace.kL2ScaleCols == base.Workspace.kL2ScaleCols
                        )
                    # Stage two waits for the tiles stage one computes.
                    assert l2.kStage1TileCount == l1.kStage1TileCount
                    for flag in ("kFuseStage2", "kStage2Wide"):
                        assert getattr(l1, flag) == getattr(b1, flag)
                        assert getattr(l2, flag) == getattr(b2, flag)
                    assert (
                        l1.TokenDispatch.kPipelinedDispatch
                        == b1.TokenDispatch.kPipelinedDispatch
                    )


@pytest.mark.parametrize("bound", ["fused", "split", "pipelined", "logical"])
def test_decode_mode_switches_read_unset_as_the_default(monkeypatch, bound) -> None:
    # Unset, a decode-mode row bound is None (the configuration's default);
    # set, its value, the empty value and 0 being the old kernels.
    module = _launch_module()
    name, read = {
        "fused": ("TOKENSPEED_PETIT_FUSED_STAGE2", module._fused_stage2_max_tokens),
        "split": (
            "TOKENSPEED_PETIT_SPLIT_HOT_EXPERTS",
            module._split_hot_experts_max_tokens,
        ),
        "pipelined": (
            "TOKENSPEED_PETIT_PIPELINED_DISPATCH",
            module._pipelined_dispatch_max_tokens,
        ),
        "logical": ("TOKENSPEED_PETIT_LOGICAL_INTER", module._logical_inter_max_tokens),
    }[bound]
    monkeypatch.delenv(name, raising=False)
    assert read() is None
    for value, rows in (("0", 0), ("", 0), ("1024", 1024), ("466", 466)):
        monkeypatch.setenv(name, value)
        assert read() == rows
    monkeypatch.setenv(name, "-1")
    with pytest.raises(ValueError):
        read()


def test_decode_modes_on_by_default_for_dsv41_flash_at_8_ranks(monkeypatch) -> None:
    # Unset, TOKENSPEED_PETIT_FUSED_STAGE2, _SPLIT_HOT_EXPERTS,
    # _PIPELINED_DISPATCH and _LOGICAL_INTER take calls of 1..1,024 rows a rank
    # of DeepSeek V4.1 Flash's experts (the target's and the DSpark draft's) at
    # 8 ranks, where they were benched and served; 4 ranks and other models
    # keep the old kernels. A set value (0: the old kernels) decides alone.
    module = _launch_module()
    bounds = (
        "kFusedStage2MaxTokens",
        "kSplitHotExpertsMaxTokens",
        "kPipelinedDispatchMaxTokens",
        "kLogicalInterMaxTokens",
    )
    assert module.kDecodeModesDefaultRows == 1024
    assert module.DecodeModesDefault(8, 5120, 2560)
    for ranks, hidden, inter in (
        (4, 5120, 2560),  # DSv4.1 Flash at EP4
        (8, 7168, 3072),  # DeepSeek V4
        (8, 2880, 3072),  # gpt-oss-120b
        (8, 3584, 3072),  # Kimi K3
        (8, 4096, 4096),  # Muse Spark
    ):
        assert not module.DecodeModesDefault(ranks, hidden, inter)
    for name in bounds:
        monkeypatch.setattr(module, name, None)
    counts = (0, 1, 466, 582, 1024, 1025)
    for ranks, experts, top_k in ((8, 384, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        keys = {n: config.variant_key(n, reduce_routes=True) for n in counts}
        on = ranks == 8
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        assert module.DecodeModesDefaultRows(adapter.Config) == (1024 if on else 0)
        for name in bounds:
            monkeypatch.setattr(module, name, 0)
        old = {n: config.variant_key(n, reduce_routes=True) for n in counts}
        assert all(
            mode not in k[1]
            for mode in ("/f12", "/sh", "/pd", "/li")
            for k in old.values()
        )
        for n in counts:
            suffix = "/f12/sh/pd/li" if on and 0 < n <= 1024 else ""
            assert keys[n] == (old[n][0], old[n][1] + suffix, *old[n][2:]), (ranks, n)
            assert module.MegaMoEStage2Tile(solution, n) == "m32"
        # an explicit bound applies at any rank count
        for name in bounds:
            monkeypatch.setattr(module, name, 1024)
        assert (
            config.variant_key(466, reduce_routes=True)[1]
            == old[466][1] + "/f12/sh/pd/li"
        )
        for name in bounds:
            monkeypatch.setattr(module, name, None)
    # unset at 8 ranks, a decode call runs stage two inside the stage-1 launch
    config = _config(8, 384, 6, 4096)
    solution = config._solution_id_for_tokens(466)
    assert module.MegaMoEStage2Tile(solution, 466) == "fused"
