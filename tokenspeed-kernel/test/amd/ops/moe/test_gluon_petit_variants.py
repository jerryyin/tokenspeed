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

Imports the vendored ``petit_kernel`` package, and TokenSpeed's Petit profiles
where a test names one (no device needed).
"""

import pytest
from tokenspeed_kernel.thirdparty.gluon_petit import petit_kernel as pk

# Every decode mode with an off path forced off (the launch module's
# kDecodeModesForced): fused stage two, the split and the logical width off;
# the dispatch is the pipelined copy. A test that forces one mode keeps the
# others off.
_DECODE_MODES_OFF = {"fused_stage2": 0, "split_hot_experts": 0, "logical_inter": 0}


@pytest.fixture(autouse=True)
def _decode_modes_off(monkeypatch):
    # The enumerations below are the old kernels': force Petit's decode modes
    # off whatever their region tables select.
    monkeypatch.setattr(_launch_module(), "kDecodeModesForced", dict(_DECODE_MODES_OFF))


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
    # kDecodeModesForced["fused_stage2"] = N: calls of 1..N rows a rank launch
    # stage one with stage two inside, a stage-1 kernel of its own that
    # startup must compile.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts(reduce_routes=True)
    base_keys = {
        n: config.variant_key(n, reduce_routes=True)
        for n in (0, 1, 466, 582, 1024, 1025)
    }
    assert all("f12" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(
        module, "kDecodeModesForced", {**_DECODE_MODES_OFF, "fused_stage2": 1024}
    )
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
            b1, b2, bc = adapter.Kernels(True, m64, w8, True)
            f1, f2, fc = adapter.Kernels(True, m64, w8, True, fuse_stage2=True)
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


def test_fused_stage2_keeps_the_stage2_launch_for_biased_eight_wave_tiles(
    monkeypatch,
) -> None:
    # gpt-oss-120b's stage two has a bias, which the eight-wave fused tickets'
    # epilogue (MegaMoETwoStage2WideEpilogue) does not apply. Forced on for
    # every row, its eight-wave calls (EP8 from 1,024 rows a rank) keep the
    # stage-1, stage-2 and combine launches; its four-wave calls fuse.
    from tokenspeed_kernel.ops.moe.gluon import _GPT_OSS_120B_PROFILE, _megamoe_config

    module = _launch_module()
    monkeypatch.setattr(
        module, "kDecodeModesForced", {**_DECODE_MODES_OFF, "fused_stage2": 4096}
    )
    config = _megamoe_config(_GPT_OSS_120B_PROFILE, 8, 4096)
    for n, tile in ((466, "fused"), (1023, "fused"), (1024, "m32"), (2048, "m32")):
        solution = config._solution_id_for_tokens(n)
        assert module.MegaMoEStage2Tile(solution, n) == tile, n
    assert "/f12" in config.variant_key(466, reduce_routes=True)[1]
    assert "/f12" not in config.variant_key(1024, reduce_routes=True)[1]
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(1024))
    assert adapter.Stage1Tile(1024) == (True, True)
    assert not adapter.FusedStage2(1024)
    adapter.Kernels(True, True, True, True, fuse_stage2=adapter.FusedStage2(1024))
    # The kernel keeps its assert for a direct request.
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, True, True, fuse_stage2=True)


def test_logical_inter_names_its_variants(monkeypatch) -> None:
    # kDecodeModesForced["logical_inter"] = N: calls of 1..N rows a rank of a
    # model whose weights are padded past its logical width (DSv4.1: 2,304 of
    # 2,560) launch stage-1 and stage-2 kernels computing only the logical
    # columns, variants of their own that startup must compile ("/li", as do
    # the calls kLogicalInterRegions selects); the empty call (in 16 rows'
    # Triton class) computes every column. A config without a narrower
    # logical width keeps its keys.
    module = _launch_module()
    monkeypatch.setattr(
        module, "kDecodeModesForced", {**_DECODE_MODES_OFF, "logical_inter": 4096}
    )
    config = _config(8, 384, 6, 4096, logical_inter_dim=2304)
    padded = _config(8, 384, 6, 4096)
    for n in (0, 1, 16, 466, 582, 1024, 1025, 4096):
        key = padded.variant_key(n, reduce_routes=True)
        suffix = "/li" if n else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        )
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(padded.variant_token_counts(reduce_routes=True)) <= set(counts)
    assert 16 in counts
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    assert {
        config.variant_key(n, reduce_routes=True) for n in range(0, 4097, 13)
    } <= keys
    # The logical width rounds up to the 256-column K step; one at the padded
    # width, or past it, computes every column or is refused.
    solution = config._solution_id_for_tokens(466)
    for logical, expected in ((2304, 2304), (2200, 2304), (2305, 0), (2560, 0)):
        assert module.MegaMoEComputeInterDim(solution, 466, logical) == expected
    assert module.MegaMoEComputeInterDim(solution, 0, 2304) == 0
    assert module.MegaMoEComputeInterDim(solution, 4096, 2304) == 2304
    with pytest.raises(ValueError):
        _config(8, 384, 6, 4096, logical_inter_dim=2561)
    # kDecodeModesForced["logical_inter"] bounds the calls (0: every column).
    monkeypatch.setattr(
        module, "kDecodeModesForced", {**_DECODE_MODES_OFF, "logical_inter": 1024}
    )
    assert module.MegaMoEComputeInterDim(solution, 1024, 2304) == 2304
    assert module.MegaMoEComputeInterDim(solution, 1025, 2304) == 0
    monkeypatch.setattr(module, "kDecodeModesForced", dict(_DECODE_MODES_OFF))
    assert module.MegaMoEComputeInterDim(solution, 466, 2304) == 0


def test_compute_inter_dim_needs_two_k_steps(monkeypatch) -> None:
    # MegaMoEComputeInterConfig computes at least two 256-column K steps: a
    # narrower logical width computes every column instead, forced on or not.
    module = _launch_module()
    monkeypatch.setattr(
        module, "kDecodeModesForced", {**_DECODE_MODES_OFF, "logical_inter": 4096}
    )
    config = _config(8, 384, 6, 4096)
    solution = config._solution_id_for_tokens(466)
    for logical, expected in ((1, 0), (256, 0), (257, 512), (512, 512), (2304, 2304)):
        assert module.MegaMoEComputeInterDim(solution, 466, logical) == expected


def test_logical_inter_is_a_no_op_for_unpadded_models(monkeypatch) -> None:
    # gpt-oss-120b (2,880 rounds to its 3,072), DeepSeek V4, Kimi K3 and
    # Muse Spark (weights at their logical width) compute every column, also
    # with the logical width forced on.
    from tokenspeed_kernel.ops.moe import gluon

    module = _launch_module()
    monkeypatch.setattr(
        module, "kDecodeModesForced", {**_DECODE_MODES_OFF, "logical_inter": 4096}
    )
    for profile in (
        gluon._GPT_OSS_120B_PROFILE,
        gluon._DSV4_PROFILE,
        gluon._KIMI_K3_PROFILE,
        gluon._MUSE_SPARK_PROFILE,
    ):
        config = gluon._megamoe_config(profile, 8, 4096)
        assert config.logical_inter_dim == profile.logical_intermediate
        for n in (1, 466, 1024, 4096):
            solution = config._solution_id_for_tokens(n)
            assert (
                module.MegaMoEComputeInterDim(solution, n, config.logical_inter_dim)
                == 0
            ), (profile.name, n)
            assert "/li" not in config.variant_key(n, reduce_routes=True)[1]


def test_logical_inter_kernels_compute_the_logical_columns() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for fused in (False, True):
                    b1, b2, bc = adapter.Kernels(True, m64, w8, True, fuse_stage2=fused)
                    l1, l2, lc = adapter.Kernels(
                        True, m64, w8, True, fuse_stage2=fused, compute_inter=2304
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


def test_dispatch_holds_a_whole_row_a_wave() -> None:
    # The dispatch copies one payload row a wave, each loaded whole ahead of
    # the previous row's stores, and its owner block loads several routes a
    # thread before counting or listing them.
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for fused in (False, True):
                    stage1, _, _ = adapter.Kernels(
                        True, m64, w8, True, fuse_stage2=fused
                    )
                    dispatch = stage1.TokenDispatch
                    # kRowPasses 16-byte pieces a lane (DSv4.1: 2,560 + 160
                    # bytes, 170 pieces, 3 passes).
                    assert (
                        dispatch.kRowPasses * 64
                        >= dispatch.kRowVecs
                        > (dispatch.kRowPasses - 1) * 64
                    )
                    assert dispatch.kThreads % 64 == 0
                    assert dispatch.kRouteLoadsAhead > 1


@pytest.mark.parametrize("mode", ["fused_stage2", "split_hot_experts", "logical_inter"])
def test_decode_mode_regions_are_their_measured_rows(monkeypatch, mode) -> None:
    # Each region row turns its mode on exactly at its first and last rows a
    # rank for its geometry, where the variant key changes class too (so
    # startup compiles both sides), and names the measurement behind it; a
    # geometry without a row keeps the old kernels.
    from tokenspeed_kernel.ops.moe import gluon

    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", {})
    table, on, suffix = {
        "fused_stage2": (
            module.kFusedStage2Regions,
            lambda adapter, n: adapter.FusedStage2(n),
            "/f12",
        ),
        "split_hot_experts": (
            module.kSplitHotExpertsRegions,
            lambda adapter, n: adapter.SplitHotExperts(n),
            "/sh",
        ),
        # A logical width of 2,304 columns, narrower than every registered
        # padded width: only the region data decide.
        "logical_inter": (
            module.kLogicalInterRegions,
            lambda adapter, n: adapter.ComputeInterDim(n, 2304) != 0,
            "/li",
        ),
    }[mode]
    kwargs = {"logical_inter_dim": 2304} if mode == "logical_inter" else {}
    assert table
    for region in table:
        assert "dsv41-mi355-petit-decode-modes r" in region.evidence
        assert 0 < region.first <= region.last
        geometry = (
            region.num_ranks,
            region.num_experts,
            region.top_k,
            region.hidden_size,
            region.inter_dim,
        )
        config = _config(
            region.num_ranks, region.num_experts, region.top_k, 4096, **kwargs
        )
        for n, expected in (
            (region.first - 1, False),
            (region.first, True),
            (region.last, True),
            (region.last + 1, False),
        ):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
            C = adapter.Config
            assert (
                C.kNumRanks,
                C.kNumExperts,
                C.kTopK,
                C.kHiddenSize,
                C.kInterDim,
            ) == geometry
            assert on(adapter, n) == expected, (geometry, n)
            key = config.variant_key(n, reduce_routes=True)
            assert (suffix in key[1]) == expected, (geometry, n)
    for profile in (
        gluon._GPT_OSS_120B_PROFILE,
        gluon._DSV4_PROFILE,
        gluon._KIMI_K3_PROFILE,
        gluon._MUSE_SPARK_PROFILE,
    ):
        config = gluon._megamoe_config(profile, 8, 4096)
        for n in (1, 466, 1024):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
            assert not on(adapter, n), (profile.name, n)


def test_split_hot_experts_switch_names_its_variants(monkeypatch) -> None:
    # kDecodeModesForced["split_hot_experts"] = N: calls of 64..N rows a rank
    # at a producer count other than 56 (192 at EP8 below 512 rows) launch a
    # stage-1 kernel whose dispatch splits hot experts' lists over their
    # destination's producers, a variant of its own (with or without the
    # fused stage two) that startup must compile. Below 64 rows no list can
    # be split, and 56 producers always split.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts(reduce_routes=True)
    rows = (0, 1, 63, 64, 466, 511, 512, 582, 1024, 1025)
    base_keys = {n: config.variant_key(n, reduce_routes=True) for n in rows}
    assert all("/sh" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(
        module, "kDecodeModesForced", {**_DECODE_MODES_OFF, "split_hot_experts": 1024}
    )
    for n, key in base_keys.items():
        suffix = "/sh" if 64 <= n < 512 else ""
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        ), n
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(63))
    assert adapter.Config.kProducerBlocks == 192 and not adapter.SplitHotExperts(63)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(582))
    assert adapter.Config.kProducerBlocks == 56 and not adapter.SplitHotExperts(582)
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(base_counts) <= set(counts) and 64 in counts
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    assert {
        config.variant_key(n, reduce_routes=True) for n in range(0, 4097, 13)
    } <= keys
    monkeypatch.setattr(
        module,
        "kDecodeModesForced",
        {**_DECODE_MODES_OFF, "split_hot_experts": 1024, "fused_stage2": 1024},
    )
    for n, key in base_keys.items():
        suffix = ("/f12" if 0 < n <= 1024 else "") + ("/sh" if 64 <= n < 512 else "")
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + suffix,
            *key[2:],
        ), n


def test_split_hot_experts_kernels_replace_stage1_dispatch_only() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for fused in (False, True):
                    b1, b2, bc = adapter.Kernels(True, m64, w8, True, fuse_stage2=fused)
                    s1, s2, sc = adapter.Kernels(
                        True, m64, w8, True, fuse_stage2=fused, split_hot_experts=True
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


def test_device_views_name_callees_by_configuration() -> None:
    # The compiler names a called device method by its arguments; a
    # configuration's view must name it by the configuration, not by the
    # view's address (which a later view of another configuration can reuse
    # within one compile, making the module reuse the wrong function).
    module = _launch_module()
    from lib.tal.device import _CompileTimeView

    config = _config(8, 384, 6, 4096)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    m32, _, _ = adapter.Kernels(True, False, False, True)
    w8, _, _ = adapter.Kernels(True, True, True, True)
    first = _CompileTimeView(m32.Stage1Tiles).mangle()
    assert first == _CompileTimeView(m32.Stage1Tiles).mangle()
    assert first != _CompileTimeView(w8.Stage1Tiles).mangle()
    assert (
        _CompileTimeView(m32.Stage2Tiles).mangle()
        == _CompileTimeView(w8.Stage2Tiles).mangle()
    )
