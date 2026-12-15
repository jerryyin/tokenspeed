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

from types import SimpleNamespace

import pytest
from tokenspeed_kernel.thirdparty.gluon_petit import petit_kernel as pk


@pytest.fixture(autouse=True)
def _stage2_m64_off(monkeypatch):
    # The enumerations below are the default path's: pin
    # TOKENSPEED_PETIT_STAGE2_M64 off whatever the environment sets.
    monkeypatch.setattr(_launch_module(), "kStage2M64MaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kFusedStage2MaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kFusedCombine", False)
    monkeypatch.setattr(_launch_module(), "kFinishCombine", False)
    monkeypatch.setattr(_launch_module(), "kCombineZeroFiller", False)
    monkeypatch.setattr(_launch_module(), "kPipelinedDispatchMaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kLogicalInterMaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kStage2ShareW2MaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kPushListsAheadMaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kWeightPolicyMaxTokens", 0)
    monkeypatch.setattr(_launch_module(), "kCombineReducers", 0)


def _config(
    world_size: int, num_experts: int, top_k: int, capacity: int, **kwargs
):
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
    assert _config(4, experts, top_k, capacity).variant_token_counts() == expected


def test_prefill_tail_variant_is_compiled() -> None:
    # A 50,000-token prompt leaves an 848-row prefill tail at 1,024, 2,048 and
    # 4,096-token chunks; its m64/w4 stage-1 variant compiled for 27-28 s
    # inside a serving step before startup compiled every variant.
    config = _config(4, 384, 6, 4096)
    assert config.variant_key(848) == ("cta56", "m64_w4", "div16", "within_2gb")
    assert config.variant_key(848) in {
        config.variant_key(n) for n in config.variant_token_counts()
    }


def test_routes_beyond_2gb_are_compiled() -> None:
    # Routes are [num_tokens, 6, 5120] BF16, past 2^31 - 1 bytes from 34,953
    # rows, where Triton on AMD compiles a separate combine kernel. Reduced
    # rows stay within 2 GiB at this capacity.
    config = _config(4, 384, 6, 65504)
    counts = (0, 1, 2, 480, 481, 512, 513, 1008, 1009)
    assert config.variant_token_counts() == counts
    assert config.variant_token_counts(reduce_routes=False) == (*counts, 34953, 34960)


def _launch_module():
    import sys

    import lib.moe.rocm.mega_moe as forwarding

    return sys.modules[forwarding.MegaMoESolutionAdapter.__module__]


def test_stage2_m64_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_STAGE2_M64=N: calls of 1..N rows a rank launch the
    # paired stage 2, a variant of its own that startup must compile.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    monkeypatch.setattr(module, "kStage2M64MaxTokens", 0)
    base_counts = config.variant_token_counts()
    base_keys = {n: config.variant_key(n) for n in (0, 1, 466, 582, 1024, 1025)}
    assert all("s2m64" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kStage2M64MaxTokens", 1024)
    for n, key in base_keys.items():
        paired = 0 < n <= 1024
        expected = (key[0], key[1] + ("/s2m64" if paired else ""), *key[2:])
        assert config.variant_key(n) == expected
    counts = config.variant_token_counts()
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n) for n in counts}
    assert {config.variant_key(n) for n in range(0, 4097, 13)} <= keys


def test_stage2_m64_kernels_replace_stage2_only() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768)
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
        for m64, w8 in ((False, False), (True, False), (True, True)):
            b1, b2, bc = adapter.Kernels(True, m64, w8, True)
            s1, s2, sc = adapter.Kernels(True, m64, w8, True, stage2_m64=True)
            assert s1.cache_key == b1.cache_key and sc.cache_key == bc.cache_key
            assert s2.cache_key != b2.cache_key
            assert s2.kStage2PairBlocks and not b2.kStage2PairBlocks
            # Stage 2 waits on stage 1's arrival masks and reads its 32-row pool.
            assert s2.kStage1TileCount == b2.kStage1TileCount
            assert s2.kSortedTokenBlock == b2.kSortedTokenBlock == 32
            assert s2.kStage2GridBlocks == b2.kStage2GridBlocks
            assert s2.Scheduler.kLinear2Tiles == b2.Scheduler.kLinear2Tiles
            # Both blocks' staged inputs fit the base's LDS union.
            assert s2.kComputeWords >= 2 * s2.Stage2Input.kInputShmWords
            assert s2.kShmWords == b2.kShmWords
            assert s2.Stage2Tiles is b2.Stage2Tiles


def test_fused_stage2_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_FUSED_STAGE2=N: calls of 1..N rows a rank launch stage
    # one with stage two inside, a stage-1 kernel of its own that startup
    # must compile; it takes precedence over TOKENSPEED_PETIT_STAGE2_M64.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts()
    base_keys = {n: config.variant_key(n) for n in (0, 1, 466, 582, 1024, 1025)}
    assert all("f12" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    monkeypatch.setattr(module, "kStage2M64MaxTokens", 4096)
    for n, key in base_keys.items():
        fused = 0 < n <= 1024
        suffix = "/f12" if fused else "/s2m64" if n else ""
        assert config.variant_key(n) == (key[0], key[1] + suffix, *key[2:])
    counts = config.variant_token_counts()
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n) for n in counts}
    assert {config.variant_key(n) for n in range(0, 4097, 13)} <= keys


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
            assert f1.Stage2Tiles is b2.Stage2Tiles


def test_fused_combine_switch(monkeypatch) -> None:
    # TOKENSPEED_PETIT_FUSED_COMBINE=1: the calls TOKENSPEED_PETIT_FUSED_STAGE2
    # fuses run the combine in that launch too, a stage-1 kernel of its own
    # per output class; other calls are unchanged.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    monkeypatch.setattr(module, "kFusedCombine", True)
    base = {n: config.variant_key(n) for n in (0, 1, 466, 1025)}
    assert all("f12" not in key[1] for key in base.values())
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    for n, key in base.items():
        suffix = "/f12c" if 0 < n <= 1024 else ""
        assert config.variant_key(n) == (key[0], key[1] + suffix, *key[2:])
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    for m64, w8 in ((False, False), (True, False), (True, True)):
        for reduce in (True, False):
            f1, _, _ = adapter.Kernels(True, m64, w8, reduce, fuse_stage2=True)
            c1, c2, cc = adapter.Kernels(
                True, m64, w8, reduce, fuse_stage2=True, fuse_combine=True
            )
            assert c1.kFuseCombine and not f1.kFuseCombine
            assert c1.cache_key != f1.cache_key
            assert c1.Reducer.kReduceRoutes == reduce
            assert c1.Reducer.kNumSMs == c1.kNumSMs
            assert c1.Reducer.kThreads == c1.kThreads
            # Its grid sync is not the combine kernel's.
            assert c1.kFusedCombineGridSyncIndex != cc.kOutputHandoffGridSyncIndex
            assert c1.kFusedCombineGridSyncIndex < c1.Config.kGridSyncSlots


def test_finish_combine_switch(monkeypatch) -> None:
    # TOKENSPEED_PETIT_FUSED_COMBINE=2: the calls TOKENSPEED_PETIT_FUSED_STAGE2
    # fuses run the combine in that launch with vLLM's finish handoff, a
    # stage-1 kernel of its own (write-through returns, the finish counter);
    # =1's kernels and every other call are unchanged.
    module = _launch_module()
    from lib.gemm.rocm.intrinsics import BufferResource

    config = _config(8, 384, 6, 4096)
    monkeypatch.setattr(module, "kFusedCombine", True)
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    fused = {n: config.variant_key(n) for n in (0, 1, 466, 1025)}
    monkeypatch.setattr(module, "kFinishCombine", True)
    for n, key in fused.items():
        if 0 < n <= 1024:
            assert key[1].endswith("/f12c")
            assert config.variant_key(n) == (key[0], key[1] + "f", *key[2:])
        else:
            assert config.variant_key(n) == key
    solution = config._solution_id_for_tokens(466)
    assert module.MegaMoEStage2Tile(solution, 466) == "fused_finish"
    assert module.MegaMoEStage2Tile(solution, 1025) == "m32"
    # Without the fused combine (=2 implies it when read from the environment)
    # nothing is fused into the combine.
    monkeypatch.setattr(module, "kFusedCombine", False)
    assert module.MegaMoEStage2Tile(solution, 466) == "fused"
    adapter = module._MegaMoESolution(solution)
    system = BufferResource.kSC0Bit | BufferResource.kSC1Bit
    for m64, w8 in ((False, False), (True, False), (True, True)):
        for reduce in (True, False):
            c1, c2, cc = adapter.Kernels(
                True, m64, w8, reduce, fuse_stage2=True, fuse_combine=True
            )
            f1, f2, fc = adapter.Kernels(
                True,
                m64,
                w8,
                reduce,
                fuse_stage2=True,
                fuse_combine=True,
                finish_combine=True,
            )
            assert f1.kFinishCombine and f1.kFuseCombine and not c1.kFinishCombine
            assert f1.cache_key != c1.cache_key
            # The returns: =1's non-temporal stores, =2's write-through ones.
            assert c1.Stage2Epilogue.kReturnStoreAux == BufferResource.kNTBit
            assert f1.Stage2Epilogue.kReturnStoreAux == system
            assert f1.Stage2Epilogue.cache_key != c1.Stage2Epilogue.cache_key
            assert type(f1.Stage2Epilogue) is type(c1.Stage2Epilogue)
            assert f1.Reducer.cache_key == c1.Reducer.cache_key
            # Its finish count (stage-two tickets) takes a grid-sync slot of
            # its own: not =1's grid barrier's, not the combine kernel's.
            assert f1.kFinishTicketSlot < f1.Config.kGridSyncSlots
            assert f1.kFinishTicketSlot not in (
                c1.kFusedCombineGridSyncIndex,
                cc.kOutputHandoffGridSyncIndex,
            )
            # It counts the scheduler's tickets: a pair of W2 tiles in the
            # eight-wave tile, one tile in the four-wave ones.
            assert f1.kStage2TicketTiles == (2 if f1.kStage2Wide else 1)
            assert f1.kStage2Wide == (w8 is True)
            # The stage-2 and combine kernels it returns (not launched) are =1's.
            assert (f2.cache_key, fc.cache_key) == (c2.cache_key, cc.cache_key)
    with pytest.raises(AssertionError):
        module.MegaMoETwoStageCommComputeKernel(
            adapter.Config, True, kFuseStage2=True, kFinishCombine=True
        )


def test_combine_zero_filler_switch(monkeypatch) -> None:
    # TOKENSPEED_PETIT_COMBINE_ZERO_FILLER=1: the combine of every reduced
    # call, its own launch or fused, zeroes a padded replay's filler rows, so
    # TokenSpeed skips its zeroing launch. It splits no count class (startup
    # compiles the same counts, each with its zeroing combine); route calls
    # (unreduced) keep their kernels.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    config = _config(8, 384, 6, 4096)
    counts = config.variant_token_counts()
    keys = {n: config.variant_key(n) for n in (0, 1, 466, 1025)}
    assert ops.mega_moe_combine_zero_filler() is False
    monkeypatch.setattr(module, "kCombineZeroFiller", True)
    assert ops.mega_moe_combine_zero_filler() is True
    assert config.variant_token_counts() == counts
    assert {n: config.variant_key(n) for n in keys} == keys
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    assert adapter.CombineZeroFiller(466, True)
    assert adapter.CombineZeroFiller(0, True)
    assert not adapter.CombineZeroFiller(466, False)
    for reduce in (True, False):
        s1, s2, cc = adapter.Kernels(True, True, True, reduce)
        z1, z2, zc = adapter.Kernels(True, True, True, reduce, zero_filler=True)
        assert not cc.kZeroFiller and zc.kZeroFiller == reduce
        assert (zc.cache_key != cc.cache_key) == reduce
        assert (z1.cache_key, z2.cache_key) == (s1.cache_key, s2.cache_key)
        assert not z1.kZeroFiller
        for finish in (False, True):
            f1, _, fc = adapter.Kernels(
                True,
                True,
                True,
                reduce,
                fuse_stage2=True,
                fuse_combine=True,
                finish_combine=finish,
            )
            g1, _, gc = adapter.Kernels(
                True,
                True,
                True,
                reduce,
                fuse_stage2=True,
                fuse_combine=True,
                finish_combine=finish,
                zero_filler=True,
            )
            assert not f1.kZeroFiller and g1.kZeroFiller == reduce
            assert (g1.cache_key != f1.cache_key) == reduce
            assert g1.kFinishCombine == finish
            assert gc.kZeroFiller == reduce
    with pytest.raises(AssertionError):
        module.MegaMoECombineKernel(adapter.Config, False, kZeroFiller=True)
    with pytest.raises(AssertionError):
        module.MegaMoETwoStageCommComputeKernel(
            adapter.Config, True, kFuseStage2=True, kZeroFiller=True
        )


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


def test_pipelined_dispatch_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_PIPELINED_DISPATCH=N: calls of 1..N rows a rank launch a
    # stage-1 kernel whose dispatch pushes pipelined rows, a variant of its
    # own (with or without the fused stage two) that startup must compile.
    module = _launch_module()
    config = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts()
    base_keys = {n: config.variant_key(n) for n in (0, 1, 466, 582, 1024, 1025)}
    assert all("/pd" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kPipelinedDispatchMaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/pd" if 0 < n <= 1024 else ""
        assert config.variant_key(n) == (key[0], key[1] + suffix, *key[2:])
    counts = config.variant_token_counts()
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n) for n in counts}
    assert {config.variant_key(n) for n in range(0, 4097, 13)} <= keys
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/f12/pd" if 0 < n <= 1024 else ""
        assert config.variant_key(n) == (key[0], key[1] + suffix, *key[2:])


def test_pipelined_dispatch_kernels_replace_stage1_dispatch_only() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for fused in ({}, {"fuse_stage2": True}):
                    b1, b2, bc = adapter.Kernels(True, m64, w8, True, **fused)
                    p1, p2, pc = adapter.Kernels(
                        True, m64, w8, True, pipelined_dispatch=True, **fused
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


def test_trace_region_is_opt_in_and_matches_its_layout() -> None:
    # TOKENSPEED_PETIT_TRACE=1 builds the adapter's config with kTrace: a
    # region after the local area (8 calls x 3 kernels x 256 CTAs x 16 sites
    # of u64 stamps, then 2 x 8 x 64 x 2 ping stamps); off, the workspace and
    # keys are the untraced ones.
    module = _launch_module()
    from lib.moe.rocm.mega_moe.workspace import MegaMoEWorkspace
    from lib.moe.rocm.mega_moe_config_selector import MegaMoEConfigSelector

    for ranks, capacity in ((8, 32768), (4, 1024)):
        config = _config(ranks, 384, 6, capacity)
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
        solution = adapter.Config.kSolution
        off = MegaMoEWorkspace(MegaMoEConfigSelector(solution))
        on = MegaMoEWorkspace(MegaMoEConfigSelector(solution, kTrace=True))
        assert not off.kTrace and on.kTrace
        assert getattr(adapter.Config, "kTrace", False) == module.kPetitTrace
        same = (
            MegaMoEConfigSelector(solution, kTrace=True)
            if module.kPetitTrace
            else MegaMoEConfigSelector(solution)
        )
        assert same.cache_key == adapter.Config.cache_key
        assert MegaMoEConfigSelector(solution, kTrace=True).cache_key != (
            MegaMoEConfigSelector(solution).cache_key
        )
        assert on.kTraceBytes == 8 * 3 * 256 * 16 * 8 + 2 * 8 * 64 * 2 * 8
        assert on.kTraceLocalOffset >= off.kLocalBytes
        assert on.kLocalBytes == on.kTraceLocalOffset + on.kTraceBytes < 1 << 32
        assert on.kTraceLocalOffset % 4096 == 0
        assert on.TraceOffset(5, 2, 7, 3) == on.kTraceLocalOffset + (
            ((5 * 3 + 2) * 256 + 7) * 16 + 3
        ) * 8
        assert on.TracePingStampOffset(1, 3, 9, 1) == on.kTraceLocalOffset + (
            8 * 3 * 256 * 16 + ((1 * 8 + 3) * 64 + 9) * 2 + 1
        ) * 8
        # The ping words sit after the control record's dispatch words.
        assert on.kDirectControlOffset + on.kDirectControlBytes <= on.kTracePingWordOffset
        assert on.TracePingWordOffset(ranks - 1, 1, 7) + 4 <= ranks * on.kXGpuBarrierRecordBytes


def test_logical_inter_switch_names_its_variants(monkeypatch) -> None:
    # TOKENSPEED_PETIT_LOGICAL_INTER=N: calls of 1..N rows a rank of a model
    # whose weights are padded past its logical width (DSv4.1: 2,304 of
    # 2,560) launch stage-1 and stage-2 kernels computing only the logical
    # columns, variants of their own that startup must compile. A config
    # without a narrower logical width keeps its keys.
    module = _launch_module()
    config = _config(8, 384, 6, 4096, logical_inter_dim=2304)
    padded = _config(8, 384, 6, 4096)
    base_counts = config.variant_token_counts()
    assert base_counts == padded.variant_token_counts()
    base_keys = {n: config.variant_key(n) for n in (0, 1, 466, 582, 1024, 1025)}
    assert base_keys == {n: padded.variant_key(n) for n in base_keys}
    assert all("/li" not in key[1] for key in base_keys.values())
    monkeypatch.setattr(module, "kLogicalInterMaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/li" if 0 < n <= 1024 else ""
        assert config.variant_key(n) == (key[0], key[1] + suffix, *key[2:])
        assert padded.variant_key(n) == key
    counts = config.variant_token_counts()
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n) for n in counts}
    assert {config.variant_key(n) for n in range(0, 4097, 13)} <= keys
    monkeypatch.setattr(module, "kFusedStage2MaxTokens", 1024)
    monkeypatch.setattr(module, "kPipelinedDispatchMaxTokens", 1024)
    for n, key in base_keys.items():
        suffix = "/f12/pd/li" if 0 < n <= 1024 else ""
        assert config.variant_key(n) == (key[0], key[1] + suffix, *key[2:])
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
                for extra in (
                    {},
                    {"stage2_m64": True},
                    {"fuse_stage2": True},
                    {"fuse_stage2": True, "pipelined_dispatch": True},
                    {"fuse_stage2": True, "fuse_combine": True},
                ):
                    b1, b2, bc = adapter.Kernels(True, m64, w8, True, **extra)
                    l1, l2, lc = adapter.Kernels(
                        True, m64, w8, True, compute_inter=2304, **extra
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
                        assert narrow.Stage2Tiles is base.Stage2Tiles
                        assert (
                            narrow.Workspace.kL2ScaleCols == base.Workspace.kL2ScaleCols
                        )
                    # Stage two waits for the tiles stage one computes.
                    assert l2.kStage1TileCount == l1.kStage1TileCount
                    for flag in (
                        "kFuseStage2",
                        "kFuseCombine",
                        "kStage2Wide",
                        "kStage2PairBlocks",
                    ):
                        assert getattr(l1, flag) == getattr(b1, flag)
                        assert getattr(l2, flag) == getattr(b2, flag)
                    assert (
                        l1.TokenDispatch.kPipelinedDispatch
                        == b1.TokenDispatch.kPipelinedDispatch
                    )


@pytest.mark.parametrize("bound", ["fused", "pipelined", "logical"])
def test_decode_mode_switches_read_unset_as_the_default(monkeypatch, bound) -> None:
    # Unset, a decode-mode row bound is None (the configuration's default);
    # set, its value, the empty value and 0 being the old kernels.
    module = _launch_module()
    name, read = {
        "fused": ("TOKENSPEED_PETIT_FUSED_STAGE2", module._fused_stage2_max_tokens),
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
    # Unset, TOKENSPEED_PETIT_FUSED_STAGE2, _PIPELINED_DISPATCH and
    # _LOGICAL_INTER take calls of 1..1,024 rows a rank of DeepSeek V4.1
    # Flash's experts (the target's and the DSpark draft's) at 8 ranks, where
    # they were benched and served; 4 ranks and other models keep the old
    # kernels. A set value (0: the old kernels) decides alone.
    module = _launch_module()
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
    for name in (
        "kFusedStage2MaxTokens",
        "kPipelinedDispatchMaxTokens",
        "kLogicalInterMaxTokens",
    ):
        monkeypatch.setattr(module, name, None)
    counts = (0, 1, 466, 582, 1024, 1025)
    for ranks, experts, top_k in ((8, 384, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        keys = {n: config.variant_key(n) for n in counts}
        on = ranks == 8
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        assert module.DecodeModesDefaultRows(adapter.Config) == (1024 if on else 0)
        for name in (
            "kFusedStage2MaxTokens",
            "kPipelinedDispatchMaxTokens",
            "kLogicalInterMaxTokens",
        ):
            monkeypatch.setattr(module, name, 0)
        old = {n: config.variant_key(n) for n in counts}
        assert all("/f12" not in k[1] and "/pd" not in k[1] for k in old.values())
        for n in counts:
            suffix = "/f12/pd/li" if on and 0 < n <= 1024 else ""
            assert keys[n] == (old[n][0], old[n][1] + suffix, *old[n][2:]), (ranks, n)
            tile = module.MegaMoEStage2Tile(solution, n)
            assert tile in ("m32", "m64")
        # an explicit bound applies at any rank count
        for name in (
            "kFusedStage2MaxTokens",
            "kPipelinedDispatchMaxTokens",
            "kLogicalInterMaxTokens",
        ):
            monkeypatch.setattr(module, name, 1024)
        assert config.variant_key(466)[1] == old[466][1] + "/f12/pd/li"
        for name in (
            "kFusedStage2MaxTokens",
            "kPipelinedDispatchMaxTokens",
            "kLogicalInterMaxTokens",
        ):
            monkeypatch.setattr(module, name, None)
    # the fused combine stays opt-in: the default's fused calls keep the
    # combine's own launch
    monkeypatch.setattr(module, "kFusedCombine", False)
    config = _config(8, 384, 6, 4096)
    solution = config._solution_id_for_tokens(466)
    assert module.MegaMoEStage2Tile(solution, 466) == "fused"


def test_combine_switches_stay_opt_in_over_the_decode_modes_default(monkeypatch) -> None:
    # TOKENSPEED_PETIT_FUSED_COMBINE=2 stays opt-in where the decode modes are
    # on by default (DSv4.1 Flash at 8 ranks, every decode-mode variable
    # unset): unset, a call of 1..1,024 rows takes f12pdli with the
    # combine's own launch; read from the environment it acts on top of the
    # default. TOKENSPEED_PETIT_COMBINE_ZERO_FILLER=1 (pinned off here; its
    # default is test_served_switches_on_by_default_for_dsv41_flash_at_8_ranks's)
    # acts on top of the default too.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    for name, read, on in (
        ("TOKENSPEED_PETIT_FUSED_COMBINE", module._finish_combine, "2"),
    ):
        monkeypatch.delenv(name, raising=False)
        assert read() is False
        monkeypatch.setenv(name, on)
        assert read() is True
        monkeypatch.setenv(name, "0")
        assert read() is False
    monkeypatch.delenv("TOKENSPEED_PETIT_FUSED_COMBINE", raising=False)
    assert module._fused_combine() is False
    monkeypatch.setenv("TOKENSPEED_PETIT_FUSED_COMBINE", "2")
    assert module._fused_combine() is True
    for name in (
        "kFusedStage2MaxTokens",
        "kPipelinedDispatchMaxTokens",
        "kLogicalInterMaxTokens",
    ):
        monkeypatch.setattr(module, name, None)
    counts = (0, 1, 466, 582, 1024, 1025)
    for ranks in (8, 4):
        on = ranks == 8
        config = _config(ranks, 384, 6, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        # unset: the default's kernels only
        keys = {n: config.variant_key(n) for n in counts}
        for n in counts:
            assert "/f12c" not in keys[n][1]
            assert keys[n][1].endswith("/f12/pd/li") == (on and 0 < n <= 1024)
        assert not adapter.FinishCombine(466)
        assert not adapter.CombineZeroFiller(466, True)
        assert ops.mega_moe_combine_zero_filler() is False
        assert module.MegaMoEStage2Tile(solution, 466) == ("fused" if on else "m32")
        # the zero filler on top: every reduced call, the same variant keys
        monkeypatch.setattr(module, "kCombineZeroFiller", True)
        assert ops.mega_moe_combine_zero_filler() is True
        assert {n: config.variant_key(n) for n in counts} == keys
        assert adapter.CombineZeroFiller(466, True)
        assert not adapter.CombineZeroFiller(466, False)
        assert module.MegaMoEStage2Tile(solution, 466) == ("fused" if on else "m32")
        # FUSED_COMBINE=2 on top: the default's fused calls end with the
        # finish handoff (f12cf); the others keep their kernels
        monkeypatch.setattr(module, "kFusedCombine", True)
        monkeypatch.setattr(module, "kFinishCombine", True)
        for n in counts:
            fused = on and 0 < n <= 1024
            assert adapter.FinishCombine(n) == fused
            expected = keys[n][1].replace("/f12/", "/f12cf/") if fused else keys[n][1]
            assert config.variant_key(n) == (keys[n][0], expected, *keys[n][2:])
        assert module.MegaMoEStage2Tile(solution, 466) == (
            "fused_finish" if on else "m32"
        )
        for name in ("kFusedCombine", "kFinishCombine", "kCombineZeroFiller"):
            monkeypatch.setattr(module, name, False)


def test_stage2_share_w2_switch(monkeypatch) -> None:
    # TOKENSPEED_PETIT_STAGE2_SHARE_W2=N: calls of 1..N rows a rank whose
    # stage two TOKENSPEED_PETIT_FUSED_STAGE2 fuses into an eight-wave
    # stage-1 tile take tickets of two blocks of one expert by two W2 tiles,
    # a stage-1 kernel of its own (/w2) that startup must compile; every
    # other call, and every call with the switch off, keeps its kernels.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.delenv("TOKENSPEED_PETIT_STAGE2_SHARE_W2", raising=False)
    # unset: the decode modes' default (None)
    assert module._stage2_share_w2_max_tokens() is None
    for value, rows in (("0", 0), ("", 0), ("1024", 1024)):
        monkeypatch.setenv("TOKENSPEED_PETIT_STAGE2_SHARE_W2", value)
        assert module._stage2_share_w2_max_tokens() == rows
    monkeypatch.setenv("TOKENSPEED_PETIT_STAGE2_SHARE_W2", "-1")
    with pytest.raises(ValueError):
        module._stage2_share_w2_max_tokens()
    counts = (0, 1, 255, 256, 466, 582, 1024, 1025)
    for name in (
        "kFusedStage2MaxTokens",
        "kPipelinedDispatchMaxTokens",
        "kLogicalInterMaxTokens",
    ):
        monkeypatch.setattr(module, name, None)
    for ranks, experts, top_k in ((8, 384, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        keys = {n: config.variant_key(n) for n in counts}
        monkeypatch.setattr(module, "kStage2ShareW2MaxTokens", 1024)
        for n in counts:
            # the decode modes' default fuses 1..1,024 rows at 8 ranks; the
            # eight-wave stage-1 tile (m64_w8) takes the shared tickets
            fused = ranks == 8 and 0 < n <= 1024
            w8 = adapter.Stage1Tile(n)[1]
            share = fused and w8
            assert adapter.ShareW2(n) == share, (ranks, experts, n)
            assert ops.mega_moe_stage2_share_w2(solution, n) == share
            expected = (
                keys[n][1].replace("/f12/", "/f12/w2/") if share else keys[n][1]
            )
            assert config.variant_key(n) == (keys[n][0], expected, *keys[n][2:])
            # the stage-2 tile name keeps naming the fused launch
            assert module.MegaMoEStage2Tile(solution, n) == (
                "fused" if fused else "m32"
            )
        # the fused combine's launches take it too (f12c, f12cf)
        monkeypatch.setattr(module, "kFusedCombine", True)
        monkeypatch.setattr(module, "kFinishCombine", True)
        for n in counts:
            share = ranks == 8 and 0 < n <= 1024 and adapter.Stage1Tile(n)[1]
            assert ("/f12cf/w2/" in config.variant_key(n)[1]) == bool(share)
        monkeypatch.setattr(module, "kFusedCombine", False)
        monkeypatch.setattr(module, "kFinishCombine", False)
        monkeypatch.setattr(module, "kStage2ShareW2MaxTokens", 0)
        assert {n: config.variant_key(n) for n in counts} == keys
    # The kernels: only the fused eight-wave stage-1 kernel changes.
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    for combine in ({}, {"fuse_combine": True}, {"fuse_combine": True, "finish_combine": True}):
        f1, f2, fc = adapter.Kernels(True, True, True, True, fuse_stage2=True, **combine)
        s1, s2, sc = adapter.Kernels(
            True, True, True, True, fuse_stage2=True, share_w2=True, **combine
        )
        assert s1.kShareW2 and not f1.kShareW2
        assert s1.cache_key != f1.cache_key
        assert (s2.cache_key, sc.cache_key) == (f2.cache_key, fc.cache_key)
        assert s1.kStage2Wide and s1.kNumWarps == 8
        # both blocks' staged inputs fit stage one's LDS union, unchanged
        assert s1.kComputeWords >= 2 * s1.Stage2Input.kInputShmWords
        assert s1.kShmWords == f1.kShmWords
        assert s1.Stage2Epilogue.cache_key == f1.Stage2Epilogue.cache_key
        # a pair of 32-row blocks is one 64-row stage-1 tile's rows
        assert s1.kRoutesPerBlock == 2 * s1.kStage2BlockRows == 64
    # share_w2 without the fused stage two is not built by Kernels, and the
    # kernel refuses it without an eight-wave fused stage two
    b1, _, _ = adapter.Kernels(True, True, True, True, share_w2=True)
    assert not b1.kFuseStage2 and not getattr(b1, "kShareW2", False)
    with pytest.raises(AssertionError):
        module.MegaMoETwoStageCommComputeKernel(adapter.Config, True, kShareW2=True)
    with pytest.raises(AssertionError):
        module.MegaMoETwoStageCommComputeKernel(
            adapter.Config, True, kFuseStage2=True, kShareW2=True
        )


def test_push_lists_ahead_switch(monkeypatch) -> None:
    # TOKENSPEED_PETIT_PUSH_LISTS_AHEAD=N: calls of 1..N rows a rank whose
    # dispatch TOKENSPEED_PETIT_PIPELINED_DISPATCH pipelines push each
    # producer's lists back to back, a stage-1 kernel of its own (/la) that
    # startup must compile; every other call, and every call with the switch
    # off, keeps its kernels.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.delenv("TOKENSPEED_PETIT_PUSH_LISTS_AHEAD", raising=False)
    assert module._push_lists_ahead_max_tokens() == 0
    for value, rows in (("0", 0), ("", 0), ("1024", 1024)):
        monkeypatch.setenv("TOKENSPEED_PETIT_PUSH_LISTS_AHEAD", value)
        assert module._push_lists_ahead_max_tokens() == rows
    monkeypatch.setenv("TOKENSPEED_PETIT_PUSH_LISTS_AHEAD", "-1")
    with pytest.raises(ValueError):
        module._push_lists_ahead_max_tokens()
    counts = (0, 1, 255, 256, 466, 582, 1024, 1025)
    for name in (
        "kFusedStage2MaxTokens",
        "kPipelinedDispatchMaxTokens",
        "kLogicalInterMaxTokens",
    ):
        monkeypatch.setattr(module, name, None)
    for ranks, experts, top_k in ((8, 384, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        keys = {n: config.variant_key(n) for n in counts}
        monkeypatch.setattr(module, "kPushListsAheadMaxTokens", 1024)
        for n in counts:
            # the decode modes' default pipelines 1..1,024 rows at 8 ranks
            on = ranks == 8 and 0 < n <= 1024
            assert adapter.PushListsAhead(n) == on, (ranks, experts, n)
            assert ops.mega_moe_push_lists_ahead(solution, n) == on
            expected = keys[n][1].replace("/pd", "/pd/la") if on else keys[n][1]
            assert config.variant_key(n) == (keys[n][0], expected, *keys[n][2:])
        # with TOKENSPEED_PETIT_STAGE2_SHARE_W2 too: both suffixes
        monkeypatch.setattr(module, "kStage2ShareW2MaxTokens", 1024)
        key = config.variant_key(466)[1]
        if ranks == 8:
            assert "/pd/la" in key and ("/w2/" in key) == adapter.Stage1Tile(466)[1]
        monkeypatch.setattr(module, "kStage2ShareW2MaxTokens", 0)
        # a pipelined dispatch set explicitly: on below 64 experts a rank
        # only (a producer's lists are one 64-bit mask; EP4 holds 96)
        monkeypatch.setattr(module, "kPipelinedDispatchMaxTokens", 1024)
        assert adapter.PushListsAhead(466) == (experts // ranks < 64)
        monkeypatch.setattr(module, "kPipelinedDispatchMaxTokens", None)
        monkeypatch.setattr(module, "kPushListsAheadMaxTokens", 0)
        assert {n: config.variant_key(n) for n in counts} == keys
    # The kernels: only the stage-1 kernels' dispatch changes.
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    for m64, w8 in ((False, False), (True, False), (True, True)):
        for extra in ({}, {"fuse_stage2": True}, {"fuse_stage2": True, "fuse_combine": True}):
            p1, p2, pc = adapter.Kernels(True, m64, w8, True, pipelined_dispatch=True, **extra)
            a1, a2, ac = adapter.Kernels(
                True, m64, w8, True, pipelined_dispatch=True, lists_ahead=True, **extra
            )
            assert a1.TokenDispatch.kListsAhead and not p1.TokenDispatch.kListsAhead
            assert a1.TokenDispatch.kPipelinedDispatch
            assert a1.cache_key != p1.cache_key
            assert a1.TokenDispatch.cache_key != p1.TokenDispatch.cache_key
            assert (a2.cache_key, ac.cache_key) == (p2.cache_key, pc.cache_key)
            assert a1.kShmWords == p1.kShmWords
            assert a1.TokenDispatch.kShmWords == p1.TokenDispatch.kShmWords
    # lists_ahead without the pipelined dispatch is not built by Kernels, and
    # the dispatch refuses it
    b1, _, _ = adapter.Kernels(True, True, True, True, lists_ahead=True)
    assert not b1.TokenDispatch.kListsAhead
    with pytest.raises(AssertionError):
        type(b1.TokenDispatch)(adapter.Config, True, False, False, True)


def test_weight_policy_switch(monkeypatch) -> None:
    # TOKENSPEED_PETIT_WEIGHT_POLICY=N: calls of 1..N rows a rank whose stage
    # two TOKENSPEED_PETIT_FUSED_STAGE2 fuses pick each ticket's weight-load
    # cache policy from its expert's block count, a stage-1 kernel of its
    # own (/wp) that startup must compile; every other call, and every call
    # with the switch off, keeps its kernels.
    module = _launch_module()
    from lib.gemm.rocm.intrinsics import BufferResource
    from lib.tal.device import _CompileTimeView
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.delenv("TOKENSPEED_PETIT_WEIGHT_POLICY", raising=False)
    # unset: the decode modes' default (None)
    assert module._weight_policy_max_tokens() is None
    for value, rows in (("0", 0), ("", 0), ("1024", 1024)):
        monkeypatch.setenv("TOKENSPEED_PETIT_WEIGHT_POLICY", value)
        assert module._weight_policy_max_tokens() == rows
    monkeypatch.setenv("TOKENSPEED_PETIT_WEIGHT_POLICY", "-1")
    with pytest.raises(ValueError):
        module._weight_policy_max_tokens()
    counts = (0, 1, 255, 256, 466, 582, 1024, 1025)
    for name in (
        "kFusedStage2MaxTokens",
        "kPipelinedDispatchMaxTokens",
        "kLogicalInterMaxTokens",
    ):
        monkeypatch.setattr(module, name, None)
    for ranks, experts, top_k in ((8, 384, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        keys = {n: config.variant_key(n) for n in counts}
        monkeypatch.setattr(module, "kWeightPolicyMaxTokens", 1024)
        for n in counts:
            # the decode modes' default fuses (and pipelines) 1..1,024 rows
            # at 8 ranks, at every stage-1 tile
            on = ranks == 8 and 0 < n <= 1024
            assert adapter.WeightPolicy(n) == on, (ranks, experts, n)
            assert ops.mega_moe_weight_policy(solution, n) == on
            expected = keys[n][1].replace("/pd", "/wp/pd") if on else keys[n][1]
            assert config.variant_key(n) == (keys[n][0], expected, *keys[n][2:])
            assert module.MegaMoEStage2Tile(solution, n) == ("fused" if on else "m32")
        # with TOKENSPEED_PETIT_STAGE2_SHARE_W2 and the fused combine too
        monkeypatch.setattr(module, "kStage2ShareW2MaxTokens", 1024)
        monkeypatch.setattr(module, "kFusedCombine", True)
        monkeypatch.setattr(module, "kFinishCombine", True)
        if ranks == 8:
            key = config.variant_key(582)[1]
            w2 = "/w2" if adapter.Stage1Tile(582)[1] else ""
            assert f"/f12cf{w2}/wp/pd" in key, key
        for name in ("kFusedCombine", "kFinishCombine"):
            monkeypatch.setattr(module, name, False)
        monkeypatch.setattr(module, "kStage2ShareW2MaxTokens", 0)
        # off with the fused stage two off
        monkeypatch.setattr(module, "kFusedStage2MaxTokens", 0)
        assert not adapter.WeightPolicy(466)
        monkeypatch.setattr(module, "kFusedStage2MaxTokens", None)
        monkeypatch.setattr(module, "kWeightPolicyMaxTokens", 0)
        assert {n: config.variant_key(n) for n in counts} == keys
    # The kernels: only the fused stage-1 kernel changes, and its streamed
    # copy differs from it in the weight tiles' cache bits only.
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    for m64, w8 in ((False, False), (True, False), (True, True)):
        for extra in (
            {},
            {"share_w2": True},
            {"fuse_combine": True, "finish_combine": True, "zero_filler": True},
            {"pipelined_dispatch": True, "compute_inter": 2304},
        ):
            if "share_w2" in extra and not w8:
                continue
            f1, f2, fc = adapter.Kernels(True, m64, w8, True, fuse_stage2=True, **extra)
            p1, p2, pc = adapter.Kernels(
                True, m64, w8, True, fuse_stage2=True, weight_policy=True, **extra
            )
            assert p1.kWeightPolicy and not f1.kWeightPolicy
            assert not hasattr(f1, "Streamed")
            assert p1.cache_key != f1.cache_key
            assert (p2.cache_key, pc.cache_key) == (f2.cache_key, fc.cache_key)
            assert p1.kShmWords == f1.kShmWords
            # the cached tiles are the base kernel's
            for field in ("Stage1Tiles", "Stage1Op", "Stage2Tiles", "Stage2Epilogue"):
                assert getattr(p1, field).cache_key == getattr(f1, field).cache_key
            streamed = p1.Streamed
            assert not streamed.kWeightPolicy
            assert streamed.cache_key not in (p1.cache_key, f1.cache_key)
            for field in ("Stage1Tiles", "Stage2Tiles"):
                cached, nt = getattr(p1, field), getattr(streamed, field)
                assert cached.TileOps.kWeightLoadAux == BufferResource.kNone
                assert nt.TileOps.kWeightLoadAux == BufferResource.kNTBit
                assert nt.cache_key != cached.cache_key
                assert (
                    _CompileTimeView(nt).mangle() != _CompileTimeView(cached).mangle()
                )
                # the same tile shapes, weights and input
                assert nt.TileOps.Weight is cached.TileOps.Weight
                assert nt.TileOps.Input is cached.TileOps.Input
                assert nt.Config.kNumWarps == cached.Config.kNumWarps
                assert nt.Config.kGroupM == cached.Config.kGroupM
            assert type(streamed.Stage1Op) is type(p1.Stage1Op)
            assert streamed.Stage1Op.Tiles is streamed.Stage1Tiles
            # everything else is the kernel's own
            for field in (
                "Stage2Epilogue",
                "Scheduler",
                "Workspace",
                "TokenDispatch",
                "Input",
                "ActivationQuantizer",
                "Stage2Input",
            ):
                assert getattr(streamed, field) is getattr(p1, field)
            assert streamed.kShmWords == p1.kShmWords
    # weight_policy without the fused stage two is not built by Kernels, and
    # the kernel refuses it
    b1, _, _ = adapter.Kernels(True, True, True, True, weight_policy=True)
    assert not getattr(b1, "kWeightPolicy", False) and not hasattr(b1, "Streamed")
    with pytest.raises(AssertionError):
        module.MegaMoETwoStageCommComputeKernel(adapter.Config, True, kWeightPolicy=True)


def test_combine_reducers_switch(monkeypatch) -> None:
    # TOKENSPEED_PETIT_COMBINE_REDUCERS=R: the finish handoff's calls
    # (TOKENSPEED_PETIT_FUSED_COMBINE=2) wait and reduce in CTAs 0..R-1 only,
    # a stage-1 kernel of its own whose reducer's grid is R CTAs; the others
    # leave after their tickets. It splits no count class (startup compiles
    # the same counts); every other kernel, and every call with the switch
    # off or without =2, keeps its kernels.
    module = _launch_module()
    from lib.gemm.rocm.intrinsics import BufferResource

    monkeypatch.delenv("TOKENSPEED_PETIT_COMBINE_REDUCERS", raising=False)
    assert module._combine_reducers() == 0
    for value, reducers in (("0", 0), ("", 0), ("128", 128), ("8", 8), ("256", 256)):
        monkeypatch.setenv("TOKENSPEED_PETIT_COMBINE_REDUCERS", value)
        assert module._combine_reducers() == reducers
    for value in ("-8", "100", "1"):
        monkeypatch.setenv("TOKENSPEED_PETIT_COMBINE_REDUCERS", value)
        with pytest.raises(ValueError):
            module._combine_reducers()
    counts = (0, 1, 466, 582, 1024, 1025)
    for name in (
        "kFusedStage2MaxTokens",
        "kPipelinedDispatchMaxTokens",
        "kLogicalInterMaxTokens",
    ):
        monkeypatch.setattr(module, name, None)
    for ranks, experts, top_k in ((8, 384, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        token_counts = config.variant_token_counts()
        monkeypatch.setattr(module, "kCombineReducers", 128)
        # without FUSED_COMBINE=2 it does nothing
        assert all(adapter.CombineReducers(n) == 0 for n in counts)
        monkeypatch.setattr(module, "kFusedCombine", True)
        monkeypatch.setattr(module, "kFinishCombine", True)
        keys = {n: config.variant_key(n) for n in counts}
        for n in counts:
            # the decode modes' default fuses 1..1,024 rows at 8 ranks
            fused = ranks == 8 and 0 < n <= 1024
            assert adapter.CombineReducers(n) == (128 if fused else 0), (ranks, n)
        # the same count classes and keys with the switch off
        monkeypatch.setattr(module, "kCombineReducers", 0)
        assert all(adapter.CombineReducers(n) == 0 for n in counts)
        assert {n: config.variant_key(n) for n in counts} == keys
        assert config.variant_token_counts() == token_counts
        monkeypatch.setattr(module, "kFusedCombine", False)
        monkeypatch.setattr(module, "kFinishCombine", False)
    # The kernels: only the finish handoff's stage-1 kernel changes.
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    system = BufferResource.kSC0Bit | BufferResource.kSC1Bit
    for m64, w8 in ((False, False), (True, False), (True, True)):
        for reduce in (True, False):
            for extra in (
                {},
                {"zero_filler": True},
                {"zero_filler": True, "share_w2": w8, "pipelined_dispatch": True},
            ):
                kw = dict(fuse_stage2=True, fuse_combine=True, finish_combine=True)
                f1, f2, fc = adapter.Kernels(True, m64, w8, reduce, **kw, **extra)
                r1, r2, rc = adapter.Kernels(
                    True, m64, w8, reduce, **kw, combine_reducers=128, **extra
                )
                assert f1.kCombineReducers == 0 and r1.kCombineReducers == 128
                assert r1.cache_key != f1.cache_key
                assert (r2.cache_key, rc.cache_key) == (f2.cache_key, fc.cache_key)
                # the reducer's grid: 128 CTAs of the launch's 256, the same
                # threads and reduce mode; the default's is the launch's
                assert f1.Reducer.kNumSMs == f1.kNumSMs == r1.kNumSMs == 256
                assert r1.Reducer.kNumSMs == 128
                assert r1.Reducer.kThreads == f1.Reducer.kThreads == r1.kThreads
                assert r1.Reducer.kReduceRoutes == reduce
                assert r1.Reducer.cache_key != f1.Reducer.cache_key
                # the protocol is the finish handoff's: its returns, its
                # count slot and tiles a ticket, its zero filler
                assert r1.kFinishCombine and r1.kFuseCombine
                assert r1.Stage2Epilogue.kReturnStoreAux == system
                assert r1.Stage2Epilogue.cache_key == f1.Stage2Epilogue.cache_key
                assert r1.kFinishTicketSlot == f1.kFinishTicketSlot
                assert r1.kStage2TicketTiles == f1.kStage2TicketTiles
                assert r1.kZeroFiller == f1.kZeroFiller
                assert r1.kShareW2 == f1.kShareW2
                assert r1.kShmWords == f1.kShmWords
            # combine_reducers without the finish handoff is not built by
            # Kernels: =1's fused combine and the unfused launch keep theirs
            for kw in ({"fuse_stage2": True}, {"fuse_stage2": True, "fuse_combine": True}):
                c1, _, _ = adapter.Kernels(True, m64, w8, reduce, **kw)
                d1, _, _ = adapter.Kernels(True, m64, w8, reduce, combine_reducers=128, **kw)
                assert d1.cache_key == c1.cache_key
                assert getattr(d1, "kCombineReducers", 0) == 0
    # the kernel refuses it without the finish handoff, off a multiple of the
    # eight work shards, or above the launch's CTAs
    for kw, reducers in (
        ({"kFuseStage2": True, "kFuseCombine": True}, 128),
        ({"kFuseStage2": True, "kFuseCombine": True, "kFinishCombine": True}, 100),
        ({"kFuseStage2": True, "kFuseCombine": True, "kFinishCombine": True}, 264),
    ):
        with pytest.raises(AssertionError):
            module.MegaMoETwoStageCommComputeKernel(
                adapter.Config, True, kCombineReducers=reducers, **kw
            )


# TOKENSPEED_PETIT_STAGE2_SHARE_W2, TOKENSPEED_PETIT_WEIGHT_POLICY and
# TOKENSPEED_PETIT_COMBINE_ZERO_FILLER as they were served together with the
# decode modes for a hang-free hour (each named explicitly).
_SERVED_SWITCHES = {
    "kStage2ShareW2MaxTokens": 1024,
    "kWeightPolicyMaxTokens": 1024,
    "kCombineZeroFiller": True,
}
# Their old paths (=0), the kernels before they were on by default.
_OLD_SWITCHES = {
    "kStage2ShareW2MaxTokens": 0,
    "kWeightPolicyMaxTokens": 0,
    "kCombineZeroFiller": False,
}
_DECODE_MODE_BOUNDS = (
    "kFusedStage2MaxTokens",
    "kPipelinedDispatchMaxTokens",
    "kLogicalInterMaxTokens",
)


def _call_choices(module, adapter, config, n, reduce_routes):
    # Everything Invoke reads to pick a call's kernels (its Kernels keywords,
    # tiles and launches), the caller's zeroing, and the variant key startup
    # compiles by.
    return (
        adapter.Stage1Tile(n),
        adapter.Stage2M64(n),
        adapter.FusedStage2(n),
        adapter.ShareW2(n),
        adapter.WeightPolicy(n),
        adapter.FusedCombine(n),
        adapter.FinishCombine(n),
        adapter.CombineReducers(n),
        adapter.CombineZeroFiller(n, reduce_routes),
        adapter.PipelinedDispatch(n),
        adapter.PushListsAhead(n),
        adapter.ComputeInterDim(n, 2304),
        config.variant_key(n, reduce_routes=reduce_routes),
    )


@pytest.mark.parametrize(
    "name,read",
    [
        ("TOKENSPEED_PETIT_STAGE2_SHARE_W2", "_stage2_share_w2_max_tokens"),
        ("TOKENSPEED_PETIT_WEIGHT_POLICY", "_weight_policy_max_tokens"),
        ("TOKENSPEED_PETIT_COMBINE_ZERO_FILLER", "_combine_zero_filler"),
    ],
)
def test_served_switches_read_unset_as_the_default(monkeypatch, name, read) -> None:
    # Unset, each reads None (the configuration's default); set, its value:
    # the row bounds' empty value and 0, and the zero filler's every value
    # but 1, being the old kernels.
    read = getattr(_launch_module(), read)
    monkeypatch.delenv(name, raising=False)
    assert read() is None
    if name.endswith("ZERO_FILLER"):
        for value, on in (("1", True), ("0", False), ("", False), ("2", False)):
            monkeypatch.setenv(name, value)
            assert read() is on
        return
    for value, rows in (("0", 0), ("", 0), ("1024", 1024), ("466", 466)):
        monkeypatch.setenv(name, value)
        assert read() == rows
    monkeypatch.setenv(name, "-1")
    with pytest.raises(ValueError):
        read()


def test_served_switches_on_by_default_for_dsv41_flash_at_8_ranks(monkeypatch) -> None:
    # Unset, TOKENSPEED_PETIT_STAGE2_SHARE_W2 and TOKENSPEED_PETIT_WEIGHT_POLICY
    # take the decode modes' default bound (1,024 rows a rank of DeepSeek V4.1
    # Flash's experts at 8 ranks: the target's 384 experts, its 416 slots with
    # 32 replicas and the DSpark draft's 128) and TOKENSPEED_PETIT_COMBINE_ZERO_FILLER
    # the decode modes' configurations, so every call there picks exactly the
    # kernels, tiles and zeroing of the three named as they were served
    # (STAGE2_SHARE_W2=1024 WEIGHT_POLICY=1024 COMBINE_ZERO_FILLER=1) and
    # startup compiles the same variants. 0 restores each old path alone; 4
    # ranks and other models keep the old kernels.
    module = _launch_module()
    from tokenspeed_kernel.ops.moe import gluon
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    def pin(values):
        for name, value in values.items():
            monkeypatch.setattr(module, name, value)

    unset = dict.fromkeys(_SERVED_SWITCHES)
    pin(dict.fromkeys(_DECODE_MODE_BOUNDS))
    assert module.CombineZeroFillerOn(None, 8, 5120, 2560)
    for ranks, hidden, inter in (
        (4, 5120, 2560),  # DSv4.1 Flash at EP4
        (8, 7168, 3072),  # DeepSeek V4
        (8, 2880, 3072),  # gpt-oss-120b
    ):
        assert not module.CombineZeroFillerOn(None, ranks, hidden, inter)
        assert module.CombineZeroFillerOn(True, ranks, hidden, inter)
    for ranks, experts, top_k in ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6)):
        on = ranks == 8
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        caller = SimpleNamespace(world_size=ranks, model_dim=5120, inter_dim=2560)
        counts = range(config.max_tokens_per_rank + 1)
        choices = {}
        for label, values in (
            ("unset", unset),
            ("served", _SERVED_SWITCHES),
            ("old", _OLD_SWITCHES),
        ):
            pin(values)
            choices[label] = {
                (n, r): _call_choices(module, adapter, config, n, r)
                for n in counts
                for r in (True, False)
            }
            choices[label, "counts"] = (
                config.variant_token_counts(),
                config.variant_token_counts(reduce_routes=False),
            )
            choices[label, "caller"] = (
                gluon._combine_zero_filler_on(caller),
                ops.mega_moe_combine_zero_filler(ranks, 5120, 2560),
            )
        # unset at 8 ranks: what the served set picks, at every row count
        # and for reduced and route calls; elsewhere what the old paths pick
        same = "served" if on else "old"
        assert choices["unset"] == choices[same], (ranks, experts)
        assert choices["unset", "counts"] == choices[same, "counts"]
        assert choices["unset", "caller"] == ((True, True) if on else (False, False))
        assert choices["served", "caller"] == (True, True)
        assert choices["old", "caller"] == (False, False)
        if on:
            # the served kernels: f12 with /w2 at the eight-wave tile and /wp
            for n in (1, 255, 256, 466, 582, 1024, 1025):
                key = choices["unset"][n, True][-1][1]
                old = choices["old"][n, True][-1][1]
                fused = 0 < n <= 1024
                w2 = "/w2" if fused and adapter.Stage1Tile(n)[1] else ""
                wp = "/wp" if fused else ""
                assert key == old.replace("/f12", "/f12" + w2 + wp), (n, key, old)
                assert ("/f12/" in old) == fused
            assert choices["old"] != choices["served"]
        # 0 restores each old path alone, the other two keeping the default
        for name in _SERVED_SWITCHES:
            pin(unset)
            monkeypatch.setattr(module, name, _OLD_SWITCHES[name])
            for n in (0, 1, 466, 582, 1024, 1025):
                got = _call_choices(module, adapter, config, n, True)
                for index, field in (
                    (3, "kStage2ShareW2MaxTokens"),
                    (4, "kWeightPolicyMaxTokens"),
                    (8, "kCombineZeroFiller"),
                ):
                    source = "old" if field == name else ("served" if on else "old")
                    assert got[index] == choices[source][n, True][index], (name, n)
        pin(unset)
    # unset, the module's flag needs the configuration it is asked about
    with pytest.raises(ValueError):
        ops.mega_moe_combine_zero_filler()
    pin(_SERVED_SWITCHES)
    assert ops.mega_moe_combine_zero_filler() is True
    pin(_OLD_SWITCHES)
    assert ops.mega_moe_combine_zero_filler() is False
