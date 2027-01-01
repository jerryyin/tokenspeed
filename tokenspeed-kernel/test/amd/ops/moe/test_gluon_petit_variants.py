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
def _petit_switches_off(monkeypatch):
    # The enumerations below are main's path's: pin Petit's forcing switches
    # off whatever the environment sets; a test that needs a table or a mode
    # sets it.
    module = _launch_module()
    for switch in (
        "kDecodeModesForced",
        "kShareW2Forced",
        "kShareInputForced",
        "kReadyTilesForced",
        "kFusedPromptForced",
        "kDecodeCombineForced",
        "kDecodeReturnsForced",
        "kPromptLogicalWidthForced",
        "kPromptStage2Forced",
        "kPromptRouteI8Forced",
        "kPromptCombineForced",
        "kPromptStage1M128Forced",
        "kPromptEarlyStage2Forced",
    ):
        monkeypatch.setattr(module, switch, False)
    monkeypatch.setattr(
        module, "kPromptEarlyStage2Set", module.kPromptEarlyStage2DefaultSet
    )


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


def test_petit_decode_regions_rows_and_probes() -> None:
    # PETIT_DECODE_REGIONS: gfx950, EP8, DeepSeek V4.1 Flash's three Petit
    # geometries, 1-1,024 rows a rank; every row cites its evidence, and the
    # boundary probes reach one past each edge and another platform.
    module = _launch_module()
    table = module.PETIT_DECODE_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_DECODE_MODES"
    assert table.implementations == ("decode_modes",)
    assert {row.shape for row in table.rows} == {
        (384, 6, 5120, 2560),
        (416, 6, 5120, 2560),
        (128, 3, 5120, 2560),
    }
    assert all(row.evidence and row.layout == "ep8" for row in table.rows)
    probes = {}
    for key, impl in table.boundary_probes():
        probes.setdefault((key.platform, key.rows), set()).add(impl)
    assert probes == {
        ("gfx950", 1): {"decode_modes"},
        ("gfx950", 0): {module.MAIN},
        ("gfx950", 1024): {"decode_modes"},
        ("gfx950", 1025): {module.MAIN},
        ("not-gfx950", 1): {module.MAIN},
    }


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
def test_petit_decode_modes_switch_values(value, forced) -> None:
    module = _launch_module()
    table = module.PETIT_DECODE_REGIONS
    assert table.forced({table.switch: value}) is forced
    assert table.forced({}) is None
    for bad in ("1024", "on", "-1"):
        with pytest.raises(ValueError, match="TOKENSPEED_PETIT_DECODE_MODES"):
            table.forced({table.switch: bad})


_SERVED_DECODE_ROWS = (1, 276, 426, 466, 492, 570, 582, 654, 762, 1024)


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("forced", (None, True, False))
def test_petit_decode_modes_follow_the_region(
    monkeypatch, ranks, experts, top_k, forced
) -> None:
    # With the switch unset, EP8 calls of DeepSeek V4.1 Flash's geometries
    # take the decode modes at 1-1,024 rows a rank (the served decode graphs:
    # 46-127 requests, 276-762 rows), and every other call (no rows, more
    # than 1,024, EP4) launches main's kernels; "1" takes them at every call
    # of at least one row, "0" at none.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", forced)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    for n in (0, *_SERVED_DECODE_ROWS, 1025, 8192, 32768):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        if forced is None:
            on = ranks == 8 and 0 < n <= 1024
        else:
            on = bool(forced) and n > 0
        assert adapter.DecodeModes(n) is on, n
        assert config.decode_modes(n) is on, n
        assert ops.mega_moe_decode_modes(solution, n) is on
        assert adapter.FusedStage2(n) is on
        assert adapter.PipelinedDispatch(n) is on
        assert module.MegaMoEStage2Tile(solution, n) == ("fused" if on else "m32")
        assert adapter.ComputeInterDim(n, 2304) == (2304 if on else 0)
        suffix = "/f12/pd/li" if on else ""
        tile = module.MegaMoEStage1Tile(solution, n)
        assert config.variant_key(n, reduce_routes=True)[1] == tile + suffix


def test_petit_decode_modes_keep_main_at_every_main_probe(monkeypatch) -> None:
    # The off-region check from the table: every boundary probe whose verdict
    # is main launches main's kernels with the switch unset (an adapter keyed
    # at the probe), and every probe inside launches the decode modes.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    probes = list(module.PETIT_DECODE_REGIONS.boundary_probes())
    assert sum(impl == module.MAIN for _, impl in probes) == 9
    for key, impl in probes:
        monkeypatch.setattr(adapter, "RegionKey", lambda n, key=key: key)
        assert adapter.DecodeModes(key.rows) is (
            impl != module.MAIN and key.rows > 0
        ), key


def test_decode_modes_name_their_variants(monkeypatch) -> None:
    # The decode modes: calls of 1..1,024 rows a rank launch stage one with
    # stage two inside (/f12), a pipelined dispatch (/pd) and, for weights
    # padded past their logical width (DSv4.1: 2,304 of 2,560), only the
    # logical columns (/li): stage-1 (and stage-2) kernels of their own that
    # startup must compile. A config without a narrower logical width keeps
    # its other keys.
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
    for key in base_keys.values():
        assert "/f12" not in key[1] and "/pd" not in key[1] and "/li" not in key[1]
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    for n, key in base_keys.items():
        on = 0 < n <= 1024
        assert config.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + ("/f12/pd/li" if on else ""),
            *key[2:],
        )
        assert padded.variant_key(n, reduce_routes=True) == (
            key[0],
            key[1] + ("/f12/pd" if on else ""),
            *key[2:],
        )
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(base_counts) <= set(counts) and 1025 in counts
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    assert {
        config.variant_key(n, reduce_routes=True) for n in range(0, 4097, 13)
    } <= keys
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


class _RecordedLaunch:
    """A launch stand-in recording each launch's keywords (compile or not)."""

    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def warmup(self, *args, **kwargs):
        self.launches.append((self.name, kwargs))

    def __getitem__(self, grid):
        return self.warmup


def _record_grid_launches(module, monkeypatch, *, live_rows, include_early):
    """Record each launch's name, grid, positional arguments and keywords."""
    import contextlib

    import lib.streams
    import torch

    launches = []

    class _GridLaunch(_RecordedLaunch):
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                self.launches.append((self.name, grid, args, kwargs))

            return launch

    names = (
        "MegaMoEStage1",
        "MegaMoEStage12",
        "MegaMoEStage12Combine",
        "MegaMoEStage2",
        "MegaMoECombine",
    )
    if include_early:
        names += ("MegaMoEStage1Early",)
    for name in names:
        monkeypatch.setattr(module, name, _GridLaunch(name, launches))
    monkeypatch.setattr(module, "MegaMoELiveRows", lambda device: live_rows)
    monkeypatch.setattr(lib.streams, "native_stream", lambda stream, device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    return launches


def _launch_params(module, C, num_tokens, *, reduce_routes, round_rows):
    rows = object()
    return module.MegaMoEParams(
        out=rows,
        output_row_stride=C.kHiddenSize,
        w13=rows,
        w2=rows,
        scales_w13=rows,
        scales_w2=rows,
        input_tokens=rows,
        input_topk_ids=rows,
        input_topk_weights=rows,
        num_tokens=num_tokens,
        hidden_size=C.kComputeHiddenSize,
        inter_dim=C.kInterDim,
        w13_bias=None,
        w2_bias=None,
        workspace=SimpleNamespace(device=None),
        rank=0,
        reduce_routes=reduce_routes,
        round_rows=round_rows,
    )


@pytest.mark.parametrize("ranks", (4, 8))
@pytest.mark.parametrize("num_tokens", (1, 466, 600, 1024))
@pytest.mark.parametrize("fused", (False, True))
def test_every_stage_launch_reserves_its_lds(
    monkeypatch, ranks, num_tokens, fused
) -> None:
    # The stages address their LDS through raw addresses, so every stage
    # launch must request its storage (llvm_fn_attrs=raw_lds_attrs, #4809) or
    # it launches without LDS. The fused stage-1/2 launch runs stage two's
    # tickets in the same LDS: it reserves the larger of both stages'.
    import contextlib

    import lib.streams
    import torch

    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", fused)
    launches = []
    for name in ("MegaMoEStage1", "MegaMoEStage12", "MegaMoEStage2", "MegaMoECombine"):
        monkeypatch.setattr(module, name, _RecordedLaunch(name, launches))
    monkeypatch.setattr(module, "MegaMoELiveRows", lambda device: None)
    monkeypatch.setattr(lib.streams, "native_stream", lambda stream, device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    config = _config(ranks, 384, 6, 4096)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    params = _launch_params(module, C, num_tokens, reduce_routes=True, round_rows=None)
    assert adapter.Invoke(params, compile_only=True) == 0
    stage1, stage2, _ = adapter.Kernels(
        True,
        *adapter.Stage1Tile(num_tokens),
        True,
        **({"fuse_stage2": True} if fused else {}),
    )

    def lds_bytes(*kernels):
        return str((max(k.kShmWords for k in kernels) + 3) // 4 * 16)

    expected = (
        [("MegaMoEStage12", lds_bytes(stage1, stage2))]
        if fused
        else [
            ("MegaMoEStage1", lds_bytes(stage1)),
            ("MegaMoEStage2", lds_bytes(stage2)),
        ]
    )
    stages = [(n, kw) for n, kw in launches if n != "MegaMoECombine"]
    assert [n for n, _ in stages] == [n for n, _ in expected]
    for (name, kwargs), (_, size) in zip(stages, expected):
        assert kwargs["llvm_fn_attrs"] == (("amdgpu-lds-size", size),), name
        assert int(size) >= 16 * 1024, name
    assert [n for n, _ in launches][-1] == "MegaMoECombine"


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


def test_logical_inter_kernels_compute_the_logical_columns() -> None:
    module = _launch_module()
    for ranks, experts, top_k in ((8, 384, 6), (4, 384, 6), (8, 128, 3)):
        config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
        for tokens in (466, 1164):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(tokens))
            for m64, w8 in ((False, False), (True, False), (True, True)):
                for extra in (
                    {},
                    {"fuse_stage2": True},
                    {"fuse_stage2": True, "pipelined_dispatch": True},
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
                    for flag in ("kFuseStage2", "kStage2Wide"):
                        assert getattr(l1, flag) == getattr(b1, flag)
                        assert getattr(l2, flag) == getattr(b2, flag)
                    assert (
                        l1.TokenDispatch.kPipelinedDispatch
                        == b1.TokenDispatch.kPipelinedDispatch
                    )


def _prompt_region(table, ranks, experts, top_k, n) -> bool:
    # Read the data independently of the adapter's RegionKey and resolve.
    return any(
        row.layout == f"ep{ranks}"
        and tuple(row.shape) == (experts, top_k, 5120, 2560)
        and n in row.rows
        for row in table.rows
    )


def _assert_prompt_regions(module, table, implementation):
    assert table.forced_impl == implementation
    assert table.implementations == ((implementation,) if table.rows else ())
    assert {row.shape for row in table.rows} <= {
        (384, 6, 5120, 2560),
        (416, 6, 5120, 2560),
    }
    assert all(
        row.evidence
        and row.layout == "ep8"
        and row.platform == "gfx950"
        and row.rows.lo >= 1025
        and row.rows.hi is not None
        and row.rows.hi <= 32768
        for row in table.rows
    )
    decode = module.PETIT_DECODE_REGIONS
    assert all(
        not a.overlaps(b) for a in table.rows for b in decode.rows
    ), "the prompt rows' table starts above the decode modes' rows"
    probes = {}
    for key, impl in table.boundary_probes():
        probes.setdefault((key.platform, key.shape, key.rows), set()).add(impl)
    expected = {}
    for row in table.rows:
        lo, hi, shape = row.rows.lo, row.rows.hi, tuple(row.shape)
        expected[("gfx950", shape, lo)] = {implementation}
        expected[("gfx950", shape, lo - 1)] = {module.MAIN}
        expected[("gfx950", shape, hi)] = {implementation}
        expected[("gfx950", shape, hi + 1)] = {module.MAIN}
        expected[("not-gfx950", shape, lo)] = {module.MAIN}
    assert probes == expected


def _assert_prompt_switch(table, value, forced, invalid_number, switch):
    assert table.forced({table.switch: value}) is forced
    assert table.forced({}) is None
    for bad in (invalid_number, "on", "-1"):
        with pytest.raises(ValueError, match=switch):
            table.forced({table.switch: bad})


def _prompt_probes(module, monkeypatch, table):
    # Exercise the real adapter with each boundary key, including the three
    # main-path probes per row (below, above and on another platform).
    config = _config(8, 384, 6, 32768, logical_inter_dim=2304)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
    probes = list(table.boundary_probes())
    assert sum(impl == module.MAIN for _, impl in probes) == 3 * len(table.rows)
    for key, impl in probes:
        monkeypatch.setattr(adapter, "RegionKey", lambda n, key=key: key)
        yield adapter, key, impl


def test_petit_prompt_logical_width_regions_rows_and_probes() -> None:
    module = _launch_module()
    table = module.PETIT_PROMPT_LOGICAL_WIDTH_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_PROMPT_LOGICAL_WIDTH"
    _assert_prompt_regions(module, table, "logical_width")


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
def test_petit_prompt_logical_width_switch_values(value, forced) -> None:
    table = _launch_module().PETIT_PROMPT_LOGICAL_WIDTH_REGIONS
    _assert_prompt_switch(
        table, value, forced, "2304", "TOKENSPEED_PETIT_PROMPT_LOGICAL_WIDTH"
    )


_PROMPT_ROWS = (1025, 1164, 4096, 8192, 25568, 32768)


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, False))
@pytest.mark.parametrize("forced", (None, True, False))
def test_petit_prompt_logical_width_follows_the_region(
    monkeypatch, ranks, experts, top_k, decode, forced
) -> None:
    # With both switches unset, EP8 calls of the target's geometries compute
    # the logical 2,304 columns at 1-1,024 rows a rank with the decode modes
    # (fused stage two, pipelined dispatch) and at the rows this table holds
    # above them (stage two in its own launch, main's dispatch; none until
    # the EP8 screen). The draft's geometry, EP4, the empty call and every
    # row the table does not hold keep main's 2,560 columns above 1,024
    # rows. "1" narrows every call of at least one row the decode modes leave,
    # "0" none; the decode modes' own rows never change.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kPromptLogicalWidthForced", forced)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    padded = _config(ranks, experts, top_k, 32768)
    for n in (0, 1, 466, 1024, *_PROMPT_ROWS):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        decoding = (
            ranks == 8 and 0 < n <= 1024 if decode is None else bool(decode) and n > 0
        )
        in_region = _prompt_region(
            module.PETIT_PROMPT_LOGICAL_WIDTH_REGIONS, ranks, experts, top_k, n
        )
        prompt = (
            not decoding and n > 0 and (in_region if forced is None else bool(forced))
        )
        assert adapter.DecodeModes(n) is decoding, n
        assert adapter.PromptLogicalWidth(n) is prompt, n
        narrow = decoding or prompt
        assert adapter.ComputeInterDim(n, 2304) == (2304 if narrow else 0), n
        assert ops.mega_moe_compute_inter_dim(solution, n, 2304) == (
            2304 if narrow else 0
        )
        # The prompt rows keep stage two in its own launch and main's
        # dispatch: only the logical width's kernels (/li) are their own.
        assert module.MegaMoEStage2Tile(solution, n) == ("fused" if decoding else "m32")
        assert adapter.PipelinedDispatch(n) is decoding
        tile = module.MegaMoEStage1Tile(solution, n)
        suffix = "/f12/pd" if decoding else ""
        assert config.variant_key(n, reduce_routes=True)[1] == tile + suffix + (
            "/li" if narrow else ""
        ), n
        # Weights at their padded width (no logical width) compute every
        # column whatever the tables say.
        assert padded.variant_key(n, reduce_routes=True)[1] == tile + suffix, n


def test_petit_prompt_logical_width_keeps_main_at_every_main_probe(
    monkeypatch,
) -> None:
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptLogicalWidthForced", None)
    table = module.PETIT_PROMPT_LOGICAL_WIDTH_REGIONS
    for adapter, key, impl in _prompt_probes(module, monkeypatch, table):
        decoding = adapter.DecodeModes(key.rows)
        assert adapter.PromptLogicalWidth(key.rows) is (
            impl != module.MAIN and not decoding
        ), key
        assert adapter.ComputeInterDim(key.rows, 2304) == (
            2304 if impl != module.MAIN or decoding else 0
        ), key


def test_petit_prompt_logical_width_variants_are_compiled(monkeypatch) -> None:
    # Startup compiles every variant a rank can launch (variant_token_counts):
    # with the table, the prompt rows' logical-width stage-1 and stage-2
    # kernels (/li without /f12) are among them at the target's EP8 geometry
    # where the table holds the row (main's kernels elsewhere), each prompt
    # row's key is one of them, and the decode modes' keys are unchanged.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    config = _config(8, 384, 6, 32768, logical_inter_dim=2304)
    monkeypatch.setattr(module, "kPromptLogicalWidthForced", False)
    main_keys = {n: config.variant_key(n, reduce_routes=True) for n in (1, 466, 1024)}
    main_counts = config.variant_token_counts(reduce_routes=True)
    monkeypatch.setattr(module, "kPromptLogicalWidthForced", None)
    table = module.PETIT_PROMPT_LOGICAL_WIDTH_REGIONS
    counts = config.variant_token_counts(reduce_routes=True)
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    for n, key in main_keys.items():
        assert config.variant_key(n, reduce_routes=True) == key
    for n in _PROMPT_ROWS:
        key = config.variant_key(n, reduce_routes=True)
        narrow = _prompt_region(table, 8, 384, 6, n)
        assert key in keys and key[1].endswith("/li") is narrow, n
        assert "/f12" not in key[1], n
    # Every prompt-row variant is its main variant, with /li where the table
    # holds the row: the same counts, the same producer geometry, stage-1
    # tile and Triton classes.
    solution = config._solution_id_for_tokens(4096)
    for n in counts:
        key = config.variant_key(n, reduce_routes=True)
        if n > 1024:
            tile = module.MegaMoEStage1Tile(solution, n)
            suffix = "/li" if _prompt_region(table, 8, 384, 6, n) else ""
            assert key[1] == tile + suffix, (n, key)
    assert counts == main_counts


def test_petit_prompt_stage2_regions_rows_and_probes() -> None:
    module = _launch_module()
    table = module.PETIT_PROMPT_STAGE2_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_PROMPT_STAGE2"
    _assert_prompt_regions(module, table, "batched_returns")


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
def test_petit_prompt_stage2_switch_values(value, forced) -> None:
    table = _launch_module().PETIT_PROMPT_STAGE2_REGIONS
    _assert_prompt_switch(table, value, forced, "4", "TOKENSPEED_PETIT_PROMPT_STAGE2")


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, False))
@pytest.mark.parametrize("forced", (None, True, False))
def test_petit_prompt_stage2_follows_the_region(
    monkeypatch, ranks, experts, top_k, decode, forced
) -> None:
    # With the switches unset, a call above the decode modes' 1,024 rows runs
    # the prompt rows' stage two exactly where this table holds its rows.
    # "1" selects every nonempty call left by decode, "0" selects none.
    # Only the stage-2 kernel changes (/ps2).
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kPromptStage2Forced", forced)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    for n in (0, 1, 466, 1024, *_PROMPT_ROWS):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        decoding = (
            ranks == 8 and 0 < n <= 1024 if decode is None else bool(decode) and n > 0
        )
        in_region = _prompt_region(
            module.PETIT_PROMPT_STAGE2_REGIONS, ranks, experts, top_k, n
        )
        prompt = (
            not decoding and n > 0 and (in_region if forced is None else bool(forced))
        )
        assert adapter.DecodeModes(n) is decoding, n
        assert adapter.PromptStage2(n) is prompt, n
        assert module.MegaMoEPromptStage2(solution, n) is prompt, n
        assert ops.mega_moe_prompt_stage2(solution, n) is prompt, n
        assert module.MegaMoEStage2Tile(solution, n) == ("fused" if decoding else "m32")
        assert adapter.PipelinedDispatch(n) is decoding
        assert adapter.ComputeInterDim(n, 2304) == (2304 if decoding else 0), n
        tile = module.MegaMoEStage1Tile(solution, n)
        suffix = "/f12/pd/li" if decoding else ""
        assert config.variant_key(n, reduce_routes=True)[1] == tile + suffix + (
            "/ps2" if prompt else ""
        ), n


def test_petit_prompt_stage2_keeps_main_at_every_main_probe(monkeypatch) -> None:
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptStage2Forced", None)
    table = module.PETIT_PROMPT_STAGE2_REGIONS
    for adapter, key, impl in _prompt_probes(module, monkeypatch, table):
        decoding = adapter.DecodeModes(key.rows)
        assert adapter.PromptStage2(key.rows) is (
            impl != module.MAIN and not decoding
        ), key


def test_prompt_stage2_kernels_replace_stage2_only() -> None:
    # The prompt rows' stage two changes only the stage-2 kernel: stage one
    # and the combine keep main's kernels, stage two keeps main's tiles, input
    # staging and LDS size; its epilogue issues the stores back to back, and
    # it launches 4 CTAs a CU at 4 waves an EU (main: 5 a CU, no attribute).
    module = _launch_module()
    from lib.moe.rocm.ops.mega_moe.route_output import (
        MegaMoETwoStage2BatchedEpilogue,
        MegaMoETwoStage2Epilogue,
    )

    for ranks, experts, top_k in ((8, 384, 6), (8, 416, 6), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 32768)
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
        for m64, w8 in ((False, False), (True, False), (True, True)):
            for compute_inter in (0, 2304):
                kw = {"compute_inter": compute_inter} if compute_inter else {}
                b1, b2, bc = adapter.Kernels(True, m64, w8, True, **kw)
                p1, p2, pc = adapter.Kernels(
                    True, m64, w8, True, prompt_stage2=True, **kw
                )
                assert p1.cache_key == b1.cache_key and pc.cache_key == bc.cache_key
                assert p2.cache_key != b2.cache_key
                assert p2.kPromptStage2 and not b2.kPromptStage2
                assert not b1.kPromptStage2 and not p1.kPromptStage2
                assert type(b2.Stage2Epilogue) is MegaMoETwoStage2Epilogue
                assert isinstance(p2.Stage2Epilogue, MegaMoETwoStage2BatchedEpilogue)
                assert p2.Stage2Epilogue.cache_key != b2.Stage2Epilogue.cache_key
                assert p2.Stage2Tiles is b2.Stage2Tiles
                assert p2.kShmWords == b2.kShmWords
                assert p2.kK256Tiles == b2.kK256Tiles
                assert b2.kStage2GridBlocks == 5 * b2.kNumSMs
                assert p2.kStage2GridBlocks == 4 * p2.kNumSMs == 1024
                assert b2.kLaunchAttrs == () and b1.kLaunchAttrs == ()
                assert p2.kLaunchAttrs == (("amdgpu-waves-per-eu", "4,4"),)
        with pytest.raises(AssertionError):
            adapter.Kernels(
                True, True, True, True, fuse_stage2=True, prompt_stage2=True
            )


@pytest.mark.parametrize("num_tokens", (466, 1024, 1025, 4096))
@pytest.mark.parametrize("forced", (None, True, False))
def test_prompt_stage2_launch_grid_and_attributes(
    monkeypatch, num_tokens, forced
) -> None:
    # Invoke launches the prompt rows' stage-2 kernel on its resident grid
    # (4 CTAs a CU) with its waves-an-EU attribute beside the LDS request,
    # only on a call the table or the switch covers; main's stage two keeps
    # its 5 CTAs a CU and the LDS request alone; the decode modes' fused
    # launch has no stage-2 launch.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptStage2Forced", forced)
    launches = _record_grid_launches(
        module, monkeypatch, live_rows=None, include_early=False
    )
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    params = _launch_params(module, C, num_tokens, reduce_routes=True, round_rows=None)
    assert adapter.Invoke(params, compile_only=False) == 0
    decoding = num_tokens <= 1024
    prompt = adapter.PromptStage2(num_tokens)
    assert prompt is (
        not decoding
        and (
            _prompt_region(module.PETIT_PROMPT_STAGE2_REGIONS, 8, 384, 6, num_tokens)
            if forced is None
            else bool(forced)
        )
    )
    names = [n for n, _, _, _ in launches]
    if decoding:
        assert names == ["MegaMoEStage12", "MegaMoECombine"]
        return
    assert names == ["MegaMoEStage1", "MegaMoEStage2", "MegaMoECombine"]
    _, grid, _, kwargs = launches[1]
    lds = tuple(a for a in kwargs["llvm_fn_attrs"] if a[0] == "amdgpu-lds-size")
    assert len(lds) == 1
    if prompt:
        assert grid == (4 * C.kNumSMs,)
        assert kwargs["llvm_fn_attrs"][1:] == (("amdgpu-waves-per-eu", "4,4"),)
    else:
        assert grid == (5 * C.kNumSMs,)
        assert kwargs["llvm_fn_attrs"] == lds
    # Stage one's launch is main's whatever the switch.
    assert launches[0][1] == (C.kNumSMs,)


def _prompt_variant_keys(module, monkeypatch, switch, table):
    # Startup must cover each prompt key both by table and when forced.
    # Neither setting changes the decode keys or the token counts.
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    config = _config(8, 384, 6, 32768, logical_inter_dim=2304)
    monkeypatch.setattr(module, switch, False)
    main_keys = {n: config.variant_key(n, reduce_routes=True) for n in (1, 466, 1024)}
    main_counts = config.variant_token_counts(reduce_routes=True)
    for forced in (None, True):
        monkeypatch.setattr(module, switch, forced)
        counts = config.variant_token_counts(reduce_routes=True)
        keys = {config.variant_key(n, reduce_routes=True) for n in counts}
        for n, key in main_keys.items():
            assert config.variant_key(n, reduce_routes=True) == key
        for n in _PROMPT_ROWS:
            key = config.variant_key(n, reduce_routes=True)
            on = forced or _prompt_region(table, 8, 384, 6, n)
            assert key in keys, n
            yield n, key[1], bool(on)
        assert counts == main_counts


def test_petit_prompt_stage2_variants_are_compiled(monkeypatch) -> None:
    module = _launch_module()
    for n, key, on in _prompt_variant_keys(
        module, monkeypatch, "kPromptStage2Forced", module.PETIT_PROMPT_STAGE2_REGIONS
    ):
        assert key.endswith("/ps2") is on, n
        assert "/f12" not in key, n


def test_petit_prompt_combine_regions_rows_and_probes() -> None:
    module = _launch_module()
    table = module.PETIT_PROMPT_COMBINE_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_PROMPT_COMBINE"
    _assert_prompt_regions(module, table, "wide_combine")


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
def test_petit_prompt_combine_switch_values(value, forced) -> None:
    table = _launch_module().PETIT_PROMPT_COMBINE_REGIONS
    _assert_prompt_switch(table, value, forced, "4", "TOKENSPEED_PETIT_PROMPT_COMBINE")


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, False))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("stage2", (None, True))
def test_petit_prompt_combine_follows_the_region(
    monkeypatch, ranks, experts, top_k, decode, forced, stage2
) -> None:
    # With the switches unset, a call above the decode modes' 1,024 rows runs
    # the prompt rows' combine exactly where this table holds its rows.
    # "1" selects every nonempty call left by decode, "0" selects none.
    # Only the combine changes (/pc), even with prompt stage two enabled.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kPromptCombineForced", forced)
    monkeypatch.setattr(module, "kPromptStage2Forced", stage2)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    for n in (0, 1, 466, 1024, *_PROMPT_ROWS):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        decoding = (
            ranks == 8 and 0 < n <= 1024 if decode is None else bool(decode) and n > 0
        )
        in_region = _prompt_region(
            module.PETIT_PROMPT_COMBINE_REGIONS, ranks, experts, top_k, n
        )
        prompt = (
            not decoding and n > 0 and (in_region if forced is None else bool(forced))
        )
        stage2_on = (
            not decoding
            and n > 0
            and (
                _prompt_region(
                    module.PETIT_PROMPT_STAGE2_REGIONS, ranks, experts, top_k, n
                )
                if stage2 is None
                else stage2
            )
        )
        assert adapter.DecodeModes(n) is decoding, n
        assert adapter.PromptCombine(n) is prompt, n
        assert module.MegaMoEPromptCombine(solution, n) is prompt, n
        assert ops.mega_moe_prompt_combine(solution, n) is prompt, n
        assert adapter.PromptStage2(n) is stage2_on, n
        assert module.MegaMoEStage2Tile(solution, n) == ("fused" if decoding else "m32")
        assert adapter.ComputeInterDim(n, 2304) == (2304 if decoding else 0), n
        tile = module.MegaMoEStage1Tile(solution, n)
        suffix = "/f12/pd/li" if decoding else ""
        assert config.variant_key(n, reduce_routes=True)[1] == (
            tile + suffix + ("/ps2" if stage2_on else "") + ("/pc" if prompt else "")
        ), n


def test_petit_prompt_combine_keeps_main_at_every_main_probe(monkeypatch) -> None:
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptCombineForced", None)
    table = module.PETIT_PROMPT_COMBINE_REGIONS
    for adapter, key, impl in _prompt_probes(module, monkeypatch, table):
        decoding = adapter.DecodeModes(key.rows)
        assert adapter.PromptCombine(key.rows) is (
            impl != module.MAIN and not decoding
        ), key


def test_prompt_combine_kernel_replaces_the_combine_only() -> None:
    # The prompt rows' combine is main's combine (same handshake, workspace,
    # block size, reduce and 8-bit choices) on every CU (256 CTAs against
    # 128) with the unrolled reducer of 5 lane steps; its own cache entries,
    # one per (reduce_routes, route_i8), beside Kernels' unchanged ones.
    module = _launch_module()
    from lib.moe.rocm.mega_moe.mega_moe_two_stage_kernel import MegaMoECombineKernel
    from lib.moe.rocm.mega_moe.prompt_combine import (
        MegaMoEPromptCombineKernel,
        SourceRouteReducerUnrolled,
        kPromptCombineCtasPerCu,
        kPromptCombineUnroll,
    )
    from lib.moe.rocm.ops.mega_moe.route_output import SourceRouteReducer

    assert (kPromptCombineCtasPerCu, kPromptCombineUnroll) == (1, 5)
    for ranks, experts, top_k in ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 32768)
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
        C = adapter.Config
        for reduce in (True, False):
            for route_i8 in (False, True):
                kw = {"route_i8": True, "route_i8_capable": True} if route_i8 else {}
                _, _, main = adapter.Kernels(True, True, True, reduce, **kw)
                pc = adapter.PromptCombineKernel(reduce, route_i8=route_i8)
                assert pc is adapter.PromptCombineKernel(reduce, route_i8=route_i8)
                assert type(main) is MegaMoECombineKernel
                assert type(main.Reducer) is SourceRouteReducer
                assert isinstance(pc, MegaMoECombineKernel)
                assert type(pc) is MegaMoEPromptCombineKernel
                assert type(pc.Reducer) is SourceRouteReducerUnrolled
                assert pc.cache_key != main.cache_key
                assert pc.Reducer.cache_key != main.Reducer.cache_key
                assert main.kNumSMs == 128 == C.kNumSMs // 2
                assert pc.kNumSMs == pc.Reducer.kNumSMs == C.kNumSMs == 256
                assert main.Reducer.kNumSMs == 128
                assert (pc.kNumWarps, pc.kThreads) == (main.kNumWarps, main.kThreads)
                assert pc.Reducer.kThreads == main.Reducer.kThreads == 512
                assert (
                    pc.kOutputHandoffGridSyncIndex == main.kOutputHandoffGridSyncIndex
                )
                assert pc.Reducer.kUnroll == 5
                assert pc.Reducer.kReduceRoutes is main.Reducer.kReduceRoutes is reduce
                assert pc.Reducer.kRouteI8 is main.Reducer.kRouteI8 is route_i8
                assert pc.Workspace.cache_key == main.Workspace.cache_key
                for field in ("kTopK", "kHiddenSize", "kVecCols", "kNumRanks"):
                    assert getattr(pc.Reducer, field) == getattr(main.Reducer, field)


def _combine_reads(num_tokens, grid_blocks, unroll, vec_cols=640, threads=512):
    # The (token, first vector, vectors) runs a combine's waves read, from
    # the index arithmetic of SourceRouteReducer.Run (unroll 1, multi-rank)
    # and SourceRouteReducerUnrolled.Run, written out on the host: every
    # wave task, every lane step of it (64 lanes), clipped as the kernels
    # clip them.
    warps = threads // 64
    total_waves = grid_blocks * warps
    waves_per_token = (total_waves + num_tokens - 1) // num_tokens
    vecs_per_wave = (vec_cols + waves_per_token - 1) // waves_per_token
    total_tasks = num_tokens * waves_per_token
    runs = []
    for sm_id in range(grid_blocks):
        for wid in range(warps):
            base = sm_id * warps
            for task_base in range(base, total_tasks, total_waves):
                task = task_base + sm_id * warps + wid - base
                if task >= total_tasks:
                    continue
                token, wave_in_token = divmod(task, waves_per_token)
                for vec_base in range(0, vecs_per_wave, 64 * unroll):
                    for step in range(unroll):
                        lo = vec_base + step * 64
                        hi = min(
                            lo + 64,
                            vecs_per_wave,
                            vec_cols - wave_in_token * vecs_per_wave,
                        )
                        if hi > lo:
                            first = wave_in_token * vecs_per_wave + lo
                            runs.append((token, first, hi - lo))
    return runs


@pytest.mark.parametrize("num_tokens", (1, 2, 7, 1025, 2047, 2048, 2049, 4096, 9001))
def test_prompt_combine_reads_every_vector_once(num_tokens) -> None:
    # Both combines read each token's 640 vectors (5,120 BF16 columns) exactly
    # once, every one by one wave's lane, at main's 128 CTAs and unroll 1 and
    # at the prompt rows' 256 CTAs and unroll 5 (and the two other pairings):
    # the unrolled reducer covers main's (token, column) set, so with main's
    # per-value arithmetic every output word is main's.
    for grid, unroll in ((128, 1), (256, 5), (256, 2), (128, 5)):
        seen = {}
        for token, first, count in _combine_reads(num_tokens, grid, unroll):
            seen.setdefault(token, []).append((first, count))
        assert sorted(seen) == list(range(num_tokens)), (grid, unroll)
        for token, runs in seen.items():
            runs.sort()
            cursor = 0
            for first, count in runs:
                assert first == cursor, (grid, unroll, token, runs)
                cursor += count
            assert cursor == 640, (grid, unroll, token)


@pytest.mark.parametrize("num_tokens", (0, 466, 1024, 1025, 4096, 32768))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("route_i8", (False, True))
@pytest.mark.parametrize("stage2", (False, True))
@pytest.mark.parametrize("reduce", (True, False))
def test_prompt_combine_launch_grid(
    monkeypatch, num_tokens, forced, route_i8, stage2, reduce
) -> None:
    # Invoke launches the prompt rows' combine on every CU (256 CTAs) only on
    # a call the table or switch covers, reading 8-bit rows where P6r's table
    # or switch selects them; main's combine keeps its 128 CTAs and its own
    # kernel object; stage one and stage two (main's or P6s2's) are launched
    # as without it, and the decode modes' fused launch keeps main's combine.
    module = _launch_module()
    from lib.moe.rocm.mega_moe.prompt_combine import MegaMoEPromptCombineKernel

    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptCombineForced", forced)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", route_i8)
    monkeypatch.setattr(module, "kPromptStage2Forced", stage2)
    launches = _record_grid_launches(
        module, monkeypatch, live_rows=None, include_early=False
    )
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    params = _launch_params(
        module, C, num_tokens, reduce_routes=reduce, round_rows=None
    )
    assert adapter.Invoke(params, compile_only=False) == 0
    decoding = 0 < num_tokens <= 1024
    prompt = num_tokens > 1024 and (
        _prompt_region(module.PETIT_PROMPT_COMBINE_REGIONS, 8, 384, 6, num_tokens)
        if forced is None
        else bool(forced)
    )
    assert adapter.PromptCombine(num_tokens) is prompt
    names = [n for n, _, _, _ in launches]
    kernels = {n: args[-1] for n, _, args, _ in launches}
    combine = kernels["MegaMoECombine"]
    _, combine_grid, _, combine_kwargs = launches[-1]
    eight_bit = num_tokens > 1024 and route_i8
    assert combine.Reducer.kRouteI8 is eight_bit
    assert combine.Reducer.kReduceRoutes is reduce
    assert combine_kwargs["num_warps"] == 8
    assert "llvm_fn_attrs" not in combine_kwargs
    if prompt:
        assert type(combine) is MegaMoEPromptCombineKernel
        assert combine is adapter.PromptCombineKernel(reduce, route_i8=eight_bit)
        assert combine_grid == (C.kNumSMs,) == (256,)
    else:
        assert type(combine) is not MegaMoEPromptCombineKernel
        assert combine_grid == (128,)
    if decoding:
        assert names == ["MegaMoEStage12", "MegaMoECombine"]
        return
    assert names == ["MegaMoEStage1", "MegaMoEStage2", "MegaMoECombine"]
    assert launches[0][1] == (C.kNumSMs,)
    prompt_stage2 = stage2 and num_tokens > 0
    assert kernels["MegaMoEStage2"].kPromptStage2 is prompt_stage2
    assert launches[1][1] == ((4 if prompt_stage2 else 5) * C.kNumSMs,)


def test_petit_prompt_combine_variants_are_compiled(monkeypatch) -> None:
    module = _launch_module()
    for n, key, on in _prompt_variant_keys(
        module, monkeypatch, "kPromptCombineForced", module.PETIT_PROMPT_COMBINE_REGIONS
    ):
        assert key.endswith("/pc") is on, n
        assert "/f12" not in key, n


def test_petit_share_w2_regions_rows_and_probes() -> None:
    # PETIT_SHARE_W2_REGIONS: the decode modes' rows, each citing PR 6's
    # evidence; its probes' verdicts are the decode modes'.
    module = _launch_module()
    table, decode = module.PETIT_SHARE_W2_REGIONS, module.PETIT_DECODE_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_SHARE_W2"
    assert table.implementations == ("share_w2",)
    assert all(row.evidence for row in table.rows)
    assert [(r.platform, r.layout, r.rows, r.shape) for r in table.rows] == [
        (r.platform, r.layout, r.rows, r.shape) for r in decode.rows
    ]
    assert [(k, impl != module.MAIN) for k, impl in table.boundary_probes()] == [
        (k, impl != module.MAIN) for k, impl in decode.boundary_probes()
    ]


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
@pytest.mark.parametrize("decode", [None, True, False])
def test_petit_share_w2_switch_values(value, forced, decode) -> None:
    # TOKENSPEED_PETIT_SHARE_W2: unset, its table; "1" wherever the decode
    # modes run, refused with them forced off; "0" nowhere; other values fail.
    module = _launch_module()
    environ = {"TOKENSPEED_PETIT_SHARE_W2": value}
    if forced and decode is False:
        with pytest.raises(ValueError, match="TOKENSPEED_PETIT_DECODE_MODES=0"):
            module._share_w2_forced(decode, environ)
    else:
        assert module._share_w2_forced(decode, environ) is forced
    with pytest.raises(ValueError, match="TOKENSPEED_PETIT_SHARE_W2"):
        module._share_w2_forced(decode, {"TOKENSPEED_PETIT_SHARE_W2": "1024"})


@pytest.mark.parametrize(
    "decode,share",
    # every pair of the two switches' values but share forced on with the
    # decode modes forced off, which import refuses
    [(d, s) for d in (None, True, False) for s in (None, True, False)][:-2]
    + [(False, False)],
)
def test_petit_share_w2_follows_its_region(monkeypatch, decode, share) -> None:
    # The shared W2 options run where the decode modes run and their own
    # table (or switch) selects them: with both unset, the served EP8 decode
    # calls of DeepSeek V4.1 Flash's geometries (1-1,024 rows a rank).
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kShareW2Forced", share)
    for ranks, experts, top_k in ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
        for n in (0, 1, 276, 466, 570, 762, 1024, 1025, 8192):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
            in_region = ranks == 8 and 0 < n <= 1024
            decoding = in_region if decode is None else bool(decode) and n > 0
            shared = decoding and (in_region if share is None else bool(share))
            assert adapter.DecodeModes(n) is decoding, (ranks, experts, n)
            assert adapter.SharedW2(n) is shared, (ranks, experts, n)
            assert adapter.ShareW2(n) == (shared and adapter.Stage1Tile(n)[1])
            assert adapter.WeightPolicy(n) is shared


def test_stage2_share_w2_switch(monkeypatch) -> None:
    # The shared W2 options: calls whose stage two the decode modes fuse into
    # an eight-wave stage-1 tile take tickets of two blocks of one expert by
    # two W2 tiles (/w2), and at every tile pick their weight loads' cache
    # policy (/wp): stage-1 kernels of their own that startup must compile;
    # every other call, and every call with the switch off, keeps its
    # kernels.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    counts = (0, 1, 255, 256, 466, 582, 1024, 1025)
    # the decode modes by their table (EP8, 1-1,024 rows a rank)
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    for ranks, experts, top_k in ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        keys = {n: config.variant_key(n, reduce_routes=True) for n in counts}
        monkeypatch.setattr(module, "kShareW2Forced", None)
        for n in counts:
            # the decode modes fuse 1..1,024 rows at EP8 (their table); the
            # eight-wave stage-1 tile (m64_w8) takes the shared tickets
            fused = ranks == 8 and 0 < n <= 1024
            w8 = adapter.Stage1Tile(n)[1]
            share = fused and w8
            assert adapter.ShareW2(n) == share, (ranks, experts, n)
            assert ops.mega_moe_stage2_share_w2(solution, n) == share
            expected = keys[n][1]
            if fused:
                expected = expected.replace(
                    "/f12/", "/f12/w2/wp/" if w8 else "/f12/wp/"
                )
            assert config.variant_key(n, reduce_routes=True) == (
                keys[n][0],
                expected,
                *keys[n][2:],
            )
            # the stage-2 tile name keeps naming the fused launch
            assert module.MegaMoEStage2Tile(solution, n) == (
                "fused" if fused else "m32"
            )
        monkeypatch.setattr(module, "kShareW2Forced", False)
        assert {n: config.variant_key(n, reduce_routes=True) for n in counts} == keys
    # The kernels: only the fused eight-wave stage-1 kernel changes.
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    for extra in ({}, {"pipelined_dispatch": True, "compute_inter": 2304}):
        f1, f2, fc = adapter.Kernels(True, True, True, True, fuse_stage2=True, **extra)
        s1, s2, sc = adapter.Kernels(
            True, True, True, True, fuse_stage2=True, share_w2=True, **extra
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


def test_weight_policy_switch(monkeypatch) -> None:
    # The weight policy (one of the shared W2 options): calls whose stage two
    # the decode modes fuse pick each ticket's weight-load cache policy from
    # its expert's block count, at every stage-1 tile, a stage-1 kernel of
    # its own (/wp) that startup must compile; every other call, and every
    # call with the switch off, keeps its kernels.
    module = _launch_module()
    from lib.gemm.rocm.intrinsics import BufferResource
    from lib.tal.device import _CompileTimeView
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    counts = (0, 1, 255, 256, 466, 582, 1024, 1025)
    # the decode modes by their table (EP8, 1-1,024 rows a rank)
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    for ranks, experts, top_k in ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 4096, logical_inter_dim=2304)
        solution = config._solution_id_for_tokens(466)
        adapter = module._MegaMoESolution(solution)
        keys = {n: config.variant_key(n, reduce_routes=True) for n in counts}
        monkeypatch.setattr(module, "kShareW2Forced", None)
        for n in counts:
            # the decode modes fuse (and pipeline) 1..1,024 rows at EP8 (their
            # table), at every stage-1 tile; the eight-wave tile adds /w2
            on = ranks == 8 and 0 < n <= 1024
            assert adapter.WeightPolicy(n) == on, (ranks, experts, n)
            assert ops.mega_moe_weight_policy(solution, n) == on
            w2 = "/w2" if adapter.Stage1Tile(n)[1] else ""
            expected = keys[n][1].replace("/pd", f"{w2}/wp/pd") if on else keys[n][1]
            assert config.variant_key(n, reduce_routes=True) == (
                keys[n][0],
                expected,
                *keys[n][2:],
            )
            assert module.MegaMoEStage2Tile(solution, n) == ("fused" if on else "m32")
        # off with the decode modes (the fused stage two) off
        monkeypatch.setattr(module, "kDecodeModesForced", False)
        assert not adapter.WeightPolicy(466)
        monkeypatch.setattr(module, "kDecodeModesForced", None)
        monkeypatch.setattr(module, "kShareW2Forced", False)
        assert {n: config.variant_key(n, reduce_routes=True) for n in counts} == keys
    # The kernels: only the fused stage-1 kernel changes, and its streamed
    # copy differs from it in the weight tiles' cache bits only.
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    for m64, w8 in ((False, False), (True, False), (True, True)):
        for extra in (
            {},
            {"share_w2": True},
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
        module.MegaMoETwoStageCommComputeKernel(
            adapter.Config, True, kWeightPolicy=True
        )


def _prompt_route_i8_capable(module, ranks, experts, top_k, forced) -> bool:
    # Whether a process's stage twos must return flagged rows in 8 bits: the
    # switch's "1", or (unset) a row of the table at this geometry and EP.
    if forced is not None:
        return bool(forced)
    return any(
        row.layout == f"ep{ranks}" and tuple(row.shape) == (experts, top_k, 5120, 2560)
        for row in module.PETIT_PROMPT_ROUTE_I8_REGIONS.rows
    )


def _prompt_route_i8_round_rows(
    module, ranks, experts, top_k, forced, decode=None, capacity=32768
) -> int:
    # The fewest rows a round's busiest rank carries for its stage twos to be
    # built to return 8-bit rows (P6r-d), from the table's data: 0 with the
    # switch's "1", -1 with "0" or no row at this geometry and EP, else the
    # lowest selected count of a row (past the decode modes' rows, 1-1,024 at
    # EP8 unless their switch says otherwise).
    if forced is not None:
        return 0 if forced else -1
    decode_hi = (1024 if ranks == 8 else 0) if decode is None else 0
    fewest = [
        max(row.rows.lo, decode_hi + 1, 1)
        for row in module.PETIT_PROMPT_ROUTE_I8_REGIONS.rows
        if row.layout == f"ep{ranks}"
        and tuple(row.shape) == (experts, top_k, 5120, 2560)
        and max(row.rows.lo, decode_hi + 1, 1) <= min(row.rows.hi, capacity)
    ]
    return min(fewest) if fewest else -1


def _round_capable(fewest, round_rows) -> bool:
    # Whether a round whose busiest rank carries round_rows rows (-1: unknown)
    # builds its stage twos capable, given _prompt_route_i8_round_rows.
    return fewest >= 0 and (round_rows < 0 or round_rows >= fewest)


def test_petit_prompt_route_i8_regions_rows_and_probes() -> None:
    module = _launch_module()
    table = module.PETIT_PROMPT_ROUTE_I8_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_PROMPT_ROUTE_I8"
    _assert_prompt_regions(module, table, "route_i8")
    # The busiest rank decides capability for every rank, so a selected
    # interval must extend all the way to the served capacity.
    assert all(row.rows.hi == 32768 for row in table.rows)


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
def test_petit_prompt_route_i8_switch_values(value, forced) -> None:
    table = _launch_module().PETIT_PROMPT_ROUTE_I8_REGIONS
    _assert_prompt_switch(table, value, forced, "4", "TOKENSPEED_PETIT_PROMPT_ROUTE_I8")


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, False))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("stage2", (False, True))
def test_petit_prompt_route_i8_follows_the_region(
    monkeypatch, ranks, experts, top_k, decode, forced, stage2
) -> None:
    # With the switch unset, a call above the decode modes' 1,024 rows gets
    # its routes back in 8 bits exactly where this table holds its rows.
    # "1" selects every nonempty call left by decode, "0" selects none.
    # The decision composes with the prompt rows'
    # stage two (P6s2) and changes no other: the decode modes, the dispatch,
    # the logical width and the stage-2 tile stay theirs; only the stage-1
    # kernel and the combine are its own (/r8).
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", forced)
    monkeypatch.setattr(module, "kPromptStage2Forced", stage2)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    capable = _prompt_route_i8_capable(module, ranks, experts, top_k, forced)
    for n in (0, 1, 466, 1024, *_PROMPT_ROWS):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        decoding = (
            ranks == 8 and 0 < n <= 1024 if decode is None else bool(decode) and n > 0
        )
        in_region = _prompt_region(
            module.PETIT_PROMPT_ROUTE_I8_REGIONS, ranks, experts, top_k, n
        )
        route_i8 = (
            not decoding and n > 0 and (in_region if forced is None else bool(forced))
        )
        assert adapter.RouteI8Supported()
        assert adapter.RouteI8Capable() is capable
        assert module.MegaMoERouteI8Capable(solution) is capable
        assert ops.mega_moe_route_i8_capable(solution) is capable
        fewest = _prompt_route_i8_round_rows(
            module, ranks, experts, top_k, forced, decode
        )
        assert (fewest >= 0) is capable
        assert adapter.RouteI8RoundRows() == fewest
        assert module.MegaMoERouteI8RoundRows(solution) == fewest
        assert ops.mega_moe_route_i8_round_rows(solution) == fewest
        assert config.route_i8_round_rows() == fewest
        for round_rows in (-1, 0, 1, 466, 1024, 1025, 4095, 4096, 32768):
            expected = _round_capable(fewest, round_rows)
            assert adapter.RoundRouteI8(round_rows) is expected, round_rows
            assert module.MegaMoERoundRouteI8(solution, round_rows) is expected
            assert config.round_capable(round_rows) is expected
        assert adapter.DecodeModes(n) is decoding, n
        assert adapter.PromptRouteI8(n) is route_i8, n
        assert module.MegaMoEPromptRouteI8(solution, n) is route_i8, n
        assert ops.mega_moe_prompt_route_i8(solution, n) is route_i8, n
        assert not route_i8 or capable
        # A call the table selects makes its own round capable (P6r-d).
        assert not route_i8 or adapter.RoundRouteI8(n)
        assert module.MegaMoEStage2Tile(solution, n) == ("fused" if decoding else "m32")
        assert adapter.PipelinedDispatch(n) is decoding
        assert adapter.ComputeInterDim(n, 2304) == (2304 if decoding else 0), n
        prompt_stage2 = stage2 and not decoding and n > 0
        assert adapter.PromptStage2(n) is prompt_stage2
        tile = module.MegaMoEStage1Tile(solution, n)
        suffix = "/f12/pd/li" if decoding else ""
        assert config.variant_key(n, reduce_routes=True)[1] == tile + suffix + (
            "/ps2" if prompt_stage2 else ""
        ) + ("/r8" if route_i8 else ""), n
        assert (
            config.variant_key(n, reduce_routes=True, round_capable=True)[1]
            == tile
            + suffix
            + ("/ps2" if prompt_stage2 else "")
            + ("/r8" if route_i8 else "")
            + "/c8"
        ), n


def test_petit_prompt_route_i8_needs_value_columns(monkeypatch) -> None:
    # A geometry whose stage two returns padded columns (GPT-OSS: 2,880 hidden
    # columns computed as 3,072) cannot hold the scales after the values: the
    # switch's "1" selects no call there and builds no stage two capable.
    module = _launch_module()
    monkeypatch.setattr(module, "kPromptRouteI8Forced", True)
    config = pk.MegaMoeConfig(
        world_size=8,
        num_experts=128,
        topk=4,
        model_dim=2880,
        activation=pk.MegaMoeActivation.mxfp4,
        activation_function=pk.MegaMoeActivationFunction("swiglu"),
        stages=pk.MegaMoeStages.two_stage,
        inter_dim=3072,
        has_bias=True,
        max_tokens_per_rank=4096,
    )
    for n in (1, 1025, 4096):
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
        assert not adapter.RouteI8Supported()
        assert not adapter.RouteI8Capable()
        assert not adapter.PromptRouteI8(n)
        assert not config.variant_key(n, reduce_routes=True)[1].endswith("/r8")


def test_petit_prompt_route_i8_keeps_main_at_every_main_probe(monkeypatch) -> None:
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    table = module.PETIT_PROMPT_ROUTE_I8_REGIONS
    for adapter, key, impl in _prompt_probes(module, monkeypatch, table):
        decoding = adapter.DecodeModes(key.rows)
        assert adapter.PromptRouteI8(key.rows) is (
            impl != module.MAIN and not decoding
        ), key


def test_route_i8_kernels() -> None:
    # 8-bit returns: route_i8_capable replaces only the stage-2 epilogue (the
    # four-wave one, batched with the prompt rows' stage two, or the fused
    # launch's four- or eight-wave one) with its capable twin; route_i8 adds
    # the dispatch's flag to stage one and the 8-bit reader to the combine.
    # Tiles, input staging, LDS, grids and attributes stay as they were, and
    # neither keyword leaves every kernel main's.
    module = _launch_module()
    from lib.moe.rocm.ops.mega_moe.route_output import (
        MegaMoETwoStage2BatchedEpilogue,
        MegaMoETwoStage2Epilogue,
        MegaMoETwoStage2RouteI8Epilogue,
        MegaMoETwoStage2WideEpilogue,
        MegaMoETwoStage2WideRouteI8Epilogue,
        kRouteI8Flag,
    )

    assert kRouteI8Flag == 1 << 31
    for ranks, experts, top_k in ((8, 384, 6), (8, 416, 6), (4, 384, 6)):
        config = _config(ranks, experts, top_k, 32768)
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
        for m64, w8 in ((False, False), (True, False), (True, True)):
            for compute_inter in (0, 2304):
                kw = {"compute_inter": compute_inter} if compute_inter else {}
                for stage2_kw in ({}, {"prompt_stage2": True}):
                    b1, b2, bc = adapter.Kernels(True, m64, w8, True, **kw, **stage2_kw)
                    c1, c2, cc = adapter.Kernels(
                        True, m64, w8, True, route_i8_capable=True, **kw, **stage2_kw
                    )
                    r1, r2, rc = adapter.Kernels(
                        True,
                        m64,
                        w8,
                        True,
                        route_i8=True,
                        route_i8_capable=True,
                        **kw,
                        **stage2_kw,
                    )
                    batched = bool(stage2_kw)
                    # main's (or P6s2's) kernels without the keywords
                    assert b1.TokenDispatch.kSourceRankFlags == 0
                    assert not b2.kRouteI8Capable and not bc.Reducer.kRouteI8
                    assert type(b2.Stage2Epilogue) is (
                        MegaMoETwoStage2BatchedEpilogue
                        if batched
                        else MegaMoETwoStage2Epilogue
                    )
                    # capable: the stage-2 epilogue only
                    assert c1.cache_key == b1.cache_key and cc.cache_key == bc.cache_key
                    assert c2.cache_key != b2.cache_key and c2.kRouteI8Capable
                    assert type(c2.Stage2Epilogue) is MegaMoETwoStage2RouteI8Epilogue
                    assert c2.Stage2Epilogue.kBatchedMetadata is batched
                    assert c2.Stage2Epilogue.cache_key != b2.Stage2Epilogue.cache_key
                    assert c2.Stage2Tiles is b2.Stage2Tiles
                    assert c2.kShmWords == b2.kShmWords
                    assert c2.kStage2GridBlocks == b2.kStage2GridBlocks
                    assert c2.kLaunchAttrs == b2.kLaunchAttrs
                    assert c2.Stage2Epilogue.kShmWords == b2.Stage2Epilogue.kShmWords
                    # route_i8: stage one's flag and the combine's reader
                    assert r2.cache_key == c2.cache_key
                    assert r1.cache_key not in (b1.cache_key, c1.cache_key)
                    assert r1.TokenDispatch.kSourceRankFlags == kRouteI8Flag
                    assert r1.kShmWords == b1.kShmWords
                    assert rc.cache_key != bc.cache_key and rc.Reducer.kRouteI8
                    assert rc.kNumSMs == bc.kNumSMs
        # The fused stage two (the decode modes): the stage-1 launch's
        # epilogue is the capable one; its dispatch is not flagged.
        for m64, w8, wide in ((True, False, False), (True, True, True)):
            f1, _, fc = adapter.Kernels(True, m64, w8, True, fuse_stage2=True)
            g1, _, gc = adapter.Kernels(
                True, m64, w8, True, fuse_stage2=True, route_i8_capable=True
            )
            assert gc.cache_key == fc.cache_key
            assert g1.cache_key != f1.cache_key and g1.kRouteI8Capable
            assert g1.TokenDispatch.kSourceRankFlags == 0
            assert g1.kShmWords == f1.kShmWords
            assert type(f1.Stage2Epilogue) is (
                MegaMoETwoStage2WideEpilogue if wide else MegaMoETwoStage2Epilogue
            )
            assert type(g1.Stage2Epilogue) is (
                MegaMoETwoStage2WideRouteI8Epilogue
                if wide
                else MegaMoETwoStage2RouteI8Epilogue
            )
            assert g1.Stage2Epilogue.kShmWords == f1.Stage2Epilogue.kShmWords
        with pytest.raises(AssertionError):
            adapter.Kernels(True, True, True, True, route_i8=True)
        with pytest.raises(AssertionError):
            adapter.Kernels(
                True,
                True,
                True,
                True,
                fuse_stage2=True,
                route_i8=True,
                route_i8_capable=True,
            )


@pytest.mark.parametrize("num_tokens", (0, 466, 1024, 1025, 4096))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("stage2", (False, True))
@pytest.mark.parametrize("round_rows", (None, -1, 32768))
def test_route_i8_launch_kernels(
    monkeypatch, num_tokens, forced, stage2, round_rows
) -> None:
    # Invoke launches, on every call of a round whose busiest rank reaches the
    # table's rows (round_rows; None: the call's own rows; -1: unknown, every
    # call of a process whose table can select 8-bit returns), a capable
    # stage two (the fused one at decode rows), and flags stage one and reads
    # 8-bit rows in the combine only on a call the table or switch selects;
    # grids and attributes are as without it.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", forced)
    monkeypatch.setattr(module, "kPromptStage2Forced", stage2)
    launches = _record_grid_launches(
        module, monkeypatch, live_rows=None, include_early=False
    )
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    params = _launch_params(
        module, C, num_tokens, reduce_routes=True, round_rows=round_rows
    )
    assert adapter.Invoke(params, compile_only=False) == 0
    fewest = _prompt_route_i8_round_rows(module, 8, 384, 6, forced)
    capable = _round_capable(fewest, num_tokens if round_rows is None else round_rows)
    assert (fewest >= 0) is _prompt_route_i8_capable(module, 8, 384, 6, forced)
    decoding = 0 < num_tokens <= 1024
    route_i8 = (
        num_tokens > 1024
        and capable
        and (
            _prompt_region(module.PETIT_PROMPT_ROUTE_I8_REGIONS, 8, 384, 6, num_tokens)
            if forced is None
            else bool(forced)
        )
    )
    assert adapter.PromptRouteI8(num_tokens) is route_i8
    kernels = {name: args[-1] for name, _, args, _ in launches}
    combine = kernels["MegaMoECombine"]
    assert combine.Reducer.kRouteI8 is route_i8
    if decoding:
        assert [n for n, _, _, _ in launches] == ["MegaMoEStage12", "MegaMoECombine"]
        fused = kernels["MegaMoEStage12"]
        assert fused.kRouteI8Capable is capable
        assert fused.TokenDispatch.kSourceRankFlags == 0
        return
    assert [n for n, _, _, _ in launches] == [
        "MegaMoEStage1",
        "MegaMoEStage2",
        "MegaMoECombine",
    ]
    stage1, stage2_kernel = kernels["MegaMoEStage1"], kernels["MegaMoEStage2"]
    assert stage2_kernel.kRouteI8Capable is capable
    assert stage1.TokenDispatch.kSourceRankFlags == (1 << 31 if route_i8 else 0)
    prompt_stage2 = stage2 and num_tokens > 0
    assert stage2_kernel.kPromptStage2 is prompt_stage2
    assert launches[1][1] == ((4 if prompt_stage2 else 5) * C.kNumSMs,)
    assert launches[0][1] == (C.kNumSMs,)


def test_route_i8_round_rows_below_the_call_are_refused(monkeypatch) -> None:
    # round_rows is the round's busiest rank's rows: fewer than the call's own
    # is a caller's error (ranks could disagree on the round), refused before
    # any launch; -1 (unknown) and None (the call's own) are taken.
    module = _launch_module()
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
    C = adapter.Config
    params = _launch_params(module, C, 4096, reduce_routes=True, round_rows=4095)
    assert adapter.Invoke(params, compile_only=True) == (
        module.kFusedMoEErrorInvalidArgument
    )


def test_petit_round_rows_from_the_dispatch_counts() -> None:
    # TokenSpeed's Petit apply hands Petit the round's busiest rank's rows,
    # max_num_tokens_per_gpu (the per-rank counts every rank holds for the
    # dispatch): no new collective. Missing, or below the call's own rows,
    # it is unknown (-1).
    from tokenspeed_kernel.ops.moe import gluon

    assert gluon._petit_round_rows(466, 1024) == 1024
    assert gluon._petit_round_rows(0, 26934) == 26934
    assert gluon._petit_round_rows(4096, 4096) == 4096
    assert gluon._petit_round_rows(4096, None) == -1
    assert gluon._petit_round_rows(4096, 2048) == -1


def _with_route_i8_rows(module, monkeypatch, lo=4096, hi=32768):
    # PETIT_PROMPT_ROUTE_I8_REGIONS with a row for each of the target's two
    # geometries at lo-hi rows a rank (the screened rows' shape), whatever the
    # tree's table holds, as the adapter reads it.
    table = module.PETIT_PROMPT_ROUTE_I8_REGIONS
    rows = tuple(
        module.RegionRow(
            impl="route_i8",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=module.Span(lo, hi),
            shape=shape,
            evidence="test",
        )
        for shape in ((384, 6, 5120, 2560), (416, 6, 5120, 2560))
    )
    monkeypatch.setattr(
        module,
        "PETIT_PROMPT_ROUTE_I8_REGIONS",
        module.RegionTable(
            name=table.name,
            switch=table.switch,
            rows=rows,
            forced_impl=table.forced_impl,
        ),
    )


@pytest.mark.parametrize("rows", ("tree", "screened"))
@pytest.mark.parametrize("stage2", (False, True))
@pytest.mark.parametrize("experts", (384, 416))
def test_petit_prompt_route_i8_variants_are_compiled(
    monkeypatch, rows, stage2, experts
) -> None:
    # Startup compiles every variant a rank can launch (variant_launches), in
    # each kind of round it can run in (P6r-d):
    # - a round below the table's rows (every decode-only round, every
    #   captured decode graph, a prompt-carrying round whose calls are all
    #   outside the rows) compiles and launches main's variants: exactly
    #   main's keys, at main's counts below the rows;
    # - a round reaching the rows compiles every count's capable variant
    #   (/c8), with the 8-bit returns' own stage one and combine (/r8) where
    #   the table selects the call; the switch's "1" makes every round so.
    module = _launch_module()
    if rows == "screened":
        _with_route_i8_rows(module, monkeypatch)
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptStage2Forced", stage2)
    config = _config(8, experts, 6, 32768, logical_inter_dim=2304)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", False)
    main_counts = config.variant_token_counts(reduce_routes=True)
    main_keys = {n: config.variant_key(n, reduce_routes=True) for n in main_counts}
    assert config.variant_launches(reduce_routes=True) == tuple(
        (n, n) for n in main_counts
    )
    probes = sorted({*range(0, 32769, 61), 1024, 1025, 4095, 4096, *_PROMPT_ROWS})
    main_probe_keys = {n: config.variant_key(n, reduce_routes=True) for n in probes}
    for forced in (None, True):
        monkeypatch.setattr(module, "kPromptRouteI8Forced", forced)
        fewest = _prompt_route_i8_round_rows(module, 8, experts, 6, forced)
        launches = config.variant_launches(reduce_routes=True)
        main_rounds = [(n, r) for n, r in launches if not config.round_capable(r)]
        capable_rounds = [(n, r) for n, r in launches if config.round_capable(r)]
        assert all(r == n for n, r in main_rounds)
        assert all(r >= n for n, r in capable_rounds)
        # Rounds below the rows: main's variants, keys and counts.
        below = [n for n in main_counts if fewest < 0 or n < fewest]
        assert [n for n, _ in main_rounds] == below
        for n in below:
            assert config.variant_key(n, reduce_routes=True) == main_keys[n], n
        compiled = {
            config.variant_key(n, reduce_routes=True, round_capable=c)
            for n, r in launches
            for c in (config.round_capable(r),)
        }
        for n in probes:
            if fewest < 0 or (fewest > 0 and n < fewest):
                # A round of n rows a rank on every rank: main's key.
                key = config.variant_key(n, reduce_routes=True)
                assert key == main_probe_keys[n] and key in compiled, n
            if fewest >= 0:
                key = config.variant_key(n, reduce_routes=True, round_capable=True)
                assert key in compiled, n
                on = forced or _prompt_region(
                    module.PETIT_PROMPT_ROUTE_I8_REGIONS, 8, experts, 6, n
                )
                assert key[1].endswith("/r8/c8") is bool(on and n > 1024), n
        if fewest < 0:
            # The tree's table empty: no round is capable; main's launches.
            assert launches == tuple((n, n) for n in main_counts)
        if forced:
            assert fewest == 0 and not main_rounds
        if rows == "screened" and forced is None:
            assert fewest == 4096


def _invoke_launches(
    module, monkeypatch, config, num_tokens, round_rows, rank, *, min_round_rows=None
):
    # The launches one rank's Invoke makes for a call of num_tokens rows in a
    # round whose busiest rank carries round_rows rows: (name, grid, the
    # arguments but the kernel, the keywords, the kernel's cache key).
    launches = _record_grid_launches(
        module, monkeypatch, live_rows="live", include_early=False
    )
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    params = module.MegaMoEParams(
        out="out",
        output_row_stride=C.kHiddenSize,
        w13="w13",
        w2="w2",
        scales_w13="s13",
        scales_w2="s2",
        input_tokens="tokens",
        input_topk_ids="ids",
        input_topk_weights="weights",
        num_tokens=num_tokens,
        hidden_size=C.kComputeHiddenSize,
        inter_dim=C.kInterDim,
        w13_bias=None,
        w2_bias=None,
        workspace=SimpleNamespace(device=None),
        rank=rank,
        reduce_routes=True,
        logical_inter_dim=2304,
        min_round_rows=min_round_rows,
        round_rows=round_rows,
    )
    assert adapter.Invoke(params, compile_only=False) == 0
    return [
        (name, grid, args[:-1], kwargs, args[-1].cache_key, args[-1])
        for name, grid, args, kwargs in launches
    ]


@pytest.mark.parametrize("experts", (384, 416))
@pytest.mark.parametrize("stage2", (False, True))
@pytest.mark.parametrize(
    "case,counts",
    (
        # decode-only rounds (the decode modes' fused launch on every rank)
        ("decode", (64, 466, 1024, 1, 0, 64, 466, 1024)),
        ("decode-idle", (0, 0, 0, 0, 0, 0, 0, 3)),
        # prompt-carrying rounds whose calls are all below the rows
        ("prompt-below", (1025, 2048, 4095, 466, 0, 64, 3000, 1164)),
        # prompt-carrying rounds with one or more ranks in the rows
        ("one-in", (4096, 64, 466, 0, 1, 1024, 2048, 3000)),
        ("one-in-26934", (26934, 75, 66, 0, 466, 64, 1, 1024)),
        ("all-in", (26934, 32768, 4096, 16384, 26934, 8192, 25568, 32768)),
    ),
)
def test_petit_prompt_route_i8_round_selects_every_rank(
    monkeypatch, experts, stage2, case, counts
) -> None:
    # P6r-d with the screened rows on (4,096-32,768 rows a rank of the
    # target's two geometries) and the switch unset: each of 8 ranks decides
    # from the round's per-rank counts every rank holds for the dispatch
    # (round_rows = max(counts), the same on every rank; no new collective).
    # - No rank in the rows: every rank launches exactly main's kernels with
    #   main's grids, arguments and keywords (the switch's "0" here).
    # - Some rank in the rows: every rank's stage two (fused at decode rows)
    #   is the capable one, since it may return that rank's flagged rows;
    #   only a rank in the rows flags its dispatch and reads 8-bit rows.
    module = _launch_module()
    _with_route_i8_rows(module, monkeypatch)
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptStage2Forced", stage2)
    config = _config(8, experts, 6, 32768, logical_inter_dim=2304)
    round_rows = max(counts)
    in_rows = [4096 <= n <= 32768 for n in counts]
    for rank, n in enumerate(counts):
        monkeypatch.setattr(module, "kPromptRouteI8Forced", False)
        main = _invoke_launches(module, monkeypatch, config, n, round_rows, rank)
        monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
        rows = _invoke_launches(module, monkeypatch, config, n, round_rows, rank)
        names = [launch[0] for launch in rows]
        assert names == [launch[0] for launch in main], (case, rank)
        stage2_kernel = rows[0 if names[0] == "MegaMoEStage12" else 1][-1]
        stage1_kernel, combine = rows[0][-1], rows[-1][-1]
        if not any(in_rows):
            # main's kernels, grids, arguments and keywords
            assert [launch[:5] for launch in rows] == [launch[:5] for launch in main], (
                case,
                rank,
            )
            assert not stage2_kernel.kRouteI8Capable
            assert stage1_kernel.TokenDispatch.kSourceRankFlags == 0
            assert not combine.Reducer.kRouteI8
            continue
        assert stage2_kernel.kRouteI8Capable, (case, rank)
        assert stage1_kernel.TokenDispatch.kSourceRankFlags == (
            1 << 31 if in_rows[rank] else 0
        ), (case, rank)
        assert combine.Reducer.kRouteI8 is in_rows[rank], (case, rank)
        # grids, arguments and keywords as main's: only kernels differ
        assert [launch[:4] for launch in rows] == [launch[:4] for launch in main]


def _route_rows(seed, tokens=64, top_k=6, hidden=5120):
    # BF16 rows like a stage two's weighted returns: Gaussian values with a
    # heavy-tailed scale per 32-column group, an all-zero group, a group of
    # one nonzero value, tiny and large magnitudes and exact powers of two.
    import torch

    g = torch.Generator().manual_seed(seed)
    rows = torch.randn((tokens, top_k, hidden), generator=g)
    groups = rows.view(tokens, top_k, hidden // 32, 32)
    groups *= torch.exp2(
        torch.randint(-20, 12, (tokens, top_k, hidden // 32, 1), generator=g)
    )
    groups[0, 0, 0] = 0.0
    groups[0, 0, 1] = 0.0
    groups[0, 0, 1, 5] = -3.0
    groups[1, 1, 2] = 2.0 ** torch.arange(-16, 16).float()
    groups[1, 1, 3] = 448.0 * 2.0**10
    groups[2, 2, 4, ::2] = 127.0
    groups[2, 2, 4, 1::2] = -127.5
    return rows.to(torch.bfloat16)


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_route_i8_reference_format(seed) -> None:
    # The 8-bit row format both kernels implement (RouteI8QuantizeReference /
    # RouteI8DequantizeReference, the bits the GPU test checks the kernels
    # against): bytes in [1, 255] (u8 = q + 128, |q| <= 127), an all-zero
    # group's scale 0 and bytes 128; each group's E8M0 exponent the smallest
    # whose step holds its largest value in 127 steps, one smaller would
    # not; every value within half a step (and an FP32 rounding of the
    # offset) of its BF16 value; a value on the grid returns exactly.
    import torch
    from lib.moe.rocm.ops.mega_moe.route_output import (
        RouteI8DequantizeReference,
        RouteI8QuantizeReference,
        RouteI8RowBytes,
    )

    assert RouteI8RowBytes(5120) == 5280
    rows = _route_rows(seed)
    values, scales = RouteI8QuantizeReference(rows)
    assert values.dtype == scales.dtype == torch.uint8
    assert values.shape == rows.shape and scales.shape == rows.shape[:-1] + (160,)
    x = rows.float().view(*rows.shape[:-1], 160, 32)
    amax = x.abs().amax(dim=-1)
    zero = amax == 0
    assert bool(zero[0, 0, 0]) and int(scales[0, 0, 0]) == 0
    assert bool((values.view_as(x)[zero] == 128).all())
    assert bool((values[~zero.repeat_interleave(32, dim=-1)] >= 1).all())
    nz = ~zero
    step = torch.exp2(scales.double() - 127.0)
    assert bool((amax.double()[nz] <= 127.0 * step[nz] * (1 + 2**-20)).all())
    assert bool((amax.double()[nz] > 127.0 * step[nz] / 2).all())
    back = RouteI8DequantizeReference(values, scales).double().view_as(x)
    err = (back - x.double()).abs()
    half = (step / 2)[..., None]
    assert bool((err <= half * (1 + 2**-15)).all())
    again, again_scales = RouteI8QuantizeReference(back.view_as(rows).float())
    assert torch.equal(again_scales, scales) and torch.equal(again, values)
    # A power-of-two factor moves only the exponents (the GPU test's weights).
    scaled, scaled_scales = RouteI8QuantizeReference(
        (rows.float() * 0.25).to(rows.dtype)
    )
    assert torch.equal(scaled, values)
    assert torch.equal(scaled_scales[nz], scales[nz] - 2)


@pytest.mark.parametrize("seed", (0, 1))
def test_route_i8_reference_combine_tolerance(seed) -> None:
    # The tolerance 8-bit returns introduce against main's BF16 returns, as
    # the GPU test asserts it: the FP32 route sums differ by at most the
    # routes' half steps (RouteI8ErrorBound), each output then rounded to
    # BF16 once; and on Gaussian rows (one scale), the summed output's RMS
    # error is under 1 % of its RMS (printed; BF16 returns' under 0.3 %).
    import torch
    from lib.moe.rocm.ops.mega_moe.route_output import (
        RouteI8CombineReference,
        RouteI8ErrorBound,
    )

    rows = _route_rows(seed)
    main = rows.double().sum(dim=1)
    i8 = RouteI8CombineReference(rows).double()
    bound = RouteI8ErrorBound(rows).double()
    bf16_ulp = torch.exp2(torch.floor(torch.log2(i8.abs().clamp_min(1e-38))) - 7)
    assert bool(((i8 - main).abs() <= bound * (1 + 2**-10) + bf16_ulp).all())
    g = torch.Generator().manual_seed(seed + 100)
    plain = torch.randn((256, 6, 5120), generator=g).to(torch.bfloat16)
    exact = plain.double().sum(dim=1)
    rms = exact.pow(2).mean().sqrt()
    i8_rms = (RouteI8CombineReference(plain).double() - exact).pow(2).mean().sqrt()
    bf16_rms = (exact.float().to(torch.bfloat16).double() - exact).pow(2).mean().sqrt()
    print(
        f"route_i8 seed={seed} relative RMS error: 8-bit {float(i8_rms / rms):.5f} "
        f"BF16 {float(bf16_rms / rms):.5f}"
    )
    assert i8_rms / rms < 1e-2, float(i8_rms / rms)
    assert bf16_rms / rms < 3e-3, float(bf16_rms / rms)


# --- The prompt rows' 128-row stage-1 tile (P6f-3's stage-one half,
# PETIT_PROMPT_STAGE1_M128_REGIONS) ------------------------------------------


def test_petit_prompt_stage1_m128_regions_rows_and_probes() -> None:
    module = _launch_module()
    table = module.PETIT_PROMPT_STAGE1_M128_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_PROMPT_STAGE1_M128"
    _assert_prompt_regions(module, table, "m128_tiles")


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
def test_petit_prompt_stage1_m128_switch_values(value, forced) -> None:
    table = _launch_module().PETIT_PROMPT_STAGE1_M128_REGIONS
    _assert_prompt_switch(
        table, value, forced, "4", "TOKENSPEED_PETIT_PROMPT_STAGE1_M128"
    )


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, False))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("stage2", (False, True))
def test_petit_prompt_stage1_m128_follows_the_region(
    monkeypatch, ranks, experts, top_k, decode, forced, stage2
) -> None:
    # With the switch unset a call runs the 128-row stage-1 tile exactly
    # where the table holds its rows (none until the EP8 screen); "1" on
    # every call the decode modes leave that runs the eight-wave tile; "0"
    # on none. The decode modes, P6s2's stage two, the logical width and
    # P6r's returns decide as without it; the variant key gains "/m128" and
    # is otherwise the key with the switch off.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kPromptStage2Forced", True if stage2 else None)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    for n in (0, 1, 466, 1024, *_PROMPT_ROWS):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        monkeypatch.setattr(module, "kPromptStage1M128Forced", False)
        off_key = config.variant_key(n, reduce_routes=True)
        off = (
            adapter.DecodeModes(n),
            adapter.PromptStage2(n),
            adapter.PromptRouteI8(n),
            adapter.ComputeInterDim(n, 2304),
            module.MegaMoEStage1Tile(solution, n),
        )
        monkeypatch.setattr(module, "kPromptStage1M128Forced", forced)
        decoding = (
            ranks == 8 and 0 < n <= 1024 if decode is None else bool(decode) and n > 0
        )
        w8 = adapter.Stage1Tile(n)[1]
        in_region = _prompt_region(
            module.PETIT_PROMPT_STAGE1_M128_REGIONS, ranks, experts, top_k, n
        )
        m128 = (
            not decoding
            and n > 0
            and w8
            and (in_region if forced is None else bool(forced))
        )
        assert adapter.DecodeModes(n) is decoding, n
        assert adapter.PromptStage1M128(n) is m128, n
        assert module.MegaMoEPromptStage1M128(solution, n) is m128, n
        assert ops.mega_moe_prompt_stage1_m128(solution, n) is m128, n
        assert (
            adapter.DecodeModes(n),
            adapter.PromptStage2(n),
            adapter.PromptRouteI8(n),
            adapter.ComputeInterDim(n, 2304),
            module.MegaMoEStage1Tile(solution, n),
        ) == off, n
        key = config.variant_key(n, reduce_routes=True)
        assert ("/m128" in key[1]) is m128, (n, key)
        assert key[:1] + (key[1].replace("/m128", ""),) + key[2:] == off_key, n
        if m128 and "/ps2" in key[1]:
            assert key[1].index("/ps2") < key[1].index("/m128")


def test_petit_prompt_stage1_m128_keeps_main_at_every_main_probe(
    monkeypatch,
) -> None:
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptStage1M128Forced", None)
    table = module.PETIT_PROMPT_STAGE1_M128_REGIONS
    for adapter, key, impl in _prompt_probes(module, monkeypatch, table):
        assert adapter.PromptStage1M128(key.rows) is (
            impl != module.MAIN and not adapter.DecodeModes(key.rows)
        ), key


@pytest.mark.parametrize("ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (4, 384, 6)))
@pytest.mark.parametrize("compute_inter", (0, 2304))
@pytest.mark.parametrize("prompt_stage2", (False, True))
def test_prompt_stage1_m128_kernels(
    ranks, experts, top_k, compute_inter, prompt_stage2
) -> None:
    # The 128-row tile changes the stage-1 kernel (its own config: 128 rows
    # by 128 columns, eight waves as two 64-row halves of four, each wave the
    # 64-row tile's wave tile; claims by XCD and column tile in groups of 16
    # blocks) and only the stage-1 tile count of the stage-2 kernel (its
    # arrival mask: 20 or 18 tiles instead of 10 or 9); stage two's tiles,
    # staging, LDS and epilogue, and the combine, are main's. Its LDS is the
    # 64-row tile's.
    module = _launch_module()
    from lib.moe.rocm.mega_moe_config_selector import (
        MegaMoEStage1M64W8Config,
        MegaMoEStage1M128W8Config,
    )

    config = _config(ranks, experts, top_k, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
    kw = {"compute_inter": compute_inter} if compute_inter else {}
    if prompt_stage2:
        kw["prompt_stage2"] = True
    b1, b2, bc = adapter.Kernels(True, True, True, True, **kw)
    m1, m2, mc = adapter.Kernels(True, True, True, True, prompt_stage1_m128=True, **kw)
    width = compute_inter or 2560
    assert type(b1.Config) is MegaMoEStage1M64W8Config
    assert type(m1.Config) is MegaMoEStage1M128W8Config
    assert m1.cache_key != b1.cache_key and m2.cache_key != b2.cache_key
    assert mc.cache_key == bc.cache_key
    # Stage one: 128 x 128 tickets, 8 waves, the 64-row tile's wave tile.
    C, B = m1.Config, b1.Config
    assert (C.kGroupM, C.kStage1GroupN, C.kNumWarps, C.kThreads) == (128, 128, 8, 512)
    assert (B.kGroupM, B.kStage1GroupN, B.kNumWarps, B.kThreads) == (64, 256, 8, 512)
    assert C.Input.kGroupM == 128 and C.Input.kWaveRowGroups == 2
    assert B.Input.kWaveRowGroups == 1
    assert m1.kStage1TileCount == width // 128 and b1.kStage1TileCount == width // 256
    assert m1.Scheduler.kLinear1Tiles == width // 128
    assert m1.Scheduler.kStage1M == 128 and m1.Scheduler.kStage1MGroup == 16
    assert b1.Scheduler.kStage1MGroup == 0 and not b1.kStage1Grouped
    assert m1.kStage1Grouped and m1.kQuantRouteStride == 16
    assert b1.kQuantRouteStride == 8
    mt, bt = m1.Stage1Tiles.TileOps, b1.Stage1Tiles.TileOps
    assert (mt.MatmulOp.kMRepeats, mt.MatmulOp.kNRepeats) == (
        bt.MatmulOp.kMRepeats,
        bt.MatmulOp.kNRepeats,
    )
    assert m1.Stage1Tiles.kAccumFragments == b1.Stage1Tiles.kAccumFragments == 8
    assert m1.ActivationQuantizer.kInputFragments == 8
    assert m1.ActivationQuantizer.kWaveM128 and not b1.ActivationQuantizer.kWaveM128
    w, wb = C.W13, B.W13
    assert (w.kGroupN, w.kTileM, w.kWaveTileM, w.kWaveTileN, w.kLoadGlobal) == (
        128,
        128,
        64,
        32,
        2,
    )
    assert (wb.kGroupN, wb.kWaveTileM, wb.kWaveTileN, wb.kLoadGlobal) == (
        256,
        64,
        32,
        2,
    )
    # LDS: the quantizer's 128 x 128 words equal 64 x 256; the input staging
    # (two stages of 128 rows) stays below them.
    assert m1.ActivationQuantizer.kQuantizeShmWords == (
        b1.ActivationQuantizer.kQuantizeShmWords
    )
    assert m1.Stage1Op.kShmWords < m1.ActivationQuantizer.kQuantizeShmWords
    assert m1.kShmWords == b1.kShmWords
    assert module.raw_lds_attrs(m1) == module.raw_lds_attrs(b1)
    # Stage two: main's kernel but for the arrival mask's tile count.
    assert m2.kPromptStage1M128 and not b2.kPromptStage1M128
    assert m2.kStage1TileCount == width // 128 and b2.kStage1TileCount == width // 256
    assert m2.Stage2Tiles is b2.Stage2Tiles
    assert type(m2.Stage2Epilogue) is type(b2.Stage2Epilogue)
    assert m2.kShmWords == b2.kShmWords and m2.kK256Tiles == b2.kK256Tiles
    assert m2.kStage2GridBlocks == b2.kStage2GridBlocks
    assert m2.kLaunchAttrs == b2.kLaunchAttrs
    assert not m2.kStage1Grouped
    # Only an eight-wave, separate stage two.
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, False, True, prompt_stage1_m128=True)
    with pytest.raises(AssertionError):
        adapter.Kernels(
            True, True, True, True, fuse_stage2=True, prompt_stage1_m128=True
        )


def test_prompt_stage1_m128_waves_load_main_waves_weights() -> None:
    # Each wave of a 128-column tile t reads, for every 16-column fragment,
    # the W13 value bytes and the 32-column scale words main's 64-row tile's
    # wave 4 (t % 2) + w % 4 of tile t // 2 reads (the tile base and the
    # wave's offset, from the layouts' own host arithmetic), for both
    # halves; the two halves read the same weights. So a 128-row ticket's
    # each wave runs the 64-row tile's MFMAs on main's weights.
    module = _launch_module()
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
    m1, _, _ = adapter.Kernels(True, True, True, True, prompt_stage1_m128=True)
    b1, _, _ = adapter.Kernels(True, True, True, True)
    dim = adapter.Config.kDim
    k256 = dim // 256

    def value_bytes(layout, tile, wid, fragment):
        return (
            tile * layout.kGroupN * dim // 2
            + layout.LayoutSelector.ValueOffsetBytes(wid, fragment, dim)
        )

    def scale_word(layout, tile, wid):
        groups = layout.kGroupN // 64
        return (dim // 128) * groups * 64 * tile + (
            layout.LayoutSelector.N32Offset(wid, 0) * k256 * 64
        )

    mw, bw = m1.Config.W13, b1.Config.W13
    for tile in range(2560 // 128):
        for wid in range(8):
            main_tile, main_wid = tile // 2, 4 * (tile % 2) + wid % 4
            for fragment in range(mw.kLoadGlobal):
                assert value_bytes(mw, tile, wid, fragment) == value_bytes(
                    bw, main_tile, main_wid, fragment
                ), (tile, wid, fragment)
            assert scale_word(mw, tile, wid) == scale_word(bw, main_tile, main_wid)
    # The W13 kernel arguments' per-tile scale stride (MxFp4W13.Initialize).
    assert m1.Config.W13Weights.kScaleGroupsPerOutputTile == 2
    assert b1.Config.W13Weights.kScaleGroupsPerOutputTile == 4


def _grouped_claims(blocks, tiles, group, shards=8):
    # The CPU model of MegaMoETwoStageScheduler.GetStage1GroupedWork's
    # arithmetic: (block, tile) of claim ``claim`` of shard ``shard``, or None
    # past the last.
    slabs, rest = tiles // shards, tiles % shards
    own = group // shards
    slab_claims = slabs * group
    group_claims = slab_claims + rest * own
    full = blocks // group
    grouped = full * group_claims

    def claim_work(shard, claim):
        if claim < grouped:
            g, r = divmod(claim, group_claims)
            if r < slab_claims:
                return g * group + r % group, shard + shards * (r // group)
            r -= slab_claims
            return g * group + shard * own + r // max(rest, 1), slabs * shards + (
                r % max(rest, 1)
            )
        tail = shard + shards * (claim - grouped)
        block, tile = full * group + tail // tiles, tail % tiles
        return (block, tile) if block < blocks else None

    return claim_work


@pytest.mark.parametrize("tiles", (20, 18, 10, 9, 8, 16, 24))
@pytest.mark.parametrize("group", (8, 16, 32))
def test_petit_prompt_stage1_m128_claims_cover_every_ticket_once(tiles, group) -> None:
    # Every (block, column tile) of a call is claimed exactly once over the
    # eight shards, each shard's claims end at its first empty one (a CTA
    # stops at its first invalid ticket), the shards' counts differ by at
    # most one, and inside the full groups a column tile below 8a runs only
    # on shard tile % 8 (its W13 tile on one XCD).
    claim_work = None
    for blocks in (0, 1, 7, 8, 15, 16, 17, 31, 32, 47, 63, 64, 100, 211, 256, 1300):
        claim_work = _grouped_claims(blocks, tiles, group)
        seen = {}
        counts = []
        for shard in range(8):
            claim = 0
            while (work := claim_work(shard, claim)) is not None:
                assert work not in seen, (blocks, shard, claim, work)
                seen[work] = shard
                claim += 1
            for later in range(claim, claim + 3 * tiles * group):
                assert claim_work(shard, later) is None
            counts.append(claim)
        assert set(seen) == {(b, t) for b in range(blocks) for t in range(tiles)}
        assert max(counts) - min(counts) <= 1, (blocks, counts)
        full = blocks // group * group
        for (block, tile), shard in seen.items():
            if block < full and tile < tiles // 8 * 8:
                assert shard == tile % 8, (block, tile, shard)
    # The model's constants are the device code's.
    module = _launch_module()
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
    for compute_inter, tiles in ((0, 20), (2304, 18)):
        kw = {"compute_inter": compute_inter} if compute_inter else {}
        m1, _, _ = adapter.Kernels(
            True, True, True, True, prompt_stage1_m128=True, **kw
        )
        s = m1.Scheduler
        assert s.kLinear1Tiles == tiles and s.kStage1MGroup == 16
        assert (s.kGroupedSlabs, s.kGroupedRest, s.kGroupedOwnBlocks) == (
            tiles // 8,
            tiles % 8,
            2,
        )
        assert s.kGroupedClaims == tiles // 8 * 16 + tiles % 8 * 2


@pytest.mark.parametrize("num_tokens", (466, 1024, 1025, 4096, 32768))
@pytest.mark.parametrize("forced", (None, True, False))
def test_prompt_stage1_m128_launches(monkeypatch, num_tokens, forced) -> None:
    # Invoke launches the 128-row stage-1 kernel and its stage-2 kernel only
    # on a call the table or the switch covers, on main's grids and with
    # main's attributes (the same LDS request); main's kernels elsewhere and
    # beside the decode modes' fused launch.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptStage1M128Forced", forced)
    launches = _record_grid_launches(
        module, monkeypatch, live_rows=None, include_early=False
    )
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    params = _launch_params(module, C, num_tokens, reduce_routes=True, round_rows=None)
    assert adapter.Invoke(params, compile_only=False) == 0
    switched = list(launches)
    launches.clear()
    monkeypatch.setattr(module, "kPromptStage1M128Forced", False)
    assert adapter.Invoke(params, compile_only=False) == 0
    main = list(launches)
    monkeypatch.setattr(module, "kPromptStage1M128Forced", forced)
    decoding = num_tokens <= 1024
    m128 = adapter.PromptStage1M128(num_tokens)
    assert m128 is (
        not decoding
        and (
            _prompt_region(
                module.PETIT_PROMPT_STAGE1_M128_REGIONS, 8, 384, 6, num_tokens
            )
            if forced is None
            else bool(forced)
        )
    )
    names = [n for n, _, _, _ in switched]
    assert names == [n for n, _, _, _ in main]
    if decoding:
        assert names == ["MegaMoEStage12", "MegaMoECombine"]
        assert switched[0][2][-1] is main[0][2][-1]
        assert not switched[0][2][-1].kStage1Grouped
        return
    assert names == ["MegaMoEStage1", "MegaMoEStage2", "MegaMoECombine"]
    stage1, stage2, combine = (launch[2][-1] for launch in switched)
    main1, main2, main_combine = (launch[2][-1] for launch in main)
    assert stage1.kStage1Grouped is m128 and stage2.kPromptStage1M128 is m128
    assert not main1.kStage1Grouped and not main2.kPromptStage1M128
    assert (stage1 is main1) is not m128 and (stage2 is main2) is not m128
    assert combine.cache_key == main_combine.cache_key
    if m128:
        assert stage1.Config.kGroupM == 128 and main1.Config.kGroupM == 64
        assert stage2.kStage1TileCount == 2 * main2.kStage1TileCount
    for launch, main_launch in zip(switched, main):
        # Main's grids, arguments but the kernel, and attributes.
        assert launch[1] == main_launch[1]
        assert launch[2][:-1] == main_launch[2][:-1]
        assert launch[3] == main_launch[3]
    assert switched[0][1] == (C.kNumSMs,)
    assert switched[0][3]["llvm_fn_attrs"] == module.raw_lds_attrs(main1)


def test_petit_prompt_stage1_m128_variants_are_compiled(monkeypatch) -> None:
    module = _launch_module()
    for n, key, on in _prompt_variant_keys(
        module,
        monkeypatch,
        "kPromptStage1M128Forced",
        module.PETIT_PROMPT_STAGE1_M128_REGIONS,
    ):
        assert ("/m128" in key) is on, n


def _proposed_prompt_table(module, name, implementation):
    # Both candidate schedules use the same two geometries and row range.
    return module.RegionTable(
        name=name,
        switch=f"TOKENSPEED_{name.upper()}",
        rows=tuple(
            module.RegionRow(
                impl=implementation,
                platform="gfx950",
                model="*",
                layout="ep8",
                rows=module.Span(4096, 32768),
                shape=shape,
                evidence="proposed",
            )
            for shape in ((384, 6, 5120, 2560), (416, 6, 5120, 2560))
        ),
        forced_impl=implementation,
    )


@pytest.mark.parametrize("experts", (384, 416))
def test_petit_prompt_stage1_m128_proposed_rows(monkeypatch, experts) -> None:
    # With the proposed rows in the table and the switch unset, an EP8 call of
    # the target's geometries runs m128 exactly at 4,096-32,768 rows a rank;
    # EP4 and the DSpark draft keep main's; startup's counts gain only the
    # row edge's first count of each Triton integer class (4,096 and 4,097),
    # each of whose keys carries /m128.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptStage1M128Forced", None)
    config = _config(8, experts, 6, 32768, logical_inter_dim=2304)
    main_counts = config.variant_token_counts(reduce_routes=True)
    monkeypatch.setattr(
        module,
        "PETIT_PROMPT_STAGE1_M128_REGIONS",
        _proposed_prompt_table(module, "petit_prompt_stage1_m128", "m128_tiles"),
    )
    for n in (1024, 1025, 4095, 4096, 4097, 26934, 32768):
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
        assert adapter.PromptStage1M128(n) is (n >= 4096), n
        key = config.variant_key(n, reduce_routes=True)
        assert ("/m128" in key[1]) is (n >= 4096), (n, key)
    for ranks, other, top_k in ((4, 384, 6), (8, 128, 3)):
        other_config = _config(ranks, other, top_k, 32768)
        adapter = module._MegaMoESolution(other_config._solution_id_for_tokens(8192))
        assert not adapter.PromptStage1M128(8192)
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(counts) - set(main_counts) == {4096, 4097}
    assert set(main_counts) <= set(counts)
    for n in (4096, 4097):
        assert "/m128" in config.variant_key(n, reduce_routes=True)[1]


# --- The prompt rows' early stage two (P6f-4,
# PETIT_PROMPT_EARLY_STAGE2_REGIONS) -----------------------------------------


def test_petit_prompt_early_stage2_regions_rows_and_probes() -> None:
    module = _launch_module()
    table = module.PETIT_PROMPT_EARLY_STAGE2_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2"
    _assert_prompt_regions(module, table, "early_stage2")


@pytest.mark.parametrize("value,forced", [("", None), ("1", True), ("0", False)])
def test_petit_prompt_early_stage2_switch_values(value, forced) -> None:
    table = _launch_module().PETIT_PROMPT_EARLY_STAGE2_REGIONS
    _assert_prompt_switch(
        table, value, forced, "4", "TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2"
    )


@pytest.mark.parametrize(
    "value,expected",
    [
        ("", (2, 7)),
        ("2,7", (2, 7)),
        (" 8,4 ", (8, 4)),
        ("2,16", (2, 16)),
        ("32,1", (32, 1)),
        ("1,7", None),
        ("0,7", None),
        ("2,0", None),
        ("2,17", None),
        ("33,4", None),
        ("2", None),
        ("2,7,1", None),
        ("on", None),
    ],
)
def test_petit_prompt_early_stage2_set_values(value, expected) -> None:
    # The early set (K, P): the reference's EP8 tune (one CTA in 2, 7/16) by
    # default; the screen's sub-variant variable names another; K below 2
    # (no CTA left to drain a shard's stage-1 queue) and P outside 1-16 are
    # refused.
    module = _launch_module()
    variable = module.PETIT_PROMPT_EARLY_STAGE2_SET_VARIABLE
    assert variable == "TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2_SET"
    assert module.kPromptEarlyStage2DefaultSet == (2, 7)
    assert module._prompt_early_stage2_set({}) == (2, 7)
    if expected is None:
        with pytest.raises(ValueError, match=variable):
            module._prompt_early_stage2_set({variable: value})
    else:
        assert module._prompt_early_stage2_set({variable: value}) == expected


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, False))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("stage2", (False, True))
@pytest.mark.parametrize("m128", (False, True))
def test_petit_prompt_early_stage2_follows_the_region(
    monkeypatch, ranks, experts, top_k, decode, forced, stage2, m128
) -> None:
    # With the switch unset a call runs the early stage two exactly where the
    # table holds its rows (none until the EP8 screen); "1" on every call the
    # decode modes leave that runs the eight-wave stage-1 tile; "0" on none.
    # The decode modes, P6s2's stage two, the 128-row stage-1 tile, P6f-1's
    # combine, the logical width and P6r's returns decide as without it; the
    # variant key gains "/es2" (after "/m128") and is otherwise the key with
    # the switch off.
    module = _launch_module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kPromptStage2Forced", True if stage2 else None)
    monkeypatch.setattr(module, "kPromptStage1M128Forced", True if m128 else None)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    for n in (0, 1, 466, 1024, *_PROMPT_ROWS):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        monkeypatch.setattr(module, "kPromptEarlyStage2Forced", False)
        off_key = config.variant_key(n, reduce_routes=True)
        off = (
            adapter.DecodeModes(n),
            adapter.PromptStage2(n),
            adapter.PromptStage1M128(n),
            adapter.PromptCombine(n),
            adapter.PromptRouteI8(n),
            adapter.ComputeInterDim(n, 2304),
            module.MegaMoEStage1Tile(solution, n),
        )
        monkeypatch.setattr(module, "kPromptEarlyStage2Forced", forced)
        decoding = (
            ranks == 8 and 0 < n <= 1024 if decode is None else bool(decode) and n > 0
        )
        w8 = adapter.Stage1Tile(n)[1]
        in_region = _prompt_region(
            module.PETIT_PROMPT_EARLY_STAGE2_REGIONS, ranks, experts, top_k, n
        )
        early = (
            not decoding
            and n > 0
            and w8
            and (in_region if forced is None else bool(forced))
        )
        assert adapter.DecodeModes(n) is decoding, n
        assert adapter.PromptEarlyStage2(n) is early, n
        assert module.MegaMoEPromptEarlyStage2(solution, n) is early, n
        assert ops.mega_moe_prompt_early_stage2(solution, n) is early, n
        assert (
            adapter.DecodeModes(n),
            adapter.PromptStage2(n),
            adapter.PromptStage1M128(n),
            adapter.PromptCombine(n),
            adapter.PromptRouteI8(n),
            adapter.ComputeInterDim(n, 2304),
            module.MegaMoEStage1Tile(solution, n),
        ) == off, n
        key = config.variant_key(n, reduce_routes=True)
        assert ("/es2" in key[1]) is early, (n, key)
        assert key[:1] + (key[1].replace("/es2", ""),) + key[2:] == off_key, n
        for before in ("/ps2", "/m128"):
            if early and before in key[1]:
                assert key[1].index(before) < key[1].index("/es2")


def test_petit_prompt_early_stage2_keeps_main_at_every_main_probe(
    monkeypatch,
) -> None:
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptEarlyStage2Forced", None)
    table = module.PETIT_PROMPT_EARLY_STAGE2_REGIONS
    for adapter, key, impl in _prompt_probes(module, monkeypatch, table):
        assert adapter.PromptEarlyStage2(key.rows) is (
            impl != module.MAIN and not adapter.DecodeModes(key.rows)
        ), key


@pytest.mark.parametrize("ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (4, 384, 6)))
@pytest.mark.parametrize("compute_inter", (0, 2304))
@pytest.mark.parametrize("prompt_stage2", (False, True))
@pytest.mark.parametrize("m128", (False, True))
@pytest.mark.parametrize("route_i8", (None, "capable", "selected"))
def test_prompt_early_stage2_kernels(
    ranks, experts, top_k, compute_inter, prompt_stage2, m128, route_i8
) -> None:
    # The early stage two changes the stage-1 kernel (its stage-one tiles,
    # config, claims and LDS are main's; it adds the eight-wave stage-two
    # ticket of one block by two W2 tiles with write-through stage-1 rows,
    # the returns' destinations loaded ahead, or P6r's 8-bit returns in a
    # capable round) and the stage-2 kernel only in its claims (its tiles,
    # epilogue, LDS, grid and attributes are main's or P6s2's); the combine
    # is untouched.
    module = _launch_module()
    route_output = _early_stage2_route_output()
    config = _config(ranks, experts, top_k, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
    kw = {"compute_inter": compute_inter} if compute_inter else {}
    if prompt_stage2:
        kw["prompt_stage2"] = True
    if m128:
        kw["prompt_stage1_m128"] = True
    if route_i8:
        kw["route_i8_capable"] = True
        kw["route_i8"] = route_i8 == "selected"
    b1, b2, bc = adapter.Kernels(True, True, True, True, **kw)
    e1, e2, ec = adapter.Kernels(True, True, True, True, early_stage2=(2, 7), **kw)
    f1, f2, _ = adapter.Kernels(True, True, True, True, early_stage2=(8, 4), **kw)
    assert len({b1.cache_key, e1.cache_key, f1.cache_key}) == 3
    assert len({b2.cache_key, e2.cache_key}) == 2 and e2.cache_key == f2.cache_key
    assert ec.cache_key == bc.cache_key
    # Stage one: main's (or m128's) config, tiles, claims and LDS.
    assert type(e1.Config) is type(b1.Config)
    assert e1.Config.cache_key == b1.Config.cache_key
    assert (e1.kStage1TileCount, e1.kStage1Grouped) == (
        b1.kStage1TileCount,
        b1.kStage1Grouped,
    )
    # Its pair tickets stage two blocks' input K stages; stage one's LDS
    # (the quantizer's) still bounds the launch's.
    assert e1.kComputeWords >= 2 * e1.Stage2Input.kInputShmWords
    assert e1.kShmWords == b1.kShmWords
    assert module.raw_lds_attrs(e1) == module.raw_lds_attrs(b1)
    assert e1.kEarlyStage2PairTickets == 4 and not e1.kShareW2
    assert e1.kEarlyStage2 and (e1.kEarlyStage2K, e1.kEarlyStage2P) == (2, 7)
    assert (f1.kEarlyStage2K, f1.kEarlyStage2P) == (8, 4)
    assert not b1.kEarlyStage2 and not b1.kStage2Wide
    assert e1.kStage2Wide and not e1.kFuseStage2 and not e1.kStage2Claimed
    # Its stage-two ticket: two four-wave W2 tiles a CTA, the returns'
    # destinations loaded ahead with main's stores, or P6r's 8-bit returns.
    if route_i8:
        assert (
            type(e1.Stage2Epilogue) is route_output.MegaMoETwoStage2WideRouteI8Epilogue
        )
        assert e1.kRouteI8Capable and not e1.kLoadedReturns
    else:
        assert (
            type(e1.Stage2Epilogue) is route_output.MegaMoETwoStage2WideReturnsEpilogue
        )
        assert e1.Stage2Epilogue.kRouteStoreAux == b2.Stage2Epilogue.kRouteStoreAux
        assert e1.kLoadedReturns and not e1.kDecodeReturns
    assert e1.Stage2Tiles is b2.Stage2Tiles
    assert e1.kK256Tiles == b2.kK256Tiles
    assert e1.Scheduler.kLinear2Tiles % 2 == 0
    assert e1.kEarlyStage2DoneOffset == e2.kEarlyStage2DoneOffset
    # Stage two: main's (or P6s2's) kernel but its claims.
    assert e2.kStage2Claimed and not b2.kStage2Claimed and not e2.kEarlyStage2
    assert type(e2.Stage2Epilogue) is type(b2.Stage2Epilogue)
    assert e2.Stage2Tiles is b2.Stage2Tiles
    # Its expert metadata in LDS (two words a lane: 512 bytes at 52 slots a
    # rank), read each claim.
    lanes = e2.Scheduler.kNumExpertsPerLane
    assert e2.kClaimMetadataWord == b2.kShmWords
    assert e2.kShmWords == b2.kShmWords + 2 * 64 * lanes
    assert e2.kK256Tiles == b2.kK256Tiles
    assert e2.kStage2GridBlocks == b2.kStage2GridBlocks
    assert e2.kLaunchAttrs == b2.kLaunchAttrs
    assert e2.kStage1TileCount == b2.kStage1TileCount
    assert e2.kRouteI8Capable == b2.kRouteI8Capable
    # Only an eight-wave stage one with its stage two in its own launch.
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, False, True, early_stage2=(2, 7))
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, True, True, fuse_stage2=True, early_stage2=(2, 7))
    # K >= 2 keeps CTAs that drain every shard's stage-1 queue.
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, True, True, early_stage2=(1, 7))


def _early_stage2_route_output():
    import lib.moe.rocm.ops.mega_moe.route_output as route_output

    return route_output


def test_prompt_early_stage2_done_word_is_its_own() -> None:
    # The finished stage-1 ticket count lives in the second work-head set's
    # first 64-byte line, past the head word the dispatch clears and the
    # claims count on, and before the next head: no other area of the local
    # workspace is it.
    module = _launch_module()
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(4096))
    e1, e2, _ = adapter.Kernels(True, True, True, True, early_stage2=(2, 7))
    W = e1.Workspace
    head = W.DirectPushWorkHeadOffset(0, 1)
    assert W.kDirectWorkShardStride == 64
    assert head + 4 <= e1.kEarlyStage2DoneOffset
    assert e1.kEarlyStage2DoneOffset + 4 <= W.DirectPushWorkHeadOffset(1, 1)
    heads = {
        W.DirectPushWorkHeadOffset(shard, head_set)
        for shard in range(W.kDirectWorkShards)
        for head_set in range(W.kDirectWorkHeadSets)
    }
    assert e1.kEarlyStage2DoneOffset not in heads
    assert e1.kEarlyStage2DoneOffset < W.InputTokenTopKExpertIDOffset()


def _early_stage2_schedule(experts, tiles, k, p, seed, sms=256, shards=8):
    # The CPU model of the early stage two's claims (ComputeStage1Only's early
    # limit, NextEarlyStage2Work, ComputeStage2Claimed) over a random
    # interleaving of the launch's CTAs, all resident. ``experts`` lists each
    # expert's 32-row blocks. Stage-1 tickets (a block by a column tile,
    # block-major) come from eight shard heads (shard + 8 * claim); stage-two
    # tickets (a block by one of its 20 W2 tiles) from eight more, counted
    # four a pair ticket: pair ticket ``shard + 8 * (c // 4)`` (an expert's
    # blocks 2q and 2q + 1, by W2 tiles 2r and 2r + 1, pair-major:
    # GetStage2WidePairWork) holds the shard's claims c to c + 3. A CTA runs
    # a claimed ticket for a random time; it leaves stage one at its shard's
    # first invalid claim, or, early (one in k of its shard), after a ticket
    # past p/16 of the stage-1 tickets; past stage one it claims a pair
    # ticket (four claims) while some stage-1 ticket is unfinished, waiting
    # until its blocks' stage-1 tiles finished; the claimed stage-2 launch
    # then takes the rest one claim at a time. Returns the stage-1 tickets
    # run, the stage-two (block, W2 tile) tickets each launch ran, and
    # whether the launch hung (a CTA waiting on a tile that nothing in flight
    # or still in stage one will finish).
    import random

    rng = random.Random(seed)
    blocks = sum(experts)
    total1 = blocks * tiles
    pairs = []  # (first block, blocks) of each pair of an expert's blocks
    base = 0
    for count in experts:
        for q in range(0, count, 2):
            pairs.append((base + q, min(2, count - q)))
        base += count
    pair_tickets = len(pairs) * 10

    def pair_work(pid):
        if pid >= pair_tickets:
            return None
        first, count = pairs[pid // 10]
        return first, count, 2 * (pid % 10)

    head1, head2 = [0] * shards, [0] * shards
    state = {c: "s1" for c in range(sms)}
    free_at = {c: 0 for c in range(sms)}
    waits = {}
    finish = {}
    stage1_run, early_run, rest_run = [], [], []
    limit = total1 * p // 16
    step = 0
    while True:
        step += 1
        done = {t for t, at in finish.items() if at <= step}
        for c, needed in list(waits.items()):
            if needed <= done:
                del waits[c]
                free_at[c] = step + rng.randint(1, 30)
        runnable = [
            c
            for c in range(sms)
            if state[c] != "gone" and c not in waits and free_at[c] <= step
        ]
        if not runnable:
            if all(v == "gone" for v in state.values()):
                break
            if waits and all(at <= step for at in finish.values()):
                return stage1_run, early_run, rest_run, True
            continue
        c = rng.choice(runnable)
        shard = c % shards
        if state[c] == "s1":
            ticket = shard + shards * head1[shard]
            head1[shard] += 1
            if ticket >= total1:
                state[c] = "s2"
                continue
            stage1_run.append(ticket)
            free_at[c] = finish[ticket] = step + rng.randint(1, 40)
            if (c // shards) % k == 0 and ticket >= limit:
                state[c] = "s2"
            continue
        if len(done) >= total1:
            state[c] = "gone"
            continue
        assert head2[shard] % 4 == 0
        work = pair_work(shard + shards * (head2[shard] // 4))
        head2[shard] += 4
        if work is None:
            state[c] = "gone"
            continue
        first, count, tile = work
        early_run += [(first + h, tile + t) for h in range(count) for t in range(2)]
        waits[c] = {(first + h) * tiles + t for h in range(count) for t in range(tiles)}
    for shard in range(shards):
        while True:
            claim = head2[shard]
            head2[shard] += 1
            work = pair_work(shard + shards * (claim // 4))
            if work is None:
                break
            first, count, tile = work
            half, sub = (claim % 4) // 2, claim % 2
            if half < count:
                rest_run.append((first + half, tile + sub))
    return stage1_run, early_run, rest_run, False


_EARLY_STAGE2_EXPERTS = {
    0: [],
    1: [1],
    3: [3],
    26: [1, 4, 0, 7, 2, 3, 9],
    211: [5, 0, 13, 1, 2, 40, 7, 3, 3, 64, 11, 2, 9, 17, 6, 28],
}


@pytest.mark.parametrize("k,p", ((2, 7), (8, 4), (2, 16), (32, 1), (4, 8)))
@pytest.mark.parametrize("blocks", (0, 1, 3, 26, 211))
@pytest.mark.parametrize("seed", (0, 1))
def test_petit_prompt_early_stage2_runs_every_ticket_once(k, p, blocks, seed) -> None:
    # Every stage-1 ticket runs once; every stage-two (block, W2 tile) runs
    # once, in the stage-1 launch or the claimed stage-2 launch; no stage-two
    # ticket waits on a stage-1 tile that no CTA still in stage one can claim
    # (each shard keeps CTAs that are not early: k >= 2).
    tiles = 10
    experts = _EARLY_STAGE2_EXPERTS[blocks]
    assert sum(experts) == blocks
    stage1_run, early_run, rest_run, stranded = _early_stage2_schedule(
        experts, tiles, k, p, seed
    )
    assert sorted(stage1_run) == list(range(blocks * tiles))
    run = early_run + rest_run
    assert len(run) == len(set(run))
    assert set(run) == {(b, t) for b in range(blocks) for t in range(20)}
    assert not stranded
    # Each shard of the 256-CTA launch has CTAs in both sets for every k the
    # set variable allows.
    for kk in range(2, 33):
        for shard in range(8):
            ctas = [c for c in range(256) if c % 8 == shard]
            early = [c for c in ctas if (c // 8) % kk == 0]
            assert early and len(early) < len(ctas), (kk, shard)


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_petit_prompt_early_stage2_needs_late_ctas(seed) -> None:
    # The model's hang check bites: with every CTA early (k = 1, which the
    # set variable and the kernel refuse) the stage-1 tickets past the limit
    # are never claimed and a stage-two ticket waits forever.
    experts = _EARLY_STAGE2_EXPERTS[211]
    _, _, _, stranded = _early_stage2_schedule(experts, 10, 1, 1, seed)
    assert stranded


@pytest.mark.parametrize("num_tokens", (466, 1024, 1025, 4096, 32768))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("others", (False, True))
def test_prompt_early_stage2_launches(monkeypatch, num_tokens, forced, others) -> None:
    # Invoke launches the early stage-1 kernel (MegaMoEStage1Early, with
    # MegaMoEStage12's arguments) and the claimed stage-2 kernel only on a
    # call the table or the switch covers, on main's grids and with main's
    # attributes (the same LDS request); main's kernels elsewhere and beside
    # the decode modes' fused launch; with P6s2, P6r, P6f-1 and P6f-3 on as
    # well ("others"), theirs.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptEarlyStage2Forced", forced)
    for name in (
        "kPromptStage2Forced",
        "kPromptRouteI8Forced",
        "kPromptCombineForced",
        "kPromptStage1M128Forced",
    ):
        monkeypatch.setattr(module, name, True if others else False)
    launches = _record_grid_launches(
        module, monkeypatch, live_rows=None, include_early=True
    )
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    params = _launch_params(module, C, num_tokens, reduce_routes=True, round_rows=None)
    w2, scales_w2 = object(), object()
    params.w2, params.scales_w2 = w2, scales_w2
    assert adapter.Invoke(params, compile_only=False) == 0
    switched = list(launches)
    launches.clear()
    monkeypatch.setattr(module, "kPromptEarlyStage2Forced", False)
    assert adapter.Invoke(params, compile_only=False) == 0
    main = list(launches)
    monkeypatch.setattr(module, "kPromptEarlyStage2Forced", forced)
    decoding = num_tokens <= 1024
    early = adapter.PromptEarlyStage2(num_tokens)
    assert early is (
        not decoding
        and (
            _prompt_region(
                module.PETIT_PROMPT_EARLY_STAGE2_REGIONS, 8, 384, 6, num_tokens
            )
            if forced is None
            else bool(forced)
        )
    )
    names = [n for n, _, _, _ in switched]
    if decoding:
        assert names == [n for n, _, _, _ in main]
        assert names == ["MegaMoEStage12", "MegaMoECombine"]
        assert switched[0][2][-1] is main[0][2][-1]
        assert not switched[0][2][-1].kEarlyStage2
        return
    assert [n for n, _, _, _ in main] == [
        "MegaMoEStage1",
        "MegaMoEStage2",
        "MegaMoECombine",
    ]
    if not early:
        assert names == [n for n, _, _, _ in main]
        for launch, main_launch in zip(switched, main):
            assert launch[1:3] == main_launch[1:3] and launch[3] == main_launch[3]
        return
    assert names == ["MegaMoEStage1Early", "MegaMoEStage2", "MegaMoECombine"]
    stage1, stage2, combine = (launch[2][-1] for launch in switched)
    main1, main2, main_combine = (launch[2][-1] for launch in main)
    assert stage1.kEarlyStage2 and stage2.kStage2Claimed
    assert (stage1.kEarlyStage2K, stage1.kEarlyStage2P) == (2, 7)
    assert stage1.Config.cache_key == main1.Config.cache_key
    assert stage2.kPromptStage2 is main2.kPromptStage2
    assert stage2.kRouteI8Capable is main2.kRouteI8Capable
    assert combine.cache_key == main_combine.cache_key
    # MegaMoEStage1Early takes MegaMoEStage12's arguments: MegaMoEStage1's with
    # the W2 weights, scales and bias after w13's bias.
    args1, main_args1 = switched[0][2], main[0][2]
    assert args1[:4] == main_args1[:4]
    assert args1[4:7] == (w2, scales_w2, None)
    assert args1[7:-1] == main_args1[4:-1]
    for launch, main_launch in zip(switched, main):
        # Main's grids and attributes, but the stage-2 launch's LDS request,
        # 512 bytes more for its expert metadata (kClaimMetadataWord).
        assert launch[1] == main_launch[1]
        if launch[0] != "MegaMoEStage2":
            assert launch[3] == main_launch[3]
    attrs = dict(switched[1][3])
    assert attrs.pop("llvm_fn_attrs") == (
        module.raw_lds_attrs(stage2) + stage2.kLaunchAttrs
    )
    main_attrs = dict(main[1][3])
    main_attrs.pop("llvm_fn_attrs")
    assert attrs == main_attrs
    assert module.raw_lds_attrs(stage2) == (
        ("amdgpu-lds-size", str((main2.kShmWords + 128 + 3) // 4 * 16)),
    )
    assert switched[1][2][:-1] == main[1][2][:-1]
    assert switched[0][1] == (C.kNumSMs,)
    assert switched[0][3]["llvm_fn_attrs"] == module.raw_lds_attrs(main1)


def test_petit_prompt_early_stage2_variants_are_compiled(monkeypatch) -> None:
    module = _launch_module()
    for n, key, on in _prompt_variant_keys(
        module,
        monkeypatch,
        "kPromptEarlyStage2Forced",
        module.PETIT_PROMPT_EARLY_STAGE2_REGIONS,
    ):
        assert ("/es2" in key) is on, n


@pytest.mark.parametrize("experts", (384, 416))
def test_petit_prompt_early_stage2_proposed_rows(monkeypatch, experts) -> None:
    # With the proposed rows in the table and the switch unset, an EP8 call of
    # the target's geometries runs the early stage two exactly at
    # 4,096-32,768 rows a rank; EP4 and the DSpark draft keep main's;
    # startup's counts gain only the row edge's first count of each Triton
    # integer class (4,096 and 4,097), each of whose keys carries /es2.
    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kPromptEarlyStage2Forced", None)
    config = _config(8, experts, 6, 32768, logical_inter_dim=2304)
    main_counts = config.variant_token_counts(reduce_routes=True)
    monkeypatch.setattr(
        module,
        "PETIT_PROMPT_EARLY_STAGE2_REGIONS",
        _proposed_prompt_table(module, "petit_prompt_early_stage2", "early_stage2"),
    )
    for n in (1024, 1025, 4095, 4096, 4097, 26934, 32768):
        adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
        assert adapter.PromptEarlyStage2(n) is (n >= 4096), n
        key = config.variant_key(n, reduce_routes=True)
        assert ("/es2" in key[1]) is (n >= 4096), (n, key)
    for ranks, other, top_k in ((4, 384, 6), (8, 128, 3)):
        other_config = _config(ranks, other, top_k, 32768)
        adapter = module._MegaMoESolution(other_config._solution_id_for_tokens(8192))
        assert not adapter.PromptEarlyStage2(8192)
    counts = config.variant_token_counts(reduce_routes=True)
    assert set(counts) - set(main_counts) == {4096, 4097}
    assert set(main_counts) <= set(counts)
    for n in (4096, 4097):
        assert "/es2" in config.variant_key(n, reduce_routes=True)[1]


def test_share_input_bounds_and_route_identity():
    config = _config(8, 416, 6, 32768)
    adapter = _launch_module()._MegaMoESolution(config._solution_id)
    w = adapter.Workspace
    start = w.RouteIndexOffset(0, 0, 0)
    end = w.InputTokenTopKExpertWeightOffset()
    assert start > w.InputTokenTopKExpertIDOffset() + 192 * 4
    assert w.RouteOrdinalOffset(0) == start
    assert w.RouteOrdinalOffset(196607) + 4 == start + 786432 <= end
    for source in range(8):
        for flag in (0, 1 << 31):
            for token in (0, 17, 32767):
                assert {
                    w.SharedInputRow(source | flag, token * 6 + slot)
                    for slot in range(6)
                } == {source * 32768 + token}
    last = w.SharedInputRow(0x80000007, 196607)
    assert last == 262143
    assert (last + 1) * 2720 == 713031680 < min(2**31, w.kL1TokenBufferBytes)
    assert w.kSlotStride > 2**32
    assert w.kMaxPoolTokens == 1574496
    assert w.kL1PayloadArrivalMaskBytes * 8 == w.kMaxPoolTokens
    assert w.kTokenMetadataBytes == w.kMaxPoolTokens * 8


def _flash_r32_config():
    return _config(8, 416, 6, 32768, logical_inter_dim=2304)


def _use_prompt_regions(module, monkeypatch, *extra):
    # Restore table selection only for the switches exercised by this test.
    for switch in (
        "kDecodeModesForced",
        "kPromptRouteI8Forced",
        "kPromptStage2Forced",
        "kPromptCombineForced",
        *extra,
    ):
        monkeypatch.setattr(module, switch, None)


def _startup_keys(config, launches, reduce):
    return {
        config.variant_key(
            n, reduce_routes=reduce, round_capable=config.round_capable(r)
        )
        for n, r in launches
    }


@pytest.mark.parametrize("reduce", [True, False])
def test_share_input_launches(monkeypatch, reduce):
    module = _launch_module()
    table = module.PETIT_SHARE_INPUT_REGIONS
    assert not table.rows
    for value, forced in ((None, None), ("0", False), ("1", True)):
        assert table.forced({table.switch: value} if value else {}) is forced
    _use_prompt_regions(module, monkeypatch, "kShareW2Forced")
    config = _flash_r32_config()
    counts = (32768, 4096, 1025, 468, 64, 1, 0, 0)
    probes = (*counts, 255, 256, 511, 512, 1024, 4095, 16383, 16384)
    monkeypatch.setattr(module, "kShareInputForced", None)
    launches = config.variant_launches(reduce_routes=reduce)
    keys = [config.variant_key(n, reduce_routes=reduce) for n in probes]
    assert all("/si" not in key[1] for key in keys)
    calls = _record_grid_launches(
        module, monkeypatch, live_rows="pair", include_early=False
    )
    baseline = {}
    for forced in (None, False, True):
        monkeypatch.setattr(module, "kShareInputForced", forced)
        assert config.variant_launches(reduce_routes=reduce) == launches
        compiled = _startup_keys(config, launches, reduce)
        for n, key in zip(probes, keys):
            current = config.variant_key(n, reduce_routes=reduce)
            assert current == (key[0], key[1] + ("/si" if forced else ""), *key[2:])
            for r in (n, -1, max(counts)):
                capable = config.round_capable(r)
                assert (
                    config.variant_key(n, reduce_routes=reduce, round_capable=capable)
                    in compiled
                )
                adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
                params = _launch_params(
                    module, adapter.Config, n, reduce_routes=reduce, round_rows=r
                )
                params.logical_inter_dim = 2304
                params.input_bf16 = reduce and 0 < n <= 1024
                calls.clear()
                assert adapter.Invoke(params, False) == 0
                first, *rest = (args[-1] for _, _, args, _ in calls)
                keys_now = tuple(args[-1].cache_key for _, _, args, _ in calls)
                grids = [(name, grid, kwargs) for name, grid, args, kwargs in calls]
                if forced is None:
                    baseline[n, r] = grids, keys_now
                else:
                    old_grids, old_keys = baseline[n, r]
                    assert old_grids == grids
                    assert (old_keys[0] != keys_now[0]) is forced
                    assert old_keys[1:] == keys_now[1:]
                assert first.kShareInput is bool(forced)
                assert first.TokenDispatch.kShareInput is bool(forced)
                assert first.kFuseStage2 is (0 < n <= 1024)
                assert first.TokenDispatch.kInputBf16 is params.input_bf16
                assert first.TokenDispatch.kSourceRankFlags == (
                    1 << 31 if n >= 4096 else 0
                )
                assert (
                    first if first.kFuseStage2 else rest[0]
                ).kRouteI8Capable is capable
                assert len(rest) == (1 if first.kFuseStage2 else 2)
                if not first.kFuseStage2:
                    assert not rest[0].kShareInput


def test_share_input_scope_and_agreement(monkeypatch):
    import torch.distributed as dist

    module = _launch_module()
    monkeypatch.setattr(module, "kShareInputForced", True)
    for args in (
        (4, 384, 6, 32768),
        (8, 384, 6, 32768),
        (8, 128, 3, 32768),
        (8, 416, 6, 1024),
    ):
        config = _config(*args)
        assert "/si" not in config.variant_key(468, reduce_routes=True)[1]
        assert not module.MegaMoEShareInput(config._solution_id)

    config = _config(8, 416, 6, 32768)
    for other in (
        (32768, True, -1),
        (32768, False, -1),
        (1024, True, -1),
        (32768, True, 4096),
    ):

        def gather(peers, local):
            peers[:] = [local] * 7 + [other]

        monkeypatch.setattr(dist, "all_gather_object", gather)
        if other == (32768, True, -1):
            config.check_input_protocol()
        else:
            with pytest.raises(
                RuntimeError, match="Inconsistent Petit input protocols"
            ):
                config.check_input_protocol()


@pytest.mark.parametrize("reduce", [True, False])
def test_ready_tiles_launches_and_startup(monkeypatch, reduce):
    module = _launch_module()
    table = module.PETIT_READY_TILES_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_READY_TILES" and not table.rows
    _use_prompt_regions(module, monkeypatch, "kShareW2Forced")
    config = _flash_r32_config()
    calls = _record_grid_launches(
        module, monkeypatch, live_rows="pair", include_early=False
    )
    cases = (
        0,
        1,
        255,
        256,
        426,
        468,
        486,
        510,
        511,
        512,
        522,
        558,
        594,
        636,
        1024,
        1025,
        4095,
        4096,
        16383,
        16384,
        26934,
        32768,
    )
    baseline = {}
    for value, forced in ((None, None), ("0", False), ("1", True)):
        assert table.forced({table.switch: value} if value else {}) is forced
        monkeypatch.setattr(module, "kReadyTilesForced", forced)
        compiled = _startup_keys(
            config, config.variant_launches(reduce_routes=reduce), reduce
        )
        for n in cases:
            solution = config._solution_id_for_tokens(n)
            adapter = module._MegaMoESolution(solution)
            enabled = bool(forced) and n >= 256
            assert module.MegaMoEReadyTiles(solution, n) is enabled
            for r in (n, -1, 32768):
                capable = config.round_capable(r)
                key = config.variant_key(n, reduce_routes=reduce, round_capable=capable)
                assert key in compiled and ("/ready" in key[1]) is enabled
                params = _launch_params(
                    module, adapter.Config, n, reduce_routes=reduce, round_rows=r
                )
                params.input_bf16 = reduce and 0 < n <= 1024
                params.logical_inter_dim = 2304
                calls.clear()
                assert adapter.Invoke(params, False) == 0
                signature = [
                    (name, grid, args[-1].cache_key, kw)
                    for name, grid, args, kw in calls
                ]
                if value is None:
                    baseline[n, r] = signature
                if not enabled:
                    assert signature == baseline[n, r]
                    continue
                assert module.MegaMoEStage2Tile(solution, n) == "fused"
                assert module.MegaMoEStage2ShareW2(solution, n)
                assert signature[-1] == baseline[n, r][-1]
                assert [(name, grid[0]) for name, grid, _, _ in calls[:-1]] == [
                    ("MegaMoEStage1", 256),
                    ("MegaMoEStage1", 192 if n < 512 else 56),
                    ("MegaMoEStage12", 224),
                ]
                assert [kw["PushOnly"] for _, _, _, kw in calls[:2]] == [False, True]
                kernel = calls[2][2][-1]
                assert kernel.kReadyTiles and kernel.kShareW2 and kernel.kFuseStage2
                assert kernel.kStage1TileCount == (9 if n <= 1024 else 10)
                assert kernel.kWeightPolicy is (n <= 1024)
                assert kernel.kRouteI8Capable is capable
                if capable:
                    assert kernel.Stage2Epilogue.kBatchedMetadata is (n >= 16384)
                assert kernel.TokenDispatch.kInputBf16 is params.input_bf16
                assert kernel.TokenDispatch.kSourceRankFlags == (
                    1 << 31 if n >= 4096 else 0
                )
                assert not kernel.TokenDispatch.kShareInput
                assert (
                    kernel.Workspace.kWorkspaceBytes
                    == adapter.Workspace.kWorkspaceBytes
                )


def test_ready_tiles_scope(monkeypatch):
    module = _launch_module()
    monkeypatch.setattr(module, "kReadyTilesForced", True)
    for args in (
        (4, 384, 6, 32768),
        (8, 384, 6, 32768),
        (8, 128, 3, 32768),
        (8, 416, 6, 1024),
    ):
        config = _config(*args)
        assert "/ready" not in config.variant_key(468, reduce_routes=True)[1]
    config = _config(8, 416, 6, 32768)
    for switch in (
        "kShareInputForced",
        "kPromptEarlyStage2Forced",
        "kPromptStage1M128Forced",
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, switch, True)
            assert "/ready" not in config.variant_key(32768, reduce_routes=True)[1]


@pytest.mark.parametrize("width", [2304, 2560])
def test_ready_tiles_publication_and_drain(width):
    # Interleave last arrivals, replacement, delayed claims on an old
    # hint, saturation by helpers and an entirely unaided drain.
    config = _config(8, 416, 6, 32768)
    adapter = _launch_module()._MegaMoESolution(config._solution_id)
    kernel, _, _ = adapter.Kernels(
        True,
        True,
        True,
        True,
        ready_tiles=True,
        compute_inter=2304 if width == 2304 else 0,
    )
    w, scheduler = kernel.Workspace, kernel.Scheduler
    assert w.kMaxPoolBlocks == 49203
    assert (
        w.ReadyCounterOffset(w.kMaxPoolBlocks - 1) + 4
        == w.L2TokenBufferOffset(0)
        < 2**31
    )
    assert [w.ReadyHintOffset(i) for i in range(8)] == [
        w.DirectPushWorkHeadOffset(i, 1) for i in range(8)
    ]
    for n in (1, 31, 32, 33, 63, 64):
        for expert, block in ((0, 0), (51, w.kMaxPoolBlocks - 2)):
            word = scheduler.ReadyBlock(expert, block, n)
            assert 0 < word < 2**32
            assert (
                scheduler.ReadyExpert(word),
                scheduler.ReadyPoolBlock(word),
                scheduler.ReadyRows(word),
            ) == (expert, block, n)
    counts = {}
    for generation in ([(0, 0, 64), (51, 2, 1), (51, 3, 33)], [], [(12, 0, 31)]):
        hint = 0
        owners = []
        returned = []
        for expert, block, rows in generation:
            addr = w.ReadyCounterOffset(block)
            counts[addr] = 0
            for _ in range(width // 256):
                old = counts[addr]
                counts[addr] += 1
                if old == kernel.kStage1TileCount - 1:
                    hint = scheduler.ReadyBlock(expert, block, rows)
                    owners.append(hint)
                else:
                    assert hint == 0 or scheduler.ReadyPoolBlock(hint) != block
        for word, helpers in zip(owners, (3, 223, 0)):
            block = scheduler.ReadyPoolBlock(word)
            addr = w.ReadyCounterOffset(block)
            for attempt in range(helpers + 10):
                tile = scheduler.ReadyTile(counts[addr])
                counts[addr] += 1
                if tile < scheduler.kLinear2Tiles:
                    returned.extend((block, col) for col in (tile, tile + 1))
                if attempt >= helpers and tile + 2 >= scheduler.kLinear2Tiles:
                    break
            assert scheduler.ReadyTile(counts[addr]) >= 20
        assert returned == [
            (block, col) for _, block, _ in generation for col in range(20)
        ]


@pytest.mark.parametrize("reduce", [True, False])
def test_fused_prompt_launches(monkeypatch, reduce):
    module = _launch_module()
    table = module.PETIT_FUSED_PROMPT_REGIONS
    assert table.switch == "TOKENSPEED_PETIT_FUSED_PROMPT"
    (region,) = table.rows
    assert (region.rows.lo, region.rows.hi) == (26934, 32768)
    assert region.shape == (416, 6, 5120, 2560)
    assert (region.platform, region.layout) == ("gfx950", "ep8")
    _use_prompt_regions(module, monkeypatch)
    config = _flash_r32_config()
    calls = _record_grid_launches(
        module, monkeypatch, live_rows="pair", include_early=False
    )
    baseline = {}
    for value, forced in (("0", False), (None, None), ("1", True)):
        assert table.forced({table.switch: value} if value else {}) is forced
        monkeypatch.setattr(module, "kFusedPromptForced", forced)
        compiled = _startup_keys(
            config, config.variant_launches(reduce_routes=reduce), reduce
        )
        for n in (
            0,
            1,
            255,
            256,
            468,
            511,
            512,
            1024,
            1025,
            4095,
            4096,
            16383,
            16384,
            26933,
            26934,
            26935,
            30705,
            32767,
            32768,
        ):
            solution = config._solution_id_for_tokens(n)
            adapter = module._MegaMoESolution(solution)
            assert region.covers(adapter.RegionKey(n)) is (26934 <= n <= 32768)
            enabled = (
                (reduce and n in region.rows)
                if forced is None
                else forced and n >= 16384
            )
            assert module.MegaMoEFusedPrompt(solution, n, 2304, reduce) is enabled
            for r in (n, -1, 32768):
                key = config.variant_key(
                    n, reduce_routes=reduce, round_capable=config.round_capable(r)
                )
                assert key in compiled
                assert ("m128_w8_fused_prompt" in key[1]) is enabled
                params = _launch_params(
                    module, adapter.Config, n, reduce_routes=reduce, round_rows=r
                )
                params.logical_inter_dim = 2304
                calls.clear()
                assert adapter.Invoke(params, False) == 0
                signature = [
                    (name, grid, args[-1].cache_key, kw)
                    for name, grid, args, kw in calls
                ]
                launched = calls.copy()
                calls.clear()
                assert adapter.Invoke(params, compile_only=True) == 0
                assert calls == [
                    (name, dict(kw, grid=grid)) for name, grid, _, kw in launched
                ]
                calls[:] = launched
                if forced is False:
                    baseline[n, r] = signature
                if not enabled:
                    assert signature == baseline[n, r]
                    continue
                ((name, grid, args, kw),) = calls
                assert (name, grid, kw["num_warps"]) == (
                    "MegaMoEStage12Combine",
                    (256,),
                    8,
                )
                kernel = args[-1]
                assert isinstance(kernel, module.FusedPrompt) and args[12] == "pair"
                assert kernel.Reducer.kReduceRoutes is reduce
                assert kernel.Reducer.kNumSMs == kernel.kReducers == 128
                assert kernel.TokenDispatch.kSourceRankFlags == 1 << 31
                assert kernel.Stage2Epilogue.kRouteStoreAux == kernel.kSystem
                assert (
                    kernel.Workspace.kWorkspaceBytes
                    == adapter.Workspace.kWorkspaceBytes
                )
                assert (kernel.kStage1TileCount, kernel.kK256Tiles) == (9, 9)
                assert kernel.kColumns == 10
                assert kernel.Stage2Epilogue.kTileCols == 512
                assert "/li" in key[1]
                assert not kernel.kReadyTiles and not kernel.kShareInput


@pytest.mark.parametrize("forced", [None, True])
def test_fused_prompt_scope(monkeypatch, forced):
    module = _launch_module()
    monkeypatch.setattr(module, "kFusedPromptForced", forced)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    for args in (
        (4, 384, 6, 32768),
        (8, 384, 6, 32768),
        (8, 128, 3, 32768),
        (8, 416, 6, 16384),
    ):
        config = _config(*args)
        n = config.max_tokens_per_rank
        assert not module.MegaMoEFusedPrompt(config._solution_id_for_tokens(n), n)
    config = _config(8, 416, 6, 32768)
    solution = config._solution_id_for_tokens(32768)
    assert module.MegaMoEFusedPrompt(solution, 32768)
    assert not module.MegaMoEFusedPrompt(solution, 32769)
    small = config._solution_id_for_tokens(468)
    assert not module.MegaMoEFusedPrompt(small, 32768)
    for switch, value in (
        ("kDecodeModesForced", True),
        ("kShareInputForced", True),
        ("kReadyTilesForced", True),
        ("kPromptEarlyStage2Forced", True),
        ("kPromptStage1M128Forced", True),
        ("kPromptLogicalWidthForced", True),
        ("kPromptRouteI8Forced", False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, switch, value)
            assert not module.MegaMoEFusedPrompt(solution, 32768)


def test_fused_prompt_default_requires_served_inputs(monkeypatch):
    module = _launch_module()
    monkeypatch.setattr(module, "kFusedPromptForced", None)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    calls = _record_grid_launches(
        module, monkeypatch, live_rows="pair", include_early=False
    )
    for logical in (0, 2304, 2305, 2560):
        config = _config(8, 416, 6, 32768, logical_inter_dim=logical)
        adapter = module._MegaMoESolution(config._solution_id)
        key = config.variant_key(32768, reduce_routes=True, round_capable=True)
        assert ("fused_prompt" in key[1]) is (logical == 2304)
        for mode in ("packed", "bf16", "internal", "bias"):
            p = _launch_params(
                module, adapter.Config, 32768, reduce_routes=True, round_rows=32768
            )
            p.logical_inter_dim = logical
            p.input_bf16 = mode == "bf16"
            if mode == "internal":
                p.input_tokens = p.input_topk_ids = p.input_topk_weights = None
            if mode == "bias":
                p.w13_bias = object()
            calls.clear()
            assert adapter.Invoke(p, False) == 0
            fused = logical == 2304 and mode == "packed"
            assert calls[0][0] == (
                "MegaMoEStage12Combine" if fused else "MegaMoEStage1"
            )
            assert calls[0][2][-1].kStage1TileCount == (9 if fused else 10)


def _check_mixed_returns(launches, n):
    first = launches[0][-1]
    writer = first if first.kFuseStage2 else launches[1][-1]
    assert writer.kRouteI8Capable
    assert first.TokenDispatch.kSourceRankFlags == (1 << 31 if n >= 4096 else 0)
    assert launches[-1][-1].Reducer.kRouteI8 is (n >= 4096)


def test_fused_prompt_mixed_return_capability(monkeypatch):
    module = _launch_module()
    _use_prompt_regions(module, monkeypatch, "kFusedPromptForced")
    config = _flash_r32_config()
    counts = (30705, 656, 0, 1, 4095, 4096, 26933, 26934)
    assert config.route_i8_round_rows() == 4096
    # Supplying the small peer's own rows as the common maximum would
    # compile a writer unable to decode the high bit in a peer's source ID.
    assert not config.round_capable(656)
    assert config.round_capable(-1)
    local = _invoke_launches(module, monkeypatch, config, 656, 656, 1)
    assert not local[0][-1].kRouteI8Capable
    for rank, n in enumerate(counts):
        launches = _invoke_launches(module, monkeypatch, config, n, max(counts), rank)
        first = launches[0][-1]
        assert isinstance(first, module.FusedPrompt) is (n >= 26934)
        _check_mixed_returns(launches, n)


def test_fused_prompt_common_experiment(monkeypatch):
    module = _launch_module()
    assert module.kCommonPrompt is False
    config = _flash_r32_config()
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)

    def launch(n, minimum, maximum, rank, *, forced, common):
        monkeypatch.setattr(module, "kFusedPromptForced", forced)
        monkeypatch.setattr(module, "kCommonPrompt", common)
        calls = _invoke_launches(
            module, monkeypatch, config, n, maximum, rank, min_round_rows=minimum
        )
        _check_mixed_returns(calls, n)
        return isinstance(calls[0][-1], module.FusedPrompt), [
            item[:-1] for item in calls
        ]

    for counts in (
        (0, 1, 456, 4095, 4096, 26933, 26934, 32768),
        (26933,) + (32768,) * 7,
        (26934,) + (32768,) * 7,
        (32768,) * 8,
    ):
        for rank, n in enumerate(counts):
            args = n, min(counts), max(counts), rank
            off = launch(*args, forced=False, common=False)
            local = launch(*args, forced=None, common=False)
            assert not off[0] and local[0] is (n >= 26934)
            assert launch(*args, forced=False, common=True) == off
            assert launch(*args, forced=None, common=True) == (
                local if min(counts) >= 26934 else off
            )
    for minimum, maximum in (
        (None, 32768),
        (30001, 32768),
        (26934, -1),
        (26934, None),
        (26934, 32769),
    ):
        args = 30000, minimum, maximum, 0
        assert launch(*args, forced=None, common=True) == launch(
            *args, forced=False, common=False
        )


def test_fused_prompt_experiment_padding():
    import torch
    from tokenspeed_kernel.ops.moe.gluon import (
        _DSV41_FLASH_R32_PROFILE,
        _pad_gate_up_pair,
        _pad_mxfp4_pair,
    )

    # Nonzero up to the last logical nibble and exponent. Check both
    # projection boundaries in the native layout consumed by the MFMAs.
    def packed(pair):
        return pk.repack_moe_kernel_layout(
            *pair, layout=pk.MoeKernelLayout.native_mxfp4
        )

    def full(rows, cols, value):
        return torch.full((1, rows, cols), value, dtype=torch.uint8)

    gate_up = _pad_gate_up_pair(
        full(4608, 2560, 0x77), full(4608, 160, 123), _DSV41_FLASH_R32_PROFILE
    )
    down = _pad_mxfp4_pair(
        full(5120, 1152, 0x77), full(5120, 72, 123), rows=5120, columns=2560
    )
    w2, s2 = packed(down)
    for matrix, fill in zip(packed(gate_up), (0x77, 123)):
        tiles = matrix.view(2, 10, -1)
        assert (tiles[:, :9] == fill).all()
        assert not tiles[:, 9].any()
    for tiles, fill in (
        (w2.view(5120 // 16, 10, -1), 0x77),
        (s2.view(5120 // 32, 10, -1), 123),
    ):
        assert (tiles[:, :9] == fill).all()
        assert not tiles[:, 9].any()


@pytest.mark.parametrize("logical, steps", [(0, 10), (2304, 9), (2305, 10), (2560, 10)])
def test_fused_prompt_experiment_width(monkeypatch, logical, steps):
    module = _launch_module()
    monkeypatch.setattr(module, "kFusedPromptForced", True)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    config = _config(8, 416, 6, 32768, logical_inter_dim=logical)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(32768))
    calls = _record_grid_launches(
        module, monkeypatch, live_rows="pair", include_early=False
    )
    params = _launch_params(
        module, adapter.Config, 32768, reduce_routes=True, round_rows=32768
    )
    params.logical_inter_dim = logical
    assert adapter.Invoke(params, False) == 0
    ((name, _, args, _),) = calls
    assert name == "MegaMoEStage12Combine"
    kernel = args[-1]
    assert kernel.kStage1TileCount == kernel.kK256Tiles == steps
    assert kernel.kInterDim == 2560 and kernel.Stage2Input.kScaleCols == 80

    params.input_bf16 = True
    calls.clear()
    assert adapter.Invoke(params, False) == 0
    assert calls[0][0] == "MegaMoEStage1"
    assert calls[0][2][-1].kStage1TileCount == 10


@pytest.mark.parametrize("width", [2304, 0])
def test_fused_prompt_experiment_ticket_coverage(width):
    module = _launch_module()
    config = _config(8, 416, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(32768))
    kernel = adapter.Kernels(
        True,
        True,
        True,
        True,
        route_i8=True,
        route_i8_capable=True,
        fused_prompt=True,
        compute_inter=width,
    )[0]
    columns = (width or 2560) // 256
    maximum = 8 * 32768 * 6
    full = maximum // 128
    for tiles in (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, full + 51):
        up, down = [], []
        for shard in range(kernel.kWorkShards):
            claim = 0
            while claim * kernel.kWorkShards + shard < tiles * columns:
                up.append(kernel.UpTicket(shard, claim, tiles))
                claim += 1
            claim = 0
            while (index := kernel.DownIndex(shard, claim)) < tiles * 10:
                down.append(kernel.DownTicket(index, tiles))
                claim += 1
        assert sorted(up) == list(range(tiles * columns))
        assert sorted(down) == list(range(tiles * 10))
        if tiles >= 8:
            assert up[:8] == [m * columns for m in range(8)]
        if tiles >= 16:
            assert down[:16] == [m * 10 for m in range(16)]
    workspace = kernel.Workspace
    assert workspace.kMaxPoolBlocks * 32 >= maximum + 52 * 31
    assert (full + 51) * 4 <= workspace.kRouteOutputReadyBytes
    block = workspace.kMaxPoolBlocks - 4
    packed = kernel.Scheduler.ReadyBlock(51, block, 128)
    assert kernel.Scheduler.ReadyExpert(packed) == 51
    assert kernel.Scheduler.ReadyPoolBlock(packed) == block
    assert kernel.Scheduler.ReadyRows(packed) == 128


def test_fused_prompt_experiment_publish_on_completed_work():
    module = _launch_module()
    config = _config(8, 416, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(32768))
    kernel = adapter.Kernels(
        True, True, True, True, route_i8=True, route_i8_capable=True, fused_prompt=True
    )[0]
    maximum = (8 * 32768 * 6 // 128 + 51) * 10
    for arrivals, publisher in (
        ([0] * 256, 0),
        ([maximum] + [0] * 255, 0),
        ([0, 8, 0, 11, 1] + [0] * 251, 4),
        ([0] * 255 + [20], 255),
    ):
        count = 0
        published = []
        total = sum(arrivals)
        for index, finished in enumerate(arrivals):
            if kernel.Publishes(count, finished, total):
                published.append(index)
            count += kernel.ReturnDelta(finished)
            assert count & 511 == index + 1
        assert published == [publisher]
        assert count >> 9 == total


def test_joint_decode_experiment_launches(monkeypatch):
    from tokenspeed_kernel.ops.moe import joint_decode

    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    config = _flash_r32_config()
    other = _config(8, 384, 6, 32768, logical_inter_dim=2304)

    def launch(cfg, n, low, high, rank):
        return _invoke_launches(
            module, monkeypatch, cfg, n, high, rank, min_round_rows=low
        )

    for n in (426, 431, *range(432, 499, 6), 469, 499, 504, 4096, 26934):
        for rank in range(8):
            original = launch(config, n, n, n, rank)
            for arm in ("off", "shared", "routed", "joint"):
                with joint_decode.force(arm, n):
                    got = launch(config, n, n, n, rank)
                assert joint_decode.selected(n) == "off"
                if arm in ("routed", "joint") and 432 <= n <= 498 and n % 6 == 0:
                    assert len(got) == 1
                    name, grid, _, kw, _, kernel = got[0]
                    assert (name, grid, kw["num_warps"]) == (
                        "MegaMoEStage12Combine",
                        (256,),
                        8,
                    )
                    assert kernel.kJointDecode and kernel.DecodeCombine.kReducers == 256
                    assert kernel.kStage1TileCount == kernel.kK256Tiles == 9
                else:
                    assert got == original
    for cfg, low, high in (
        (config, None, 468),
        (config, 462, 468),
        (config, 468, 474),
        (config, None, -1),
        (other, 468, 468),
    ):
        control = launch(cfg, 468, low, high, 0)
        with joint_decode.force("joint", 468):
            assert launch(cfg, 468, low, high, 0) == control
    with pytest.raises(ValueError), joint_decode.force("on", 468):
        pass


def test_joint_decode_experiment_drain(monkeypatch):
    """One resident worker can finish all queues even with no home work."""
    from tokenspeed_kernel.ops.moe import joint_decode

    module = _launch_module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    cfg = _flash_r32_config()
    with joint_decode.force("joint", 468):
        (launch,) = _invoke_launches(
            module, monkeypatch, cfg, 468, 468, 0, min_round_rows=468
        )
    schedule = launch[-1].Scheduler
    for blocks in (0, 1, 2, 7, 8, 9, 28, 29, 52, 53, 374, 425):
        for multi in (False, True):
            if not multi and blocks > 52:
                continue
            queues = [
                list(range(schedule.JointLength(blocks, d, multi))) for d in range(8)
            ]
            for home in range(8):
                heads = [0] * 8
                indices = []
                while any(len(q) > h for q, h in zip(queues, heads)):
                    die = home
                    if heads[die] == len(queues[die]):
                        die = max(
                            range(8), key=lambda d: (len(queues[d]) - heads[d], d)
                        )
                    indices.append(schedule.JointIndex(blocks, die, heads[die], multi))
                    heads[die] += 1
                if not multi:
                    assert len(indices) == min(256, blocks * 9)
                    indices.extend(range(len(indices), blocks * 19))
                assert sorted(indices) == list(range(blocks * 19))
                produced = [0] * blocks
                for i in indices:
                    if i < blocks * 9:
                        produced[i // 9] += 1
                    else:
                        assert produced[(i - blocks * 9) // 10] == 9


@pytest.mark.parametrize("n,k", [(4608, 5120), (5120, 2304)])
def test_joint_decode_experiment_packing(n, k):
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.joint_decode import (
        packed_projection,
    )

    gen = torch.Generator().manual_seed(468)
    original = torch.randint(256, (n, k), dtype=torch.uint8, generator=gen)
    weight = original.clone().view(torch.float8_e4m3fn)
    address = weight.data_ptr()
    with pytest.raises(RuntimeError, match="restore"), packed_projection(weight):
        for r in (0, 15, 16, 31, 32, n - 1):
            group = 32 if n == 4608 else 16
            base = (r // group) * k * group + (r % group) * 16
            row = (
                weight.view(torch.uint8)
                .flatten()[base:]
                .as_strided((k // 16, 16), (group * 16, 1))
            )
            assert torch.equal(row.flatten(), original[r])
        raise RuntimeError("restore")
    assert weight.data_ptr() == address
    assert torch.equal(original, weight.view(torch.uint8))


def test_joint_decode_experiment_rounding_boundaries():
    from tokenspeed_kernel.ops.moe.joint_decode import ROWS
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import _native_launch_config

    for m in ROWS:
        assert tuple(_native_launch_config(m, 4608, 5120)) == (128, 256, 3)


@pytest.mark.parametrize("common", [False, True])
def test_joint_prompt_launches(monkeypatch, common):
    from tokenspeed_kernel.ops.moe import joint_prompt

    module = _launch_module()
    _use_prompt_regions(module, monkeypatch, "kFusedPromptForced")
    config = _flash_r32_config()
    for counts in (
        (0, 468, 4095, 4096, 26933, 26934, 26935, 32768),
        (26933,) + (32768,) * 7,
        (26934,) + (32767,) * 7,
        (32768,) * 8,
    ):
        for rank, n in enumerate(counts):
            low, high = min(counts), max(counts)
            expected = n >= 26934 and (not common or low >= 26934)
            assert joint_prompt.eligible(config, n, low, high, common) is expected

            def launch():
                return _invoke_launches(
                    module, monkeypatch, config, n, high, rank, min_round_rows=low
                )

            with monkeypatch.context() as patch:
                patch.setattr(module, "kCommonPrompt", common)
                control = launch()
            grids = [256]
            if not expected:
                if n == 0 or n > 1024:
                    grids.append(1024 if n >= 16384 else 1280)
                grids.append(256 if n > 1024 else 128)
            assert [grid for _, grid, *_ in control] == [(g,) for g in grids]
            for arm in ("unchanged", "prologue", "shared", "joint"):
                with joint_prompt.force(arm, n, common=common):
                    got = launch()
                assert joint_prompt.policy(n, False) == (False, False)
                if not expected or arm in ("unchanged", "shared"):
                    assert got == control
                    continue
                ((name, grid, args, kwargs, key, kernel),) = got
                assert isinstance(kernel, module.JointPrompt)
                assert (name, grid, args, kwargs) == control[0][:4]
                assert key != control[0][4]
                assert grid == (256,) and kwargs["num_warps"] == 8
                assert kernel.kStage1TileCount == kernel.kK256Tiles == 9
                assert kernel.kColumns == 10 and kernel.kGroup == 16
                assert kernel.TokenDispatch.kSourceRankFlags == 1 << 31
                assert kernel.kRouteI8Capable and kernel.Reducer.kRouteI8
    for low, high in ((None, 32768), (31000, 32768), (26934, -1)):
        assert joint_prompt.eligible(config, 30000, low, high, common) is (not common)
    for experts, topk in ((384, 6), (128, 3)):
        other = _config(8, experts, topk, 32768, logical_inter_dim=2304)
        assert not joint_prompt.eligible(other, 32768, 32768, 32768, common)


def test_joint_prompt_claim_tail(monkeypatch):
    from tokenspeed_kernel.ops.moe import joint_prompt

    module = _launch_module()
    monkeypatch.setattr(module, "kFusedPromptForced", None)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    config = _flash_r32_config()
    with joint_prompt.force("joint", 32768, common=True):
        kernel = _invoke_launches(
            module, monkeypatch, config, 32768, 32768, 0, min_round_rows=32768
        )[0][-1]
    assert kernel.kClaimBatch == 2
    for tiles in (*range(34), 8 * 32768 * 6 // 128 + 51):
        total = tiles * 9
        seen = []
        for shard in range(8):
            claim = 0
            while claim * 8 + shard < total:
                seen.append(kernel.UpTicket(shard, claim, tiles))
                if kernel.HasSecond(shard, claim, total):
                    seen.append(kernel.UpTicket(shard, claim + 1, tiles))
                claim += kernel.kClaimBatch
        assert sorted(seen) == list(range(total))


def test_joint_prompt_dense_boundaries():
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import _native_launch_config

    for rows in (26934, 26935, 32767, 32768):
        for n, k in ((4608, 5120), (5120, 2304)):
            assert tuple(_native_launch_config(rows, n, k)) == (256, 256, 1)


@pytest.mark.parametrize("experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("rows", [16, 640, 2048])
def test_n16_tiles(experts, top_k, rows):
    import torch
    from tokenspeed_kernel.ops.moe.amd_reference_decode import pack_slots

    module = _launch_module()
    config = _config(8, experts, top_k, 4096, logical_inter_dim=2304)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(rows))
    tile = adapter.Stage1Tile(rows)
    native = adapter.Kernels(True, *tile, True)
    first, second, _ = adapter.Kernels(True, *tile, True, n16=True)
    assert first.cache_key != native[0].cache_key
    assert second.cache_key != native[1].cache_key
    assert first.kStage1TileCount == second.kK256Tiles == 9
    assert second.Config.kInterDim == 2560
    assert second.Config.kWeightInterDim == 2304
    gen = torch.Generator().manual_seed(487)

    def bank(n, k):
        return torch.randint(256, (1, n, k), dtype=torch.uint8, generator=gen)

    layer = SimpleNamespace(
        num_local_experts=1,
        w13_weight=bank(4608, 2560),
        w13_weight_scale=bank(4608, 160),
        w2_weight=bank(5120, 1152),
        w2_weight_scale=bank(5120, 72),
    )
    w13, s13, w2, s2 = pack_slots(layer)
    layout = pk.MoeKernelLayout.native_mxfp4
    expected, scale = pk.repack_moe_kernel_layout(
        layer.w13_weight, layer.w13_weight_scale, layout=layout
    )
    down, ds = pk.repack_moe_kernel_layout(
        layer.w2_weight, layer.w2_weight_scale, layout=layout
    )
    assert torch.equal(w2.flatten(), down.flatten())
    assert torch.equal(s2.flatten(), ds.flatten())
    # Reconstruct every native tile from the interleaved storage. One
    # 32-bit scale word spans two 16-row groups and two K groups.
    up = first.Config.W13
    words = s13.view(torch.int32).reshape(-1, 2, 1280)
    for projection in (0, 1):
        delta = projection * up.ValueProjectionOffsetBytes(5120, 2560)
        blocks = w13.view(-1, 2, 40960)[:, delta // 40960]
        assert torch.equal(blocks.flatten(), expected.view(2, -1)[projection])
        byte = projection * up.ScaleProjectionOffsetBytes(5120, 2560)
        got = up.PairScales(words[:, 0].long(), words[:, 1].long(), byte)
        assert torch.equal(
            got.int().view(torch.uint8).flatten(), scale.view(2, -1)[projection]
        )


@pytest.mark.parametrize(
    "rows,experts,top_k,reduce",
    [
        (16, 384, 6, True),
        (640, 128, 3, True),
        (4096, 384, 6, True),
        (640, 384, 6, False),
        (0, 128, 3, True),
    ],
)
def test_n16_compile(monkeypatch, rows, experts, top_k, reduce):
    import contextlib

    import lib.streams
    import torch
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("gfx950 only")
    module = _launch_module()
    config = _config(8, experts, top_k, 4096, logical_inter_dim=2304)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(rows))
    params = _launch_params(
        module, adapter.Config, rows, reduce_routes=reduce, round_rows=max(640, rows)
    )
    params.inter_dim = params.logical_inter_dim = 2304
    params.w13 = params.w2 = params.scales_w13 = params.scales_w2 = torch.empty(
        64, dtype=torch.uint8
    )
    params.workspace = params.input_tokens = params.w13
    params.input_topk_ids = torch.empty(64, dtype=torch.int32)
    params.input_topk_weights = torch.empty(64, dtype=torch.float32)
    params.out = torch.empty(64, dtype=torch.bfloat16)
    monkeypatch.setattr(module, "MegaMoELiveRows", lambda device: params.input_topk_ids)
    monkeypatch.setattr(lib.streams, "native_stream", lambda stream, device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kFusedPromptForced", None)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    assert adapter.Invoke(params, compile_only=True) == 0
