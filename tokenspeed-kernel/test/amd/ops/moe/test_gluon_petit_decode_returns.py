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

"""CPU checks of Petit's decode returns (N2s; mega_moe.PETIT_DECODE_RETURNS_REGIONS,
route_output._DecodeReturnsWriteBack): the region table, its forcing switch,
the calls it selects, the kernels and launches it builds (alone and with the
decode combine), the variants startup compiles, and a host model of the
epilogue's lanes, rows and bytes against main's. No device is needed."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.regions import MAIN, RegionRow, RegionTable
from tokenspeed_kernel.thirdparty.gluon_petit import petit_kernel as pk

_DSV41 = ((384, 6, 5120, 2560), (416, 6, 5120, 2560), (128, 3, 5120, 2560))
_SERVED_DECODE_ROWS = (1, 64, 255, 256, 276, 426, 466, 492, 570, 582, 654, 762, 1024)


def _module():
    import sys

    import lib.moe.rocm.mega_moe as forwarding

    return sys.modules[forwarding.MegaMoESolutionAdapter.__module__]


def _route_output():
    import lib.moe.rocm.ops.mega_moe.route_output as route_output

    return route_output


@pytest.fixture(autouse=True)
def _petit_switches_off(monkeypatch):
    # Main's path whatever the environment sets; a test that needs a table,
    # a mode or a switch sets it.
    module = _module()
    for name in (
        "kDecodeModesForced",
        "kShareW2Forced",
        "kPromptLogicalWidthForced",
        "kPromptStage2Forced",
        "kPromptRouteI8Forced",
        "kDecodeCombineForced",
        "kDecodeReturnsForced",
    ):
        monkeypatch.setattr(module, name, False)


def _config(world_size, num_experts, top_k, capacity=4096, **kwargs):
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


def _admitted_table(module):
    # The table as a screen would fill it: the proposed rows.
    return RegionTable(
        name="petit_decode_returns",
        switch="TOKENSPEED_PETIT_DECODE_RETURNS",
        rows=tuple(
            RegionRow(
                impl="decode_returns",
                platform="gfx950",
                model="*",
                layout="ep8",
                rows=rows,
                shape=shape,
                evidence="test",
            )
            for shape, rows in module.PETIT_DECODE_RETURNS_PROPOSED
        ),
        forced_impl="decode_returns",
    )


def test_table_is_empty_and_its_switch_forces_it():
    module = _module()
    table = module.PETIT_DECODE_RETURNS_REGIONS
    assert table.rows == () and table.forced_impl == "decode_returns"
    assert module._DECODE_RETURNS_ROWS == ()
    assert table.switch == "TOKENSPEED_PETIT_DECODE_RETURNS"
    assert table.forced({}) is None
    assert table.forced({table.switch: ""}) is None
    assert table.forced({table.switch: "1"}) is True
    assert table.forced({table.switch: "0"}) is False
    for bad in ("on", "2", "1024", "true"):
        with pytest.raises(ValueError, match="TOKENSPEED_PETIT_DECODE_RETURNS"):
            table.forced({table.switch: bad})
    # Forced on with the decode modes forced off (its fused stage two) is
    # refused.
    with pytest.raises(ValueError, match="TOKENSPEED_PETIT_DECODE_MODES=0"):
        module._decode_returns_forced(False, {table.switch: "1"})
    for decode in (None, True, False):
        assert module._decode_returns_forced(decode, {table.switch: "0"}) is False
        assert module._decode_returns_forced(decode, {}) is None
    assert module._decode_returns_forced(None, {table.switch: "1"}) is True
    assert module._decode_returns_forced(True, {table.switch: "1"}) is True


def test_proposed_region_is_the_decode_modes_region():
    module = _module()
    decode = module.PETIT_DECODE_REGIONS
    assert {
        (shape, (rows.lo, rows.hi))
        for shape, rows in module.PETIT_DECODE_RETURNS_PROPOSED
    } == {(row.shape, (row.rows.lo, row.rows.hi)) for row in decode.rows}
    assert {shape for shape, _ in module.PETIT_DECODE_RETURNS_PROPOSED} == set(_DSV41)
    probes = {}
    for key, impl in _admitted_table(module).boundary_probes():
        probes.setdefault((key.platform, key.rows), set()).add(impl)
    assert probes == {
        ("gfx950", 1): {"decode_returns"},
        ("gfx950", 0): {MAIN},
        ("gfx950", 1024): {"decode_returns"},
        ("gfx950", 1025): {MAIN},
        ("not-gfx950", 1): {MAIN},
    }


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, True))
@pytest.mark.parametrize("forced", (None, True, False))
def test_decode_returns_follow_their_switch_and_the_decode_modes(
    monkeypatch, ranks, experts, top_k, decode, forced
):
    # Unset (the empty table) and "0": no call; "1": every call the decode
    # modes fuse stage two in (1-1,024 rows a rank at EP8 by their table,
    # every call of a row with the decode modes forced on), finalized or with
    # deferred routes, never an empty call and never past them.
    module = _module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kDecodeReturnsForced", forced)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    for n in (0, *_SERVED_DECODE_ROWS, 1025, 8192, 32768):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        fused = adapter.FusedStage2(n)
        on = bool(forced) and fused
        assert adapter.DecodeReturns(n) is on, n
        assert ops.mega_moe_decode_returns(solution, n) is on
        for reduce_routes in (True, False):
            key = config.variant_key(n, reduce_routes=reduce_routes)
            assert ("/dr" in key[1]) is on, key
        # Its own key: no other switch's suffix appears or goes.
        assert "/fc" not in config.variant_key(n, reduce_routes=True)[1]


@pytest.mark.parametrize("ranks", (4, 8))
def test_an_admitted_table_runs_them_at_ep8_decode_rows_only(monkeypatch, ranks):
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "PETIT_DECODE_RETURNS_REGIONS", _admitted_table(module))
    for experts, top_k in ((384, 6), (416, 6), (128, 3)):
        if ranks == 4 and experts == 416:
            continue
        config = _config(ranks, experts, top_k, 32768)
        for n in (0, *_SERVED_DECODE_ROWS, 1025, 4096):
            adapter = module._MegaMoESolution(config._solution_id_for_tokens(n))
            for forced, expected in (
                (None, ranks == 8 and 0 < n <= 1024),
                (False, False),
                (True, adapter.FusedStage2(n)),
            ):
                monkeypatch.setattr(module, "kDecodeReturnsForced", forced)
                assert adapter.DecodeReturns(n) is expected, (experts, n, forced)


def _with_route_i8_rows(module, monkeypatch, lo=4096, hi=32768):
    # PETIT_PROMPT_ROUTE_I8_REGIONS (P6r) with a row for each of the target's
    # two geometries at lo-hi rows a rank, whatever the tree's table holds.
    table = module.PETIT_PROMPT_ROUTE_I8_REGIONS
    rows = tuple(
        RegionRow(
            impl="route_i8",
            platform="gfx950",
            model="*",
            layout="ep8",
            rows=module.Span(lo, hi),
            shape=shape,
            evidence="test",
        )
        for shape in _DSV41[:2]
    )
    monkeypatch.setattr(
        module,
        "PETIT_PROMPT_ROUTE_I8_REGIONS",
        RegionTable(
            name=table.name,
            switch=table.switch,
            rows=rows,
            forced_impl=table.forced_impl,
        ),
    )


class _RecordedLaunch:
    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def warmup(self, *args, **kwargs):
        self.launches.append((self.name, args, kwargs))

    def __getitem__(self, grid):
        return self.warmup


def _invoke(monkeypatch, num_tokens, reduce_routes=True, ranks=8, round_rows=None):
    import lib.streams

    module = _module()
    launches = []
    for name in (
        "MegaMoEStage1",
        "MegaMoEStage12",
        "MegaMoEStage12Combine",
        "MegaMoEStage2",
        "MegaMoECombine",
    ):
        monkeypatch.setattr(module, name, _RecordedLaunch(name, launches))
    monkeypatch.setattr(module, "MegaMoELiveRows", lambda device: "live-rows")
    monkeypatch.setattr(lib.streams, "native_stream", lambda stream, device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    config = _config(ranks, 384, 6, 4096)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    C = adapter.Config
    rows = object()
    params = module.MegaMoEParams(
        out=object(),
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
    assert adapter.Invoke(params, compile_only=True) == 0
    return adapter, launches


@pytest.mark.parametrize("num_tokens", (1, 64, 466, 1024))
@pytest.mark.parametrize("round_rows", (None, 1024, 4095, 4096, 32768))
def test_a_route_i8_capable_round_keeps_its_own_epilogue(
    monkeypatch, num_tokens, round_rows
):
    # With P6r's rows, a round whose stage twos return 8-bit rows (its busiest
    # rank at 4,096 rows or more) builds its fused stage two kRouteI8Capable,
    # whose epilogue is its own: the decode returns stay off there, even
    # forced, and run in every other round.
    module = _module()
    _with_route_i8_rows(module, monkeypatch)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kDecodeReturnsForced", True)
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    rr = num_tokens if round_rows is None else round_rows
    capable = rr >= 4096
    assert adapter.RoundRouteI8(rr) is capable
    assert adapter.DecodeReturns(num_tokens, round_rows) is (not capable)
    _, launches = _invoke(monkeypatch, num_tokens, round_rows=round_rows)
    assert [name for name, _, _ in launches] == ["MegaMoEStage12", "MegaMoECombine"]
    stage1 = launches[0][1][-1]
    assert stage1.kRouteI8Capable is capable
    assert stage1.kDecodeReturns is (not capable)
    key = config.variant_key(num_tokens, reduce_routes=True, round_capable=capable)
    assert ("/dr" in key[1]) is (not capable)
    with pytest.raises(AssertionError):
        adapter.Kernels(
            True,
            True,
            True,
            True,
            fuse_stage2=True,
            route_i8_capable=True,
            decode_returns=True,
        )


@pytest.mark.parametrize("experts,top_k", ((384, 6), (128, 3)))
def test_decode_returns_kernels(experts, top_k):
    # Kernels(decode_returns=True): only the fused stage-1 kernel differs; its
    # stage two's epilogue is the returns epilogue of its tile (eight waves,
    # 64 lanes a 512-column row; four waves, 32 lanes a 256-column row) with
    # main's non-temporal stores, the same LDS; with the decode combine its
    # copy stores write-through, and the weight policy's streamed copy shares
    # it.
    module = _module()
    route_output = _route_output()
    from lib.gemm.rocm.intrinsics import BufferResource

    config = _config(8, experts, top_k, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    for m64, w8, share in (
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ):
        kw = {"fuse_stage2": True, **({"share_w2": True} if share else {})}
        b1, b2, bc = adapter.Kernels(True, m64, w8, True, **kw)
        r1, r2, rc = adapter.Kernels(True, m64, w8, True, decode_returns=True, **kw)
        assert r1.cache_key != b1.cache_key
        assert r2.cache_key == b2.cache_key and rc.cache_key == bc.cache_key
        assert not b1.kDecodeReturns and r1.kDecodeReturns
        wide = w8
        assert r1.kStage2Wide is wide
        base_epilogue, epilogue = b1.Stage2Epilogue, r1.Stage2Epilogue
        assert type(base_epilogue) is (
            route_output.MegaMoETwoStage2WideEpilogue
            if wide
            else route_output.MegaMoETwoStage2Epilogue
        )
        assert type(epilogue) is (
            route_output.MegaMoETwoStage2WideReturnsEpilogue
            if wide
            else route_output.MegaMoETwoStage2ReturnsEpilogue
        )
        assert isinstance(epilogue, type(base_epilogue))
        assert epilogue.cache_key != base_epilogue.cache_key
        assert epilogue.kReturnLanes == (64 if wide else 32)
        assert epilogue.kTileCols == (512 if wide else 256)
        assert epilogue.kTileRows == 32 and epilogue.kNumWarps == (8 if wide else 4)
        assert epilogue.kShmWords == base_epilogue.kShmWords
        assert epilogue.kRouteStoreAux == BufferResource.kNTBit
        assert r1.kShmWords == b1.kShmWords
        # With the decode combine: its write-through copy of this epilogue.
        f1, _, _ = adapter.Kernels(
            True, m64, w8, True, decode_returns=True, decode_combine=True, **kw
        )
        c1, _, _ = adapter.Kernels(True, m64, w8, True, decode_combine=True, **kw)
        assert type(f1.Stage2Epilogue) is type(epilogue)
        assert f1.Stage2Epilogue.kRouteStoreAux == (
            BufferResource.kSC0Bit | BufferResource.kSC1Bit
        )
        assert f1.Stage2Epilogue.cache_key not in (
            epilogue.cache_key,
            c1.Stage2Epilogue.cache_key,
        )
        assert f1.kDecodeCombine == 128 and f1.kDecodeReturns
        assert f1.kShmWords == c1.kShmWords
        assert f1.DecodeCombine.kTicketKind == c1.DecodeCombine.kTicketKind
    # The weight policy's streamed copy runs the same returns epilogue.
    w1, _, _ = adapter.Kernels(
        True,
        True,
        True,
        True,
        fuse_stage2=True,
        weight_policy=True,
        decode_returns=True,
    )
    assert w1.Streamed.Stage2Epilogue is w1.Stage2Epilogue
    assert w1.Streamed.kDecodeReturns
    # Only with a fused stage two.
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, True, True, decode_returns=True)


@pytest.mark.parametrize("num_tokens", (1, 64, 255, 256, 466, 1024))
@pytest.mark.parametrize("forced", (None, True, False))
@pytest.mark.parametrize("combine", (None, True))
def test_invoke_passes_the_returns_kernel(monkeypatch, num_tokens, forced, combine):
    # Forced on, a call the decode modes fuse launches the same kernels with
    # the returns-built stage-1 kernel (MegaMoEStage12, or
    # MegaMoEStage12Combine with the decode combine); off, the decode modes'.
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", True)
    monkeypatch.setattr(module, "kDecodeReturnsForced", forced)
    monkeypatch.setattr(module, "kDecodeCombineForced", combine)
    adapter, launches = _invoke(monkeypatch, num_tokens)
    names = [name for name, _, _ in launches]
    if combine:
        assert names == ["MegaMoEStage12Combine"]
        stage1 = launches[0][1][15]
        assert stage1.kDecodeCombine == 128
    else:
        assert names == ["MegaMoEStage12", "MegaMoECombine"]
        stage1 = launches[0][1][-1]
    assert stage1.kDecodeReturns is bool(forced)
    assert stage1.kStage2Wide is adapter.Stage1Tile(num_tokens)[1]
    # Deferred routes run them too (the same returned rows).
    _, launches = _invoke(monkeypatch, num_tokens, reduce_routes=False)
    assert [n for n, _, _ in launches] == ["MegaMoEStage12", "MegaMoECombine"]
    assert launches[0][1][-1].kDecodeReturns is bool(forced)


def test_prompt_rows_and_ep4_keep_mains_stage_two(monkeypatch):
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    # P6f-4's early stage two by its table (empty at these calls), not forced
    monkeypatch.setattr(module, "kPromptEarlyStage2Forced", None)
    monkeypatch.setattr(module, "kDecodeReturnsForced", True)
    for kwargs in ({"num_tokens": 1025}, {"num_tokens": 466, "ranks": 4}):
        _, launches = _invoke(monkeypatch, **kwargs)
        assert [n for n, _, _ in launches] == [
            "MegaMoEStage1",
            "MegaMoEStage2",
            "MegaMoECombine",
        ]
        assert not launches[0][1][-1].kDecodeReturns
        assert not launches[1][1][-1].kDecodeReturns


def test_the_decode_returns_variants_are_compiled(monkeypatch):
    # Startup compiles one count of each variant key: forced on, every decode
    # count's key names /dr and is among the compiled ones; the counts are
    # unchanged.
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kDecodeReturnsForced", True)
    config = _config(8, 384, 6, 4096, logical_inter_dim=2304)
    counts = config.variant_token_counts(reduce_routes=True)
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    for n in range(1, 1025, 7):
        key = config.variant_key(n, reduce_routes=True)
        assert "/dr" in key[1] and key in keys
    assert "/dr" not in config.variant_key(1025, reduce_routes=True)[1]
    monkeypatch.setattr(module, "kDecodeReturnsForced", None)
    assert config.variant_token_counts(reduce_routes=True) == counts
    assert all(
        "/dr" not in config.variant_key(n, reduce_routes=True)[1] for n in counts
    )


def _main_writeback_map(tile_rows, waves, tile_cols, tile_col):
    """main's WriteBack (MegaMoETwoStage2Epilogue / ...WideEpilogue) on the
    host: per (wave, row group), the row and each (LDS word -> route-row
    byte offset) its 4-byte stores write."""
    out = {}
    for wid in range(waves):
        for row_group in range(tile_rows // waves):
            row = wid + row_group * waves
            for col_part in range(tile_cols // 128):
                for wtid in range(64):
                    pair_col = col_part * 64 + wtid
                    word = row * (tile_cols // 2) + pair_col
                    out[word] = (row, (tile_col + pair_col * 2) * 2, 4)
    return out


def _returns_writeback_map(tile_rows, waves, tile_cols, tile_col):
    """_DecodeReturnsWriteBack's LoadRowMetadata and WriteBackLoaded on the
    host: lane k of wave w holds row w + k * waves's metadata, row group k
    reads it from lane k, and lane i (i < tile_cols // 8) stores LDS words
    4 i .. 4 i + 3 of the row as 16 bytes at byte tile_col * 2 + 16 i."""
    lanes = tile_cols // 8
    groups = tile_rows // waves
    out = {}
    for wid in range(waves):
        metadata_row = {
            wtid: wid + (wtid % groups) * waves
            for wtid in range(64)
            if wtid < groups and wid + (wtid % groups) * waves < tile_rows
        }
        for row_group in range(groups):
            row = wid + row_group * waves
            assert metadata_row[row_group] == row
            for wtid in range(64):
                if wtid >= lanes:
                    continue
                lane = min(wtid, lanes - 1)
                for j in range(4):
                    word = row * (tile_cols // 2) + lane * 4 + j
                    out[word] = (row, tile_col * 2 + lane * 16 + 4 * j, 4)
    return out


@pytest.mark.parametrize("waves,tile_cols", ((8, 512), (4, 256)))
@pytest.mark.parametrize("tile_col", (0, 512, 4608))
def test_returns_store_mains_bytes_from_mains_words(waves, tile_cols, tile_col):
    # Every staged LDS word of every row goes to the same row and the same
    # bytes of its route row as main's 4-byte stores send it; every row is
    # written once by its own wave; a lane reads only its row's words.
    main = _main_writeback_map(32, waves, tile_cols, tile_col)
    returns = _returns_writeback_map(32, waves, tile_cols, tile_col)
    assert returns == main
    assert len(main) == 32 * tile_cols // 2
    assert max(off + size for _, off, size in main.values()) <= 5120 * 2
