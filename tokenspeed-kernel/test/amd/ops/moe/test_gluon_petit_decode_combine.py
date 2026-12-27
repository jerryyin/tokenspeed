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

"""CPU checks of Petit's decode combine (N2c; mega_moe.PETIT_DECODE_COMBINE_REGIONS,
decode_combine.py): the region table, its forcing switch, the calls it
selects, the kernels and launches it builds, the variants startup compiles,
the gluon apply's zeroing choice and a host model of its finish protocol.
No device is needed."""

import contextlib
import random
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.moe import gluon
from tokenspeed_kernel.regions import MAIN, RegionRow, RegionTable
from tokenspeed_kernel.thirdparty.gluon_petit import petit_kernel as pk

_DSV41 = ((384, 6, 5120, 2560), (416, 6, 5120, 2560), (128, 3, 5120, 2560))
_SERVED_DECODE_ROWS = (1, 64, 276, 426, 466, 492, 570, 582, 654, 762, 1024)


def _module():
    import sys

    import lib.moe.rocm.mega_moe as forwarding

    return sys.modules[forwarding.MegaMoESolutionAdapter.__module__]


def _combine_module():
    import lib.moe.rocm.ops.mega_moe.decode_combine as decode_combine

    return decode_combine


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
        name="petit_decode_combine",
        switch="TOKENSPEED_PETIT_DECODE_COMBINE",
        rows=tuple(
            RegionRow(
                impl="decode_combine",
                platform="gfx950",
                model="*",
                layout="ep8",
                rows=rows,
                shape=shape,
                evidence="test",
            )
            for shape, rows in module.PETIT_DECODE_COMBINE_PROPOSED
        ),
        forced_impl="decode_combine",
    )


def test_table_is_empty_and_its_switch_forces_it():
    module = _module()
    table = module.PETIT_DECODE_COMBINE_REGIONS
    assert table.rows == () and table.forced_impl == "decode_combine"
    assert table.switch == "TOKENSPEED_PETIT_DECODE_COMBINE"
    assert table.forced({}) is None
    assert table.forced({table.switch: ""}) is None
    assert table.forced({table.switch: "1"}) is True
    assert table.forced({table.switch: "0"}) is False
    for bad in ("on", "2", "128", "true"):
        with pytest.raises(ValueError, match="TOKENSPEED_PETIT_DECODE_COMBINE"):
            table.forced({table.switch: bad})
    # Forced on with the decode modes forced off (its fused launch) is refused.
    with pytest.raises(ValueError, match="TOKENSPEED_PETIT_DECODE_MODES=0"):
        module._decode_combine_forced(False, {table.switch: "1"})
    for decode in (None, True, False):
        assert module._decode_combine_forced(decode, {table.switch: "0"}) is False
        assert module._decode_combine_forced(decode, {}) is None
    assert module._decode_combine_forced(None, {table.switch: "1"}) is True
    assert module.kDecodeCombineReducers == 128


def test_proposed_region_is_the_decode_modes_region():
    module = _module()
    decode = module.PETIT_DECODE_REGIONS
    assert {
        (shape, (rows.lo, rows.hi))
        for shape, rows in module.PETIT_DECODE_COMBINE_PROPOSED
    } == {(row.shape, (row.rows.lo, row.rows.hi)) for row in decode.rows}
    assert {shape for shape, _ in module.PETIT_DECODE_COMBINE_PROPOSED} == set(_DSV41)
    probes = {}
    for key, impl in _admitted_table(module).boundary_probes():
        probes.setdefault((key.platform, key.rows), set()).add(impl)
    assert probes == {
        ("gfx950", 1): {"decode_combine"},
        ("gfx950", 0): {MAIN},
        ("gfx950", 1024): {"decode_combine"},
        ("gfx950", 1025): {MAIN},
        ("not-gfx950", 1): {MAIN},
    }


@pytest.mark.parametrize(
    "ranks,experts,top_k", ((8, 384, 6), (8, 416, 6), (8, 128, 3), (4, 384, 6))
)
@pytest.mark.parametrize("decode", (None, True))
@pytest.mark.parametrize("forced", (None, True, False))
def test_decode_combine_follows_its_switch_and_the_decode_modes(
    monkeypatch, ranks, experts, top_k, decode, forced
):
    # Unset (the empty table) and "0": no call; "1": every call the decode
    # modes fuse stage two in (1-1,024 rows a rank at EP8 by their table,
    # every call of a row with the decode modes forced on), never an empty
    # call and never past them.
    module = _module()
    from tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel import ops

    monkeypatch.setattr(module, "kDecodeModesForced", decode)
    monkeypatch.setattr(module, "kDecodeCombineForced", forced)
    config = _config(ranks, experts, top_k, 32768, logical_inter_dim=2304)
    for n in (0, *_SERVED_DECODE_ROWS, 1025, 8192, 32768):
        solution = config._solution_id_for_tokens(n)
        adapter = module._MegaMoESolution(solution)
        fused = adapter.FusedStage2(n)
        on = bool(forced) and fused
        assert adapter.DecodeCombine(n) is on, n
        assert ops.mega_moe_decode_combine(solution, n) is on
        assert config.decode_combine(n) is on
        key = config.variant_key(n, reduce_routes=True)
        assert ("/fc" in key[1]) is on, key
        # Routes (deferred finalize) keep the separate combine.
        assert "/fc" not in config.variant_key(n, reduce_routes=False)[1]


@pytest.mark.parametrize("ranks", (4, 8))
def test_an_admitted_table_runs_it_at_ep8_decode_rows_only(monkeypatch, ranks):
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "PETIT_DECODE_COMBINE_REGIONS", _admitted_table(module))
    for experts, top_k in ((384, 6), (416, 6), (128, 3)):
        if ranks == 4 and experts == 416:
            continue
        config = _config(ranks, experts, top_k, 32768)
        for n in (0, *_SERVED_DECODE_ROWS, 1025, 4096):
            for forced, expected in (
                (None, ranks == 8 and 0 < n <= 1024),
                (False, False),
            ):
                monkeypatch.setattr(module, "kDecodeCombineForced", forced)
                assert config.decode_combine(n) is expected, (experts, n, forced)


def test_a_route_i8_capable_process_keeps_the_separate_combine(monkeypatch):
    # A process whose stage twos return 8-bit rows (PETIT_PROMPT_ROUTE_I8)
    # keeps main's stores in its epilogue, so its fused calls keep the
    # separate combine even forced.
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", True)
    monkeypatch.setattr(module, "kDecodeCombineForced", True)
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(466))
    assert adapter.DecodeCombine(466)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", True)
    assert adapter.RouteI8Capable()
    assert not adapter.DecodeCombine(466)
    assert not config.decode_combine(466)


@pytest.mark.parametrize("experts,top_k", ((384, 6), (128, 3)))
def test_decode_combine_kernels(experts, top_k):
    # Kernels(decode_combine=True): only the fused stage-1 kernel differs; its
    # stage two returns rows with write-through stores (the same values to the
    # same bytes), its combine runs 128 reducers of the launch's threads, its
    # LDS is the fused launch's, and it counts the tickets its queue hands out.
    module = _module()
    combine = _combine_module()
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
        f1, f2, fc = adapter.Kernels(True, m64, w8, True, decode_combine=True, **kw)
        assert f1.cache_key != b1.cache_key
        assert f2.cache_key == b2.cache_key and fc.cache_key == bc.cache_key
        assert b1.kDecodeCombine == 0 and f1.kDecodeCombine == 128
        assert not hasattr(b1, "DecodeCombine")
        assert b1.Stage2Epilogue.kRouteStoreAux == BufferResource.kNTBit
        assert f1.Stage2Epilogue.kRouteStoreAux == (
            BufferResource.kSC0Bit | BufferResource.kSC1Bit
        )
        assert f1.Stage2Epilogue.cache_key != b1.Stage2Epilogue.cache_key
        assert type(f1.Stage2Epilogue) is type(b1.Stage2Epilogue)
        assert f1.kShmWords == b1.kShmWords
        dc = f1.DecodeCombine
        assert dc.kReducers == 128 and dc.kGridBlocks == f1.kNumSMs == 256
        assert dc.kThreads == f1.kThreads == (512 if w8 else 256)
        assert dc.Reducer.kNumSMs == 128 and dc.Reducer.kThreads == f1.kThreads
        assert dc.Reducer.kReduceRoutes
        assert dc.kTicketKind == (
            combine.kTicketsPairTilePair
            if share
            else (combine.kTicketsBlockTilePair if w8 else combine.kTicketsBlockTile)
        )
        assert dc.kPairTickets is share
        assert dc.kTilePairTickets is (w8 and not share)
        # Slots of the rank's local area no kernel syncs on.
        assert dc.kFinishTicketSlot != dc.kArrivalSlot
        assert (
            max(dc.kFinishTicketSlot, dc.kArrivalSlot) < dc.Workspace.kMaxGridSyncSlots
        )
        assert module.MegaMoECombineKernel.kOutputHandoffGridSyncIndex not in (
            dc.kFinishTicketSlot,
            dc.kArrivalSlot,
        )
    # The weight policy's streamed copy returns rows write-through too.
    w1, _, _ = adapter.Kernels(
        True,
        True,
        True,
        True,
        fuse_stage2=True,
        weight_policy=True,
        decode_combine=True,
    )
    assert w1.Streamed.Stage2Epilogue is w1.Stage2Epilogue
    assert w1.Streamed.DecodeCombine is w1.DecodeCombine
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, True, True, decode_combine=True)
    with pytest.raises(AssertionError):
        adapter.Kernels(True, True, True, False, fuse_stage2=True, decode_combine=True)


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
    out = object()
    params = module.MegaMoEParams(
        out=out,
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
    return adapter, launches, out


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


@pytest.mark.parametrize("num_tokens", (1, 64, 466, 1024))
@pytest.mark.parametrize("round_rows", (None, 1024, 4095, 4096, 32768, -1))
def test_the_decode_combine_follows_the_rounds_route_i8_capability(
    monkeypatch, num_tokens, round_rows
):
    # With P6r's rows (P6r-d: a round's stage twos return 8-bit rows only when
    # its busiest rank reaches the rows), a fused decode call keeps Petit's
    # decode combine in every round that keeps main's stage two and the
    # separate combine (with the capable stage two) in every capable round;
    # the apply's zeroing choice and startup's variant keys agree with it.
    module = _module()
    _with_route_i8_rows(module, monkeypatch)
    monkeypatch.setattr(module, "kPromptRouteI8Forced", None)
    # The decode modes' table (1-1,024 rows a rank), so prompt calls exist.
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kDecodeCombineForced", True)
    config = _config(8, 384, 6, 32768)
    adapter = module._MegaMoESolution(config._solution_id_for_tokens(num_tokens))
    assert adapter.RouteI8RoundRows() == 4096
    rr = num_tokens if round_rows is None else round_rows
    capable = rr < 0 or rr >= 4096
    assert adapter.RoundRouteI8(rr) is capable
    assert adapter.DecodeCombine(num_tokens, round_rows) is (not capable)
    assert config.decode_combine(num_tokens, round_rows) is (not capable)
    workspace = SimpleNamespace(config=config)
    assert gluon._launch_zeroes_filler_rows(workspace, num_tokens, round_rows) is (
        not capable
    )
    _, launches, _ = _invoke(monkeypatch, num_tokens, round_rows=round_rows)
    names = [name for name, _, _ in launches]
    if capable:
        assert names == ["MegaMoEStage12", "MegaMoECombine"]
        stage1 = launches[0][1][-1]
        assert stage1.kRouteI8Capable and not stage1.kDecodeCombine
    else:
        assert names == ["MegaMoEStage12Combine"]
        assert launches[0][1][15].kDecodeCombine == 128
    key = config.variant_key(num_tokens, reduce_routes=True, round_capable=capable)
    assert ("/fc" in key[1]) is (not capable)
    assert ("/c8" in key[1]) is capable
    # Startup compiles this call's variant (P6r-d's variant_launches).
    assert key in {
        config.variant_key(n, reduce_routes=True, round_capable=config.round_capable(r))
        for n, r in config.variant_launches(reduce_routes=True)
    }


@pytest.mark.parametrize("num_tokens", (1, 64, 466, 1024))
@pytest.mark.parametrize("forced", (None, True, False))
def test_invoke_launches_one_kernel_with_the_decode_combine(
    monkeypatch, num_tokens, forced
):
    # Forced on, a reduced call the decode modes fuse launches only
    # MegaMoEStage12Combine (its out and stride after the live-row pair, the
    # fused launch's grid and LDS); off, MegaMoEStage12 then MegaMoECombine.
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", True)
    monkeypatch.setattr(module, "kDecodeCombineForced", forced)
    adapter, launches, out = _invoke(monkeypatch, num_tokens)
    names = [name for name, _, _ in launches]
    stage1, stage2, _ = adapter.Kernels(
        True,
        *adapter.Stage1Tile(num_tokens),
        True,
        **({"decode_combine": True} if forced else {}),
        **{
            k: v
            for k, v in (
                ("fuse_stage2", True),
                ("share_w2", adapter.ShareW2(num_tokens)),
                ("weight_policy", adapter.WeightPolicy(num_tokens)),
                ("pipelined_dispatch", adapter.PipelinedDispatch(num_tokens)),
            )
            if v
        },
    )
    lds = str((max(stage1.kShmWords, stage2.kShmWords) + 3) // 4 * 16)
    if forced:
        assert names == ["MegaMoEStage12Combine"]
        _, args, kwargs = launches[0]
        assert args[12] == "live-rows" and args[13] is out
        assert args[14] == adapter.Config.kHiddenSize and args[15] is stage1
        assert stage1.kDecodeCombine == 128
        assert kwargs["llvm_fn_attrs"] == (("amdgpu-lds-size", lds),)
        assert kwargs["grid"] == (adapter.Config.kNumSMs,)
    else:
        assert names == ["MegaMoEStage12", "MegaMoECombine"]
        assert not launches[0][1][-1].kDecodeCombine


def test_routes_and_prompt_rows_keep_the_separate_combine(monkeypatch):
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    # P6f-4's early stage two by its table (empty at these calls), not forced
    monkeypatch.setattr(module, "kPromptEarlyStage2Forced", None)
    monkeypatch.setattr(module, "kDecodeCombineForced", True)
    _, launches, _ = _invoke(monkeypatch, 466, reduce_routes=False)
    assert [n for n, _, _ in launches] == ["MegaMoEStage12", "MegaMoECombine"]
    _, launches, _ = _invoke(monkeypatch, 1025)
    assert [n for n, _, _ in launches] == [
        "MegaMoEStage1",
        "MegaMoEStage2",
        "MegaMoECombine",
    ]
    # EP4 is outside the decode modes' table.
    _, launches, _ = _invoke(monkeypatch, 466, ranks=4)
    assert [n for n, _, _ in launches] == [
        "MegaMoEStage1",
        "MegaMoEStage2",
        "MegaMoECombine",
    ]


def test_the_decode_combine_variants_are_compiled(monkeypatch):
    # Startup compiles one count of each variant key: forced on, every
    # reduced decode count's key names /fc and is among the compiled ones.
    module = _module()
    monkeypatch.setattr(module, "kDecodeModesForced", None)
    monkeypatch.setattr(module, "kDecodeCombineForced", True)
    config = _config(8, 384, 6, 4096, logical_inter_dim=2304)
    counts = config.variant_token_counts(reduce_routes=True)
    keys = {config.variant_key(n, reduce_routes=True) for n in counts}
    for n in range(1, 1025, 7):
        key = config.variant_key(n, reduce_routes=True)
        assert "/fc" in key[1] and key in keys
    assert "/fc" not in config.variant_key(1025, reduce_routes=True)[1]
    monkeypatch.setattr(module, "kDecodeCombineForced", None)
    assert config.variant_token_counts(reduce_routes=True) == counts
    assert all(
        "/fc" not in config.variant_key(n, reduce_routes=True)[1] for n in counts
    )


@pytest.mark.parametrize("selected", (False, True))
def test_apply_skips_the_zeroing_launch_only_for_the_decode_combine(selected):
    calls = []
    config = SimpleNamespace(decode_combine=lambda n: calls.append(n) or selected)
    workspace = SimpleNamespace(config=config)
    assert gluon._launch_zeroes_filler_rows(workspace, 492) is selected
    assert calls == [492]
    assert gluon._launch_zeroes_filler_rows(workspace, 0) is False
    # A stand-in config without the method keeps the zeroing launch.
    bare = SimpleNamespace(config=SimpleNamespace(world_size=8))
    assert gluon._launch_zeroes_filler_rows(bare, 492) is False


def _finish_model(tickets, order, reducers=128, count=0, arrivals=0):
    """The finish protocol's arithmetic (decode_combine.Finish) on the host,
    CTAs arriving in ``order`` having run ``tickets[cta]`` tickets: returns the
    signalling CTAs, each arrival's role and the two counts after the launch.
    uint32 wrap-around as on the device."""
    mask = (1 << 32) - 1
    grid = len(tickets)
    total = sum(tickets)
    signals, roles = [], {}
    for cta in order:
        done = tickets[cta]
        old = count
        if done:
            count = (count + done) & mask
        last = (done > 0 and (old + done) & mask == total) or (total == 0 and cta == 0)
        if last and total:
            count = (count - total) & mask
        arrival = arrivals
        arrivals = (arrivals + 1) & mask
        if arrival == grid - 1:
            arrivals = (arrivals - grid) & mask
        if last:
            signals.append(cta)
        roles[cta] = arrival - (grid - reducers) if arrival >= grid - reducers else None
    return signals, roles, count, arrivals


@pytest.mark.parametrize("seed", range(6))
def test_finish_protocol_model(seed):
    # Exactly one signal a call, from the CTA whose tickets complete the
    # call's (CTA 0 for a call without tickets); the last 128 arrivals take
    # reducer indices 0..127 once each, the others leave; both counts return
    # to zero, so the next call (a graph replay) starts from zero.
    rng = random.Random(seed)
    for _ in range(50):
        tickets = [0] * 256
        for _ in range(rng.choice((0, 1, 40, 600, 2000))):
            tickets[rng.randrange(rng.choice((1, 64, 256)))] += 1
        order = list(range(256))
        rng.shuffle(order)
        count = arrivals = 0
        for _ in range(3):
            signals, roles, count, arrivals = _finish_model(
                tickets, order, count=count, arrivals=arrivals
            )
            assert count == 0 and arrivals == 0
            assert len(signals) == 1
            if sum(tickets):
                ran = [c for c in order if tickets[c]]
                assert signals == [ran[-1]]
            else:
                assert signals == [0]
            reducer_ids = sorted(r for r in roles.values() if r is not None)
            assert reducer_ids == list(range(128))
            assert [roles[c] for c in order[:128]] == [None] * 128
            assert [roles[c] for c in order[128:]] == list(range(128))
