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

"""CPU checks of Petit's persistent output rows (petit_output_rows): the
region table, its forcing switch, the calls it can select and the gluon
apply's choice of output rows. No device is needed."""

from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.moe import gluon
from tokenspeed_kernel.ops.moe import petit_output_rows as por
from tokenspeed_kernel.regions import MAIN, RegionTable

# Loads the vendored Petit package (its ``lib`` modules) before the helpers.
from tokenspeed_kernel.thirdparty.gluon_petit import petit_kernel  # noqa: F401

_DSV41 = ((384, 6, 5120, 2560), (416, 6, 5120, 2560), (128, 3, 5120, 2560))
_ROWS = (1, 276, 426, 492, 570, 762, 1024)


def _decode_regions():
    import sys

    import lib.moe.rocm.mega_moe as forwarding

    return sys.modules[
        forwarding.MegaMoESolutionAdapter.__module__
    ].PETIT_DECODE_REGIONS


def test_table_is_empty_and_its_switch_forces_it():
    table = por.PETIT_PERSISTENT_OUTPUT_REGIONS
    assert table.rows == () and table.forced_impl == por.PERSISTENT_OUTPUT
    assert table.switch == "TOKENSPEED_PETIT_PERSISTENT_OUTPUT"
    assert table.forced({}) is None
    assert table.forced({table.switch: "1"}) is True
    assert table.forced({table.switch: "0"}) is False
    for bad in ("on", "2", "true"):
        with pytest.raises(ValueError, match="TOKENSPEED_PETIT_PERSISTENT_OUTPUT"):
            table.forced({table.switch: bad})


@pytest.mark.parametrize("geometry", _DSV41)
@pytest.mark.parametrize("forced", (None, False, True))
def test_selected_only_where_forced_and_it_can_run(geometry, forced):
    # Off by default: unset and "0" select nothing (every call keeps its
    # zeroing launch); "1" selects every captured, finalized call of 1-1,024
    # rows of DeepSeek V4.1 Flash's geometries at any EP size.
    for world in (4, 8):
        for rows in (0, *_ROWS, 1025, 8192):
            key = por.region_key(world, rows, geometry)
            on = bool(forced) and 1 <= rows <= 1024
            assert por.selected(key, captured=True, finalized=True, forced=forced) is on
            # never eager (no zeroing launch there) nor for deferred routes
            assert not por.selected(key, captured=False, finalized=True, forced=forced)
            assert not por.selected(key, captured=True, finalized=False, forced=forced)
    assert por.workspace_takes_rows(8, geometry, forced=forced) is bool(forced)


@pytest.mark.parametrize(
    "geometry", ((128, 4, 2880, 3072), (384, 6, 7168, 3072), (256, 8, 4096, 4096))
)
def test_other_geometries_never_take_rows(geometry):
    # gpt-oss, DeepSeek V4 and Muse Spark keep the zeroing launch even forced.
    assert not por.can_run(geometry)
    assert not por.workspace_takes_rows(8, geometry, forced=True)
    key = por.region_key(8, 492, geometry)
    assert not por.selected(key, captured=True, finalized=True, forced=True)


def test_proposed_region_is_the_decode_modes_region():
    # The region a screen would admit: EP8, the three geometries, 1-1,024
    # rows, the rows PETIT_DECODE_REGIONS runs the decode modes at.
    decode = _decode_regions()
    assert {r.shape for r in por.PROPOSED_REGION} == {r.shape for r in decode.rows}
    assert {(r.layout, r.rows.lo, r.rows.hi) for r in por.PROPOSED_REGION} == {
        (r.layout, r.rows.lo, r.rows.hi) for r in decode.rows
    }
    assert por.PERSISTENT_OUTPUT_MAX_ROWS == max(r.rows.hi for r in decode.rows)
    admitted = RegionTable(
        name="petit_persistent_output",
        switch="TOKENSPEED_PETIT_PERSISTENT_OUTPUT",
        rows=por.PROPOSED_REGION,
    )
    probes = {}
    for key, impl in admitted.boundary_probes():
        probes.setdefault((key.platform, key.rows), set()).add(impl)
    assert probes == {
        ("gfx950", 1): {por.PERSISTENT_OUTPUT},
        ("gfx950", 0): {MAIN},
        ("gfx950", 1024): {por.PERSISTENT_OUTPUT},
        ("gfx950", 1025): {MAIN},
        ("not-gfx950", 1): {MAIN},
    }
    for geometry in _DSV41:
        for rows in _ROWS:
            key8 = por.region_key(8, rows, geometry)
            assert por.selected(
                key8, captured=True, finalized=True, forced=None, table=admitted
            )
            key4 = por.region_key(4, rows, geometry)
            assert not por.selected(
                key4, captured=True, finalized=True, forced=None, table=admitted
            )
            assert not por.selected(
                key8, captured=True, finalized=True, forced=False, table=admitted
            )
        assert por.workspace_takes_rows(8, geometry, forced=None, table=admitted)
        assert not por.workspace_takes_rows(4, geometry, forced=None, table=admitted)


def _workspace(rows):
    return SimpleNamespace(config=SimpleNamespace(world_size=8), output_rows=rows)


@pytest.mark.parametrize("forced", (None, True, False))
def test_apply_takes_the_persistent_rows_only_when_selected(monkeypatch, forced):
    # gluon_petit_mxfp4_megamoe_apply's choice: a view of the workspace's
    # buffer's first rows when selected, else None (a fresh output and the
    # zeroing launch); a workspace without a buffer, another dtype or an eager
    # call always takes the fresh output.
    monkeypatch.setattr(por, "kPersistentOutputForced", forced)
    profile = gluon._DSV41_FLASH_R32_PROFILE
    buffer = torch.zeros(
        (por.PERSISTENT_OUTPUT_MAX_ROWS, profile.model_dim), dtype=torch.bfloat16
    )
    x = torch.ones((492, profile.model_dim), dtype=torch.bfloat16)
    for capturing in (False, True):
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda c=capturing: c
        )
        out = gluon._persistent_output_rows(_workspace(buffer), profile, x, 492)
        if forced and capturing:
            assert out is not None and out.shape == (492, profile.model_dim)
            assert out.data_ptr() == buffer.data_ptr() and out.is_contiguous()
        else:
            assert out is None
        assert gluon._persistent_output_rows(_workspace(None), profile, x, 492) is None
        assert (
            gluon._persistent_output_rows(_workspace(buffer), profile, x.float(), 492)
            is None
        )
        big = torch.ones((1025, profile.model_dim), dtype=torch.bfloat16)
        assert (
            gluon._persistent_output_rows(_workspace(buffer), profile, big, 1025)
            is None
        )


def test_allocated_rows_are_zero_and_sized_for_the_region():
    rows = por.allocate_rows(5120, torch.device("cpu"))
    assert rows.shape == (1024, 5120) and rows.dtype == torch.bfloat16
    assert not rows.any()


def test_profile_geometry_names_the_region_shapes():
    assert {
        gluon._profile_geometry(p)
        for p in (
            gluon._DSV41_FLASH_PROFILE,
            gluon._DSV41_FLASH_R32_PROFILE,
            gluon._DSV41_FLASH_DSPARK_PROFILE,
        )
    } == set(_DSV41)
