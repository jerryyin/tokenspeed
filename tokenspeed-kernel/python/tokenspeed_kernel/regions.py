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

"""Dispatch regions: where a carried implementation runs by default.

A region table maps a call's key (platform, model, layout, attention heads a
rank, rows, context and, for a kernel table, the problem's shape) to the
implementation that runs there. A key that no row covers runs ``MAIN``, the
implementation ``main`` already selects, so a table only ever adds the region
its implementation was measured faster in. Each table has one forcing switch,
an environment variable read by ``read_force_switch``:

- unset or empty: the table decides (``RegionTable.lookup``);
- ``1``: the table's implementation everywhere it can run (``forced_impl``
  outside the rows, the row's own implementation inside them);
- ``0``: ``MAIN`` everywhere.

The same rows serve three readers: the dispatch code (``RegionTable.resolve``
at layer build, at graph capture or per call), its unit tests, and the check
that ``main``'s path is unchanged outside the region (``boundary_probes`` and
``outside_spans`` give the keys and row or context spans no row covers). The
module is pure Python: no device and no kernel import is needed to ask.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

__all__ = [
    "ANY",
    "MAIN",
    "RegionKey",
    "RegionRow",
    "RegionTable",
    "Span",
    "platform_tag",
    "read_force_switch",
]

# The implementation main selects; a key outside every row runs it.
MAIN = "main"
# A field value that matches every key (platform, model, layout).
WILDCARD = "*"


@dataclass(frozen=True)
class Span:
    """An inclusive integer range ``lo .. hi``; ``hi`` None is unbounded."""

    lo: int = 0
    hi: int | None = None

    def __post_init__(self) -> None:
        if self.lo < 0 or (self.hi is not None and self.hi < self.lo):
            raise ValueError(f"invalid span {self.lo} .. {self.hi}")

    def __contains__(self, value: int) -> bool:
        return self.lo <= value and (self.hi is None or value <= self.hi)

    def intersects(self, other: Span) -> bool:
        lo = max(self.lo, other.lo)
        his = [h for h in (self.hi, other.hi) if h is not None]
        return not his or lo <= min(his)

    def __str__(self) -> str:
        return f"{self.lo}-{'' if self.hi is None else self.hi}"


ANY = Span()


@dataclass(frozen=True)
class RegionKey:
    """What a dispatch site knows about a call.

    ``rows`` are the rows a call launches (a captured graph's padded rows, not
    its live ones); ``context`` the tokens the call's tables or windows are
    sized for (a decode call's table width, a prefill window's cached prefix);
    ``shape`` a kernel table's problem identity (a GEMM's (N, K)), empty when
    the table does not key on one.
    """

    platform: str
    model: str
    layout: str
    heads: int = 0
    rows: int = 0
    context: int = 0
    shape: tuple[int, ...] = ()


@dataclass(frozen=True)
class RegionRow:
    """One measured region and the implementation that runs in it.

    ``evidence`` names the measurement behind the row (a report and its
    row), so a reader of the table sees why each range is where it is.
    """

    impl: str
    platform: str
    model: str
    layout: str = WILDCARD
    heads: Span = ANY
    rows: Span = ANY
    context: Span = ANY
    shape: tuple[int, ...] | None = None
    evidence: str = ""

    def __post_init__(self) -> None:
        if not self.impl:
            raise ValueError("a region row needs an implementation")

    def covers(self, key: RegionKey) -> bool:
        return (
            _matches(self.platform, key.platform)
            and _matches(self.model, key.model)
            and _matches(self.layout, key.layout)
            and (self.shape is None or tuple(self.shape) == tuple(key.shape))
            and key.heads in self.heads
            and key.rows in self.rows
            and key.context in self.context
        )

    def overlaps(self, other: RegionRow) -> bool:
        """Whether some key is covered by both rows."""
        return (
            _compatible(self.platform, other.platform)
            and _compatible(self.model, other.model)
            and _compatible(self.layout, other.layout)
            and (
                self.shape is None
                or other.shape is None
                or tuple(self.shape) == tuple(other.shape)
            )
            and self.heads.intersects(other.heads)
            and self.rows.intersects(other.rows)
            and self.context.intersects(other.context)
        )


def _matches(pattern: str, value: str) -> bool:
    return pattern == WILDCARD or pattern == value


def _compatible(a: str, b: str) -> bool:
    return WILDCARD in (a, b) or a == b


def read_force_switch(
    name: str, environ: Mapping[str, str] = os.environ
) -> bool | None:
    """A table's forcing switch: None when ``name`` is unset or empty (the
    table decides), True for "1", False for "0"; any other value fails, so a
    mistyped switch stops a server at start instead of silently serving the
    table's choice."""
    value = environ.get(name, "")
    if value == "":
        return None
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be unset, '1' or '0', got {value!r}")
    return value == "1"


@dataclass(frozen=True)
class RegionTable:
    """One area's regions (one pull request's), its forcing switch and the
    implementation ``1`` forces outside its rows.

    Rows must not overlap unless they name the same implementation, so a key
    resolves to one implementation whatever the rows' order.
    """

    name: str
    switch: str
    rows: tuple[RegionRow, ...]
    forced_impl: str | None = None
    _impls: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.switch:
            raise ValueError(f"region table {self.name!r} needs a forcing switch")
        rows = tuple(self.rows)
        object.__setattr__(self, "rows", rows)
        for i, a in enumerate(rows):
            for b in rows[i + 1 :]:
                if a.impl != b.impl and a.overlaps(b):
                    raise ValueError(
                        f"region table {self.name!r}: rows {a} and {b} overlap "
                        "with different implementations"
                    )
        impls = tuple(sorted({row.impl for row in rows} - {MAIN}))
        object.__setattr__(self, "_impls", impls)
        if self.forced_impl is None:
            if len(impls) > 1:
                raise ValueError(
                    f"region table {self.name!r} holds {impls}: name the "
                    "implementation its switch forces (forced_impl)"
                )
            object.__setattr__(self, "forced_impl", impls[0] if impls else None)
        if self.forced_impl == MAIN:
            raise ValueError(f"region table {self.name!r}: forced_impl cannot be main")

    @property
    def implementations(self) -> tuple[str, ...]:
        """The implementations other than ``MAIN`` the rows name."""
        return self._impls

    def lookup(self, key: RegionKey) -> str:
        """The implementation the table runs at ``key`` (``MAIN`` outside
        every row), with the forcing switch unset."""
        for row in self.rows:
            if row.covers(key):
                return row.impl
        return MAIN

    def resolve(self, key: RegionKey, forced: bool | None) -> str:
        """The implementation at ``key`` under a forcing switch value already
        read (``read_force_switch``; read it once, where the dispatch site is
        built, so a captured graph and its replays agree)."""
        if forced is False:
            return MAIN
        impl = self.lookup(key)
        if forced and impl == MAIN and self.forced_impl is not None:
            return self.forced_impl
        return impl

    def forced(self, environ: Mapping[str, str] = os.environ) -> bool | None:
        """This table's forcing switch (``read_force_switch``)."""
        return read_force_switch(self.switch, environ)

    def select(self, key: RegionKey, environ: Mapping[str, str] = os.environ) -> str:
        """``resolve`` with the forcing switch read from ``environ`` now."""
        return self.resolve(key, self.forced(environ))

    def boundary_probes(self) -> Iterator[tuple[RegionKey, str]]:
        """Keys at and just beyond every row's edges, each with the
        implementation the table runs there (unset switch).

        For each row: a key inside it (its lower edges), then the same key
        moved to each bounded edge of rows and context and one past it, to
        one head count beside its heads span, and to another platform. A key
        whose verdict is ``MAIN`` is a configuration the off-region check
        compiles or routes on both trees and expects identical.
        """
        seen: set[RegionKey] = set()
        for row in self.rows:
            inside = RegionKey(
                platform=row.platform if row.platform != WILDCARD else "gfx950",
                model=row.model if row.model != WILDCARD else "any",
                layout=row.layout if row.layout != WILDCARD else "any",
                heads=row.heads.lo,
                rows=row.rows.lo,
                context=row.context.lo,
                shape=tuple(row.shape or ()),
            )
            keys = [inside]
            for axis in ("heads", "rows", "context"):
                span: Span = getattr(row, axis)
                if span.lo > 0:
                    keys.append(replace(inside, **{axis: span.lo - 1}))
                if span.hi is not None:
                    keys.append(replace(inside, **{axis: span.hi}))
                    keys.append(replace(inside, **{axis: span.hi + 1}))
            if row.platform != WILDCARD:
                keys.append(replace(inside, platform=f"not-{row.platform}"))
            for key in keys:
                if key not in seen:
                    seen.add(key)
                    yield key, self.lookup(key)

    def outside_spans(
        self, base: RegionKey, axis: str = "rows", within: Span = Span(1, 32768)
    ) -> list[Span]:
        """The spans of ``axis`` (``rows`` or ``context``) inside ``within``
        where ``base`` with that axis moved runs ``MAIN``: the ranges the
        off-region check covers for one shape or layout (for example
        ``compile_check.py route --shape NAME=N,K --rows LO-HI`` per span)."""
        if axis not in ("rows", "context"):
            raise ValueError(f"axis must be 'rows' or 'context', got {axis!r}")
        if within.hi is None:
            raise ValueError("outside_spans needs a bounded span")
        edges = {within.lo, within.hi + 1}
        for row in self.rows:
            span: Span = getattr(row, axis)
            edges.add(span.lo)
            if span.hi is not None:
                edges.add(span.hi + 1)
        points = sorted(e for e in edges if within.lo <= e <= within.hi + 1)
        spans: list[Span] = []
        for lo, nxt in zip(points, points[1:]):
            if self.lookup(replace(base, **{axis: lo})) != MAIN:
                continue
            if spans and spans[-1].hi == lo - 1:
                spans[-1] = Span(spans[-1].lo, nxt - 1)
            else:
                spans.append(Span(lo, nxt - 1))
        return spans

    def records(self) -> list[dict[str, Any]]:
        """The rows as plain dictionaries (spans as "lo-hi"), for a report or
        a JSON listing of the table."""
        out = []
        for row in self.rows:
            record: dict[str, Any] = {}
            for f in fields(row):
                value = getattr(row, f.name)
                record[f.name] = str(value) if isinstance(value, Span) else value
            out.append(record)
        return out


def platform_tag(platform: Any = None) -> str:
    """The region tables' platform name of a ``PlatformInfo`` (the current
    platform when None): ``gfx950`` for CDNA4, ``gfx<major><minor>0`` for
    other AMD targets, ``sm<major><minor>`` for NVIDIA, else the vendor."""
    if platform is None:
        from tokenspeed_kernel.platform import current_platform

        platform = current_platform()
    version = platform.arch_version
    if platform.vendor == "amd":
        return f"gfx{version.major}{version.minor}0"
    if platform.vendor == "nvidia":
        return f"sm{version.major}{version.minor}"
    return str(platform.vendor)


def _main(argv: list[str] | None = None) -> int:
    """``python -m tokenspeed_kernel.regions MODULE:TABLE [--probes]``: print
    a table's rows (or its boundary probes) as JSON lines, for the off-region
    check's configurations."""
    import argparse
    import importlib
    import json

    parser = argparse.ArgumentParser(prog="python -m tokenspeed_kernel.regions")
    parser.add_argument("table", help="MODULE:ATTRIBUTE of a RegionTable")
    parser.add_argument("--probes", action="store_true", help="the boundary probes")
    args = parser.parse_args(argv)
    module, _, attr = args.table.partition(":")
    table = getattr(importlib.import_module(module), attr)
    # Run as ``python -m``, this module is ``__main__``: a table's class is
    # the one ``tokenspeed_kernel.regions`` defines, not ``__main__``'s copy.
    regions = importlib.import_module("tokenspeed_kernel.regions")
    if not isinstance(table, regions.RegionTable):
        parser.error(f"{args.table} is not a RegionTable")
    if args.probes:
        for key, impl in table.boundary_probes():
            print(json.dumps({**key.__dict__, "shape": list(key.shape), "impl": impl}))
    else:
        for record in table.records():
            print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
