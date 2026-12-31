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


"""Optional forward-thread stream timings and graph operation descriptions."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from itertools import count
from pathlib import Path
from typing import BinaryIO, Callable
from weakref import WeakKeyDictionary

import msgspec
import torch

logger = logging.getLogger(__name__)

# Capture can precede creation of the host data plane. Decide before model import.
_REVISION = os.environ.get("TOKENSPEED_DEVICE_EVENTS", "")
_ENABLED = bool(
    os.environ.get("TOKENSPEED_REQUEST_EVENTS_DIR")
    and re.fullmatch("[0-9a-f]{40}", _REVISION)
)
CAPACITY_EVENTS = _ENABLED and os.environ.get("TOKENSPEED_CAPACITY_EVENTS") == "1"
_MAX_PENDING = 8
_MAX_RANGES = 1024


def _anchor():
    return (
        time.monotonic_ns(),
        time.time_ns(),
        time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),
        time.monotonic_ns(),
    )


@dataclass
class _Capture:
    generation: int
    operations: list[dict] = field(default_factory=list)


_generations = count(1)
_graphs = WeakKeyDictionary()
_capture: ContextVar[_Capture | None] = ContextVar("device_capture", default=None)
_draft = ContextVar("draft_call", default=False)
_step: ContextVar[_Step | None] = ContextVar("device_step", default=None)


@contextmanager
def capture_operations(graph):
    """Describe recorded operations without inserting any nodes into the graph."""
    if not _ENABLED:
        yield
        return
    capture = _Capture(next(_generations))
    token = _capture.set(capture)
    try:
        yield
        try:
            _graphs[graph] = capture
        except TypeError:
            logger.exception("Cannot identify captured graph")
    finally:
        _capture.reset(token)


def _selection(event, dp, rank, peers, query_rows):
    if event.phase != "serve":
        return "startup"
    if (
        dp is None
        or len(dp) < 3
        or not 0 <= rank < peers
        or any(len(v) != peers for v in dp[:3])
    ):
        return "missing_peer"
    tokens, sizes, extends = dp[:3]
    if sizes[rank] != event.rows or any(
        not 0 <= n <= b or t < b or (b == 0 and t != 0)
        for t, b, n in zip(tokens, sizes, extends)
    ):
        return "invalid_work"
    if any(extends):
        if sum(sizes) > sum(extends) and 32768 in tokens:
            return "mixed_full"
        return "other_prompt"
    if not event.decode:
        return "eager_decode"
    capacity = event.decode[1]
    if max(sizes) > capacity or not any(sizes):
        return "invalid_work"
    if query_rows != 6 * capacity or any(t != 6 * b for t, b in zip(tokens, sizes)):
        return "other_width"
    return f"decode_{capacity}" if capacity in (96, 120) else "other_decode"


@dataclass
class _Widths:
    pre: torch.Tensor
    post: torch.Tensor
    ended: torch.Tensor
    extends: int
    prefill_outputs: int
    width: int

    def read(self, rows):
        columns = self.pre, self.post, self.ended
        if any(
            t.device.type != "cpu" or t.dtype != torch.int32 or t.shape != (rows,)
            for t in columns
        ):
            raise ValueError("invalid host columns")
        pre, post, ended = (t.tolist() for t in columns)
        for i, (before, after, end) in enumerate(zip(pre, post, ended, strict=True)):
            if i < self.extends:
                if before != int(i < self.prefill_outputs) or before != after:
                    raise ValueError("invalid prompt width")
            elif not 1 <= before <= self.width:
                raise ValueError("invalid decode width")
            if not (
                0 <= after <= before and end in (0, 1) and (before == after or end)
            ):
                raise ValueError("invalid stop observation")
        return dict(
            pre_stop=pre,
            post_stop=post,
            ended=ended,
            extends=self.extends,
            prefill_outputs=self.prefill_outputs,
            decode_width=self.width,
        )


class AcceptanceBuffer:
    """One graph-stable row per execution position, never per request slot."""

    def __init__(self, request_ends):
        self.values = torch.empty_like(request_ends)

    def begin(self, rows):
        # A path that skips sampling must never report a previous launch.
        self.values[:rows].fill_(-1)

    def snapshot(self, lengths):
        # In a decode graph this copy runs on every replay, before the stop cut.
        self.values[: lengths.numel()].copy_(lengths, non_blocking=True)

    def stage(self, ids, layout, post, ended):
        step = _step.get()
        if step is None or step.error:
            return
        if (
            not step.markers
            or step.markers[-1] is not None
            or step.ranges[-1]["name"] != "output_d2h"
        ):
            step.fail("missing_copy_marker")
            return
        if (
            tuple(ids) != step.ids
            or layout.num_extends + layout.num_decodes != len(ids)
            or step.widths is not None
        ):
            step.fail("width_keys")
            return
        try:
            step.widths = _Widths(
                self.values[: len(ids)].to("cpu", non_blocking=True, copy=True),
                post,
                ended,
                layout.num_extends,
                layout.num_prefill_outputs,
                layout.decode_width,
            )
        except RuntimeError:
            step.fail("width_copy")


@dataclass
class _Step:
    index: int
    selection: str
    select_decode: Callable[[int], str]
    ids: tuple[int, ...] = ()
    widths: _Widths | None = None
    ranges: list[dict] = field(default_factory=list)
    markers: list[tuple] = field(default_factory=list)
    graphs: dict[int, list] = field(default_factory=dict)
    query_rows: int | None = None
    error: str | None = None
    last_pending_ns: int | None = None
    observed_ns: int | None = None

    def fail(self, reason):
        if self.error is None:
            self.error = reason

    def record(self, stream):
        marker = torch.cuda.Event(enable_timing=True)
        before = time.monotonic_ns()
        marker.record(stream)
        return marker, (before, time.monotonic_ns())

    def poll(self):
        # Each pair belongs to exactly one invocation, including consecutive
        # replays of the same graph. Never re-record a pending event.
        before = time.monotonic_ns()
        if not all(end.query() and start.query() for start, end in self.markers):
            self.last_pending_ns = before
            return False
        self.observed_ns = time.monotonic_ns()
        origins = {}
        for row, (start, end) in zip(self.ranges, self.markers, strict=True):
            origin = origins.setdefault(row["stream"], start)
            offset = origin.elapsed_time(start) if origin is not start else 0.0
            duration = start.elapsed_time(end)
            if not all(math.isfinite(x) and x >= 0 for x in (offset, duration)):
                self.fail("invalid_time")
                break
            row.update(offset_ms=offset, duration_ms=duration)
        return True


@contextmanager
def _range(step, capture, name, graph, stream, fields):
    row = dict(name=name, **fields)
    if name in ("layer", "qkv", "ffn"):
        row["model"] = "draft" if _draft.get() else "target"
    try:
        if stream is None:
            stream = torch.cuda.current_stream()
        row["stream"] = stream.cuda_stream
        if "peer" in row:
            row["peer"] = row["peer"].cuda_stream
        if capture is not None:
            capture.operations.append(row)
        else:
            if graph is not None:
                template = _graphs.get(graph)
                if template is None:
                    step.fail("unknown_graph")
                else:
                    row["graph"] = template.generation
                    step.graphs[template.generation] = template.operations
            start, row["record_start_ns"] = step.record(stream)
            slot = len(step.ranges)
            step.ranges.append(row)
            step.markers.append(None)
    except Exception:
        if capture is not None:
            capture.operations.append(dict(name=name, error="capture_metadata"))
        else:
            step.fail("start_marker")
        yield
        return

    token = _draft.set(True) if name == "draft" else None
    row["begin_ns"] = time.monotonic_ns()
    try:
        yield
    finally:
        row["return_ns"] = time.monotonic_ns()
        if token is not None:
            _draft.reset(token)
        if capture is None:
            try:
                end, row["record_end_ns"] = step.record(stream)
                step.markers[slot] = (start, end)
            except Exception:
                step.fail("end_marker")


_OFF = nullcontext()


def device_range(name, *, graph=None, stream=None, **fields):
    """Bracket a submission on its actual stream, or describe a captured call."""
    if not _ENABLED:
        return _OFF
    capture = _capture.get()
    step = _step.get()
    if capture is None:
        if step is not None and name == "decode":
            step.query_rows = fields["query_rows"]
            step.selection = step.select_decode(step.query_rows)
        if step is None or step.error:
            return _OFF
        if name in ("fork_wait", "branch", "join") and step.selection != "mixed_full":
            return _OFF
        if len(step.ranges) >= _MAX_RANGES:
            step.fail("range_limit")
            return _OFF
    return _range(step, capture, name, graph, stream, fields)


def observe_call(name, *, layer_input=None):
    """Keep the original method when disabled, including during graph warmup."""

    def decorate(function):
        if not _ENABLED:
            return function

        @wraps(function)
        def observed(self, *args, **kwargs):
            step = _step.get()
            if _capture.get() is None and (
                step is None or (layer_input and step.selection != "mixed_full")
            ):
                return function(self, *args, **kwargs)
            fields = {}
            if layer_input:
                hidden = args[0] if args else kwargs[layer_input]
                fields.update(
                    layer=self.layer_id,
                    shape=tuple(hidden.shape),
                    stride=hidden.stride(),
                    dtype=str(hidden.dtype),
                )
                if name == "qkv":
                    fp8 = args[1] if len(args) > 1 else kwargs["hidden_fp8"]
                    fields.update(
                        n=self.wq_a_wkv.output_size,
                        k=self.wq_a_wkv.input_size,
                        quantization=type(self.wq_a_wkv.quant_method).__name__,
                    )
                    if fp8 is not None:
                        fields.update(
                            codes=tuple(fp8.codes.shape),
                            scales=tuple(fp8.scales.shape),
                            scale_dtype=str(fp8.scales.dtype),
                        )
            if name == "draft":
                ctx = args[0] if args else kwargs["base_ctx"]
                layout = ctx.output_layout
                fields.update(
                    blocks=layout.num_prefill_outputs + layout.num_decodes,
                    width=self.block_size,
                )
            with device_range(name, **fields):
                return function(self, *args, **kwargs)

        return observed

    return decorate


class DeviceEvents:
    """One sidecar per rank. The original forward and control schemas stay intact."""

    def __init__(self, file: BinaryIO, rank: int, peers: int, role=None, dp_rank=None):
        self.file = file
        self.rank = rank
        self.peers = peers
        self.dp_rank = dp_rank
        self.seq = self.dropped = 0
        self.pending = deque()
        self.emitted = set()
        self.counts = Counter()
        metadata = {}
        if CAPACITY_EVENTS:
            metadata.update(capacity=True, role=role, dp_rank=dp_rank)
        self.write(
            "open", engine="tokenspeed", revision=_REVISION, peers=peers, **metadata
        )

    @classmethod
    def configured(cls, directory: str, rank: int, peers: int, role=None, dp_rank=None):
        if not _ENABLED:
            if _REVISION:
                logger.error(
                    "TOKENSPEED_DEVICE_EVENTS needs the full served Git revision before import"
                )
            return None
        path = Path(directory) / "device" / f"device-{rank}-{os.getpid()}.jsonl"
        try:
            path.parent.mkdir(mode=0o700, exist_ok=True)
            return cls(path.open("xb", buffering=65536), rank, peers, role, dp_rank)
        except OSError:
            logger.exception("Cannot open device events")
            return None

    def write(self, event, **fields):
        self.seq += 1
        try:
            record = dict(
                v=1,
                pid=os.getpid(),
                rank=self.rank,
                tid=threading.get_native_id(),
                seq=self.seq,
                dropped=self.dropped,
                event=event,
                anchor=_anchor(),
                **fields,
            )
            self.file.write(msgspec.json.encode(record) + b"\n")
        except (OSError, ValueError, TypeError):
            self.dropped += 1
            if self.dropped == 1:
                logger.exception("Device events incomplete")

    def poll(self, *, closing=False):
        for _ in range(len(self.pending)):
            step = self.pending.popleft()
            try:
                ready = step.poll()
            except Exception:
                step.fail("marker_query")
                ready = False
            if not ready and not step.error:
                if not closing:
                    self.pending.append(step)
                    continue
                step.fail("pending_at_close")
            self.finish(step)

    def finish(self, step):
        fields = {}
        if CAPACITY_EVENTS and step.ids and not step.error:
            # Successful polling includes the end of output_d2h, after all
            # three host columns. Never inspect a pending or failed copy.
            if step.widths is None:
                step.fail("missing_widths")
            else:
                try:
                    fields["acceptance"] = step.widths.read(len(step.ids))
                except (RuntimeError, ValueError, TypeError):
                    step.fail("invalid_widths")
        if step.error:
            self.dropped += 1
        self.write(
            "result",
            index=step.index,
            error=step.error,
            ranges=step.ranges,
            last_pending_ns=step.last_pending_ns,
            observed_ns=step.observed_ns,
            **fields,
        )

    @contextmanager
    def launch(self, event, dp, ids=(), execute_ns=None):
        self.poll()

        def select(query_rows):
            return _selection(event, dp, self.rank, self.peers, query_rows)

        step = _Step(event.index, select(None), select)
        fields = {}
        if CAPACITY_EVENTS:
            step.ids = ids
            fields.update(admissions=ids, execute_ns=execute_ns)
            if self.dp_rank != self.rank or not 0 <= self.rank < self.peers:
                step.fail("rank_keys")
            if execute_ns is not None and not 0 < execute_ns <= event.mono_ns:
                step.fail("execute_clock")
            if (
                len(ids) != event.rows
                or any(type(i) is not int or i <= 0 for i in ids)
                or len(set(ids)) != len(ids)
            ):
                step.fail("admission_keys")
        if len(self.pending) >= _MAX_PENDING:
            step.fail("pending_limit")
        before = _anchor()
        token = _step.set(step)
        try:
            yield
        except BaseException:
            step.fail("launch_failed")
            raise
        finally:
            _step.reset(token)
            after = _anchor()
            selection = step.selection
            if (
                step.widths is not None
                and event.phase == "serve"
                and selection not in ("missing_peer", "invalid_work")
                and step.widths.extends != dp[2][self.rank]
            ):
                step.fail("extend_keys")
            self.counts[selection] += 1
            for generation, operations in step.graphs.items():
                if generation not in self.emitted:
                    self.write("capture", graph=generation, operations=operations)
                    self.emitted.add(generation)
            self.write(
                "submit",
                index=step.index,
                phase=event.phase,
                before=before,
                after=after,
                selection=selection,
                live=event.rows,
                query_rows=step.query_rows,
                agreement=dp[:3] if dp is not None else None,
                **fields,
            )
            if not step.ranges:
                step.fail("no_markers")
            if step.error:
                self.finish(step)
            else:
                self.pending.append(step)

    def close(self, dispatched):
        self.poll(closing=True)
        self.write("close", dispatched=dispatched, counts=dict(self.counts))
        try:
            self.file.close()
        except OSError:
            logger.exception("Cannot flush device events")
