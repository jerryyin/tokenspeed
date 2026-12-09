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

"""Observe device-driver free memory across named regions of execution.

Besides the startup regions (``DriverMemoryDeltaObserver``), the serving-time
views of the same memory, both off by default:

- ``--memory-log``: ``StepMemoryLog`` writes one ``MemoryStep:`` record per
  forward step of a rank (allocator bytes and peaks, driver-used bytes,
  allocator retries, OOMs, segments, largest free cached block, and the step's
  makeup), and one ``MemoryStatic:`` record when serving begins with the
  static terms (KV arena, fixed workspaces, CUDA-graph pools, Gluon Petit
  heaps, weights).
- ``--memory-watchdog-gib``: ``MemoryWatchdog`` is polled with the driver's
  free bytes and, below its threshold, dumps the allocator's memory history,
  its statistics and the last steps' records (rate-limited, never raising).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol


class DeviceMemoryModule(Protocol):
    """The slice of a torch device module the observer reads free memory through."""

    def synchronize(self, device: int) -> None: ...

    def empty_cache(self) -> None: ...

    def mem_get_info(self, device: int) -> tuple[int, int]: ...


class MemoryDeltaObserver(Protocol):
    """Record how many bytes each named region takes from driver-free memory."""

    samples: dict[str, list[int]]

    def measure(self, series: str) -> AbstractContextManager[None]: ...


@dataclass
class DriverMemoryDeltaObserver:
    """Measure regions against synchronized driver-reported free memory."""

    device_module: DeviceMemoryModule
    gpu_id: int
    samples: dict[str, list[int]] = field(default_factory=dict)

    @contextmanager
    def measure(self, series: str) -> Iterator[None]:
        self.device_module.synchronize(self.gpu_id)
        # Both first, so the endpoints sit on the same ground as the capture's own.
        gc.collect()
        self.device_module.empty_cache()
        free_before = int(self.device_module.mem_get_info(self.gpu_id)[0])

        yield

        self.device_module.synchronize(self.gpu_id)
        # Symmetric with the entry: what the region kept, not what it touched.
        gc.collect()
        self.device_module.empty_cache()
        free_after = int(self.device_module.mem_get_info(self.gpu_id)[0])
        self.samples.setdefault(series, []).append(free_before - free_after)


@dataclass(frozen=True)
class _NullMemoryDeltaObserver:
    """Measure nothing, for the paths that only ever capture."""

    samples: dict[str, list[int]] = field(default_factory=dict)

    @contextmanager
    def measure(self, series: str) -> Iterator[None]:
        del series

        yield


NULL_MEMORY_DELTA_OBSERVER: MemoryDeltaObserver = _NullMemoryDeltaObserver()


# ---------------------------------------------------------------------------
# Serving-time memory records (--memory-log) and the pre-abort watchdog
# (--memory-watchdog-gib). Everything below is reached only when one of them
# is on; with both off no code here runs on the serving path.

#: The record prefixes ``batch_log.py memory`` (the toolkit's) reads.
STEP_RECORD_PREFIX = "MemoryStep:"
STATIC_RECORD_PREFIX = "MemoryStatic:"
WATCHDOG_RECORD_PREFIX = "MemoryWatchdog:"

# Static byte terms this process measured during startup (the memory summary's
# weights and KV pool), for the serving-start record.
_STARTUP_TERMS: dict[str, int] = {}


def note_startup_terms(**terms: int) -> None:
    """Remember static memory terms, in bytes, for ``static_memory_record``."""
    for name, value in terms.items():
        _STARTUP_TERMS[name] = int(value)


def startup_terms() -> dict[str, int]:
    """The static terms noted so far in this process."""
    return dict(_STARTUP_TERMS)


def format_record(prefix: str, fields: dict[str, Any]) -> str:
    """One log line: the prefix, then ``key=value`` pairs in insertion order."""
    parts = [prefix]
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, float):
            value = f"{value:.6f}" if key == "t" else f"{value:.6g}"
        parts.append(f"{key}={value}")
    return " ".join(parts)


def step_makeup(forward_op, idle: bool) -> dict[str, Any]:
    """The step's kind and size from its forward op (None for no forward).

    Extend rows come first in a forward op (``num_extends()`` of them); their
    ``input_lengths`` are the step's prefill tokens, and the rows after them
    are decode rows (each feeding its verify width with speculative decoding).
    ``extend_context_max`` and ``extend_context_sum`` are the extend rows'
    context before the step (``extend_prefix_lens``: a later chunk of a long
    prompt attends to the chunks before it), so a step's scratch can be told
    apart from its size; 0 with no extend row or no prefix lengths.
    """
    if forward_op is None:
        return {
            "kind": "idle" if idle else "none",
            "extend_tokens": 0,
            "extend_context_max": 0,
            "extend_context_sum": 0,
            "decode_rows": 0,
            "decode_tokens": 0,
            "reqs": 0,
        }
    rows = len(forward_op.request_ids)
    extends = int(forward_op.num_extends())
    lengths = forward_op.input_lengths
    extend_tokens = int(sum(lengths[:extends]))
    decode_tokens = int(sum(lengths[extends:rows]))
    prefix_lens = getattr(forward_op, "extend_prefix_lens", None)
    prefixes = (
        [] if prefix_lens is None else [int(n) for n in list(prefix_lens)[:extends]]
    )
    if extends == 0:
        kind = "decode"
    elif extends < rows:
        kind = "mixed"
    else:
        kind = "prefill"
    return {
        "kind": kind,
        "extend_tokens": extend_tokens,
        "extend_context_max": max(prefixes, default=0),
        "extend_context_sum": sum(prefixes),
        "decode_rows": rows - extends,
        "decode_tokens": decode_tokens,
        "reqs": rows,
    }


def _stat(stats: dict, name: str, which: str = "current") -> int:
    """One counter of ``memory_stats_as_nested_dict`` (0 when absent)."""
    value = stats.get(name, 0)
    if isinstance(value, dict):
        value = value.get("all", {}).get(which, 0)
    return int(value)


def allocator_stats(device_module, gpu_id: int) -> dict[str, int]:
    """The caching allocator's counters for one device, from one stats call."""
    nested = getattr(device_module, "memory_stats_as_nested_dict", None)
    if nested is not None:
        stats = nested(gpu_id)
    else:  # pragma: no cover - device modules without the nested form
        stats = {}
        for key, value in device_module.memory_stats(gpu_id).items():
            name, _, rest = key.partition(".")
            if not rest:
                stats[name] = value
            elif rest.startswith("all."):
                stats.setdefault(name, {}).setdefault("all", {})[rest[4:]] = value
    return {
        "alloc": _stat(stats, "allocated_bytes"),
        "alloc_peak": _stat(stats, "allocated_bytes", "peak"),
        "reserved": _stat(stats, "reserved_bytes"),
        "reserved_peak": _stat(stats, "reserved_bytes", "peak"),
        "inactive_split": _stat(stats, "inactive_split_bytes"),
        "segments": _stat(stats, "segment"),
        "retries": _stat(stats, "num_alloc_retries"),
        "ooms": _stat(stats, "num_ooms"),
    }


def segment_summary(segments, gpu_id: int) -> dict[str, int]:
    """From ``torch.cuda.memory_snapshot()`` segments of one device: the
    largest inactive (free, cached) block of the default pool, and the
    reserved and allocated bytes of the private pools (CUDA graphs)."""
    largest = 0
    pool_reserved = 0
    pool_allocated = 0
    for segment in segments:
        if segment.get("device", gpu_id) != gpu_id:
            continue
        private = tuple(segment.get("segment_pool_id", (0, 0))) != (0, 0)
        if private:
            pool_reserved += int(segment.get("total_size", 0))
            pool_allocated += int(segment.get("allocated_size", 0))
            continue
        for block in segment.get("blocks", ()):
            if block.get("state") == "inactive" and block.get("size", 0) > largest:
                largest = int(block["size"])
    return {
        "largest_free": largest,
        "graph_pool_reserved": pool_reserved,
        "graph_pool_allocated": pool_allocated,
    }


def _memory_snapshot_segments():
    import torch

    try:
        return torch.cuda.memory_snapshot(include_traces=False)
    except TypeError:  # pragma: no cover - torch without include_traces
        return torch.cuda.memory_snapshot()


class StepMemoryLog:
    """``--memory-log``: one ``MemoryStep:`` record per forward step of a rank.

    ``record`` runs on the forward thread at the end of a step's launch: the
    caching allocator serves the step's allocations as it launches, so the
    peaks it reads (reset after each record) cover the step's allocations;
    the driver's used bytes are read at the same moment. The last
    ``ring_size`` records stay in memory for the watchdog's dumps.
    """

    def __init__(
        self,
        *,
        device_module,
        gpu_id: int,
        rank: int,
        dp_rank: int,
        log: Callable[[str], None],
        interval: int = 1,
        largest_free_interval: int = 0,
        ring_size: int = 64,
        snapshot_segments: Callable[[], Any] = _memory_snapshot_segments,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._device_module = device_module
        self._gpu_id = gpu_id
        self._ids = {"rank": rank, "dp_rank": dp_rank, "gpu": gpu_id}
        self._log = log
        self._interval = max(1, int(interval))
        self._largest_free_interval = max(0, int(largest_free_interval))
        self._snapshot_segments = snapshot_segments
        self._clock = clock
        self.recent: deque[dict[str, Any]] = deque(maxlen=max(1, int(ring_size)))
        self._steps = 0
        self._records = 0
        self._largest_free: int | None = None
        self._largest_free_step: int | None = None
        self._last_log_us: int | None = None
        self._warned = False
        #: Set by the bootstrap when a watchdog polls this rank: its lowest
        #: free bytes since the previous record join each record.
        self.watchdog: MemoryWatchdog | None = None

    def record(self, forward_op, *, idle: bool, starting: bool = False) -> None:
        """Log the step that just launched; never raises into serving."""
        self._steps += 1
        if (self._steps - 1) % self._interval:
            return
        try:
            self._record(forward_op, idle=idle, starting=starting)
        except Exception as exc:
            if not self._warned:
                self._warned = True
                self._log(f"{STEP_RECORD_PREFIX} disabled after an error: {exc!r}")

    def _record(self, forward_op, *, idle: bool, starting: bool) -> None:
        started = time.perf_counter()
        device_module = self._device_module
        stats = allocator_stats(device_module, self._gpu_id)
        free, total = device_module.mem_get_info(self._gpu_id)
        device_module.reset_peak_memory_stats(self._gpu_id)
        sampled_free = False
        if self._largest_free_interval and (
            self._records % self._largest_free_interval == 0
        ):
            summary = segment_summary(self._snapshot_segments(), self._gpu_id)
            self._largest_free = summary["largest_free"]
            self._largest_free_step = self._steps
            sampled_free = True
        fields: dict[str, Any] = {"t": self._clock(), **self._ids}
        fields["step"] = self._steps
        if starting:
            fields["startup"] = 1
        fields.update(step_makeup(forward_op, idle))
        fields.update(
            alloc=stats["alloc"],
            alloc_peak=stats["alloc_peak"],
            reserved=stats["reserved"],
            reserved_peak=stats["reserved_peak"],
            device_used=int(total) - int(free),
            device_total=int(total),
            inactive_split=stats["inactive_split"],
            segments=stats["segments"],
            retries=stats["retries"],
            ooms=stats["ooms"],
        )
        if self._largest_free is not None:
            fields["largest_free"] = self._largest_free
            fields["largest_free_step"] = self._largest_free_step
        watchdog = self.watchdog
        if watchdog is not None:
            low = watchdog.take_min_free()
            if low is not None:
                fields["wd_min_free"] = low
        fields["cost_us"] = int((time.perf_counter() - started) * 1e6)
        if sampled_free:
            fields["cost_includes_snapshot"] = 1
        if self._last_log_us is not None:
            fields["prev_log_us"] = self._last_log_us
        self._records += 1
        self.recent.append(fields)
        logged = time.perf_counter()
        self._log(format_record(STEP_RECORD_PREFIX, fields))
        self._last_log_us = int((time.perf_counter() - logged) * 1e6)

    def recent_records(self) -> list[dict[str, Any]]:
        """A copy of the last records (another thread may be appending)."""
        for _ in range(3):
            try:
                return list(self.recent)
            except RuntimeError:
                continue
        return []


def petit_heap_terms(gpu_id: int) -> dict[str, int]:
    """Gluon Petit's symmetric heaps on this device, reserved and physical, per
    profile (target ``dsv41_flash``, draft ``dsv41_flash_dspark``), when the
    module is loaded; it is not imported here."""
    gluon = sys.modules.get("tokenspeed_kernel.ops.moe.gluon")
    terms: dict[str, int] = {}
    if gluon is None:
        return terms
    reserved_total = 0
    physical_total = 0
    for key, workspace in list(getattr(gluon, "_workspace_cache", {}).items()):
        if key[0] != gpu_id:
            continue
        reserved, physical = workspace.config.heap_bytes()
        name = getattr(key[1], "name", str(key[1]))
        terms[f"petit_heap_reserved.{name}"] = int(reserved)
        terms[f"petit_heap_physical.{name}"] = int(physical)
        reserved_total += int(reserved)
        physical_total += int(physical)
    if terms:
        terms["petit_heap_reserved"] = reserved_total
        terms["petit_heap_physical"] = physical_total
    return terms


def static_memory_record(
    *,
    device_module,
    gpu_id: int,
    rank: int,
    dp_rank: int,
    cache_storage: dict | None,
    snapshot_segments: Callable[[], Any] = _memory_snapshot_segments,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """The static terms, in bytes, when serving begins (one record a rank).

    ``kv_arena`` is the one cache arena the target and draft views share;
    ``fixed_workspace`` the attention backends' fixed workspaces;
    ``graph_pool_*`` the CUDA-graph private pools' segments; ``petit_heap_*``
    Gluon Petit's VMM heaps (outside the allocator); ``weights_allocated``
    and ``draft_weights_allocated`` the allocator bytes each model's weight
    load added, ``weights_loaded`` and ``draft_weights_loaded`` the driver's
    free bytes it took (more: it includes what loading created outside the
    allocator); ``weights`` and ``draft_weights`` the memory summary's parameters
    and buffers (which miss weights held outside them).
    """
    fields: dict[str, Any] = {
        "t": clock(),
        "rank": rank,
        "dp_rank": dp_rank,
        "gpu": gpu_id,
    }
    geometry = (cache_storage or {}).get("geometry", {})
    for name, key in (
        ("kv_arena", "arena_bytes"),
        ("fixed_workspace", "fixed_workspace_bytes"),
        ("offload_persistent_workspace", "offload_persistent_workspace_bytes"),
    ):
        if key in geometry:
            fields[name] = int(geometry[key])
    terms = startup_terms()
    for name in (
        "weights_allocated",
        "draft_weights_allocated",
        "weights_loaded",
        "draft_weights_loaded",
        "weights",
        "draft_weights",
        "kv_cache",
        "vmm_weights",
    ):
        if name in terms:
            fields[name] = terms[name]
    fields.update(segment_summary(snapshot_segments(), gpu_id))
    fields.update(petit_heap_terms(gpu_id))
    stats = allocator_stats(device_module, gpu_id)
    free, total = device_module.mem_get_info(gpu_id)
    fields.update(
        alloc=stats["alloc"],
        reserved=stats["reserved"],
        device_used=int(total) - int(free),
        device_total=int(total),
        segments=stats["segments"],
    )
    return fields


@dataclass
class WatchdogPolicy:
    """When a crossing below the threshold becomes a dump.

    The first crossing dumps; after it, a dump needs ``min_interval_s`` since
    the previous dump or free bytes ``drop_bytes`` below the lowest free of
    any earlier dump (so drops alone dump at most threshold / drop times,
    however often free memory recovers and falls again), and at most
    ``max_dumps`` happen. Files rotate: the first dump's are kept,
    later dumps take ``keep_files - 1`` slots in turn, so the latest ones
    before an abort are on disk however long free memory stays low.
    """

    threshold_bytes: int
    min_interval_s: float = 120.0
    drop_bytes: int = 1 << 30
    max_dumps: int = 32
    keep_files: int = 4
    dumps: int = 0
    last_time: float | None = None
    last_free: int | None = None
    #: The lowest free bytes of any dump so far.
    low_free: int | None = None

    def should_dump(self, free_bytes: int, now: float) -> bool:
        if free_bytes >= self.threshold_bytes or self.dumps >= self.max_dumps:
            return False
        if self.dumps == 0:
            return True
        if now - self.last_time >= self.min_interval_s:
            return True
        return free_bytes <= self.low_free - self.drop_bytes

    def note_dump(self, free_bytes: int, now: float) -> int:
        """Count a dump; return the file slot it writes."""
        index = self.dumps
        self.dumps += 1
        self.last_time = now
        self.last_free = free_bytes
        if self.low_free is None or free_bytes < self.low_free:
            self.low_free = free_bytes
        if index == 0 or self.keep_files <= 1:
            return 0
        return 1 + (index - 1) % (self.keep_files - 1)


def start_memory_history(max_entries: int, stacks: str = "python") -> bool:
    """Record the allocator's history (each live block's allocation stack and
    the last ``max_entries`` events) for the watchdog's dumps."""
    import torch

    if max_entries <= 0:
        return False
    torch.cuda.memory._record_memory_history(
        enabled="all", context="all", stacks=stacks, max_entries=max_entries
    )
    return True


class MemoryWatchdog:
    """``--memory-watchdog-gib``: dump before the device runs out.

    ``observe`` takes the driver's free bytes (the rank's memory sampler
    polls them) and, when the policy allows, writes one file set to
    ``directory``: ``<stem>.pickle``, the allocator snapshot with its history
    (``torch.cuda.memory._dump_snapshot``), and ``<stem>.json`` with the
    trigger, ``memory_stats()``, the static terms and the last step records.
    It logs one ``MemoryWatchdog: dump`` line a dump and a ``status`` line
    every ``status_interval_s``, and never raises.
    """

    def __init__(
        self,
        *,
        policy: WatchdogPolicy,
        directory: str,
        gpu_id: int,
        rank: int,
        dp_rank: int,
        log: Callable[[str], None],
        interval_s: float = 0.025,
        step_log: StepMemoryLog | None = None,
        static_record: Callable[[], dict | None] | None = None,
        dump_snapshot: Callable[[str], None] | None = None,
        memory_stats: Callable[[int], dict] | None = None,
        clock: Callable[[], float] = time.time,
        status_interval_s: float = 300.0,
    ) -> None:
        self.policy = policy
        self.directory = directory
        self.interval_s = interval_s
        self._gpu_id = gpu_id
        self._rank = rank
        self._dp_rank = dp_rank
        self._log = log
        self._step_log = step_log
        self._static_record = static_record
        self._dump_snapshot = dump_snapshot
        self._memory_stats = memory_stats
        self._clock = clock
        self._status_interval_s = status_interval_s
        self._min_free: int | None = None
        self._status_min_free: int | None = None
        self._polls = 0
        self._status_polls = 0
        self._poll_cpu_s = 0.0
        self._next_status = time.monotonic() + status_interval_s
        self._warned = False
        self.dump_paths: list[tuple[str, str]] = []

    def take_min_free(self) -> int | None:
        """The lowest free bytes polled since the previous call."""
        low = self._min_free
        self._min_free = None
        return low

    def observe(self, free_bytes: int, total_bytes: int) -> None:
        """One poll's free bytes; dumps when the policy says so."""
        try:
            cpu = time.thread_time()
            free_bytes = int(free_bytes)
            if self._min_free is None or free_bytes < self._min_free:
                self._min_free = free_bytes
            if self._status_min_free is None or free_bytes < self._status_min_free:
                self._status_min_free = free_bytes
            self._polls += 1
            self._status_polls += 1
            now = self._clock()
            if self.policy.should_dump(free_bytes, now):
                slot = self.policy.note_dump(free_bytes, now)
                self._dump(free_bytes, int(total_bytes), now, slot)
            self._poll_cpu_s += time.thread_time() - cpu
            if time.monotonic() >= self._next_status:
                self._status()
        except Exception as exc:
            if not self._warned:
                self._warned = True
                self._log(f"{WATCHDOG_RECORD_PREFIX} error {exc!r}")

    def _status(self) -> None:
        self._next_status = time.monotonic() + self._status_interval_s
        self._log(
            format_record(
                WATCHDOG_RECORD_PREFIX + " status",
                {
                    "t": self._clock(),
                    "rank": self._rank,
                    "dp_rank": self._dp_rank,
                    "gpu": self._gpu_id,
                    "polls": self._status_polls,
                    "min_free": self._status_min_free,
                    "dumps": self.policy.dumps,
                    "poll_cpu_us_mean": (
                        int(self._poll_cpu_s / self._polls * 1e6) if self._polls else 0
                    ),
                },
            )
        )
        self._status_polls = 0
        self._status_min_free = None

    def _dump(self, free_bytes: int, total_bytes: int, now: float, slot: int) -> None:
        import torch

        started = time.perf_counter()
        os.makedirs(self.directory, exist_ok=True)
        stem = os.path.join(
            self.directory,
            f"memwatch-rank{self._rank}-dp{self._dp_rank}-gpu{self._gpu_id}"
            f"-pid{os.getpid()}-slot{slot}",
        )
        pickle_path = stem + ".pickle"
        json_path = stem + ".json"
        dump_snapshot = self._dump_snapshot or torch.cuda.memory._dump_snapshot
        memory_stats = self._memory_stats or torch.cuda.memory_stats
        error = None
        try:
            dump_snapshot(pickle_path + ".tmp")
            os.replace(pickle_path + ".tmp", pickle_path)
        except Exception as exc:
            error = repr(exc)
            pickle_path = ""
        snapshot_s = time.perf_counter() - started
        payload = {
            "trigger": {
                "time": now,
                "dump_index": self.policy.dumps,
                "slot": slot,
                "free_bytes": free_bytes,
                "total_bytes": total_bytes,
                "threshold_bytes": self.policy.threshold_bytes,
                "rank": self._rank,
                "dp_rank": self._dp_rank,
                "gpu": self._gpu_id,
                "snapshot_error": error,
                "snapshot_seconds": snapshot_s,
            },
            "memory_stats": memory_stats(self._gpu_id),
            "startup_terms": startup_terms(),
            "static_record": (
                self._static_record() if self._static_record is not None else None
            ),
            "recent_steps": (
                self._step_log.recent_records() if self._step_log is not None else []
            ),
        }
        with open(json_path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, default=str)
        os.replace(json_path + ".tmp", json_path)
        self.dump_paths.append((pickle_path, json_path))
        sizes = [
            os.path.getsize(path) if path and os.path.exists(path) else 0
            for path in (pickle_path, json_path)
        ]
        self._log(
            format_record(
                WATCHDOG_RECORD_PREFIX + " dump",
                {
                    "t": now,
                    "rank": self._rank,
                    "dp_rank": self._dp_rank,
                    "gpu": self._gpu_id,
                    "n": self.policy.dumps,
                    "slot": slot,
                    "free": free_bytes,
                    "total": total_bytes,
                    "threshold": self.policy.threshold_bytes,
                    "snapshot_s": round(snapshot_s, 3),
                    "seconds": round(time.perf_counter() - started, 3),
                    "pickle_bytes": sizes[0],
                    "json_bytes": sizes[1],
                    "files": f"{pickle_path},{json_path}",
                    "error": error,
                },
            )
        )
