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

"""--memory-log's step records and --memory-watchdog-gib's watchdog, without a
device: a fake device module stands in for torch.cuda."""

from __future__ import annotations

import json
import os
import pickle
from collections import namedtuple
from types import SimpleNamespace

import pytest

from tokenspeed.runtime.execution import memory_delta
from tokenspeed.runtime.execution.memory_delta import (
    STATIC_RECORD_PREFIX,
    STEP_RECORD_PREFIX,
    MemoryWatchdog,
    StepMemoryLog,
    WatchdogPolicy,
    format_record,
    segment_summary,
    static_memory_record,
    step_makeup,
)

GIB = 1 << 30
Profile = namedtuple("Profile", "name")


def _parse(line: str) -> dict[str, str]:
    prefix, *pairs = line.split(" ")
    assert prefix in (STEP_RECORD_PREFIX, STATIC_RECORD_PREFIX)
    return dict(pair.split("=", 1) for pair in pairs)


class FakeDevice:
    """The slice of torch.cuda the records read, with scripted values."""

    def __init__(self, free=100 * GIB, total=288 * GIB):
        self.free = free
        self.total = total
        self.allocated = 10 * GIB
        self.reserved = 12 * GIB
        self.peak_allocated = 11 * GIB
        self.peak_reserved = 13 * GIB
        self.resets = 0
        self.fail = False

    def memory_stats_as_nested_dict(self, device):
        if self.fail:
            raise RuntimeError("no device")
        return {
            "allocated_bytes": {
                "all": {"current": self.allocated, "peak": self.peak_allocated}
            },
            "reserved_bytes": {
                "all": {"current": self.reserved, "peak": self.peak_reserved}
            },
            "inactive_split_bytes": {"all": {"current": 3}},
            "segment": {"all": {"current": 7}},
            "num_alloc_retries": 2,
            "num_ooms": 1,
        }

    def mem_get_info(self, device):
        return self.free, self.total

    def reset_peak_memory_stats(self, device):
        self.resets += 1
        self.peak_allocated = self.allocated
        self.peak_reserved = self.reserved


def _op(lengths, extends, prefixes=None):
    return SimpleNamespace(
        request_ids=[f"r{i}" for i in range(len(lengths))],
        input_lengths=list(lengths),
        num_extends=lambda: extends,
        extend_prefix_lens=[0] * extends if prefixes is None else list(prefixes),
    )


SEGMENTS = [
    {
        "device": 0,
        "segment_pool_id": (0, 0),
        "total_size": 100,
        "allocated_size": 40,
        "blocks": [
            {"state": "active_allocated", "size": 40},
            {"state": "inactive", "size": 50},
            {"state": "inactive", "size": 10},
        ],
    },
    {
        "device": 0,
        "segment_pool_id": (1, 2),
        "total_size": 64,
        "allocated_size": 32,
        "blocks": [{"state": "inactive", "size": 999}],
    },
    {
        "device": 1,
        "segment_pool_id": (0, 0),
        "total_size": 4096,
        "allocated_size": 0,
        "blocks": [{"state": "inactive", "size": 4096}],
    },
]


@pytest.mark.parametrize(
    "lengths, extends, kind, extend_tokens, decode_rows, decode_tokens",
    [
        ([100, 28], 2, "prefill", 128, 0, 0),
        ([100, 4, 4], 1, "mixed", 100, 2, 8),
        ([4, 4, 4], 0, "decode", 0, 3, 12),
    ],
)
def test_step_makeup(lengths, extends, kind, extend_tokens, decode_rows, decode_tokens):
    makeup = step_makeup(_op(lengths, extends), idle=False)
    assert makeup == {
        "kind": kind,
        "extend_tokens": extend_tokens,
        "extend_context_max": 0,
        "extend_context_sum": 0,
        "decode_rows": decode_rows,
        "decode_tokens": decode_tokens,
        "reqs": len(lengths),
    }


def test_step_makeup_gives_the_extend_rows_context():
    # the second 32k chunk of a long prompt beside a first chunk; decode rows have no prefix in the record
    makeup = step_makeup(_op([32768, 2048, 4, 4], 2, prefixes=[32768, 0]), idle=False)
    assert makeup["extend_context_max"] == 32768
    assert makeup["extend_context_sum"] == 32768
    assert makeup["extend_tokens"] == 34816
    # an op without prefix lengths still records the step
    op = _op([100], 1)
    del op.extend_prefix_lens
    assert step_makeup(op, idle=False)["extend_context_max"] == 0


def test_step_makeup_of_an_idle_forward():
    assert step_makeup(None, idle=True)["kind"] == "idle"
    assert step_makeup(None, idle=True)["reqs"] == 0


def test_segment_summary_splits_the_default_pool_from_graph_pools():
    assert segment_summary(SEGMENTS, 0) == {
        "largest_free": 50,
        "graph_pool_reserved": 64,
        "graph_pool_allocated": 32,
    }


def test_format_record_skips_none_and_keeps_order():
    line = format_record("P:", {"t": 1.5, "a": 1, "b": None, "c": 0.25})
    assert line == "P: t=1.500000 a=1 c=0.25"


def test_step_record_fields_peaks_and_reset():
    device = FakeDevice(free=88 * GIB)
    lines = []
    snapshots = []
    log = StepMemoryLog(
        device_module=device,
        gpu_id=0,
        rank=3,
        dp_rank=3,
        log=lines.append,
        largest_free_interval=2,
        snapshot_segments=lambda: snapshots.append(1) or SEGMENTS,
        clock=lambda: 1000.25,
    )
    log.record(_op([100, 4], 1), idle=False, starting=True)
    device.allocated = 20 * GIB
    log.record(_op([4, 4], 0), idle=False)
    log.record(None, idle=True)
    assert len(lines) == 3
    first, second, third = (_parse(line) for line in lines)
    assert first["t"] == "1000.250000"
    assert (first["rank"], first["dp_rank"], first["gpu"]) == ("3", "3", "0")
    assert first["startup"] == "1"
    assert (first["kind"], first["extend_tokens"], first["decode_rows"]) == (
        "mixed",
        "100",
        "1",
    )
    assert int(first["alloc_peak"]) == 11 * GIB
    assert int(first["reserved_peak"]) == 13 * GIB
    assert int(first["device_used"]) == 200 * GIB
    assert int(first["device_total"]) == 288 * GIB
    assert (first["retries"], first["ooms"], first["segments"]) == ("2", "1", "7")
    assert first["inactive_split"] == "3"
    assert first["largest_free"] == "50" and first["largest_free_step"] == "1"
    assert first["cost_includes_snapshot"] == "1"
    assert "prev_log_us" not in first and "prev_log_us" in second
    # The peak counters were reset after the first record.
    assert int(second["alloc_peak"]) == 10 * GIB
    assert "startup" not in second
    # The largest free block is read every second record, repeated between.
    assert second["largest_free_step"] == "1"
    assert third["largest_free_step"] == "3"
    assert len(snapshots) == 2
    assert third["kind"] == "idle"
    assert device.resets == 3
    assert [r["step"] for r in log.recent_records()] == [1, 2, 3]


def test_step_records_every_nth_step_and_keep_a_ring():
    device = FakeDevice()
    lines = []
    log = StepMemoryLog(
        device_module=device,
        gpu_id=0,
        rank=0,
        dp_rank=0,
        log=lines.append,
        interval=3,
        ring_size=2,
    )
    for _ in range(7):
        log.record(_op([4], 0), idle=False)
    assert [_parse(line)["step"] for line in lines] == ["1", "4", "7"]
    assert [r["step"] for r in log.recent_records()] == [4, 7]
    assert all("largest_free" not in _parse(line) for line in lines)


def test_step_record_never_raises_and_warns_once():
    device = FakeDevice()
    device.fail = True
    lines = []
    log = StepMemoryLog(
        device_module=device, gpu_id=0, rank=0, dp_rank=0, log=lines.append
    )
    log.record(_op([4], 0), idle=False)
    log.record(_op([4], 0), idle=False)
    assert len(lines) == 1 and "disabled after an error" in lines[0]


def test_static_record_terms(monkeypatch):
    memory_delta.note_startup_terms(
        weights=5, draft_weights=2, kv_cache=9, weights_loaded=50, weights_allocated=45
    )
    heap = SimpleNamespace(heap_bytes=lambda: (1000, 100))
    draft_heap = SimpleNamespace(heap_bytes=lambda: (500, 50))
    gluon = SimpleNamespace(
        _workspace_cache={
            (0, Profile("dsv41_flash"), 32768): SimpleNamespace(config=heap),
            (0, Profile("dsv41_flash_dspark"), 32768): SimpleNamespace(
                config=draft_heap
            ),
            (1, Profile("dsv41_flash"), 32768): SimpleNamespace(config=heap),
        }
    )
    monkeypatch.setitem(
        memory_delta.sys.modules, "tokenspeed_kernel.ops.moe.gluon", gluon
    )
    fields = static_memory_record(
        device_module=FakeDevice(free=50 * GIB),
        gpu_id=0,
        rank=0,
        dp_rank=0,
        cache_storage={"geometry": {"arena_bytes": 77, "fixed_workspace_bytes": 66}},
        snapshot_segments=lambda: SEGMENTS,
        clock=lambda: 1.0,
    )
    assert fields["kv_arena"] == 77 and fields["fixed_workspace"] == 66
    assert fields["weights"] == 5 and fields["draft_weights"] == 2
    assert fields["weights_loaded"] == 50 and fields["weights_allocated"] == 45
    assert fields["graph_pool_reserved"] == 64
    assert fields["petit_heap_reserved"] == 1500
    assert fields["petit_heap_physical"] == 150
    assert fields["petit_heap_physical.dsv41_flash_dspark"] == 50
    assert fields["device_used"] == 238 * GIB
    line = format_record(STATIC_RECORD_PREFIX, fields)
    assert _parse(line)["petit_heap_reserved.dsv41_flash"] == "1000"


def test_policy_first_crossing_interval_drop_and_cap():
    policy = WatchdogPolicy(
        threshold_bytes=8 * GIB,
        min_interval_s=100.0,
        drop_bytes=1 * GIB,
        max_dumps=4,
        keep_files=3,
    )
    assert not policy.should_dump(9 * GIB, 0.0)
    assert policy.should_dump(7 * GIB, 0.0)
    assert policy.note_dump(7 * GIB, 0.0) == 0
    # Below the threshold, no new drop, inside the interval: no dump.
    assert not policy.should_dump(7 * GIB, 50.0)
    assert not policy.should_dump(6.5 * GIB, 50.0)
    # A further 1 GiB drop dumps at once.
    assert policy.should_dump(6 * GIB, 50.0)
    assert policy.note_dump(6 * GIB, 50.0) == 1
    # The interval since the last dump.
    assert not policy.should_dump(6 * GIB, 149.0)
    assert policy.should_dump(6 * GIB, 150.0)
    assert policy.note_dump(6 * GIB, 150.0) == 2
    assert policy.should_dump(4 * GIB, 151.0)
    # Slots rotate over keep_files - 1 after the first.
    assert policy.note_dump(4 * GIB, 151.0) == 1
    # The cap.
    assert not policy.should_dump(0, 1e9)


def test_policy_drop_counts_from_the_lowest_dump():
    """An interval dump at a higher free value does not re-arm the drop: the
    drop is measured from the lowest free of any earlier dump."""
    policy = WatchdogPolicy(
        threshold_bytes=8 * GIB, min_interval_s=100.0, drop_bytes=1 * GIB
    )
    policy.note_dump(2 * GIB, 0.0)
    # Free memory recovers; the interval dumps at 7 GiB.
    assert policy.should_dump(7 * GIB, 100.0)
    policy.note_dump(7 * GIB, 100.0)
    # 1 GiB below that interval dump, but not below the lowest dump (2 GiB).
    assert not policy.should_dump(6 * GIB, 101.0)
    assert not policy.should_dump(1.5 * GIB, 101.0)
    assert policy.should_dump(1 * GIB, 101.0)


def _watchdog(tmp_path, lines, *, step_log=None, dump_snapshot=None, **policy):
    clock = SimpleNamespace(now=0.0)

    def snapshot(path):
        with open(path, "wb") as handle:
            pickle.dump({"segments": [], "device_traces": []}, handle)

    watchdog = MemoryWatchdog(
        policy=WatchdogPolicy(threshold_bytes=8 * GIB, **policy),
        directory=str(tmp_path / "dumps"),
        gpu_id=0,
        rank=5,
        dp_rank=5,
        log=lines.append,
        step_log=step_log,
        static_record=lambda: {"kv_arena": 1},
        dump_snapshot=dump_snapshot or snapshot,
        memory_stats=lambda device: {"num_alloc_retries": 0},
        clock=lambda: clock.now,
    )
    return watchdog, clock


def test_watchdog_dumps_once_per_crossing_and_writes_the_file_set(tmp_path):
    lines = []
    device = FakeDevice()
    step_log = StepMemoryLog(
        device_module=device, gpu_id=0, rank=5, dp_rank=5, log=lines.append
    )
    watchdog, clock = _watchdog(
        tmp_path, lines, step_log=step_log, min_interval_s=60.0, keep_files=2
    )
    step_log.watchdog = watchdog
    step_log.record(_op([4], 0), idle=False)
    watchdog.observe(20 * GIB, 288 * GIB)
    assert watchdog.dump_paths == []
    for second in range(30):
        clock.now = float(second)
        watchdog.observe(7 * GIB, 288 * GIB)
    assert len(watchdog.dump_paths) == 1
    pickle_path, json_path = watchdog.dump_paths[0]
    assert os.path.basename(pickle_path).startswith("memwatch-rank5-dp5-gpu0-pid")
    assert pickle_path.endswith("-slot0.pickle") and os.path.getsize(pickle_path)
    payload = json.load(open(json_path))
    assert payload["trigger"]["free_bytes"] == 7 * GIB
    assert payload["trigger"]["threshold_bytes"] == 8 * GIB
    assert payload["memory_stats"] == {"num_alloc_retries": 0}
    assert payload["static_record"] == {"kv_arena": 1}
    assert [r["step"] for r in payload["recent_steps"]] == [1]
    dumps = [line for line in lines if line.startswith("MemoryWatchdog: dump")]
    assert len(dumps) == 1 and f"free={7 * GIB}" in dumps[0]
    assert f"files={pickle_path},{json_path}" in dumps[0]
    # The lowest polled free reaches the next step record, then resets.
    step_log.record(_op([4], 0), idle=False)
    assert _parse(lines[-1])["wd_min_free"] == str(7 * GIB)
    # After the interval: a second dump, in the rotating slot.
    clock.now = 61.0
    watchdog.observe(7 * GIB, 288 * GIB)
    assert len(watchdog.dump_paths) == 2
    assert watchdog.dump_paths[1][0].endswith("-slot1.pickle")
    assert not any(name.endswith(".tmp") for name in os.listdir(tmp_path / "dumps"))


def test_watchdog_never_raises(tmp_path):
    lines = []

    def broken(path):
        raise RuntimeError("snapshot failed")

    watchdog, _ = _watchdog(tmp_path, lines, dump_snapshot=broken)
    watchdog.observe(1 * GIB, 288 * GIB)
    pickle_path, json_path = watchdog.dump_paths[0]
    assert pickle_path == ""
    assert "snapshot failed" in json.load(open(json_path))["trigger"]["snapshot_error"]
    # An unwritable directory: one warning, no exception.
    blocker = tmp_path / "file"
    blocker.write_text("")
    watchdog.directory = str(blocker / "sub")
    watchdog.policy.min_interval_s = 0.0
    watchdog.observe(1 * GIB, 288 * GIB)
    watchdog.observe(1 * GIB, 288 * GIB)
    assert sum("MemoryWatchdog: error" in line for line in lines) == 1


def test_server_args_default_off():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    assert ServerArgs.memory_log is False
    assert ServerArgs.memory_watchdog_gib is None


def test_cli_flags_parse():
    import argparse

    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model",
            "x",
            "--memory-log",
            "--memory-log-largest-free-interval",
            "10",
            "--memory-watchdog-gib",
            "8",
            "--memory-watchdog-dir",
            "/d",
        ]
    )
    assert args.memory_log is True
    assert args.memory_log_largest_free_interval == 10
    assert args.memory_watchdog_gib == 8.0
    assert args.memory_watchdog_dir == "/d"
    defaults = parser.parse_args(["--model", "x"])
    assert defaults.memory_log is False and defaults.memory_watchdog_gib is None
