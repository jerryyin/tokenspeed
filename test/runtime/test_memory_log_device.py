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

"""--memory-log and --memory-watchdog-gib on one GPU: the records read the real
allocator and driver, and the watchdog, polled by the rank's memory sampler
thread, really dumps when its threshold is above the free memory.

``python3 test_memory_log_device.py --bench [--json PATH]`` measures their
costs on the device instead: a step record (with and without the
largest-free snapshot), one watchdog poll, an allocation loop with memory
history off and on, and a dump.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import statistics
import sys
import time

import pytest
import torch

from tokenspeed.runtime.execution.memory_delta import (
    MemoryWatchdog,
    StepMemoryLog,
    WatchdogPolicy,
    start_memory_history,
    static_memory_record,
)

GIB = 1 << 30
MIB = 1 << 20

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU (tests-job.sh, 1 GPU)"
)


class _Op:
    def __init__(self, lengths, extends):
        self.request_ids = [str(i) for i in range(len(lengths))]
        self.input_lengths = list(lengths)
        self._extends = extends

    def num_extends(self):
        return self._extends


@pytest.fixture
def history():
    start_memory_history(10000, stacks="python")
    yield
    torch.cuda.memory._record_memory_history(enabled=None)


def test_step_records_read_the_allocator_and_driver():
    torch.cuda.synchronize()
    lines = []
    log = StepMemoryLog(
        device_module=torch.cuda,
        gpu_id=torch.cuda.current_device(),
        rank=0,
        dp_rank=0,
        log=lines.append,
        largest_free_interval=1,
    )
    log.record(_Op([4], 0), idle=False)
    block = torch.empty(256 * MIB, dtype=torch.uint8, device="cuda")
    held = torch.empty(4 * MIB, dtype=torch.uint8, device="cuda")
    del block
    log.record(_Op([128, 4], 1), idle=False)
    log.record(_Op([4], 0), idle=False)
    fields = [dict(p.split("=", 1) for p in line.split(" ")[1:]) for line in lines]
    second, third = fields[1], fields[2]
    # The freed 256 MiB block was the second step's peak, not the third's.
    assert int(second["alloc_peak"]) - int(second["alloc"]) >= 256 * MIB
    assert int(third["alloc_peak"]) - int(third["alloc"]) < 256 * MIB
    assert int(second["reserved"]) >= int(second["alloc"]) + 256 * MIB
    assert int(second["largest_free"]) >= 256 * MIB
    free, total = torch.cuda.mem_get_info()
    assert int(second["device_total"]) == total
    assert int(second["device_used"]) >= int(second["reserved"])
    assert second["kind"] == "mixed" and second["extend_tokens"] == "128"
    del held


def test_static_record_counts_a_graph_pool():
    stream = torch.cuda.Stream()
    x = torch.zeros(1 << 20, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        y = x * 2
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            y = x * 2 + 1
    graph.replay()
    fields = static_memory_record(
        device_module=torch.cuda,
        gpu_id=torch.cuda.current_device(),
        rank=0,
        dp_rank=0,
        cache_storage=None,
    )
    assert fields["graph_pool_reserved"] >= y.numel() * y.element_size()
    assert fields["device_used"] >= fields["reserved"]
    del graph, y


def test_watchdog_dumps_from_the_sampler_thread_and_rate_limits(tmp_path, history):
    from tokenspeed.runtime.engine.rust_host import MemoryMetricSampler

    gpu = torch.cuda.current_device()
    keep = [torch.empty(8 * MIB, dtype=torch.uint8, device="cuda") for _ in range(4)]
    lines = []
    step_log = StepMemoryLog(
        device_module=torch.cuda, gpu_id=gpu, rank=0, dp_rank=0, log=lines.append
    )
    step_log.record(_Op([64], 1), idle=False)
    free, total = torch.cuda.mem_get_info()
    watchdog = MemoryWatchdog(
        # Above the free memory: the first poll crosses it.
        policy=WatchdogPolicy(
            threshold_bytes=total + GIB, min_interval_s=1.0, max_dumps=2, keep_files=2
        ),
        directory=str(tmp_path),
        gpu_id=gpu,
        rank=0,
        dp_rank=0,
        log=lines.append,
        interval_s=0.02,
        step_log=step_log,
    )
    step_log.watchdog = watchdog
    sampler = MemoryMetricSampler(
        sink=None,
        model_name="m",
        app_key="k",
        dp_rank=0,
        gpu_id=gpu,
        device="cuda",
        watchdog=watchdog,
    )
    sampler.start()
    try:
        deadline = time.monotonic() + 30
        while not watchdog.dump_paths and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.5)
        # Inside the minimum interval: still one dump after many polls.
        assert len(watchdog.dump_paths) == 1
        deadline = time.monotonic() + 30
        while len(watchdog.dump_paths) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(1.5)
        # The cap.
        assert len(watchdog.dump_paths) == 2
    finally:
        sampler.stop()
    first, second = watchdog.dump_paths
    assert first[0].endswith("-slot0.pickle") and second[0].endswith("-slot1.pickle")
    with open(first[0], "rb") as handle:
        snapshot = pickle.load(handle)
    sizes = {
        block["size"]
        for segment in snapshot["segments"]
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    }
    assert 8 * MIB in sizes
    # Live allocations carry their Python stacks.
    frames = [
        frame["filename"]
        for segment in snapshot["segments"]
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
        for frame in block.get("frames", ())
    ]
    assert any(name.endswith("test_memory_log_device.py") for name in frames)
    payload = json.load(open(first[1]))
    assert payload["trigger"]["free_bytes"] < payload["trigger"]["threshold_bytes"]
    assert payload["memory_stats"]["allocated_bytes.all.current"] >= 32 * MIB
    assert len(payload["recent_steps"]) == 1
    dumps = [line for line in lines if line.startswith("MemoryWatchdog: dump")]
    assert len(dumps) == 2
    del keep


# --- the cost bench -------------------------------------------------------


def _alloc_loop(iterations: int, sizes: list[int]) -> float:
    """Microseconds per allocation of an eager-step-like loop."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        live = [torch.empty(size, dtype=torch.uint8, device="cuda") for size in sizes]
        del live
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / (iterations * len(sizes)) * 1e6


def _median_us(fn, n: int) -> float:
    samples = []
    for _ in range(n):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1e6)
    return statistics.median(samples)


def bench(out_json: str | None) -> dict:
    gpu = torch.cuda.current_device()
    # A step-like allocator state: many cached segments of mixed sizes.
    sizes = [((i * 7919) % 97 + 1) * 64 * 1024 for i in range(300)]
    hold = [torch.empty(size, dtype=torch.uint8, device="cuda") for size in sizes * 8]
    del hold[::2]
    result: dict = {"device": torch.cuda.get_device_name(gpu), "gpu": gpu}
    result["segments"] = torch.cuda.memory_stats()["segment.all.current"]
    lines = []
    log = StepMemoryLog(
        device_module=torch.cuda, gpu_id=gpu, rank=0, dp_rank=0, log=lines.append
    )
    op = _Op([4] * 128 + [8192], 1)

    def record():
        log.record(op, idle=False)

    result["record_us_median"] = _median_us(record, 2000)
    result["record_cost_us_median_self_timed"] = statistics.median(
        r["cost_us"] for r in log.recent_records()
    )
    snap = StepMemoryLog(
        device_module=torch.cuda,
        gpu_id=gpu,
        rank=0,
        dp_rank=0,
        log=lines.append,
        largest_free_interval=1,
    )
    result["record_with_snapshot_us_median"] = _median_us(
        lambda: snap.record(op, idle=False), 200
    )
    result["mem_get_info_us_median"] = _median_us(
        lambda: torch.cuda.mem_get_info(gpu), 2000
    )
    watchdog = MemoryWatchdog(
        policy=WatchdogPolicy(threshold_bytes=0),
        directory="/nonexistent",
        gpu_id=gpu,
        rank=0,
        dp_rank=0,
        log=lines.append,
    )
    result["watchdog_poll_us_median"] = _median_us(
        lambda: watchdog.observe(*torch.cuda.mem_get_info(gpu)), 2000
    )
    loop_sizes = [((i * 104729) % 251 + 1) * 4096 for i in range(400)]
    _alloc_loop(20, loop_sizes)
    result["alloc_us_history_off"] = statistics.median(
        _alloc_loop(50, loop_sizes) for _ in range(5)
    )
    for stacks in ("python", "all"):
        start_memory_history(100000, stacks=stacks)
        _alloc_loop(20, loop_sizes)
        result[f"alloc_us_history_{stacks}"] = statistics.median(
            _alloc_loop(50, loop_sizes) for _ in range(5)
        )
        result[f"record_with_snapshot_us_median_history_{stacks}"] = _median_us(
            lambda: snap.record(op, idle=False), 20
        )
        path = os.path.join(
            os.environ.get("TMPDIR", "/tmp"), f"bench-{os.getpid()}.pickle"
        )
        started = time.perf_counter()
        torch.cuda.memory._dump_snapshot(path)
        result[f"dump_seconds_history_{stacks}"] = time.perf_counter() - started
        result[f"dump_bytes_history_{stacks}"] = os.path.getsize(path)
        os.remove(path)
        torch.cuda.memory._record_memory_history(enabled=None)
    result["alloc_us_history_off_after"] = statistics.median(
        _alloc_loop(50, loop_sizes) for _ in range(5)
    )
    print(json.dumps(result, indent=1))
    if out_json:
        with open(out_json, "w") as handle:
            json.dump(result, handle, indent=1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()
    if not args.bench:
        sys.exit(pytest.main([__file__, "-q"]))
    bench(args.json)
