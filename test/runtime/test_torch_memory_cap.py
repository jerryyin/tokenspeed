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

"""--torch-memory-reserve-gib without a device: a fake device module stands in
for torch.cuda (test_torch_memory_cap_device.py runs the cap on one GPU)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tokenspeed.runtime.engine.rust_host import HostBootstrap, HostDataPlane
from tokenspeed.runtime.execution import torch_memory_cap
from tokenspeed.runtime.execution.torch_memory_cap import (
    LOG_PREFIX,
    TorchMemoryCap,
    apply_torch_memory_cap,
    reserve_bytes_from_gib,
    torch_memory_limit,
)
from tokenspeed.runtime.utils.server_args import ServerArgs, prepare_server_args

GIB = 1 << 30


class FakeDevice:
    """The slice of torch.cuda the cap reads and sets, with scripted values."""

    def __init__(self, free=30 * GIB, total=288 * GIB, reserved=250 * GIB):
        self.free = free
        self.total = total
        self.reserved = reserved
        self.allocated = reserved - 5 * GIB
        self.fractions: list[tuple[float, int]] = []

    def mem_get_info(self, device):
        return self.free, self.total

    def memory_reserved(self, device):
        return self.reserved

    def memory_allocated(self, device):
        return self.allocated

    def set_per_process_memory_fraction(self, fraction, device):
        assert isinstance(fraction, float)
        assert 0.0 <= fraction <= 1.0
        self.fractions.append((fraction, device))


def _fields(line: str) -> dict[str, str]:
    head = line.split(" (", 1)[0]
    prefix, *pairs = head.split(" ")
    assert prefix == LOG_PREFIX
    return dict(pair.split("=", 1) for pair in pairs)


def test_the_limit_is_reserved_plus_free_beyond_the_reserve():
    assert torch_memory_limit(250 * GIB, 30 * GIB, 2 * GIB) == 278 * GIB
    # Less free than the reserve: the allocator keeps what it holds.
    assert torch_memory_limit(250 * GIB, GIB, 2 * GIB) == 250 * GIB
    with pytest.raises(ValueError):
        torch_memory_limit(-1, 0, 0)


def test_the_reserve_must_be_positive():
    assert reserve_bytes_from_gib(1) == GIB
    assert reserve_bytes_from_gib(0.5) == GIB // 2
    for bad in (0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="must be positive"):
            reserve_bytes_from_gib(bad)


def test_apply_sets_the_fraction_and_logs_one_line():
    device = FakeDevice()
    lines: list[str] = []
    cap = apply_torch_memory_cap(
        2.0,
        device_module=device,
        device=3,
        label="rank=5 dp_rank=5 gpu=3",
        log=lines.append,
    )
    assert isinstance(cap, TorchMemoryCap)
    limit = 250 * GIB + 28 * GIB
    assert device.fractions == [(limit / (288 * GIB), 3)]
    assert cap.state.limit == limit
    assert len(lines) == 1
    fields = _fields(lines[0])
    assert fields == {
        "rank": "5",
        "dp_rank": "5",
        "gpu": "3",
        "reason": "serving",
        "limit": str(limit),
        "reserve": str(2 * GIB),
        "free": str(30 * GIB),
        "reserved": str(250 * GIB),
        "allocated": str(245 * GIB),
        "total": str(288 * GIB),
        "fraction": f"{limit / (288 * GIB):.9f}",
    }
    assert "keeping 2.00 GiB free outside it" in lines[0]


def test_less_free_than_the_reserve_freezes_the_allocator():
    device = FakeDevice(free=GIB // 2)
    lines: list[str] = []
    cap = apply_torch_memory_cap(1.0, device_module=device, device=0, log=lines.append)
    assert cap.state.limit == 250 * GIB
    assert cap.state.frozen
    assert _fields(lines[0])["frozen"] == "1"
    assert "may not grow" in lines[0]


def test_off_is_none_and_touches_nothing():
    device = FakeDevice()
    assert (
        apply_torch_memory_cap(None, device_module=device, device=0, log=print) is None
    )
    assert device.fractions == []


def test_a_device_module_without_the_api_is_refused():
    with pytest.raises(ValueError, match="set_per_process_memory_fraction"):
        apply_torch_memory_cap(
            1.0,
            device_module=SimpleNamespace(
                mem_get_info=lambda d: (1, 2),
                memory_reserved=lambda d: 0,
                memory_allocated=lambda d: 0,
            ),
            device=0,
        )


def test_lifted_removes_the_cap_and_derives_it_again_after():
    device = FakeDevice()
    lines: list[str] = []
    cap = apply_torch_memory_cap(1.0, device_module=device, device=0, log=lines.append)
    with cap.lifted("update-weights"):
        assert device.fractions[-1] == (1.0, 0)
        assert not cap.active
        # The operation grew the allocator by 10 GiB out of free memory.
        device.reserved += 10 * GIB
        device.free -= 10 * GIB
    assert cap.active
    assert cap.state.reason == "after-update-weights"
    assert cap.state.limit == 260 * GIB + 19 * GIB
    assert lines[1] == f"{LOG_PREFIX} lifted"
    assert [_fields(lines[i])["reason"] for i in (0, 2)] == [
        "serving",
        "after-update-weights",
    ]


def test_lifted_reapplies_after_a_failure_and_is_inert_when_off():
    device = FakeDevice()
    cap = apply_torch_memory_cap(
        1.0, device_module=device, device=0, log=lambda s: None
    )
    with pytest.raises(RuntimeError):
        with cap.lifted("reload-forward"):
            raise RuntimeError("boom")
    assert cap.active and cap.state.reason == "after-reload-forward"
    cap.lift()
    count = len(device.fractions)
    with cap.lifted("resume-memory"):
        pass
    assert len(device.fractions) == count and not cap.active


def test_an_allocation_failure_at_the_cap_is_named_in_the_log():
    device = FakeDevice()
    lines: list[str] = []
    observers = []
    cap = apply_torch_memory_cap(
        1.0,
        device_module=device,
        device=0,
        label="rank=0 dp_rank=0 gpu=0",
        attach_observer=observers.append,
        log=lines.append,
    )
    assert observers == [cap.on_out_of_memory]
    # torch calls it with (device, requested, the limit, device free).
    observers[0](0, 4 * GIB, cap.state.limit, 1 * GIB)
    assert "out-of-memory at the cap" in lines[-1]
    assert "requested=4294967296" in lines[-1]
    assert "comes from this cap" in lines[-1]
    # An odd signature or a lifted cap: no exception into the allocator.
    observers[0]()
    cap.lift()
    count = len(lines)
    observers[0](0, 1, 2, 3)
    assert len(lines) == count


def test_an_observer_that_cannot_attach_leaves_the_cap():
    device = FakeDevice()
    lines: list[str] = []

    def refuse(observer):
        raise RuntimeError("no hook")

    cap = apply_torch_memory_cap(
        1.0, device_module=device, device=0, attach_observer=refuse, log=lines.append
    )
    assert cap.active
    assert "cannot attach the out-of-memory observer" in lines[0]


def test_the_hook_is_looked_up_on_torch_c():
    fake = SimpleNamespace(_C=SimpleNamespace(_cuda_attach_out_of_memory_observer=len))
    assert torch_memory_cap.torch_out_of_memory_observer_attacher(fake) is len
    assert (
        torch_memory_cap.torch_out_of_memory_observer_attacher(
            SimpleNamespace(_C=SimpleNamespace())
        )
        is None
    )


def test_server_args_default_off_and_parse():
    assert ServerArgs.torch_memory_reserve_gib is None
    assert ServerArgs(model="x").torch_memory_reserve_gib is None
    assert prepare_server_args(["--model", "x"]).torch_memory_reserve_gib is None
    args = prepare_server_args(["--model", "x", "--torch-memory-reserve-gib", "1.5"])
    assert args.torch_memory_reserve_gib == 1.5
    for bad in ("0", "-1"):
        with pytest.raises(ValueError, match="must be positive"):
            prepare_server_args(["--model", "x", "--torch-memory-reserve-gib", bad])


def _host(reserve_gib, device, monkeypatch):
    host = HostBootstrap.__new__(HostBootstrap)
    host._server_args = SimpleNamespace(
        torch_memory_reserve_gib=reserve_gib,
        device="cuda",
        mapping=SimpleNamespace(rank=1, attn=SimpleNamespace(dp_rank=1)),
    )
    host._gpu_id = 1
    host._torch_memory_cap = None
    host.data_plane = HostDataPlane.__new__(HostDataPlane)
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.torch.get_device_module",
        lambda kind: device,
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.torch_out_of_memory_observer_attacher",
        lambda torch_module: None,
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.zmq_wire.decode_request_frames",
        lambda frames: [frames[1]],
    )
    return host


def test_the_host_applies_nothing_when_off(monkeypatch):
    device = FakeDevice()
    host = _host(None, device, monkeypatch)
    host._apply_torch_memory_cap()
    assert host._torch_memory_cap is None and device.fractions == []
    plane = host.data_plane
    assert plane.torch_memory_cap is None
    calls = []
    plane._device = SimpleNamespace(
        update_weights=lambda request: calls.append(request) or (True, "ok")
    )
    assert plane.update_weights(b"payload") == (True, "ok")
    assert calls == [b"payload"] and device.fractions == []


def test_the_host_caps_once_and_lifts_around_maintenance(monkeypatch):
    device = FakeDevice()
    host = _host(2.0, device, monkeypatch)
    host._apply_torch_memory_cap()
    cap = host._torch_memory_cap
    assert cap is not None and cap.device == 1
    assert cap.label == "rank=1 dp_rank=1 gpu=1"
    assert host.data_plane.torch_memory_cap is cap
    host._apply_torch_memory_cap()  # a second call keeps the first cap
    assert host._torch_memory_cap is cap and len(device.fractions) == 1
    seen = []

    def operation(*args, **kwargs):
        seen.append(device.fractions[-1])
        return True, "ok"

    plane = host.data_plane
    plane._device = SimpleNamespace(update_weights=operation, reload_forward=operation)
    plane._transition_memory = operation
    assert plane.update_weights(b"payload") == (True, "ok")
    assert cap.active and cap.state.reason == "after-update-weights"
    assert plane.reload_forward(b"payload") == (True, "ok")
    assert cap.state.reason == "after-reload-forward"
    plane.resume_memory(["kv_cache"])
    assert cap.state.reason == "after-resume-memory"
    assert seen == [(1.0, 1)] * 3
