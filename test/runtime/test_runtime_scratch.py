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

"""The runtime scratch reserve: its size, and the allocator cap that keeps it free."""

from __future__ import annotations

import pytest

from tokenspeed.runtime.execution.runtime_scratch import (
    RCCL_PRIVATE_SEGMENT_BYTES,
    cap_allocator_below_scratch,
    runtime_scratch_reserve_bytes,
    scratch_bytes,
)

MiB = 1 << 20
GiB = 1 << 30


def test_rccl_scratch_at_256_cus_is_the_queue_scratch():
    # 256 CUs (MI355X): the device-memory drop at the first all-reduce on a new
    # stream is this queue scratch plus the 4 MiB every new stream takes.
    assert scratch_bytes(RCCL_PRIVATE_SEGMENT_BYTES, 256) == 914_358_272
    assert scratch_bytes(RCCL_PRIVATE_SEGMENT_BYTES, 256) + 4 * MiB == 876 * MiB


@pytest.mark.parametrize(
    ("is_hip", "override", "expected"),
    [
        (True, None, 1744 * 64 * 256 * 32),
        (False, None, 0),
        (True, 0, 0),
        (False, 1024, 1024 * 64 * 256 * 32),
    ],
)
def test_reserve_follows_platform_and_override(is_hip, override, expected):
    assert (
        runtime_scratch_reserve_bytes(
            is_hip=is_hip, compute_units=256, private_segment_bytes=override
        )
        == expected
    )


def test_compute_units_are_asked_only_for_a_reserve():
    def no_device() -> int:
        raise AssertionError("no reserve needs the device")

    assert runtime_scratch_reserve_bytes(
        is_hip=True, compute_units=no_device, private_segment_bytes=0
    ) == 0
    assert runtime_scratch_reserve_bytes(is_hip=False, compute_units=no_device) == 0
    assert runtime_scratch_reserve_bytes(is_hip=True, compute_units=lambda: 2) == (
        1744 * 64 * 2 * 32
    )


def test_negative_sizes_are_refused():
    with pytest.raises(ValueError):
        scratch_bytes(-1, 256)


class FakeDevice:
    def __init__(self, free: int, total: int, reserved: int) -> None:
        self.free, self.total, self.reserved = free, total, reserved
        self.fraction: tuple[float, int] | None = None

    def mem_get_info(self, device: int) -> tuple[int, int]:
        return self.free, self.total

    def memory_reserved(self, device: int) -> int:
        return self.reserved

    def set_per_process_memory_fraction(self, fraction: float, device: int) -> None:
        self.fraction = (fraction, device)


def test_cap_leaves_the_reserve_out_of_what_is_free():
    dev = FakeDevice(free=200 * GiB, total=288 * GiB, reserved=60 * GiB)
    fraction = cap_allocator_below_scratch(dev, 3, 1 * GiB)
    assert dev.fraction == (fraction, 3)
    # The allocator may hold what it holds now plus what is free, less the reserve.
    assert fraction * dev.total == pytest.approx(60 * GiB + 200 * GiB - 1 * GiB)


def test_no_reserve_sets_no_cap():
    dev = FakeDevice(free=200 * GiB, total=288 * GiB, reserved=0)
    assert cap_allocator_below_scratch(dev, 0, 0) is None
    assert dev.fraction is None


def test_reserve_larger_than_free_is_refused():
    dev = FakeDevice(free=512 * MiB, total=288 * GiB, reserved=0)
    with pytest.raises(ValueError, match="does not fit"):
        cap_allocator_below_scratch(dev, 0, 1 * GiB)
    assert dev.fraction is None
