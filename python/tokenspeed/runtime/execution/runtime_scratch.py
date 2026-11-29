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

"""Keep device memory free for the scratch the GPU runtime allocates at dispatch.

A kernel with a private segment (register spills, a stack) gets its scratch from
the runtime when it is dispatched, outside the torch allocator. On ROCm the
largest such kernel this engine launches is RCCL's ``ncclDevKernel_Generic_*``
(``.private_segment_fixed_size: 1744``, ``.uses_dynamic_stack: true``), and the
runtime sizes a queue's scratch for every wave slot on the device:
``private bytes x 64 lanes x compute units x 32 wave slots`` (872 MiB on a
256-CU MI355X; it shows as the device-memory drop at the first all-reduce on a
new stream). When the KV pool and the caching allocator leave less free than
that, the launch fails with ``HSA_STATUS_ERROR_OUT_OF_RESOURCES`` /
``hipErrorLaunchOutOfResources``, at capture or at a later replay.

:func:`runtime_scratch_reserve_bytes` prices that scratch for the memory
profile, which leaves it out of the KV budget, and :func:`cap_allocator_below_scratch`
keeps the torch allocator from taking it back: past the cap the allocator
frees its cached blocks and retries instead of filling the device.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

# RCCL's generic device kernels on ROCm 7.x (gfx950 code object metadata).
RCCL_PRIVATE_SEGMENT_BYTES = 1744
WAVE_LANES = 64
# Wave slots per compute unit the runtime sizes a queue's scratch for (gfx9).
SCRATCH_WAVE_SLOTS_PER_CU = 32


class AllocatorCapModule(Protocol):
    """The slice of a torch device module the cap reads and sets."""

    def mem_get_info(self, device: int) -> tuple[int, int]: ...

    def memory_reserved(self, device: int) -> int: ...

    def set_per_process_memory_fraction(self, fraction: float, device: int) -> None: ...


def scratch_bytes(
    private_segment_bytes: int,
    compute_units: int,
    wave_slots_per_cu: int = SCRATCH_WAVE_SLOTS_PER_CU,
    lanes: int = WAVE_LANES,
) -> int:
    """The scratch one queue holds for a kernel of ``private_segment_bytes`` a lane."""
    if private_segment_bytes < 0 or compute_units < 0:
        raise ValueError("private segment and compute units must be non-negative")
    return private_segment_bytes * lanes * compute_units * wave_slots_per_cu


def runtime_scratch_reserve_bytes(
    *,
    is_hip: bool,
    compute_units: int | Callable[[], int],
    private_segment_bytes: int | None = None,
) -> int:
    """Bytes the memory profile leaves free for dispatch-time scratch.

    ``private_segment_bytes`` overrides the RCCL kernel's 1744 B (a runtime
    whose largest scratch kernel differs); 0 turns the reserve off. CUDA
    allocates its local memory per context at launch of a module and is not
    priced here. ``compute_units`` may be a callable, asked only when there is
    a reserve to price.
    """
    if private_segment_bytes is None:
        private_segment_bytes = RCCL_PRIVATE_SEGMENT_BYTES if is_hip else 0
    if private_segment_bytes == 0:
        return 0
    if callable(compute_units):
        compute_units = compute_units()
    return scratch_bytes(private_segment_bytes, compute_units)


def cap_allocator_below_scratch(
    device_module: AllocatorCapModule, device: int, reserve_bytes: int
) -> float | None:
    """Cap the torch allocator so ``reserve_bytes`` of what is free now stays free.

    The cap is what the allocator holds now plus what is free now, less the
    reserve, as a fraction of the device: memory outside the allocator
    (weights mapped by other runtimes, communicator buffers) stays outside it.
    Returns the fraction set, or ``None`` when there is no reserve.
    """
    if reserve_bytes <= 0:
        return None
    free, total = device_module.mem_get_info(device)
    held = device_module.memory_reserved(device)
    if reserve_bytes >= free:
        raise ValueError(
            f"the runtime scratch reserve of {reserve_bytes / (1 << 30):.2f} GiB "
            f"does not fit in the {free / (1 << 30):.2f} GiB free"
        )
    fraction = (held + free - reserve_bytes) / total
    device_module.set_per_process_memory_fraction(fraction, device)
    return fraction
