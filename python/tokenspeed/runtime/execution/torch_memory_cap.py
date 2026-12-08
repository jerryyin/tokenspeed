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

"""Cap PyTorch's caching allocator so a reserve of device memory stays free.

PyTorch's caching allocator keeps every segment it ever took from the driver
and takes a new one whenever no cached block fits a request, so under varying
shapes its reservation grows past its live allocations (fragmentation) until
the device has nothing left. Memory the GPU runtime takes outside the
allocator then fails: on ROCm the scratch a kernel's private segment needs is
mapped when the kernel is dispatched (RCCL's generic kernels and Gluon's
MXFP8 GEMM among them), and a dispatch that finds 0 bytes free aborts the
process with ``HSA_STATUS_ERROR_OUT_OF_RESOURCES``.

``--torch-memory-reserve-gib G`` caps the allocator once serving's static
memory is in place (the KV pool, workspaces and CUDA-graph pools), on each
rank::

    limit = reserved now + max(free now - G GiB, 0)

so that at least G GiB the driver reports free now stay free for memory
outside PyTorch. The cap is set with ``set_per_process_memory_fraction``
(limit / total), which the native allocator (CUDA and HIP alike) enforces on
its reserved bytes, the segments it holds from the driver in every pool
(CUDA-graph private pools included), not on its allocated bytes: before a
new segment would take the reservation past the limit, the allocator frees
its cached unused segments (synchronizing the device; counted in
``num_alloc_retries``) and retries, and only if the request still does not
fit raises ``torch.OutOfMemoryError``, a Python exception whose message
carries "<limit> allowed", instead of the runtime aborting the process.

Nothing in steady serving should need the allocator to grow after startup
beyond the step transients the warm-up already exercised; what can grow
(the weights an update replaces, graphs a forward reload recaptures, regions
a memory resume maps back) runs with the cap lifted and re-derived after it
(:meth:`TorchMemoryCap.lifted`). Memory outside the allocator that grows
after startup (kernel scratch, RCCL buffers, code objects loaded on first
use, a Gluon Petit heap's physical pages) comes out of the reserve, which is
what it is for.

The feature follows vLLM's cap on its allocator after sizing an extensible
KV cache (``vllm/v1/worker/extensible_kv_cache.py``, ``set_torch_memory_limit``
and ``KV_CACHE_NON_TORCH_RESERVE_BYTES``, 1 GiB on ROCm; Apache-2.0), which
derives the limit the same way from the memory left free after its sizing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)

GIB = 1 << 30
LOG_PREFIX = "TorchMemoryCap:"


class CapDeviceModule(Protocol):
    """The slice of a torch device module the cap reads and sets."""

    def mem_get_info(self, device: int) -> tuple[int, int]: ...

    def memory_reserved(self, device: int) -> int: ...

    def memory_allocated(self, device: int) -> int: ...

    def set_per_process_memory_fraction(self, fraction: float, device: int) -> None: ...


def torch_memory_limit(reserved: int, free: int, reserve: int) -> int:
    """The bytes the allocator may hold so that ``reserve`` of ``free`` stays
    free: what it holds now plus what is free beyond the reserve. When less
    than the reserve is free the allocator keeps what it holds and does not
    grow (the limit never takes back what it already holds)."""
    if reserved < 0 or free < 0 or reserve < 0:
        raise ValueError("reserved, free and reserve must be non-negative")
    return reserved + max(free - reserve, 0)


def reserve_bytes_from_gib(gib: float) -> int:
    """``--torch-memory-reserve-gib`` in bytes; it must be positive."""
    if not gib > 0:
        raise ValueError(f"--torch-memory-reserve-gib must be positive, got {gib}")
    return int(gib * GIB)


@dataclass(frozen=True)
class CapState:
    """One application of the cap: the limit and what it was derived from."""

    limit: int
    reserve: int
    free: int
    reserved: int
    allocated: int
    total: int
    fraction: float
    reason: str

    @property
    def frozen(self) -> bool:
        """Less than the reserve was free: the allocator may not grow."""
        return self.free < self.reserve


class TorchMemoryCap:
    """Cap one device's caching allocator below a reserve, lift and re-derive
    it around operations that may grow it legitimately, and say so in the log
    when an allocation fails at the cap."""

    def __init__(
        self,
        device_module: CapDeviceModule,
        device: int,
        reserve_bytes: int,
        *,
        label: str = "",
        log: Callable[[str], None] | None = None,
    ) -> None:
        if reserve_bytes <= 0:
            raise ValueError("the reserve must be positive")
        self.device_module = device_module
        self.device = device
        self.reserve_bytes = reserve_bytes
        self.label = label
        self._log = log if log is not None else logger.info
        self.state: CapState | None = None
        self._observer_attached = False

    @property
    def active(self) -> bool:
        return self.state is not None

    def apply(self, reason: str = "serving") -> CapState:
        """Derive the limit from free and reserved memory now and set it."""
        module = self.device_module
        free, total = module.mem_get_info(self.device)
        reserved = int(module.memory_reserved(self.device))
        allocated = int(module.memory_allocated(self.device))
        limit = torch_memory_limit(reserved, int(free), self.reserve_bytes)
        fraction = min(limit / total, 1.0) if total > 0 else 1.0
        module.set_per_process_memory_fraction(fraction, self.device)
        state = CapState(
            limit=limit,
            reserve=self.reserve_bytes,
            free=int(free),
            reserved=reserved,
            allocated=allocated,
            total=int(total),
            fraction=fraction,
            reason=reason,
        )
        self.state = state
        self._log(self.format_line(state))
        return state

    def format_line(self, state: CapState) -> str:
        """The one log line per application, in bytes, with a GiB summary."""
        fields = [
            LOG_PREFIX,
            *([self.label] if self.label else []),
            f"reason={state.reason}",
            f"limit={state.limit}",
            f"reserve={state.reserve}",
            f"free={state.free}",
            f"reserved={state.reserved}",
            f"allocated={state.allocated}",
            f"total={state.total}",
            f"fraction={state.fraction:.9f}",
        ]
        if state.frozen:
            fields.append("frozen=1")
        line = " ".join(fields)
        summary = (
            f"(PyTorch may reserve up to {state.limit / GIB:.2f} GiB = "
            f"{state.reserved / GIB:.2f} reserved + "
            f"{max(state.free - state.reserve, 0) / GIB:.2f} of the "
            f"{state.free / GIB:.2f} GiB free, keeping "
            f"{min(state.reserve, state.free) / GIB:.2f} GiB free outside it"
        )
        if state.frozen:
            summary += (
                f"; less than the {state.reserve / GIB:.2f} GiB reserve is "
                "free, so it may not grow"
            )
        return f"{line} {summary})"

    def lift(self) -> None:
        """Let the allocator take the whole device again."""
        self.device_module.set_per_process_memory_fraction(1.0, self.device)
        self.state = None
        self._log(f"{LOG_PREFIX} {self.label + ' ' if self.label else ''}lifted")

    @contextmanager
    def lifted(self, reason: str) -> Iterator[None]:
        """Run an operation that may grow the allocator legitimately (a weight
        update, a graph recapture, a memory resume) without the cap, then
        derive it again from the memory the operation left."""
        was_active = self.active
        if was_active:
            self.lift()
        try:
            yield
        finally:
            if was_active:
                self.apply(reason=f"after-{reason}")

    def attach_out_of_memory_observer(self, attach: Callable[[Any], None]) -> None:
        """Register :meth:`on_out_of_memory` with the allocator, once."""
        if self._observer_attached:
            return
        attach(self.on_out_of_memory)
        self._observer_attached = True

    def on_out_of_memory(self, *args: Any) -> None:
        """The allocator's out-of-memory observer: called after it freed its
        cache and retried, right before it raises. Logs, never raises."""
        try:
            state = self.state
            if state is None:
                return
            # (device, requested bytes, the limit or the device total, free)
            device, requested, limit, device_free = (list(args) + [None] * 4)[:4]
            self._log(
                f"{LOG_PREFIX} {self.label + ' ' if self.label else ''}"
                f"out-of-memory at the cap device={device} requested={requested} "
                f"limit={state.limit} allocator_limit={limit} "
                f"reserve={state.reserve} device_free={device_free}: PyTorch's "
                "caching allocator freed its cached blocks and retried, and "
                "the request still does not fit below the limit "
                "--torch-memory-reserve-gib set, which keeps "
                f"{state.reserve / GIB:.2f} GiB free for memory outside "
                "PyTorch; the OutOfMemoryError that follows comes from this "
                "cap"
            )
        except Exception:  # an observer must never raise into the allocator
            pass


def torch_out_of_memory_observer_attacher(
    torch_module: Any,
) -> Callable[[Any], None] | None:
    """The allocator's out-of-memory observer hook, when this PyTorch has one
    (a private API: ``torch._C._cuda_attach_out_of_memory_observer``, which
    HIP builds expose under the same name)."""
    return getattr(torch_module._C, "_cuda_attach_out_of_memory_observer", None)


def apply_torch_memory_cap(
    reserve_gib: float | None,
    *,
    device_module: CapDeviceModule,
    device: int,
    label: str = "",
    attach_observer: Callable[[Any], None] | None = None,
    log: Callable[[str], None] | None = None,
) -> TorchMemoryCap | None:
    """Apply ``--torch-memory-reserve-gib`` on one device; None when it is off."""
    if reserve_gib is None:
        return None
    for name in (
        "mem_get_info",
        "memory_reserved",
        "memory_allocated",
        "set_per_process_memory_fraction",
    ):
        if not callable(getattr(device_module, name, None)):
            raise ValueError(
                "--torch-memory-reserve-gib needs a device module with "
                f"{name}(), which {device_module!r} lacks"
            )
    cap = TorchMemoryCap(
        device_module,
        device,
        reserve_bytes_from_gib(reserve_gib),
        label=label,
        log=log,
    )
    if attach_observer is not None:
        try:
            cap.attach_out_of_memory_observer(attach_observer)
        except Exception as exc:  # the cap stands without the log line
            (log or logger.warning)(
                f"{LOG_PREFIX} cannot attach the out-of-memory observer: {exc}"
            )
    cap.apply(reason="serving")
    return cap
