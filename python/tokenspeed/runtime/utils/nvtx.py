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

"""Zero-overhead NVTX range wrapper.

Off by default. Enable via `--enable-nvtx` or `TOKENSPEED_NVTX=1`.
`nvtx_range(...)` is dual-purpose — context manager or decorator:

    @nvtx_range("forward", color="blue")
    def forward(self, ...): ...

    with nvtx_range("sampling", color="yellow"):
        backend.sample(...)

The `_enabled` check is re-read at each call, so a decorator applied at
import time still arms once the CLI flag flips the flag at runtime.

On NVIDIA the ranges go to the `nvtx` package (nsys). On AMD (ROCm) they go
to ROCTx through PyTorch's ROCm build of `torch.cuda.nvtx` (`torch._C._nvtx`
calls roctxRangePushA / roctxRangePop), which `rocprofv3 --marker-trace`
records on the host timeline beside the HIP API calls (`--hip-runtime-trace`)
and the kernels (`--kernel-trace`). ROCTx has no colors or domains, so a
range is its name alone. Without either backend the switch stays off.

While enabled, every Python garbage collection is a range too ("gc genN", from
``gc.callbacks`` on the collecting thread), so a trace shows a collection that
stalls a rank's launches.
"""

from __future__ import annotations

import functools
import gc
import threading

from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.utils.env import envs

if current_platform().is_nvidia:
    import nvtx
    from nvtx.colors import _NVTX_COLORS
else:
    nvtx = None
    _NVTX_COLORS = ()

NVTX_DOMAIN: str = "tokenspeed"

# Built-in colors — keeping tokenspeed self-contained (no matplotlib
# dependency for color resolution). Anything else falls back to "blue"
# rather than crashing the server.
_VALID_COLORS = frozenset(c for c in _NVTX_COLORS if c is not None)


def _load_roctx():
    """PyTorch's ROCTx binding on a ROCm build, else None.

    ``torch._C._nvtx`` is the binding ``torch.cuda.nvtx`` wraps; a ROCm
    build compiles it against ROCTx. Loading it touches no device.
    """
    if nvtx is not None:
        return None
    try:
        import torch
    except ImportError:
        return None
    if getattr(torch.version, "hip", None) is None:
        return None
    binding = getattr(torch._C, "_nvtx", None)
    if binding is None or not callable(getattr(binding, "rangePushA", None)):
        return None
    return binding


_roctx = _load_roctx()

_nvtx_available = nvtx is not None or _roctx is not None
_enabled: bool = _nvtx_available and envs.TOKENSPEED_NVTX.get()


def set_nvtx_enabled(enabled: bool) -> None:
    global _enabled
    _enabled = _nvtx_available and enabled
    if _enabled:
        _hook_gc()


_gc_open = threading.local()


def _gc_range(phase: str, info: dict) -> None:
    """gc.callbacks hook: a range per collection, pushed and popped on the
    collecting thread; a collection that started while off is not popped."""
    if phase == "start":
        _gc_open.pushed = _enabled
        if _enabled:
            _push(f"gc gen{info.get('generation', '?')}", "red", None)
    elif getattr(_gc_open, "pushed", False):
        _gc_open.pushed = False
        _pop()


def _hook_gc() -> None:
    if _gc_range not in gc.callbacks:
        gc.callbacks.append(_gc_range)


def _push(name: str, color: str, category: str | None) -> None:
    if nvtx is not None:
        nvtx.push_range(
            message=name, color=color, domain=NVTX_DOMAIN, category=category
        )
    else:
        _roctx.rangePushA(name)


def _pop() -> None:
    if nvtx is not None:
        nvtx.pop_range(domain=NVTX_DOMAIN)
    else:
        _roctx.rangePop()


class _Range:
    __slots__ = ("name", "color", "category")

    def __init__(
        self,
        name: str,
        color: str,
        category: str | None,
    ) -> None:
        self.name = name
        self.color = color
        self.category = category

    def __enter__(self):
        if _enabled:
            _push(self.name, self.color, self.category)
        return self

    def __exit__(self, *exc):
        if _enabled:
            _pop()
        return False

    def __call__(self, func):
        name, color, category = self.name, self.color, self.category

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not _enabled:
                return func(*args, **kwargs)
            _push(name, color, category)
            try:
                return func(*args, **kwargs)
            finally:
                _pop()

        return wrapper


def nvtx_range(
    name: str,
    *,
    color: str = "blue",
    category: str | None = None,
) -> _Range:
    if color not in _VALID_COLORS:
        color = "blue"
    return _Range(name, color, category)


if _enabled:
    _hook_gc()
