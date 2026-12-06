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

"""nvtx_range on ROCm: ROCTx ranges through PyTorch's binding, off by default.

Device-free: a recorder stands in for ``torch._C._nvtx`` (roctxRangePushA /
roctxRangePop on a ROCm build) and logs each push and pop.
"""

import gc
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.utils import nvtx as nvtx_mod


class _Binding:
    def __init__(self):
        self.calls = []

    def rangePushA(self, name):  # noqa: N802 - the binding's name
        self.calls.append(("push", name))
        return 0

    def rangePop(self):  # noqa: N802 - the binding's name
        self.calls.append(("pop",))
        return 0


@pytest.fixture
def roctx(monkeypatch):
    binding = _Binding()
    monkeypatch.setattr(nvtx_mod, "nvtx", None)
    monkeypatch.setattr(nvtx_mod, "_roctx", binding)
    monkeypatch.setattr(nvtx_mod, "_nvtx_available", True)
    monkeypatch.setattr(nvtx_mod, "_enabled", False)
    # gc.callbacks is the collector's own list (replacing the module attribute
    # hides a hook from it), so the hook enabling installs is removed in place.
    callbacks = list(gc.callbacks)
    yield binding
    gc.callbacks[:] = callbacks


def test_off_by_default_makes_no_call(roctx):
    with nvtx_mod.nvtx_range("forward_step"):
        pass

    @nvtx_mod.nvtx_range("decorated")
    def run():
        return 7

    assert run() == 7
    assert roctx.calls == []


def test_enabled_ranges_nest_and_pop_on_error(roctx):
    nvtx_mod.set_nvtx_enabled(True)

    @nvtx_mod.nvtx_range("outer", color="not-a-color")
    def outer():
        with nvtx_mod.nvtx_range("inner", color="red"):
            raise KeyError("x")

    with pytest.raises(KeyError):
        outer()
    assert roctx.calls == [("push", "outer"), ("push", "inner"), ("pop",), ("pop",)]


def test_set_enabled_needs_a_backend(monkeypatch):
    monkeypatch.setattr(nvtx_mod, "nvtx", None)
    monkeypatch.setattr(nvtx_mod, "_roctx", None)
    monkeypatch.setattr(nvtx_mod, "_nvtx_available", False)
    monkeypatch.setattr(nvtx_mod, "_enabled", False)
    nvtx_mod.set_nvtx_enabled(True)
    assert nvtx_mod._enabled is False
    with nvtx_mod.nvtx_range("forward_step"):
        pass


@pytest.mark.parametrize(
    "hip, binding, expected",
    [
        ("7.0", "full", True),
        (None, "full", False),
        ("7.0", None, False),
        ("7.0", "no-push", False),
    ],
    ids=["rocm", "cuda-build", "no-binding", "stub-binding"],
)
def test_load_roctx_only_on_a_rocm_build(monkeypatch, hip, binding, expected):
    monkeypatch.setattr(nvtx_mod, "nvtx", None)
    monkeypatch.setattr(torch.version, "hip", hip)
    fake = {
        "full": _Binding(),
        "no-push": SimpleNamespace(rangePop=lambda: 0),
        None: None,
    }[binding]
    if fake is None:
        monkeypatch.delattr(torch._C, "_nvtx", raising=False)
    else:
        monkeypatch.setattr(torch._C, "_nvtx", fake, raising=False)
    loaded = nvtx_mod._load_roctx()
    assert (loaded is fake) if expected else (loaded is None)


def test_garbage_collections_are_ranges_while_enabled(roctx):
    gc.collect(0)
    assert roctx.calls == []
    nvtx_mod.set_nvtx_enabled(True)
    assert nvtx_mod._gc_range in gc.callbacks
    nvtx_mod.set_nvtx_enabled(True)
    assert gc.callbacks.count(nvtx_mod._gc_range) == 1
    gc.collect(1)
    assert roctx.calls == [("push", "gc gen1"), ("pop",)]
    roctx.calls.clear()
    nvtx_mod.set_nvtx_enabled(False)
    gc.collect(0)
    assert roctx.calls == []
    # a collection that began while off is not popped when the switch flips mid-way
    nvtx_mod._gc_range("start", {"generation": 0})
    nvtx_mod.set_nvtx_enabled(True)
    nvtx_mod._gc_range("stop", {"generation": 0})
    assert roctx.calls == []


class _Stop(Exception):
    pass


def _raise_stop(*args, **kwargs):
    raise _Stop


def test_round_boundary_ranges_wrap_the_host_loop_calls(roctx):
    """The host loop's per-round calls carry ranges, so a marker trace shows
    where a rank's host spends the gap between two rounds."""
    from tokenspeed.runtime.engine.rust_host import HostDataPlane

    nvtx_mod.set_nvtx_enabled(True)
    plane = object.__new__(HostDataPlane)
    dispatched = SimpleNamespace(results=SimpleNamespace(sync=_raise_stop))
    with pytest.raises(_Stop):
        HostDataPlane.complete(plane, dispatched)

    class _Plan:
        forward = property(_raise_stop)

    with pytest.raises(_Stop):
        HostDataPlane.execute(plane, _Plan(), None, None, None, None, None)
    assert roctx.calls == [
        ("push", "round_complete"),
        ("pop",),
        ("push", "round_execute"),
        ("pop",),
    ]
