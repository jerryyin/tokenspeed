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

"""Gluon Petit's (live, padded) row pair is never first created under capture.

Every Petit launch reads one int32 pair per device
(``gluon_petit_live_requests``). Created by a first launch inside a CUDA graph
capture, its (1, 1) fill would only be recorded, so every eager launch after
that capture read uninitialized counts and dispatched an arbitrary row count
(the illegal memory access of the permuted-placement test when it ran alone,
its placed layer captured before any eager Petit call). The workspace build
now creates the pair eagerly, and a first request under capture raises.
"""

from __future__ import annotations

import sys

import pytest
import torch
from utils import is_cdna4

if not torch.cuda.is_available() or not is_cdna4():
    pytest.skip("requires an AMD CDNA4 GPU", allow_module_level=True)

from tokenspeed_kernel.ops.moe.gluon import (  # noqa: E402
    _import_petit_kernel,
    gluon_petit_live_requests,
)


def _pairs_module():
    _import_petit_kernel()
    return sys.modules["lib.moe.rocm.mega_moe"]


def test_live_row_pair_first_requested_under_capture_raises(monkeypatch):
    module = _pairs_module()
    monkeypatch.setattr(module, "_live_rows_pairs", {})
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    scratch = torch.zeros(4, device=device)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        scratch.add_(1)
        with pytest.raises(RuntimeError, match="inside a CUDA graph capture"):
            gluon_petit_live_requests(device)
    assert module._live_rows_pairs == {}
    pair = gluon_petit_live_requests(device)
    assert pair.dtype == torch.int32 and pair.tolist() == [1, 1]


def test_live_row_pair_created_eagerly_keeps_its_address_under_capture(monkeypatch):
    module = _pairs_module()
    monkeypatch.setattr(module, "_live_rows_pairs", {})
    device = torch.device("cuda", torch.cuda.current_device())
    pair = gluon_petit_live_requests(device)
    assert pair.tolist() == [1, 1]
    seen = torch.zeros(2, dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        captured = gluon_petit_live_requests(device)
        seen.copy_(captured)
    assert captured is pair
    pair.copy_(torch.tensor([5, 16], dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    assert seen.tolist() == [5, 16]
    pair.fill_(1)
