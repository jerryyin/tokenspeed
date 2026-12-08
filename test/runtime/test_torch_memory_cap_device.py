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

"""--torch-memory-reserve-gib on one GPU: the real allocator honours the cap.

An allocation pattern that grows the caching allocator's reservation past the
limit when uncapped (a cached free segment no later request fits) instead,
capped, frees the cache and retries (``num_alloc_retries``) and stays below
the limit, leaving the reserve free on the device; a request that cannot fit
below the limit raises ``torch.OutOfMemoryError`` (no runtime abort) after
the cap's out-of-memory line; lifting the cap lets it through.

Needs a GPU of its own: run it through the toolkit's tokenspeed/tests-job.sh
on 1 GPU, inside a lease, with no other process on that device.
"""

from __future__ import annotations

import pytest
import torch

from tokenspeed.runtime.execution.torch_memory_cap import (
    LOG_PREFIX,
    apply_torch_memory_cap,
    torch_out_of_memory_observer_attacher,
)

GIB = 1 << 30
MIB = 1 << 20

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU (tests-job.sh, 1 GPU)"
)

# The room the cap leaves the allocator to grow in, above what it holds.
HEADROOM = GIB


def _alloc(nbytes: int) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, device="cuda")


def _stats() -> dict:
    return torch.cuda.memory_stats()


def _pattern() -> torch.Tensor:
    """Cache a 640 MiB segment, then ask for 768 MiB, which it cannot hold:
    uncapped, the allocator takes a second segment (1.375 GiB reserved)."""
    first = _alloc(640 * MIB)
    del first
    return _alloc(768 * MIB)


@pytest.fixture
def clean_device():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(1.0)
    yield
    torch.cuda.set_per_process_memory_fraction(1.0)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _cap(lines):
    """A cap that leaves the allocator HEADROOM above what it holds now."""
    device = torch.cuda.current_device()
    free, _ = torch.cuda.mem_get_info(device)
    reserve_gib = (free - HEADROOM) / GIB
    return apply_torch_memory_cap(
        reserve_gib,
        device_module=torch.cuda,
        device=device,
        label=f"gpu={device}",
        attach_observer=torch_out_of_memory_observer_attacher(torch),
        log=lines.append,
    )


def test_uncapped_the_pattern_grows_past_the_limit(clean_device):
    base = torch.cuda.memory_reserved()
    kept = _pattern()
    assert torch.cuda.memory_reserved() - base >= (640 + 768) * MIB > HEADROOM
    del kept


def test_capped_the_pattern_retries_and_keeps_the_reserve_free(clean_device):
    lines: list[str] = []
    cap = _cap(lines)
    limit = cap.state.limit
    assert lines and lines[0].startswith(LOG_PREFIX)
    assert (
        limit == cap.state.reserved + HEADROOM
        or abs(limit - (cap.state.reserved + HEADROOM)) < 64 * MIB
    )  # free memory moved between the two reads
    before = _stats()
    kept = _pattern()
    after = _stats()
    torch.cuda.synchronize()
    reserved = torch.cuda.memory_reserved()
    free, _ = torch.cuda.mem_get_info()
    assert reserved <= limit
    assert after["num_alloc_retries"] > before["num_alloc_retries"]
    assert after["num_ooms"] == before["num_ooms"]
    # The reserve is still free on the device (other processes aside).
    assert free >= cap.reserve_bytes - 64 * MIB
    del kept


def test_capped_a_request_beyond_the_limit_raises_and_lifting_admits_it(
    clean_device,
):
    lines: list[str] = []
    cap = _cap(lines)
    before = _stats()["num_ooms"]
    with pytest.raises(torch.OutOfMemoryError, match="out of memory") as raised:
        _alloc(HEADROOM + 256 * MIB)
    assert _stats()["num_ooms"] == before + 1
    # torch names the cap in its message ("<limit> allowed;"); print it for
    # the record of the run.
    print(f"OutOfMemoryError: {raised.value}")
    assert any("out-of-memory at the cap" in line for line in lines)
    with cap.lifted("test"):
        big = _alloc(HEADROOM + 256 * MIB)
        del big
    assert cap.active and cap.state.reason == "after-test"


def test_the_cap_counts_a_private_pool(clean_device):
    """CUDA-graph pools are private pools; the cap counts their segments."""
    lines: list[str] = []
    cap = _cap(lines)
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        inside = _alloc(HEADROOM // 2)
        with pytest.raises(torch.OutOfMemoryError, match="out of memory"):
            _alloc(HEADROOM // 2 + 256 * MIB)
    assert torch.cuda.memory_reserved() <= cap.state.limit
    del inside
