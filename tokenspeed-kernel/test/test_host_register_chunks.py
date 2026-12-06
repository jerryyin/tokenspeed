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

"""Host registrations in chunks: a large host table is registered as several
userptr buffer objects so an invalidated page re-validates one chunk, and only
when the chunks' device addresses continue each other (device-free)."""

import pytest
import tokenspeed_kernel.platform as platform_mod
import torch

CHUNK = 4 << 20  # 4 MiB chunks keep the test tensors small


class FakeCudart:
    """cudaHostRegister / cudaHostUnregister recorded, never touching a device."""

    def __init__(self, fail_at=None):
        self.registered: dict[int, int] = {}
        self.calls: list[tuple] = []
        self.fail_at = fail_at

    def cudaHostRegister(self, ptr, size, flags):
        self.calls.append(("register", ptr, size))
        if self.fail_at is not None and len(self.registered) == self.fail_at:
            return 1
        self.registered[ptr] = size
        return 0

    def cudaHostUnregister(self, ptr):
        self.calls.append(("unregister", ptr))
        return 0 if self.registered.pop(ptr, None) is not None else 1


@pytest.fixture
def fake(monkeypatch, mi350_platform):
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    monkeypatch.setenv("TOKENSPEED_HOST_REGISTER_CHUNK_BYTES", str(CHUNK))
    monkeypatch.setattr(platform_mod, "_HOST_REGISTRATIONS", {})
    return mi350_platform, cudart


def identity_device_pointer(monkeypatch, offset=0x7000_0000_0000):
    monkeypatch.setattr(
        platform_mod, "_hip_host_get_device_pointer", lambda ptr: ptr + offset
    )


def test_spans_cut_at_chunk_multiples() -> None:
    base = 3 * CHUNK + 16  # an unaligned numpy-style data pointer
    spans = platform_mod.host_register_spans(base, 2 * CHUNK + 100, CHUNK)
    assert spans == [
        (base, CHUNK - 16),
        (4 * CHUNK, CHUNK),
        (5 * CHUNK, 116),
    ]
    assert sum(size for _, size in spans) == 2 * CHUNK + 100
    assert platform_mod.host_register_spans(4 * CHUNK, CHUNK, CHUNK) == [
        (4 * CHUNK, CHUNK)
    ]


def test_large_table_registered_in_chunks_and_released(fake, monkeypatch) -> None:
    platform, cudart = fake
    identity_device_pointer(monkeypatch)
    table = torch.empty(3 * CHUNK + 1000, dtype=torch.uint8)
    platform.register_host_tensor_for_gpu_access(table)
    spans = platform_mod.host_register_spans(
        table.data_ptr(), table.numel(), CHUNK
    )
    assert len(spans) >= 4
    assert cudart.registered == dict(spans)
    platform.unregister_host_tensor_for_gpu_access(table)
    assert cudart.registered == {}
    assert platform_mod._HOST_REGISTRATIONS == {}


def test_discontiguous_device_addresses_fall_back_to_one_registration(
    fake, monkeypatch
) -> None:
    platform, cudart = fake
    monkeypatch.setattr(
        platform_mod,
        "_hip_host_get_device_pointer",
        lambda ptr: (ptr // CHUNK) * 8 * CHUNK + ptr % CHUNK,
    )
    table = torch.empty(2 * CHUNK + 1000, dtype=torch.uint8)
    platform.register_host_tensor_for_gpu_access(table)
    assert cudart.registered == {table.data_ptr(): table.numel()}
    platform.unregister_host_tensor_for_gpu_access(table)
    assert cudart.registered == {}


def test_a_failed_chunk_undoes_the_others(fake, monkeypatch) -> None:
    platform, cudart = fake
    identity_device_pointer(monkeypatch)
    cudart.fail_at = 1  # the second chunk fails; the whole tensor then registers
    table = torch.empty(2 * CHUNK + 1000, dtype=torch.uint8)
    platform.register_host_tensor_for_gpu_access(table)
    assert cudart.registered == {table.data_ptr(): table.numel()}
    assert ("unregister", table.data_ptr()) in cudart.calls


def test_small_tensor_and_zero_chunk_register_whole(fake, monkeypatch) -> None:
    platform, cudart = fake
    identity_device_pointer(monkeypatch)
    small = torch.empty(CHUNK, dtype=torch.uint8)
    platform.register_host_tensor_for_gpu_access(small)
    assert cudart.registered == {small.data_ptr(): CHUNK}
    platform.unregister_host_tensor_for_gpu_access(small)
    monkeypatch.setenv("TOKENSPEED_HOST_REGISTER_CHUNK_BYTES", "0")
    big = torch.empty(3 * CHUNK, dtype=torch.uint8)
    platform.register_host_tensor_for_gpu_access(big)
    assert cudart.registered == {big.data_ptr(): 3 * CHUNK}


def test_chunk_setting_is_validated(monkeypatch) -> None:
    monkeypatch.delenv("TOKENSPEED_HOST_REGISTER_CHUNK_BYTES", raising=False)
    assert platform_mod.host_register_chunk_bytes() == 0  # off by default
    monkeypatch.setenv("TOKENSPEED_HOST_REGISTER_CHUNK_BYTES", str(1 << 30))
    assert platform_mod.host_register_chunk_bytes() == 1 << 30
    monkeypatch.setenv("TOKENSPEED_HOST_REGISTER_CHUNK_BYTES", str(3 << 20))
    with pytest.raises(ValueError, match="multiple of"):
        platform_mod.host_register_chunk_bytes()
