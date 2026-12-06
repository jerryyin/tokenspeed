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
when the chunks' device addresses continue each other (device-free; one GPU-only
test on the real driver). Run as a script with --microcheck, it measures the KFD
queue eviction an invalidated page costs, a table registered whole against in
chunks (see microcheck)."""

import argparse
import ctypes
import glob
import json
import mmap
import os
import statistics
import time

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


# GPU only: the real driver. The chunks of a registered tensor must give one
# device base (hipHostGetDevicePointer of each chunk continues the first's),
# and a gather through that base reads the right bytes on both sides of every
# chunk boundary.


def _gpu_platform():
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    platform = platform_mod.current_platform()
    if not platform.is_amd:
        pytest.skip("chunked host registration is AMD only")
    return platform


def _boundary_rows(nbytes: int, width: int, chunk: int, base: int) -> torch.Tensor:
    """Rows on both sides of every chunk boundary (in host addresses), plus the
    first and last rows, as int64."""
    rows = nbytes // width
    picked = {0, rows - 1}
    for edge in range((base // chunk + 1) * chunk, base + nbytes, chunk):
        row = (edge - base) // width
        picked.update(r for r in range(row - 2, row + 3) if 0 <= r < rows)
    return torch.tensor(sorted(picked), dtype=torch.int64)


def _gather(table: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    from tokenspeed_kernel.ops.embedding.triton_host_gather import (
        triton_host_uint8_row_gather,
    )

    indices = rows.cuda()
    out = torch.empty((rows.numel(), table.shape[1]), dtype=torch.uint8, device="cuda")
    return triton_host_uint8_row_gather(table, indices, out)


def test_gpu_chunks_continue_one_device_base_and_gather_across_boundaries(
    monkeypatch,
) -> None:
    platform = _gpu_platform()
    monkeypatch.setenv("TOKENSPEED_HOST_REGISTER_CHUNK_BYTES", str(CHUNK))
    width = 1000  # rows straddle the chunk boundaries
    rows = 5 * CHUNK // width + 3
    storage = torch.randint(0, 256, (rows * width + 16,), dtype=torch.uint8)
    table = storage[16:].view(-1, width)  # an unaligned base, as numpy gives
    base, nbytes = table.data_ptr(), table.numel()
    platform.register_host_tensor_for_gpu_access(table)
    try:
        spans = platform_mod._HOST_REGISTRATIONS[base]
        assert len(spans) == len(platform_mod.host_register_spans(base, nbytes, CHUNK))
        assert len(spans) >= 6, "fell back to one registration"
        device_base = platform.device_visible_data_ptr(table)
        for ptr in spans:
            assert platform_mod._hip_host_get_device_pointer(ptr) == device_base + (
                ptr - base
            )
        rows = _boundary_rows(nbytes, width, CHUNK, base)
        torch.testing.assert_close(
            _gather(table, rows).cpu(), table[rows], rtol=0, atol=0
        )
    finally:
        torch.cuda.synchronize()
        platform.unregister_host_tensor_for_gpu_access(table)
    assert base not in platform_mod._HOST_REGISTRATIONS


# Microcheck (GPU, a script mode, not collected by pytest): the KFD queue
# eviction one invalidated page of a registered table costs, registered whole
# against registered in chunks. mprotect of one 4 KiB page to PROT_READ and
# back is an MMU-notifier invalidation of that page, as page migration or a THP
# split is; KFD stops the process's queues until its restore worker has
# re-validated the invalidated userptr buffer object, and adds the stopped
# time to /sys/class/kfd/kfd/proc/<pid>/stats_<gpu_id>/evicted_ms.
#
#   python3 test_host_register_chunks.py --microcheck [--table-gib 101.38] \
#       [--chunk-bytes 0 --chunk-bytes 1073741824] [--flips 20] [--interval 5] [--out FILE]

_PROT_READ, _PROT_WRITE, _MADV_HUGEPAGE, _MADV_NOHUGEPAGE = 0x1, 0x2, 14, 15


_KFD_PROC = "/sys/class/kfd/kfd/proc"


def _own_kfd_process() -> str:
    """This process's KFD directory. KFD names it by the host PID, which a
    container's PID namespace does not show, so it is the one that appears when
    this process first opens the GPU; a 1 GiB allocation must then grow its
    vram_<gpu_id>."""
    before = set(os.listdir(_KFD_PROC))
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    new = set(os.listdir(_KFD_PROC)) - before
    if str(os.getpid()) in os.listdir(_KFD_PROC):
        new = {str(os.getpid())}
    if len(new) != 1:
        raise RuntimeError(
            f"cannot tell this process's KFD directory: new {sorted(new)}"
        )
    path = f"{_KFD_PROC}/{new.pop()}"

    def vram() -> int:
        return sum(int(open(v).read().split()[0]) for v in glob.glob(f"{path}/vram_*"))

    first = vram()
    probe = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    grown = vram() - first
    del probe
    if grown < (1 << 29):
        raise RuntimeError(f"{path}: vram grew {grown} B for a 1 GiB allocation")
    return path


_KFD_DIR: list[str] = []


def _evicted_ms() -> dict[str, int]:
    """This process's KFD evicted_ms per GPU id."""
    out = {}
    for path in glob.glob(f"{_KFD_DIR[0]}/stats_*/evicted_ms"):
        with open(path) as handle:
            out[path.split("/")[-2][len("stats_") :]] = int(handle.read().split()[0])
    return out


def _anon_huge_bytes() -> int:
    """This process's anonymous memory in transparent huge pages."""
    with open("/proc/self/smaps_rollup") as handle:
        for line in handle:
            if line.startswith("AnonHugePages:"):
                return int(line.split()[1]) * 1024
    return 0


def _invalidate_page(libc, address: int) -> None:
    page = address & ~(mmap.PAGESIZE - 1)
    for prot in (_PROT_READ, _PROT_READ | _PROT_WRITE):
        if libc.mprotect(ctypes.c_void_p(page), mmap.PAGESIZE, prot) != 0:
            raise OSError(ctypes.get_errno(), f"mprotect(0x{page:x}, {prot})")


def microcheck(args) -> dict:
    import numpy as np

    _KFD_DIR[:] = [_own_kfd_process()]
    if not _evicted_ms():
        raise RuntimeError(f"{_KFD_DIR[0]}: no stats_*/evicted_ms")
    platform = platform_mod.current_platform()
    libc = ctypes.CDLL(None, use_errno=True)
    width = 512
    nbytes = int(args.table_gib * 1e9) // width * width
    t0 = time.monotonic()
    buffer = np.empty(nbytes, dtype=np.uint8)
    # madvise takes a page-aligned range; numpy's data pointer is not aligned.
    start = -(-buffer.ctypes.data // mmap.PAGESIZE) * mmap.PAGESIZE
    end = (buffer.ctypes.data + nbytes) // mmap.PAGESIZE * mmap.PAGESIZE
    advice = _MADV_HUGEPAGE if args.thp == "on" else _MADV_NOHUGEPAGE
    if libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), advice):
        raise OSError(ctypes.get_errno(), f"madvise({advice})")
    buffer.fill(0)
    table = torch.from_numpy(buffer).view(-1, width)
    rows_total = table.shape[0]
    probe = torch.cat(
        (
            _boundary_rows(nbytes, width, 1 << 30, table.data_ptr()),
            torch.randint(
                0, rows_total, (4096,), generator=torch.Generator().manual_seed(7)
            ),
        )
    ).unique()
    table[probe] = torch.randint(
        0,
        256,
        (probe.numel(), width),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(11),
    )
    expected = table[probe].clone()
    fill_s = time.monotonic() - t0
    # A long-running stream of gathers: random rows, so the GPU reads the whole table.
    load_rows = torch.randint(
        0,
        rows_total,
        (args.gather_rows,),
        dtype=torch.int64,
        generator=torch.Generator().manual_seed(13),
    ).cuda()
    load_out = torch.empty((args.gather_rows, width), dtype=torch.uint8, device="cuda")
    from tokenspeed_kernel.ops.embedding.triton_host_gather import (
        triton_host_uint8_row_gather,
    )

    def batch() -> float:
        start = time.monotonic()
        for _ in range(args.gathers):
            triton_host_uint8_row_gather(table, load_rows, load_out)
        torch.cuda.synchronize()
        return time.monotonic() - start

    report = {
        "table_bytes": nbytes,
        "thp": args.thp,
        "anon_huge_bytes": _anon_huge_bytes(),
        "fill_s": round(fill_s, 2),
        "pid": os.getpid(),
        "kfd_dir": _KFD_DIR[0],
        "evicted_ms_start": _evicted_ms(),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "modes": [],
    }
    for chunk in args.chunk_bytes:
        os.environ["TOKENSPEED_HOST_REGISTER_CHUNK_BYTES"] = str(chunk)
        t0 = time.monotonic()
        platform.register_host_tensor_for_gpu_access(table)
        register_s = time.monotonic() - t0
        registrations = len(platform_mod._HOST_REGISTRATIONS[table.data_ptr()])
        bit_identical = bool(torch.equal(_gather(table, probe).cpu(), expected))
        batch()  # warm (compile, TLB)
        controls = [batch() for _ in range(3)]
        flips = []
        for k in range(args.flips):
            time.sleep(args.interval)
            before = _evicted_ms()
            # a page inside chunk k (mod the chunk count), away from its edges
            offset = (
                ((k * (1 << 30)) % nbytes) + (1 << 29)
                if nbytes > (1 << 30)
                else nbytes // 2
            )
            start = time.monotonic()
            for _ in range(args.gathers):
                triton_host_uint8_row_gather(table, load_rows, load_out)
            _invalidate_page(libc, table.data_ptr() + min(offset, nbytes - 1))
            torch.cuda.synchronize()
            batch_s = time.monotonic() - start
            time.sleep(args.interval)
            after = _evicted_ms()
            delta = {g: after.get(g, 0) - before.get(g, 0) for g in after}
            flips.append(
                {
                    "evicted_ms": sum(delta.values()),
                    "per_gpu": {g: v for g, v in delta.items() if v},
                    "batch_s": round(batch_s, 4),
                }
            )
        bit_identical_after = bool(torch.equal(_gather(table, probe).cpu(), expected))
        torch.cuda.synchronize()
        platform.unregister_host_tensor_for_gpu_access(table)
        ev = [f["evicted_ms"] for f in flips]
        report["modes"].append(
            {
                "chunk_bytes": chunk,
                "registrations": registrations,
                "register_s": round(register_s, 2),
                "bit_identical": bit_identical,
                "bit_identical_after_flips": bit_identical_after,
                "control_batch_s": [round(c, 4) for c in controls],
                "evicted_ms_median": statistics.median(ev),
                "evicted_ms_min": min(ev),
                "evicted_ms_max": max(ev),
                "batch_s_median": statistics.median(f["batch_s"] for f in flips),
                "flips": flips,
            }
        )
        print(
            json.dumps({k: v for k, v in report["modes"][-1].items() if k != "flips"}),
            flush=True,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microcheck", action="store_true", required=True)
    parser.add_argument(
        "--table-gib",
        type=float,
        default=101.38,
        help="table size in 1e9 bytes (one Engram host table: 101.38)",
    )
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        action="append",
        help="TOKENSPEED_HOST_REGISTER_CHUNK_BYTES per mode, in order (default 0 then 1 GiB)",
    )
    parser.add_argument("--flips", type=int, default=20)
    parser.add_argument(
        "--interval", type=float, default=5.0, help="seconds before and after each flip"
    )
    parser.add_argument("--gathers", type=int, default=50, help="gathers in a batch")
    parser.add_argument("--gather-rows", type=int, default=1 << 16)
    parser.add_argument(
        "--thp",
        choices=("on", "off"),
        default="on",
        help="advise the table MADV_HUGEPAGE (on, as the Engram host shards) or "
        "MADV_NOHUGEPAGE (off: 4 KiB pages)",
    )
    parser.add_argument("--out", help="write the whole report as JSON here")
    args = parser.parse_args()
    args.chunk_bytes = args.chunk_bytes or [0, 1 << 30]
    result = microcheck(args)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=1)
