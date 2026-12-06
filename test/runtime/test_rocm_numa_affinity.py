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

"""NUMA-local CPU affinity on AMD: off by default, NVIDIA unchanged.

Device-free: a fake sysfs tree (PCI devices and this process's threads) and
recorders for ``os.sched_setaffinity`` stand in for the host. The fake host is
two sockets of 128 CPUs, nodes 0-63,128-191 and 64-127,192-255, with GPUs 0-3
on node 0 and 4-7 on node 1.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tokenspeed.runtime.utils import common
from tokenspeed.runtime.utils.env import envs

NODE_CPUS = {0: "0-63,128-191", 1: "64-127,192-255"}
# physical GPU -> PCI address; GPUs 0-3 on node 0, 4-7 on node 1
GPU_PCI = {gpu: f"0000:{0x05 + 0x10 * gpu:02x}:00.0" for gpu in range(8)}
GPU_NODE = {gpu: 0 if gpu < 4 else 1 for gpu in range(8)}
THREADS = (4100, 4101, 4107)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """The fake host, an AMD platform, and a recorder of every pin."""
    pci = tmp_path / "pci"
    for gpu, address in GPU_PCI.items():
        device = pci / address
        device.mkdir(parents=True)
        (device / "numa_node").write_text(f"{GPU_NODE[gpu]}\n")
        (device / "local_cpulist").write_text(f"{NODE_CPUS[GPU_NODE[gpu]]}\n")
    tasks = tmp_path / "task"
    for tid in THREADS:
        (tasks / str(tid)).mkdir(parents=True)
    pins: list[tuple[int, tuple[int, ...]]] = []
    state = SimpleNamespace(
        pins=pins,
        visible=list(range(8)),  # HIP_VISIBLE_DEVICES, as the runtime applies it
        affinity=set(range(256)),
        platform=SimpleNamespace(is_amd=True, is_nvidia=False),
        pci=pci,
    )
    monkeypatch.setattr(common, "_PCI_DEVICES_ROOT", str(pci))
    monkeypatch.setattr(common, "_TASK_ROOT", str(tasks))
    monkeypatch.setattr(common, "current_platform", lambda: state.platform)
    monkeypatch.setattr(
        common, "_rocm_device_pci_bus_id", lambda index: GPU_PCI[state.visible[index]]
    )
    monkeypatch.setattr(common.os, "cpu_count", lambda: 256)
    monkeypatch.setattr(common.os, "sched_getaffinity", lambda pid: state.affinity)
    monkeypatch.setattr(
        common.os,
        "sched_setaffinity",
        lambda tid, cpus: pins.append((tid, tuple(cpus))),
    )
    monkeypatch.delenv("TOKENSPEED_ROCM_NUMA_AFFINITY", raising=False)
    monkeypatch.delenv("TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    return state


def _node_cpus(node: int) -> tuple[int, ...]:
    return common.parse_cpulist(NODE_CPUS[node])


def test_parse_cpulist() -> None:
    assert common.parse_cpulist("0-63,128-191\n") == tuple(range(64)) + tuple(
        range(128, 192)
    )
    assert common.parse_cpulist("3") == (3,)
    assert common.parse_cpulist("7,1-2") == (1, 2, 7)
    assert common.parse_cpulist("\n") == ()


def test_pci_numa_local_cpus_reads_sysfs(host) -> None:
    assert common.pci_numa_local_cpus(GPU_PCI[5], str(host.pci)) == (
        1,
        _node_cpus(1),
    )
    # sysfs names are lower case; the runtime's address may not be
    assert common.pci_numa_local_cpus(GPU_PCI[2].upper(), str(host.pci))[0] == 0
    assert common.pci_numa_local_cpus("0000:ff:00.0", str(host.pci)) == (None, ())
    (host.pci / GPU_PCI[0] / "numa_node").write_text("-1\n")
    assert common.pci_numa_local_cpus(GPU_PCI[0], str(host.pci))[0] is None


def test_off_by_default_on_amd(host) -> None:
    common.maybe_set_numa_aware_cpu_affinity(0)
    assert host.pins == []


@pytest.mark.parametrize("device", range(8))
def test_on_pins_every_thread_to_the_gpu_node(host, device) -> None:
    with envs.TOKENSPEED_ROCM_NUMA_AFFINITY.override(True):
        common.maybe_set_numa_aware_cpu_affinity(device)
    cpus = _node_cpus(GPU_NODE[device])
    assert len(cpus) == 128
    assert host.pins == [(tid, cpus) for tid in THREADS]


def test_device_index_follows_visible_devices(host) -> None:
    # HIP_VISIBLE_DEVICES=4,5,6,7: the rank's device 0 is physical GPU 4.
    host.visible = [4, 5, 6, 7]
    with envs.TOKENSPEED_ROCM_NUMA_AFFINITY.override(True):
        common.maybe_set_numa_aware_cpu_affinity(0)
    assert {cpus for _, cpus in host.pins} == {_node_cpus(1)}


def test_a_constrained_process_is_left_alone(host) -> None:
    host.affinity = set(range(8))  # e.g. taskset -c 0-7
    with envs.TOKENSPEED_ROCM_NUMA_AFFINITY.override(True):
        common.maybe_set_numa_aware_cpu_affinity(0)
    assert host.pins == []


def test_no_numa_information_pins_nothing(host) -> None:
    (host.pci / GPU_PCI[0] / "numa_node").write_text("-1\n")
    (host.pci / GPU_PCI[1] / "local_cpulist").write_text("0-255\n")
    with envs.TOKENSPEED_ROCM_NUMA_AFFINITY.override(True):
        common.maybe_set_numa_aware_cpu_affinity(0)
        common.maybe_set_numa_aware_cpu_affinity(1)
    assert host.pins == []


def test_the_worker_affinity_switch_turns_both_vendors_off(host) -> None:
    with (
        envs.TOKENSPEED_ROCM_NUMA_AFFINITY.override(True),
        envs.TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY.override(False),
    ):
        common.maybe_set_numa_aware_cpu_affinity(0)
    assert host.pins == []


def test_an_exited_thread_is_skipped(host, monkeypatch) -> None:
    pins = host.pins

    def setaffinity(tid, cpus):
        if tid == THREADS[1]:
            raise ProcessLookupError(tid)
        pins.append((tid, tuple(cpus)))

    monkeypatch.setattr(common.os, "sched_setaffinity", setaffinity)
    with envs.TOKENSPEED_ROCM_NUMA_AFFINITY.override(True):
        common.maybe_set_numa_aware_cpu_affinity(0)
    assert [tid for tid, _ in pins] == [THREADS[0], THREADS[2]]


@pytest.mark.parametrize("rocm_switch", [False, True])
def test_nvidia_keeps_its_nvml_path(host, monkeypatch, rocm_switch) -> None:
    """The AMD switch changes nothing on NVIDIA: the NVML CPU set, main thread
    only, through psutil, as before."""
    nvml = tuple(range(32, 48))
    host.platform = SimpleNamespace(
        is_amd=False, is_nvidia=True, numa_cpu_affinity=(nvml,)
    )
    calls = []

    class _Process:
        pid = 1

        def cpu_affinity(self, cpus=None):
            if cpus is None:
                return list(range(256))
            calls.append(tuple(cpus))

    monkeypatch.setattr(common.psutil, "Process", _Process)
    monkeypatch.setattr(common.psutil, "cpu_count", lambda: 256)
    monkeypatch.setattr(
        common,
        "_set_rocm_numa_cpu_affinity",
        lambda device: pytest.fail("the AMD path ran on NVIDIA"),
    )
    with envs.TOKENSPEED_ROCM_NUMA_AFFINITY.override(rocm_switch):
        common.maybe_set_numa_aware_cpu_affinity(0)
    assert calls == [nvml]
    assert host.pins == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
