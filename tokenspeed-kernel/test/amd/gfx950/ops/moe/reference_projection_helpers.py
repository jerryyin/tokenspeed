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

"""CPU stand-ins and AITER tuning input for V4.1 projection tests."""

import csv
from importlib.resources import files
from types import SimpleNamespace

import torch


class DeviceWeight(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def random_device_weight(n, k, *, seed):
    raw = torch.randint(
        256,
        (n, k),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(seed),
    )
    return raw.view(torch.float8_e4m3fn).as_subclass(DeviceWeight)


def set_compute_units(monkeypatch, count):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=count),
    )


def tuning_rows():
    path = files("aiter").joinpath(
        "configs",
        "model_configs",
        "dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv",
    )
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if (row["gfx"], row["cu_num"], row["w_scale_block"]) == (
                "gfx950",
                "256",
                "32x32",
            ):
                yield row


def attention_entries(n, k):
    shape = str(n), str(k)
    return {
        int(r["M"]): (r["kernelId"], r["kernelName"])
        for r in tuning_rows()
        if (r["N"], r["K"]) == shape
    }
