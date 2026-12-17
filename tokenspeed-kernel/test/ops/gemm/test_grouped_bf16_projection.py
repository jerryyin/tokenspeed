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

"""The torch grouped projection keeps the einsum rounding and a flat row layout."""

import pytest
import torch
from tokenspeed_kernel.ops.gemm import grouped_bf16_projection

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


@requires_cuda
@pytest.mark.parametrize("groups", [1, 2, 8])
@pytest.mark.parametrize("tokens", [1, 3, 256])
def test_torch_projection_matches_einsum_bitwise_in_token_major_rows(groups, tokens):
    torch.manual_seed(groups * 1000 + tokens)
    # A slice of padded heads, as the attention output reaches the projection.
    heads = torch.randn(tokens, 16 * groups, 256, device="cuda", dtype=torch.bfloat16)
    x = heads[:, : 8 * groups].reshape(tokens, groups, -1)
    # Module weights are parameters, which still require grad outside serving.
    weight = torch.nn.Parameter(
        torch.randn(groups, 384, 2048, device="cuda", dtype=torch.bfloat16)
    )
    expected = torch.einsum("tgd,grd->tgr", x, weight)

    result = grouped_bf16_projection(x, weight, None, "torch")
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    # Token-major rows let the caller flatten the groups without a copy.
    assert result.is_contiguous()

    out = torch.full(expected.shape, float("nan"), device="cuda", dtype=torch.bfloat16)
    assert grouped_bf16_projection(x, weight, out, "torch") is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# DeepSeek V4.1 wo_a under attention DP: 8 groups of K 4,096 -> N 1,024 a
# rank, x token-major [M, 8, 4,096] as the attention output reaches it. Rows:
# every count to 128, the DEP8 decode passes (6 rows a request at 64, 75, 84
# and 100 requests), 1,024, and two Mix passes' prompt rows.
_WO_A_GROUPS, _WO_A_N, _WO_A_K = 8, 1024, 4096
_WO_A_ROWS = [*range(1, 129), 384, 450, 504, 600, 1024, 22408, 31083]
_WO_A_GRAPH_ROWS = [*range(1, 9), 64, 128, 384, 450, 504, 600, 1024]
_WO_A_SEEDS = (0, 1, 2)


def _wo_a_operands(tokens, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    rows = torch.randn(
        tokens,
        _WO_A_GROUPS * _WO_A_K,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        _WO_A_GROUPS,
        _WO_A_N,
        _WO_A_K,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    return rows.view(tokens, _WO_A_GROUPS, _WO_A_K), weight


def _nan_out(tokens):
    return torch.full(
        (tokens, _WO_A_GROUPS, _WO_A_N),
        float("nan"),
        device="cuda",
        dtype=torch.bfloat16,
    )


def _row_mismatches(x, weight, copied, direct):
    """Rows whose bytes differ (unwritten rows stay NaN), with the error of
    each form against an FP32 reference on those rows."""
    tokens = x.shape[0]
    a = copied.view(tokens, -1).view(torch.int16)
    b = direct.view(tokens, -1).view(torch.int16)
    rows = (a != b).any(1).nonzero().flatten()
    if rows.numel() == 0:
        return None
    reference = torch.einsum("tgd,grd->tgr", x[rows].float(), weight.float()).reshape(
        rows.numel(), -1
    )
    return {
        "rows": rows.numel(),
        "first_rows": rows[:8].tolist(),
        "copy_max_abs_err": (copied[rows].reshape(rows.numel(), -1).float() - reference)
        .abs()
        .max()
        .item(),
        "direct_max_abs_err": (
            direct[rows].reshape(rows.numel(), -1).float() - reference
        )
        .abs()
        .nan_to_num(float("inf"))
        .max()
        .item(),
    }


@requires_cuda
@pytest.mark.parametrize("tokens", _WO_A_ROWS)
def test_bmm_into_group_strided_out_matches_contiguous_result_bitwise(tokens):
    """The copy-free form writes the AMD copy form's bytes at wo_a's shape.

    The regression for dropping the copy in ``torch_grouped_bf16_projection``:
    PyTorch 2.14.0+rocm7.2's bmm wrote wrong rows into the group-strided out
    at 2-8 rows of 8 groups.
    """
    from tokenspeed_kernel.numerics.torch.gemm import (
        grouped_bf16_bmm_copy,
        grouped_bf16_bmm_direct,
    )

    failures = {}
    for seed in _WO_A_SEEDS:
        x, weight = _wo_a_operands(tokens, seed)
        copied = grouped_bf16_bmm_copy(x, weight, _nan_out(tokens))
        direct = grouped_bf16_bmm_direct(x, weight, _nan_out(tokens))
        mismatch = _row_mismatches(x, weight, copied, direct)
        if mismatch is not None:
            failures[seed] = mismatch
    assert not failures, (
        f"torch {torch.__version__}: bmm into the group-strided out differs "
        f"from the contiguous result at {tokens} rows: {failures}"
    )


@requires_cuda
@pytest.mark.parametrize("tokens", _WO_A_GRAPH_ROWS)
def test_bmm_into_group_strided_out_in_graph_replay(tokens):
    """As above, with both forms captured in one graph and replayed, as the
    decode pass runs wo_a."""
    from tokenspeed_kernel.numerics.torch.gemm import (
        grouped_bf16_bmm_copy,
        grouped_bf16_bmm_direct,
    )

    x, weight = _wo_a_operands(tokens, _WO_A_SEEDS[0])
    copied, direct = _nan_out(tokens), _nan_out(tokens)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        grouped_bf16_bmm_copy(x, weight, copied)
        grouped_bf16_bmm_direct(x, weight, direct)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped_bf16_bmm_copy(x, weight, copied)
        grouped_bf16_bmm_direct(x, weight, direct)
    for seed in _WO_A_SEEDS:
        fresh_x, fresh_weight = _wo_a_operands(tokens, seed)
        x.copy_(fresh_x)
        weight.copy_(fresh_weight)
        copied.fill_(float("nan"))
        direct.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        mismatch = _row_mismatches(x, weight, copied, direct)
        assert mismatch is None, (
            f"torch {torch.__version__}: graph replay of bmm into the "
            f"group-strided out differs at {tokens} rows, seed {seed}: {mismatch}"
        )


@pytest.mark.parametrize(
    ("version", "broken"),
    [
        ("2.15.0+rocm10.2.0", False),  # TokenSpeed's serving stack, verified above
        ("2.15.1+rocm10.2.0", False),
        ("2.16.0", False),
        ("2.14.0+rocm7.2", True),  # the build that wrote wrong rows
        ("2.14.1+rocm7.2.1", True),
        ("2.15.0a0+git1234567", True),  # a 2.15 pre-release keeps the copy
    ],
)
def test_copy_gate_reads_the_installed_torch_version(version, broken):
    from tokenspeed_kernel.numerics.torch import gemm

    assert gemm._bmm_group_strided_out_broken(version) is broken
    assert gemm._BMM_GROUP_STRIDED_OUT_BROKEN is gemm._bmm_group_strided_out_broken(
        torch.__version__
    )


@pytest.mark.parametrize(
    ("is_amd", "broken", "form"),
    [
        (True, True, "copy"),
        (True, False, "direct"),
        (False, True, "direct"),
        (False, False, "direct"),
    ],
)
def test_registration_drops_the_copy_unless_amd_torch_needs_it(
    monkeypatch, is_amd, broken, form
):
    """The registration's choice of body, on CPU tensors: the copy only on AMD
    with a torch whose bmm into the group-strided out is broken; both bodies
    give the einsum's values."""
    from types import SimpleNamespace

    from tokenspeed_kernel.numerics.torch import gemm

    calls = []
    for name in ("copy", "direct"):
        body = getattr(gemm, f"grouped_bf16_bmm_{name}")
        monkeypatch.setattr(
            gemm,
            f"grouped_bf16_bmm_{name}",
            lambda x, weight, out, name=name, body=body: (
                calls.append(name) or body(x, weight, out)
            ),
        )
    monkeypatch.setattr(
        gemm, "current_platform", lambda: SimpleNamespace(is_amd=is_amd)
    )
    monkeypatch.setattr(gemm, "_BMM_GROUP_STRIDED_OUT_BROKEN", broken)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(5, 2, 16, generator=generator).to(torch.bfloat16)
    weight = torch.randn(2, 8, 16, generator=generator).to(torch.bfloat16)

    out = gemm.torch_grouped_bf16_projection(x, weight, None)

    assert calls == [form]
    assert out.shape == (5, 2, 8) and out.is_contiguous()
    torch.testing.assert_close(
        out, torch.einsum("tgd,grd->tgr", x.float(), weight.float()).bfloat16()
    )
