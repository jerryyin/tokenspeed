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

"""The router top-k writing Gluon Petit's expert slots, on one GFX950 GPU.

``moe_topk(..., route_remap=(dispatch, salt))`` (DeepSeek V4.1 under
TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1) maps the router's logical ids to the
placement's slots in the top-k's own launch: the Triton top-k, the Gluon
top-k and the Gluon router GEMV + top-k write
``dispatch_topk_ids_hashed(ids, dispatch, salt)`` in their epilogue. Each must
equal the current path bit for bit: the same top-k without the remap, then the
separate replica-choice launch (``dispatch_topk_ids_hashed``, a placement with
replicas) or the static map's clamp and gather (a permutation:
``_routable_logical_ids`` and ``_topk_ids_logical_to_physical_static`` of the
runtime), with the same weights. Seeded inputs cover the served shapes: 0 to
600 rows a rank (decode and prefill rows, the router GEMV's 1-128), 384
experts top-6 with the correction bias or hash routing, FP32 and BF16 logits,
FP32 and BF16 weights, the 416-slot placement with 32 replicas and a 384-slot
permutation, a non-finite filler row, ties, and a CUDA graph replayed with new
logits.
"""

import pytest
import torch
from utils import is_cdna4

if not (torch.cuda.is_available() and is_cdna4()):
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import (  # noqa: E402
    ExpertDispatch,
    dispatch_topk_ids_hashed,
    moe_topk,
    replica_hash_salt,
)
from tokenspeed_kernel_amd.ops.gfx950.moe import (  # noqa: E402
    launch_gluon_sqrt_softplus_topk_gfx950,
)

_EXPERTS, _TOP_K, _HIDDEN = 384, 6, 4096
_ROWS = (0, 1, 2, 5, 6, 7, 31, 64, 127, 128, 129, 300, 466, 582, 600)
_ROUTER_ROWS = (1, 2, 6, 7, 64, 127, 128)
# A salt below 2**31 and one above it (a 32-bit argument and a 64-bit one).
_SALTS = (replica_hash_salt(0, 0), replica_hash_salt(39, 7))


def _replicated(experts: int, slots: int, seed: int) -> ExpertDispatch:
    """A seeded placement of ``experts`` on ``slots`` (the rest replicas of
    seeded hot experts, up to 8 a logical expert), shuffled over the slots."""
    generator = torch.Generator().manual_seed(seed)
    count = torch.ones(experts, dtype=torch.int64)
    hot = torch.randperm(experts, generator=generator)[:8]
    for extra in range(slots - experts):
        count[hot[extra % 8]] += 1
    logical = torch.repeat_interleave(torch.arange(experts), count)
    logical = logical[torch.randperm(slots, generator=generator)]
    replicas = torch.full((experts, int(count.max())), -1, dtype=torch.int32)
    for expert in range(experts):
        found = (logical == expert).nonzero().flatten().to(torch.int32)
        replicas[expert, : found.numel()] = found
    return ExpertDispatch(
        replicas.cuda().contiguous(), count.to(torch.int32).cuda().contiguous()
    )


def _static_map(experts: int, seed: int) -> torch.Tensor:
    """A seeded permutation's static map: logical expert -> its slot (int32)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(experts, generator=generator).to(torch.int32).cuda()


def _placements():
    """name -> (route_remap, the current path's logical-to-slot mapping)."""
    replicated = _replicated(_EXPERTS, 416, 20261215)
    assert replicated.replicas.shape[1] > 1
    assert int(replicated.num_replicas.sum()) == 416
    static = _static_map(_EXPERTS, 20261216)
    # The model's one-column table over the static map (a view of it).
    column = ExpertDispatch(
        static.unsqueeze(1), torch.ones(_EXPERTS, dtype=torch.int32, device="cuda")
    )
    out = {}
    for salt in _SALTS:
        out[f"r32-salt{salt}"] = (
            (replicated, salt),
            lambda ids, s=salt: dispatch_topk_ids_hashed(ids, replicated, s),
        )
    out["permutation"] = (
        (column, 0),
        lambda ids: static[ids.clamp(0, _EXPERTS - 1)].to(ids.dtype),
    )
    return out


_PLACEMENTS = _placements()


def _logits(rows: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(
        rows, _EXPERTS, device="cuda", generator=generator, dtype=torch.float32
    )
    if rows > 2:
        logits[1, :24] = logits[1, 3]  # ties resolve to the lowest expert id
        logits[2] = float("nan")  # a filler row of a padded replay
    return logits.to(dtype)


def _bits(weights: torch.Tensor) -> torch.Tensor:
    """The weights' bit patterns (a filler row's NaN weights included)."""
    return weights.view(torch.int32 if weights.dtype == torch.float32 else torch.int16)


def _check(name, rows, mapped, plain):
    (weights, slots), (plain_weights, ids) = mapped, plain
    remap, current = _PLACEMENTS[name]
    assert slots.dtype == ids.dtype and slots.shape == (rows, _TOP_K)
    assert torch.equal(slots, current(ids)), (name, rows)
    assert weights.dtype == plain_weights.dtype
    assert torch.equal(_bits(weights), _bits(plain_weights)), (name, rows)
    if remap[0].replicas.shape[1] > 1:
        assert torch.equal(
            slots, dispatch_topk_ids_hashed(ids, remap[0], remap[1], tensor_ops=True)
        )


@pytest.mark.parametrize("name", sorted(_PLACEMENTS))
@pytest.mark.parametrize("routing", ["bias", "hash"])
@pytest.mark.parametrize(
    "logits_dtype,weights_dtype",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize(
    "kernel", [None, "triton_sqrt_softplus_topk", "gluon_sqrt_softplus_topk_gfx950"]
)
def test_topk_writes_the_current_paths_slots(
    name, routing, logits_dtype, weights_dtype, kernel
):
    """The unfused router's top-k (as DeepseekV4TopK calls moe_topk: the
    selected kernel, or each top-k kernel by name at the rows it serves)."""
    remap, _ = _PLACEMENTS[name]
    generator = torch.Generator(device="cuda").manual_seed(7)
    bias = torch.randn(_EXPERTS, device="cuda", generator=generator)
    table = torch.randint(
        0, _EXPERTS, (4096, _TOP_K), generator=generator, device="cuda"
    ).to(torch.int32)
    # The Gluon top-k is selected for 1-6 rows; the others serve every count.
    gluon = kernel == "gluon_sqrt_softplus_topk_gfx950"
    rows_served = [r for r in _ROWS if 1 <= r <= 6] if gluon else _ROWS
    for rows in rows_served:
        logits = _logits(rows, logits_dtype, rows)
        if routing == "hash":
            kwargs = dict(
                hash_indices_table=table,
                input_ids=torch.randint(
                    0, 4096, (rows,), generator=generator, device="cuda"
                ).to(torch.int32),
            )
            method = "hash"
        else:
            kwargs, method = dict(correction_bias=bias), "topk"
        common = dict(topk_weights_dtype=weights_dtype, override=kernel, **kwargs)
        args = (logits, _TOP_K, "sqrt_softplus", method, True, 1.0)
        plain = moe_topk(*args, **common)
        mapped = moe_topk(*args, route_remap=remap, **common)
        _check(name, rows, mapped, plain)


@pytest.mark.parametrize("name", sorted(_PLACEMENTS))
@pytest.mark.parametrize("splits", [1, 8])
def test_gluon_topk_launch_writes_the_current_paths_slots(name, splits):
    """The Gluon top-k launch at every row count (the router GEMV hands it
    eight split-K partials), with the correction bias."""
    remap, _ = _PLACEMENTS[name]
    dispatch, salt = remap
    generator = torch.Generator(device="cuda").manual_seed(3)
    bias = torch.randn(_EXPERTS, device="cuda", generator=generator)
    for rows in _ROWS:
        logits = _logits(rows * splits, torch.float32, rows)
        logits = logits.view(splits, rows, _EXPERTS) if splits > 1 else logits
        plain = launch_gluon_sqrt_softplus_topk_gfx950(
            logits, _TOP_K, True, bias, need_scores=False, routed_scaling_factor=1.5
        )
        mapped = launch_gluon_sqrt_softplus_topk_gfx950(
            logits,
            _TOP_K,
            True,
            bias,
            need_scores=False,
            routed_scaling_factor=1.5,
            route_remap=(dispatch.replicas, dispatch.num_replicas, salt),
        )
        _check(name, rows, mapped[:2], plain[:2])


@pytest.mark.parametrize("name", sorted(_PLACEMENTS))
def test_fused_router_writes_the_current_paths_slots(name):
    """The fused router (GEMV and top-k, DeepseekV41MoE._fused_topk_output)
    at its 1-128 rows."""
    remap, _ = _PLACEMENTS[name]
    generator = torch.Generator(device="cuda").manual_seed(11)
    weight = (
        torch.randn(_EXPERTS, _HIDDEN, device="cuda", generator=generator) / 64
    ).to(torch.bfloat16)
    bias = torch.randn(_EXPERTS, device="cuda", generator=generator)
    for rows in _ROUTER_ROWS:
        x = torch.randn(rows, _HIDDEN, device="cuda", generator=generator).to(
            torch.bfloat16
        )
        common = dict(
            hidden_states=x,
            gate_weight=weight,
            correction_bias=bias,
            override="gluon_router_sqrt_softplus_topk_gfx950",
        )
        args = (None, _TOP_K, "sqrt_softplus", "topk", True, 1.0)
        plain = moe_topk(*args, **common)
        mapped = moe_topk(*args, route_remap=remap, **common)
        _check(name, rows, mapped, plain)


@pytest.mark.parametrize("name", sorted(_PLACEMENTS))
@pytest.mark.parametrize("rows", [6, 466, 582])
def test_captured_topk_replays_the_current_paths_slots(name, rows):
    """A CUDA graph of the mapped top-k, replayed with new logits (a decode
    graph's replay), equals the eager current path on those logits."""
    remap, _ = _PLACEMENTS[name]
    generator = torch.Generator(device="cuda").manual_seed(5)
    bias = torch.randn(_EXPERTS, device="cuda", generator=generator)
    logits = _logits(rows, torch.float32, 1)
    args = (logits, _TOP_K, "sqrt_softplus", "topk", True, 1.0)

    def route():
        return moe_topk(*args, correction_bias=bias, route_remap=remap)

    route()  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = route()
    for seed in (2, 3):
        logits.copy_(_logits(rows, torch.float32, seed))
        graph.replay()
        torch.cuda.synchronize()
        plain = moe_topk(*args, correction_bias=bias)
        _check(name, rows, tuple(t.clone() for t in captured), plain)
