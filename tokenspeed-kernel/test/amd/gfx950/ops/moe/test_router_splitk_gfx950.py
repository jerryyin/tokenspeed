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

"""The split-K router gate GEMM on one GFX950 GPU (DeepSeek V4.1 Flash).

``launch_gluon_router_splitk_gemm_gfx950`` writes FP32 k-slice partials of
``x @ gate.T`` (BF16 x [rows, 5120], gate [384, 5120]) that the Triton
sqrt-softplus top-k adds in slice order on load
(``gluon_router_splitk_sqrt_softplus_topk_gfx950``, opt-in by
TOKENSPEED_DSV41_ROUTER_SPLITK=1 at 129-640 rows). It is not bitwise with
the served route (hipBLASLt's ``torch.mm`` with FP32 out, then the top-k on
its logits): the sums run in another order. So:

* the logits (the partials summed in slice order) are within
  ``LOGIT_ATOL`` of FP32 torch and of an FP64 reference, at every row bucket
  and every configuration of the table;
* the top-6 ids (``ids_proof``) on served-shaped inputs (the checkpoint's
  gate statistics: weight std 0.035, bias about 10 +- 0.1; RMS-normalized
  rows; or the checkpoint's own gate, bias and ffn_norm with ``--checkpoint``
  when run as a script) equal the served route's on almost every row, and
  every row where they differ is a near-tie: its 6th and 7th biased scores
  (FP64) lie within ``TIE_MARGIN``.

Run as a script for the proof's numbers (one JSON line a layer and row count):
``python3 test_router_splitk_gfx950.py --checkpoint DIR --layers 5,20,42
--rows 384,470,592,768,1024 --samples 8 [--out FILE]``.
"""

import argparse
import json
import os
import sys

import pytest
import torch

if __name__ != "__main__":
    from utils import is_cdna4

    if not (torch.cuda.is_available() and is_cdna4()):
        pytest.skip("AMD CDNA4 is required", allow_module_level=True)

_EXPERTS, _TOP_K, _HIDDEN, _SCALE = 384, 6, 5120, 1.5
_ROWS = (1, 16, 64, 129, 200, 384, 470, 512, 592, 700, 768, 1000, 1024)
# Largest |split-K logit - reference| allowed: the checkpoint-like inputs'
# logits reach about 6 in magnitude; FP32 sums of 5,120 products in two
# orders differ by a few units in the last place of the partial sums.
LOGIT_ATOL = 5e-5
# Rows whose ids differ from the served route's must be near-ties: their 6th
# and 7th largest biased scores (sqrt(softplus(logit)) + bias, FP64) closer
# than this.
TIE_MARGIN = 1e-4


def _inputs(rows, seed, gate=None, bias=None, norm=None, device="cuda"):
    """Served-shaped router inputs: RMS-normalized BF16 rows (times ``norm``,
    the ffn_norm weight, when given), the gate [384, 5120] BF16 and the
    correction bias [384] FP32 (the checkpoint's when given, else seeded with
    its statistics)."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((rows, _HIDDEN), generator=g, device=device)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    if norm is not None:
        x = x * norm.to(device).float()
    if gate is None:
        gate = torch.randn((_EXPERTS, _HIDDEN), generator=g, device=device) * 0.035
    if bias is None:
        bias = 10.0 + 0.1 * torch.randn((_EXPERTS,), generator=g, device=device)
    return (
        x.to(torch.bfloat16),
        gate.to(device, torch.bfloat16).contiguous(),
        bias.to(device, torch.float32).contiguous(),
    )


def _ordered_sum(partials):
    total = partials[0].clone()
    for split in range(1, partials.shape[0]):
        total += partials[split]
    return total


def _choice64(logits64, bias):
    softplus = torch.where(
        logits64 > 20, logits64, torch.nn.functional.softplus(logits64)
    )
    return softplus.sqrt() + bias.double()


def ids_proof(x, gate, bias):
    """The split-K route against the served route (torch.mm, FP32 out, then
    the Triton top-k) and both against FP64: rows, rows with the same top-6
    set (and the same order), the largest logit errors (abs, relative to the
    largest |logit|) against FP32 torch and FP64, and per differing row its
    FP64 6th-7th biased-score margin."""
    from tokenspeed_kernel.ops.moe._triton.sqrt_softplus_topk import (
        triton_sqrt_softplus_topk,
    )
    from tokenspeed_kernel.ops.moe.gluon import (
        gluon_router_splitk_sqrt_softplus_topk_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe import (
        launch_gluon_router_splitk_gemm_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.router_gemv import router_splitk_config

    rows = x.shape[0]
    partials = launch_gluon_router_splitk_gemm_gfx950(x, gate)
    split_logits = _ordered_sum(partials)
    served_logits = torch.mm(x, gate.t(), out_dtype=torch.float32)
    fp32 = x.float() @ gate.float().t()
    fp64 = x.double() @ gate.double().t()
    new_w, new_ids = gluon_router_splitk_sqrt_softplus_topk_gfx950(
        x, gate, _TOP_K, True, bias, None, None, _SCALE
    )
    old_w, old_ids, _ = triton_sqrt_softplus_topk(
        served_logits, _TOP_K, True, bias, None, None, False, _SCALE, torch.float32
    )
    choice = _choice64(fp64, bias)
    ranked = choice.sort(dim=-1, descending=True).values
    margin = ranked[:, _TOP_K - 1] - ranked[:, _TOP_K]
    ref_ids = choice.topk(_TOP_K, dim=-1).indices
    same_set = (new_ids.long().sort(-1).values == old_ids.long().sort(-1).values).all(
        -1
    )
    same_ref_new = (new_ids.long().sort(-1).values == ref_ids.sort(-1).values).all(-1)
    same_ref_old = (old_ids.long().sort(-1).values == ref_ids.sort(-1).values).all(-1)
    differ = (~same_set).nonzero().flatten().tolist()
    peak = fp64.abs().max().item()
    return {
        "rows": rows,
        "config": list(router_splitk_config(rows)),
        "splits": partials.shape[0],
        "ids_same_set": int(same_set.sum()),
        "ids_same_order": int((new_ids == old_ids).all(-1).sum()),
        "ids_same_as_fp64_new": int(same_ref_new.sum()),
        "ids_same_as_fp64_served": int(same_ref_old.sum()),
        "differing_rows_margin": [float(margin[r]) for r in differ],
        "min_margin_all_rows": float(margin.min()),
        "logit_max_abs_vs_fp32": (split_logits - fp32).abs().max().item(),
        "logit_max_abs_vs_fp64": (split_logits.double() - fp64).abs().max().item(),
        "served_max_abs_vs_fp64": (served_logits.double() - fp64).abs().max().item(),
        "logit_max_rel_vs_fp64": (split_logits.double() - fp64).abs().max().item()
        / peak,
        "max_abs_logit": peak,
        "weights_max_abs_same_set": (
            (new_w - old_w)[same_set & (new_ids == old_ids).all(-1)].abs().max().item()
            if bool((same_set & (new_ids == old_ids).all(-1)).any())
            else 0.0
        ),
    }


def test_router_splitk_rows_from_env() -> None:
    """TOKENSPEED_DSV41_ROUTER_SPLITK: unset, empty or 0 selects no rows; 1
    the rows above the router GEMV's 128 up to 640 (where it measured faster);
    anything else is refused."""
    from tokenspeed_kernel.ops.moe.gluon import (
        ROUTER_SPLITK_ENV,
        router_splitk_rows_from_env,
    )

    assert router_splitk_rows_from_env({}) == frozenset()
    assert router_splitk_rows_from_env({ROUTER_SPLITK_ENV: ""}) == frozenset()
    assert router_splitk_rows_from_env({ROUTER_SPLITK_ENV: "0"}) == frozenset()
    assert router_splitk_rows_from_env({ROUTER_SPLITK_ENV: "1"}) == frozenset(
        range(129, 641)
    )
    for bad in ("2", "on", "true"):
        with pytest.raises(ValueError, match=ROUTER_SPLITK_ENV):
            router_splitk_rows_from_env({ROUTER_SPLITK_ENV: bad})


def test_router_splitk_config_table() -> None:
    """Every bucket's config splits K = 5120 evenly and tiles 384 experts."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.router_gemv import (
        ROUTER_SPLITK_CONFIGS,
        ROUTER_SPLITK_MAX_ROWS,
        router_splitk_config,
        router_splitk_splits,
    )

    bounds = [bound for bound, _ in ROUTER_SPLITK_CONFIGS]
    assert bounds == sorted(bounds) and bounds[-1] == ROUTER_SPLITK_MAX_ROWS
    for _, config in ROUTER_SPLITK_CONFIGS:
        block_m, block_n, block_k, k_iters, waves, xcd_slabs = config
        assert xcd_slabs in (0, 1)
        assert _EXPERTS % block_n == 0 and block_m % 16 == 0
        assert waves in (1, 2, 4, 8) and block_n % (16 * waves) == 0
        assert router_splitk_splits(_HIDDEN, config) * block_k * k_iters == _HIDDEN
    assert router_splitk_config(1) == ROUTER_SPLITK_CONFIGS[0][1]
    assert router_splitk_config(5000) == ROUTER_SPLITK_CONFIGS[-1][1]
    with pytest.raises(ValueError):
        router_splitk_splits(4096, (32, 64, 256, 5, 4, 1))


def _table_configs():
    from tokenspeed_kernel_amd.ops.gfx950.moe.router_gemv import ROUTER_SPLITK_CONFIGS

    return sorted({config for _, config in ROUTER_SPLITK_CONFIGS})


@pytest.mark.parametrize("rows", _ROWS)
def test_router_splitk_partials_sum_to_the_logits(rows: int) -> None:
    """The partials of the row bucket's config, and of every config of the
    table, summed in slice order, are within LOGIT_ATOL of FP32 torch and of
    FP64; rows past ``rows`` of a larger buffer are not written; a strided x
    (a row view of a wider buffer) reads the same."""
    from tokenspeed_kernel_amd.ops.gfx950.moe import (
        launch_gluon_router_splitk_gemm_gfx950,
    )

    x, gate, _ = _inputs(rows, 1000 + rows)
    fp32 = x.float() @ gate.float().t()
    fp64 = x.double() @ gate.double().t()
    # The table's configs, one wave a workgroup over 32 and 64 experts, and
    # the grid without the per-XCD row slabs.
    extra = (
        (32, 64, 128, 5, 1, 1),
        (32, 32, 128, 10, 1, 1),
        (64, 64, 128, 5, 2, 1),
        (32, 64, 128, 5, 4, 0),
        (16, 128, 256, 4, 4, 0),
    )
    for config in (None, *_table_configs(), *extra):
        partials = launch_gluon_router_splitk_gemm_gfx950(x, gate, config)
        logits = _ordered_sum(partials)
        assert (logits - fp32).abs().max().item() <= LOGIT_ATOL, config
        assert (logits.double() - fp64).abs().max().item() <= LOGIT_ATOL, config
    # The gate's shuffled copy (coalesced fragments) gives the same partials.
    from tokenspeed_kernel_amd.ops.gfx950.moe.router_gemv import (
        shuffle_router_gate_gfx950,
        shuffled_router_gate,
    )

    shuffled = shuffle_router_gate_gfx950(gate)
    assert torch.equal(
        shuffled.view(24, 160, 4, 16, 8)[3, 7, 2, 5],
        gate[16 * 3 + 5, 32 * 7 + 16 : 32 * 7 + 24],
    )
    for config in (None, *_table_configs(), *extra):
        assert torch.equal(
            launch_gluon_router_splitk_gemm_gfx950(x, gate, config, shuffled),
            launch_gluon_router_splitk_gemm_gfx950(x, gate, config),
        ), config
    assert shuffled_router_gate(gate) is shuffled_router_gate(gate)
    # A new gate (in a freed gate's storage) gets its own copy, and so does
    # an in-place update.
    other = gate.clone()
    first = shuffled_router_gate(other)
    assert torch.equal(first, shuffled)
    del other
    renewed = gate.clone() * 2
    assert torch.equal(
        shuffled_router_gate(renewed), shuffle_router_gate_gfx950(renewed)
    )
    renewed.mul_(-1)
    assert torch.equal(
        shuffled_router_gate(renewed), shuffle_router_gate_gfx950(renewed)
    )
    wide = torch.zeros((rows, _HIDDEN + 64), dtype=torch.bfloat16, device="cuda")
    wide[:, :_HIDDEN] = x
    strided = launch_gluon_router_splitk_gemm_gfx950(wide[:, :_HIDDEN], gate)
    assert torch.equal(strided, launch_gluon_router_splitk_gemm_gfx950(x, gate))


@pytest.mark.parametrize("rows", (129, 384, 470, 592, 768, 1024))
def test_router_splitk_ids_differ_only_at_near_ties(rows: int) -> None:
    """On served-shaped inputs the split-K route's top-6 set equals the served
    route's (hipBLASLt torch.mm then the Triton top-k) on every row but
    near-ties (the 6th-7th FP64 margin below TIE_MARGIN), with the same
    weights to FP32 rounding where the ids agree in order."""
    for seed in range(4):
        x, gate, bias = _inputs(rows, 7000 + 13 * rows + seed)
        proof = ids_proof(x, gate, bias)
        assert proof["logit_max_abs_vs_fp64"] <= LOGIT_ATOL, proof
        assert all(m <= TIE_MARGIN for m in proof["differing_rows_margin"]), proof
        assert proof["ids_same_set"] >= rows - max(2, rows // 100), proof
        assert proof["weights_max_abs_same_set"] <= 1e-5, proof


def test_router_splitk_selection_and_graph_replay(monkeypatch) -> None:
    """``moe_topk(None, hidden_states=, gate_weight=)`` selects the split-K
    router by name when its rows are on (the registration's traits as
    TOKENSPEED_DSV41_ROUTER_SPLITK=1 sets them), writes the replica slots of a
    route remap in the top-k's launch, and replays in a CUDA graph with new
    inputs."""
    from tokenspeed_kernel.ops.moe import (
        ExpertDispatch,
        dispatch_topk_ids_hashed,
        moe_topk,
        replica_hash_salt,
    )
    from tokenspeed_kernel.ops.moe.gluon import router_splitk_rows_from_env
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel_amd.ops.gfx950.moe import (
        launch_gluon_router_splitk_gemm_gfx950,
    )

    registry = KernelRegistry.get()
    spec = next(
        s
        for s in registry.list_kernels("moe", "router_topk")
        if s.name == "gluon_router_splitk_sqrt_softplus_topk_gfx950"
    )
    monkeypatch.setitem(
        spec.traits,
        "tokens",
        router_splitk_rows_from_env({"TOKENSPEED_DSV41_ROUTER_SPLITK": "1"}),
    )
    registry.clear_cache()
    try:
        rows = 470
        x, gate, bias = _inputs(rows, 31)
        g = torch.Generator(device="cuda").manual_seed(5)
        replicas = torch.full((_EXPERTS, 2), -1, dtype=torch.int32, device="cuda")
        slots = torch.randperm(416, device="cuda", generator=g).to(torch.int32)
        replicas[:, 0] = slots[:_EXPERTS]
        replicas[:32, 1] = slots[_EXPERTS:]
        counts = torch.ones(_EXPERTS, dtype=torch.int32, device="cuda")
        counts[:32] = 2
        dispatch = ExpertDispatch(replicas, counts)
        salt = replica_hash_salt(5, 3)
        args = dict(
            top_k=_TOP_K,
            score_function="sqrt_softplus",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=_SCALE,
            correction_bias=bias,
        )
        weights, ids = moe_topk(None, hidden_states=x, gate_weight=gate, **args)
        logits = _ordered_sum(launch_gluon_router_splitk_gemm_gfx950(x, gate))
        exp_w, exp_ids = moe_topk(logits, override="triton_sqrt_softplus_topk", **args)
        assert torch.equal(ids, exp_ids) and torch.equal(weights, exp_w)
        _, slots_ids = moe_topk(
            None,
            hidden_states=x,
            gate_weight=gate,
            route_remap=(dispatch, salt),
            **args,
        )
        assert torch.equal(slots_ids, dispatch_topk_ids_hashed(exp_ids, dispatch, salt))
        static_x = x.clone()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            moe_topk(None, hidden_states=static_x, gate_weight=gate, **args)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                g_w, g_ids = moe_topk(
                    None, hidden_states=static_x, gate_weight=gate, **args
                )
        torch.cuda.synchronize()
        x2, _, _ = _inputs(rows, 32, gate=gate.float(), bias=bias)
        static_x.copy_(x2)
        graph.replay()
        torch.cuda.synchronize()
        e_w, e_ids = moe_topk(None, hidden_states=x2, gate_weight=gate, **args)
        assert torch.equal(g_ids, e_ids) and torch.equal(g_w, e_w)
    finally:
        registry.clear_cache()


def _checkpoint_layer(directory, layer):
    """The checkpoint's gate weight, correction bias and ffn_norm weight of
    ``layer`` (safetensors, read in place)."""
    from safetensors import safe_open

    with open(os.path.join(directory, "model.safetensors.index.json")) as fh:
        index = json.load(fh)["weight_map"]
    out = {}
    for name in ("ffn.gate.weight", "ffn.gate.bias", "ffn_norm.weight"):
        key = f"layers.{layer}.{name}"
        with safe_open(os.path.join(directory, index[key]), "pt") as fh:
            out[name] = fh.get_tensor(key)
    return out["ffn.gate.weight"], out["ffn.gate.bias"], out["ffn_norm.weight"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the split-K router's ids proof")
    ap.add_argument("--checkpoint", help="DeepSeek-V4.1-Flash directory (else seeded)")
    ap.add_argument("--layers", default="5,20,42")
    ap.add_argument("--rows", default="384,470,592,768,1024")
    ap.add_argument("--samples", type=int, default=8, help="seeded batches a cell")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    lines = []
    for layer in [int(v) for v in a.layers.split(",")]:
        gate = bias = norm = None
        if a.checkpoint:
            gate, bias, norm = _checkpoint_layer(a.checkpoint, layer)
        for rows in [int(v) for v in a.rows.split(",")]:
            cells = []
            for sample in range(a.samples):
                x, g, b = _inputs(
                    rows, 100_000 * layer + 10 * rows + sample, gate, bias, norm
                )
                cells.append(ids_proof(x, g, b))
            margins = [m for c in cells for m in c["differing_rows_margin"]]
            line = {
                "layer": layer,
                "rows": rows,
                "samples": a.samples,
                "checkpoint": bool(a.checkpoint),
                "config": cells[0]["config"],
                "splits": cells[0]["splits"],
                "rows_total": sum(c["rows"] for c in cells),
                "ids_same_set": sum(c["ids_same_set"] for c in cells),
                "ids_same_order": sum(c["ids_same_order"] for c in cells),
                "ids_same_as_fp64_new": sum(c["ids_same_as_fp64_new"] for c in cells),
                "ids_same_as_fp64_served": sum(
                    c["ids_same_as_fp64_served"] for c in cells
                ),
                "differing_rows": len(margins),
                "max_differing_margin": max(margins) if margins else None,
                "min_margin_all_rows": min(c["min_margin_all_rows"] for c in cells),
                "logit_max_abs_vs_fp32": max(c["logit_max_abs_vs_fp32"] for c in cells),
                "logit_max_abs_vs_fp64": max(c["logit_max_abs_vs_fp64"] for c in cells),
                "served_max_abs_vs_fp64": max(
                    c["served_max_abs_vs_fp64"] for c in cells
                ),
                "logit_max_rel_vs_fp64": max(c["logit_max_rel_vs_fp64"] for c in cells),
                "max_abs_logit": max(c["max_abs_logit"] for c in cells),
                "weights_max_abs_same_order": max(
                    c["weights_max_abs_same_set"] for c in cells
                ),
            }
            lines.append(json.dumps(line))
            print(lines[-1], flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
