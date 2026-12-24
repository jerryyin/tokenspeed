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

"""Benchmark generators for DeepSeek V4.1 compressed sparse attention.

The generators mirror the V4.1 attention backend: packed page-planar SWA,
global and index caches, a 128-token sliding window, up to 512 compressed rows
selected per query, and the indexer that selects them. Selected rows are spread
evenly over each query's visible history, which matches the selection width and
gather footprint of a real top-k without depending on model weights.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.benchmark.graph import PreparedInvocation
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
    PreparedBenchmark,
    PreparedValidation,
    ValidationInvocation,
)
from tokenspeed_kernel.benchmark.validation import (
    OutputValidationSpec,
    ValidationOutcome,
    set_output_validator,
)
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, load_builtin_kernels
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "VALIDATION_TOLERANCES",
    "index_topk_inputs",
    "prepare_dsv41_q_norm_swa_scatter",
    "reference_selected_attention",
    "parse_prefill_requests",
    "prefill_batch_layout",
    "prepare_dsv41_cache_gather",
    "prepare_dsv41_cache_insert",
    "prepare_dsv41_index_topk",
    "prepare_dsv41_selected_attention",
    "prepare_dsv41_dense_prefill",
]


_IMPLEMENTED_MODEL_PROFILES = frozenset({"dsv41_flash_tp4"})
_IMPLEMENTED_COMPRESS_RATIOS = frozenset({0, 1, 2})
_IMPLEMENTED_SELECTIONS = frozenset({"full", "full_candidates", "reindex"})
_HEAD_DIM = 512
_INDEX_HEAD_DIM = 128
_PAGE_ROWS = 64
_ROW_BYTES = {
    "swa": 528,
    "global": 288,
    "index": 68,
    "swa_e4m3": 512,
    "global_e4m3": 512,
}
_ROW_DIMS = {
    "swa": _HEAD_DIM,
    "global": _HEAD_DIM,
    "index": _INDEX_HEAD_DIM,
    "swa_e4m3": _HEAD_DIM,
    "global_e4m3": _HEAD_DIM,
}
# The selected attention's cache rows: the checkpoint's V4.1 rows, or E4M3
# rows at unit scale (TOKENSPEED_DSV41_KV_E4M3=1's format; the gfx950 FP8
# mode reads them in place) for the SWA and global caches alike.
_SELECTED_CACHE_FORMATS = {
    "v41": ("swa", "global"),
    "e4m3": ("swa_e4m3", "global_e4m3"),
}
# Rows quantized per cache_scatter launch while filling a cache.
_FILL_CHUNK_ROWS = 1 << 16
# The backend's decode indexer tile and score tile.
_DECODE_QUERY_TILE = 256
_SCORE_CHUNK_SIZE = 256


@dataclass(frozen=True)
class _DSV41Config:
    model_profile: str
    local_heads: int
    swa_window: int
    index_topk: int
    index_heads: int
    candidate_block_size: int
    candidate_topk_blocks: int

    @property
    def softmax_scale(self) -> float:
        return _HEAD_DIM**-0.5

    @property
    def index_weight_scale(self) -> float:
        return _INDEX_HEAD_DIM**-0.5 * self.index_heads**-0.5


def _invalid(message: str) -> BenchmarkCaseError:
    return BenchmarkCaseError(BenchmarkStatus.INVALID_CASE, message)


def _implemented_value(name: str, value: object, implemented: Collection[object]):
    if value not in implemented:
        accepted = ", ".join(str(item) for item in sorted(implemented))
        raise _invalid(f"Implemented DSV4.1 {name} values: {accepted}")
    return value


def _positive(parameters: dict[str, Any], name: str) -> int:
    value = parameters[name]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise _invalid(f"DSV4.1 {name} must be a positive integer")
    return value


def _nonnegative(parameters: dict[str, Any], name: str) -> int:
    value = parameters[name]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise _invalid(f"DSV4.1 {name} must be a nonnegative integer")
    return value


def _resolve_config(request: BenchmarkRequest) -> _DSV41Config:
    parameters = request.parameters
    config = _DSV41Config(
        model_profile=_implemented_value(
            "model_profile", parameters["model_profile"], _IMPLEMENTED_MODEL_PROFILES
        ),
        local_heads=_positive(parameters, "local_heads"),
        swa_window=_positive(parameters, "swa_window"),
        index_topk=_positive(parameters, "index_topk"),
        index_heads=_positive(parameters, "index_heads"),
        candidate_block_size=_positive(parameters, "candidate_block_size"),
        candidate_topk_blocks=_positive(parameters, "candidate_topk_blocks"),
    )
    if config.candidate_block_size != 8:
        raise _invalid("DSV4.1 candidate_block_size must be 8")
    return config


def _common_parameters(config: _DSV41Config) -> dict[str, object]:
    return {
        "model_profile": config.model_profile,
        "local_heads": config.local_heads,
        "head_dim": _HEAD_DIM,
        "swa_window": config.swa_window,
        "index_topk": config.index_topk,
        "index_heads": config.index_heads,
        "index_head_dim": _INDEX_HEAD_DIM,
        "candidate_block_size": config.candidate_block_size,
        "candidate_topk_blocks": config.candidate_topk_blocks,
    }


# Correctness references and tolerances, per case kind. Each reference is the
# one its kernel tests check against (the files named), at their tolerances:
# - selected attention (decode, and the prefill op): the gathered rows
#   (cache_gather) attended by the registered torch reference
#   torch_dsv41_dense_attention, with rope_inplace on the query before and on
#   the output after; test_gluon_dsv41_selected.py checks the gfx950 kernels
#   against the same gather-softmax at rtol 0.008, atol 0.004.
# - indexer top-k: the selected rows' scores against the top scores of the
#   portable index_score (reference rounding), each row's length exact;
#   test_attention_dsv41_index_scan.py (_check) at rtol = atol = 2e-2.
# - q-norm + SWA writer: the separate rmsnorm_quantize_fp8_group32 and
#   swa_rope_scatter, bit for bit (the fused op's contract;
#   test_rmsnorm_fp8_group32.py).
VALIDATION_TOLERANCES = {
    "selected_attention": {"atol": 0.004, "rtol": 0.008},
    # FP8 operands (the eight-wave kernel's FP8 mode, the E4M3 prefill
    # workspace): q, P (and V4.1 rows' K, V) rounded to E4M3, so an
    # elementwise BF16 bound does not apply; their kernel tests' bound instead:
    # every (token, head) row's cosine to the reference and the relative
    # Frobenius error of the whole output.
    "selected_attention_fp8": {"min_cosine": 0.99, "max_relative_error": 0.1},
    # The BF16 output's tolerance plus one E4M3 rounding (2**-4 relative).
    "selected_attention_mxfp8": {"atol": 0.004, "rtol": 0.075},
    "index_topk": {"atol": 2e-2, "rtol": 2e-2},
    "q_norm_swa_scatter": {"atol": 0.0, "rtol": 0.0},
}


def _validation_config(
    parameters: dict[str, Any], kind: str
) -> dict[str, float | int] | None:
    """The case's ``validation`` (``runs``, default 1; the kind's tolerances,
    ``atol`` and ``rtol`` or for the FP8 attention ``min_cosine`` and
    ``max_relative_error``, default its ``VALIDATION_TOLERANCES``; for the indexer
    ``query_rows``, checking only the last that many query rows, the ones
    that see the most history, where scoring every row of a prefill chunk's
    whole history in the reference would be too large), or None without
    one."""
    raw = parameters.get("validation")
    if raw is None:
        return None
    keys = (
        {"runs"}
        | set(VALIDATION_TOLERANCES[kind])
        | ({"query_rows"} if kind == "index_topk" else set())
    )
    if not isinstance(raw, dict) or set(raw) - keys:
        raise _invalid(f"DSV4.1 validation takes {', '.join(sorted(keys))}")
    runs = raw.get("runs", 1)
    if not isinstance(runs, int) or isinstance(runs, bool) or runs < 1:
        raise _invalid("DSV4.1 validation runs must be a positive integer")
    config: dict[str, float | int] = {"runs": runs}
    if "query_rows" in raw:
        rows = raw["query_rows"]
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
            raise _invalid("DSV4.1 validation query_rows must be a positive integer")
        config["query_rows"] = rows
    for name, default in VALIDATION_TOLERANCES[kind].items():
        value = raw.get(name, default)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise _invalid(f"DSV4.1 validation {name} must be a nonnegative number")
        config[name] = float(value)
    return config


def _no_reference(parameters: dict[str, Any], what: str) -> None:
    """Refuse ``validation`` for a case kind without a reference here."""
    if parameters.get("validation") is not None:
        raise _invalid(f"DSV4.1 {what} has no correctness reference in this bench")


def _prepared_validation(
    config: dict[str, float | int] | None,
    prepare_run,
    validators: tuple[str, ...] = ("close",),
) -> PreparedValidation | None:
    if config is None:
        return None
    tolerances = {
        name: value
        for name, value in config.items()
        if name not in ("runs", "query_rows")
    }
    if "min_cosine" in tolerances:
        validators = ("dsv41_fp8_attention",) * len(validators)
    return PreparedValidation(
        output_specs=tuple(
            OutputValidationSpec(validator, tolerances) for validator in validators
        ),
        runs=int(config["runs"]),
        prepare_run=prepare_run,
    )


def reference_selected_attention(
    q: torch.Tensor,
    segments: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]],
    attn_sink: torch.Tensor,
    softmax_scale: float,
    positions: torch.Tensor | None = None,
    query_cos_sin: torch.Tensor | None = None,
    out_cos_sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """The selected attention's reference output, BF16 ``[T, H, 512]``.

    ``segments`` holds ``(cache, slots, lens, cache_format)`` per field (SWA,
    then global): each query reads ``slots[t, :lens[t]]`` of the field,
    skipping negative or out-of-range slots. The rows are dequantized with
    ``cache_gather`` and attended by the registered torch reference
    ``torch_dsv41_dense_attention``; ``query_cos_sin`` rotates a copy of the
    query first and ``out_cos_sin`` the output after (``rope_inplace``).
    """
    from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
        torch_dsv41_dense_attention,
    )
    from tokenspeed_kernel.ops.attention import dsv41

    q = q.clone()
    if query_cos_sin is not None:
        dsv41.rope_inplace(q, positions, query_cos_sin, None)
    parts, masks = [], []
    for cache, slots, lens, fmt in segments:
        slots = slots.long()
        parts.append(dsv41.cache_gather(cache, slots.clamp_min(0), fmt, None))
        column = torch.arange(slots.shape[1], device=slots.device)
        masks.append(
            (column[None, :] < lens[:, None])
            & (slots >= 0)
            & (slots < cache.shape[0] * _PAGE_ROWS)
        )
    rows = torch.cat(parts, dim=1)
    valid = torch.cat(masks, dim=1)
    width = rows.shape[1]
    # Each query's valid rows first, in field order; the rest past its length.
    order = torch.sort((~valid).to(torch.int8), dim=1, stable=True).indices
    base = torch.arange(q.shape[0], device=q.device)[:, None] * width
    out, _ = torch_dsv41_dense_attention(
        q,
        rows.reshape(-1, _HEAD_DIM),
        base + order,
        valid.sum(dim=1),
        attn_sink,
        softmax_scale,
    )
    if out_cos_sin is not None:
        dsv41.rope_inplace(out, positions, out_cos_sin, None)
    return out


def _validate_topk_scores(spec: OutputValidationSpec, data: tuple) -> ValidationOutcome:
    """Selected rows against reference scores, as the indexer tests check:
    each row's length is its count of finite scores capped at the width, its
    ids are distinct, ascending, in range and -1 past the length, and their
    scores sorted match the top scores sorted within ``atol``/``rtol``.
    ``actual`` is ``(ids, lengths)``, ``expected`` the scores ``[T, columns]``
    (``-inf`` where a row cannot select)."""
    atol, rtol = float(spec.kwargs["atol"]), float(spec.kwargs["rtol"])
    worst = 0.0
    for run, datum in enumerate(data):
        ids, lengths = datum.actual
        scores = datum.expected
        width = ids.shape[1]
        want = torch.minimum(
            torch.isfinite(scores).sum(dim=1),
            torch.full_like(lengths.long(), width),
        )
        if not torch.equal(lengths.long(), want):
            bad = int((lengths.long() != want).nonzero()[0])
            return ValidationOutcome(
                False,
                f"run={run} row={bad} length {int(lengths[bad])} != {int(want[bad])}",
            )
        column = torch.arange(width, device=ids.device)
        live = column[None, :] < want[:, None]
        chosen = ids.long()
        if bool(((chosen != -1) & ~live).any()) or bool(
            ((chosen < 0) | (chosen >= scores.shape[1]))[live].any()
        ):
            return ValidationOutcome(False, f"run={run} ids out of range or not -1")
        ascending = chosen[:, 1:] > chosen[:, :-1]
        if bool((~ascending & live[:, 1:]).any()):
            return ValidationOutcome(False, f"run={run} ids not strictly ascending")
        got = (
            torch.where(live, scores.gather(1, chosen.clamp_min(0)), -torch.inf)
            .sort(dim=1, descending=True)
            .values
        )
        top = scores.topk(min(width, scores.shape[1]), dim=1).values
        top = torch.where(live[:, : top.shape[1]], top, -torch.inf)
        got = got[:, : top.shape[1]]
        finite = torch.isfinite(top)
        if not torch.equal(finite, torch.isfinite(got)):
            return ValidationOutcome(False, f"run={run} selected a masked row")
        diff = (got - top).abs()[finite]
        bound = (atol + rtol * top.abs())[finite]
        if bool((diff > bound).any()):
            return ValidationOutcome(
                False, f"run={run} max score gap {float(diff.max()):.6e}"
            )
        worst = max(worst, float(diff.max()) if diff.numel() else 0.0)
    return ValidationOutcome(True, f"runs={len(data)} max_score_gap={worst:.6e}")


set_output_validator("dsv41_topk_scores", _validate_topk_scores)


def _validate_fp8_attention(
    spec: OutputValidationSpec, data: tuple
) -> ValidationOutcome:
    """An FP8-operand attention output against its reference, as the FP8
    kernels' tests hold it: every (token, head) row's cosine at least
    ``min_cosine`` where the reference row is nonzero, rows the reference
    leaves zero (no key) zero, and the whole output's relative Frobenius error
    at most ``max_relative_error``."""
    min_cosine = float(spec.kwargs["min_cosine"])
    max_relative = float(spec.kwargs["max_relative_error"])
    worst_cosine, worst_relative = 1.0, 0.0
    for run_index, datum in enumerate(data):
        actual, expected = datum.actual, datum.expected
        if not isinstance(actual, torch.Tensor) or not isinstance(
            expected, torch.Tensor
        ):
            return ValidationOutcome(False, f"run={run_index} needs tensor outputs")
        if actual.shape != expected.shape:
            return ValidationOutcome(
                False,
                f"run={run_index} shape {tuple(actual.shape)} != "
                f"{tuple(expected.shape)}",
            )
        a = actual.double().reshape(-1, actual.shape[-1])
        e = expected.double().reshape(-1, expected.shape[-1])
        if not bool(torch.isfinite(a).all()):
            return ValidationOutcome(False, f"run={run_index} non-finite output")
        e_norm = e.norm(dim=-1)
        a_norm = a.norm(dim=-1)
        live = e_norm > 0
        if bool((a_norm[~live] > 0).any()):
            return ValidationOutcome(
                False, f"run={run_index} rows without a key are not zero"
            )
        if bool(live.any()):
            cosine = (a[live] * e[live]).sum(-1) / (
                a_norm[live] * e_norm[live]
            ).clamp_min(1e-300)
            worst_cosine = min(worst_cosine, float(cosine.min()))
        total = float(e.norm())
        if total > 0:
            worst_relative = max(worst_relative, float((a - e).norm()) / total)
    passed = worst_cosine >= min_cosine and worst_relative <= max_relative
    return ValidationOutcome(
        passed,
        f"worst_row_cosine={worst_cosine:.6f} (>= {min_cosine}) "
        f"relative_error={worst_relative:.6f} (<= {max_relative})",
    )


set_output_validator("dsv41_fp8_attention", _validate_fp8_attention)


def _select(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    mode: str,
    signature_roles: dict[str, torch.dtype],
    traits: dict[str, object],
    family: str = "attention",
    solution: str | None = None,
) -> tuple[KernelSpec, Any]:
    load_builtin_kernels()
    signature = format_signature(
        **{role: dense_tensor_format(dtype) for role, dtype in signature_roles.items()}
    )
    try:
        selected = select_kernel(
            family,
            mode,
            signature,
            platform=platform,
            traits=traits,
            solution=request.solution if solution is None else solution,
            override=request.registration,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error
    spec = KernelRegistry.get().get_by_name(selected.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {selected.name!r} is not available",
        )
    return spec, selected


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _randn(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)


def _filled_cache(
    cache_format: str,
    rows: int,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    """Return a packed ``[pages, 64, row_bytes]`` field with ``rows`` valid rows.

    Rows are quantized from random BF16 vectors with the cache codec, so every
    stored byte is a value the attention kernels can meet in serving.
    """
    from tokenspeed_kernel.ops.attention import dsv41

    pages = max(1, math.ceil(rows / _PAGE_ROWS))
    cache = torch.zeros(
        (pages, _PAGE_ROWS, _ROW_BYTES[cache_format]),
        dtype=torch.uint8,
        device="cuda",
    )
    for start in range(0, rows, _FILL_CHUNK_ROWS):
        stop = min(start + _FILL_CHUNK_ROWS, rows)
        values = _randn((stop - start, _ROW_DIMS[cache_format]), generator=generator)
        slots = torch.arange(start, stop, dtype=torch.int64, device="cuda")
        dsv41.cache_scatter(values, cache, slots, cache_format)
    return cache


def spread_rows(visible: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ``min(width, visible)`` distinct rows spread over each history.

    Args:
        visible: Integer ``[T]`` visible row counts.
        width: Selection capacity.

    Returns:
        Position-sorted int32 ``[T, width]`` logical rows padded with -1, and
        int32 ``[T]`` selected counts.
    """
    visible = visible.to(torch.int64).clamp_min(0)
    lens = visible.clamp_max(width)
    column = torch.arange(width, dtype=torch.int64, device=visible.device)
    # floor(j * visible / lens) is strictly increasing in j when visible >= lens.
    rows = column[None, :] * visible[:, None] // lens.clamp_min(1)[:, None]
    rows = rows.masked_fill(column[None, :] >= lens[:, None], -1)
    return rows.to(torch.int32), lens.to(torch.int32)


def pad_query_rows(x: torch.Tensor, rows: int, fill: int | float) -> torch.Tensor:
    """Append ``fill`` rows to ``x`` up to ``rows`` leading rows.

    A captured decode graph replays its bucket's row count: the rows past the
    live batch keep empty selections (zero lengths, -1 slots).
    """
    if rows < x.shape[0]:
        raise ValueError("padded rows must cover the live rows")
    pad = x.new_full((rows - x.shape[0], *x.shape[1:]), fill)
    return torch.cat((x, pad), dim=0)


def served_rows(
    batch: int,
    q_len_per_req: int,
    graph_batch: int,
    live_rows: object = None,
    query_rows: object = None,
) -> tuple[int, int]:
    """Return ``(live, launched)`` query rows of a selected-attention call.

    ``live_rows`` (default every row of the ``batch`` requests) keeps only the
    first rows of the last request live, so a row count that is not a
    multiple of ``q_len_per_req`` (a served mean such as 539) can be timed;
    it must leave each of the ``batch`` requests at least one live row.
    ``query_rows`` (default ``graph_batch * q_len_per_req``) is the launched
    row count, any integer >= ``live``; it excludes a ``graph_batch`` other
    than ``batch``.
    """
    tokens = batch * q_len_per_req
    if live_rows is None:
        live = tokens
    elif (
        not isinstance(live_rows, int)
        or isinstance(live_rows, bool)
        or not (batch - 1) * q_len_per_req < live_rows <= tokens
    ):
        raise _invalid(
            "DSV4.1 live_rows must be an integer in "
            "((batch - 1) * q_len_per_req, batch * q_len_per_req]"
        )
    else:
        live = live_rows
    if query_rows is None:
        launched = max(graph_batch * q_len_per_req, live)
    elif graph_batch != batch:
        raise _invalid("DSV4.1 query_rows and graph_batch are exclusive")
    elif (
        not isinstance(query_rows, int)
        or isinstance(query_rows, bool)
        or query_rows < live
    ):
        raise _invalid("DSV4.1 query_rows must be an integer >= the live rows")
    else:
        launched = query_rows
    return live, launched


def fit_query_rows(
    x: torch.Tensor, live: int, launched: int, fill: int | float
) -> torch.Tensor:
    """Rows of ``x`` past ``live`` set to ``fill``, then cut or padded with
    ``fill`` to ``launched`` leading rows (a captured bucket's empty rows)."""
    x = x.clone()
    x[live:] = fill
    if launched <= x.shape[0]:
        return x[:launched].contiguous()
    return pad_query_rows(x, launched, fill)


def _query_positions(
    batch: int, q_len_per_req: int, context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if context_length < q_len_per_req:
        raise _invalid("DSV4.1 context_length must cover the query tokens")
    offsets = torch.arange(q_len_per_req, dtype=torch.int64, device="cuda")
    positions = (context_length - q_len_per_req + offsets).repeat(batch)
    requests = torch.arange(batch, dtype=torch.int64, device="cuda")
    return positions, requests.repeat_interleave(q_len_per_req)


def _request_positions(
    contexts: list[int], q_len_per_req: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each request's last ``q_len_per_req`` positions of its context, and
    each query row's request index."""
    if min(contexts) < q_len_per_req:
        raise _invalid("DSV4.1 context_length must cover the query tokens")
    offsets = torch.arange(q_len_per_req, dtype=torch.int64, device="cuda")
    ctx = torch.tensor(contexts, dtype=torch.int64, device="cuda")
    positions = (ctx[:, None] - q_len_per_req + offsets[None, :]).reshape(-1)
    requests = torch.arange(
        len(contexts), dtype=torch.int64, device="cuda"
    ).repeat_interleave(q_len_per_req)
    return positions, requests


def _takes_query_table(kernel) -> bool:
    """Whether a ``dsv41_selected_attention_rope`` registration takes the
    query's RoPE table (``query_cos_sin``, main's contract)."""
    import inspect

    try:
        parameters = inspect.signature(getattr(kernel, "impl", kernel)).parameters
    except (TypeError, ValueError):
        return False
    return "query_cos_sin" in parameters


_SELECTED_KERNELS = ("default", "waves", "fp8")


def _with_selected_kernel(
    registration: str,
    invoke,
    kind: str,
    fp8_early_loads: bool = False,
    fp8_branch_dma: bool = False,
):
    """``invoke`` with every switch of the gfx950 selected attention held, so a
    case times the kernel it names whatever the launcher's defaults and the
    environment say: ``kind`` "default" the four-wave kernel (the launch with
    the eight-wave kernel off; on any other registration ``invoke`` itself),
    "waves" the eight-wave kernel's BF16 mode, "fp8" its FP8 operand mode with
    the early loads and branch-chosen tile DMAs as ``fp8_early_loads`` and
    ``fp8_branch_dma`` say.

    Only the gfx950 registrations have the eight-wave kernel; "waves" and
    "fp8" on any other registration are not applicable. The switches are held
    while the call launches, so an eager warmup and a graph capture both
    record the chosen kernel.
    """
    gfx950 = registration.endswith("_gfx950")
    if kind == "default" and not gfx950:
        return invoke
    if not gfx950:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"selected_kernel '{kind}' needs a gfx950 registration, not {registration}",
        )
    try:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected import (
            use_selected_fp8,
            use_selected_fp8_branch_dma,
            use_selected_fp8_early_loads,
            use_selected_waves,
        )
    except ImportError as error:
        # A tree without the eight-wave kernel (main) has one gfx950 kernel:
        # "default" is the registration's own call.
        if kind == "default":
            return invoke
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"selected_kernel '{kind}' needs the gfx950 eight-wave selected "
            "attention's switches, which this tree does not have",
        ) from error

    def invoke_held() -> object:
        with use_selected_waves(kind != "default"), use_selected_fp8(
            kind == "fp8"
        ), use_selected_fp8_early_loads(fp8_early_loads), use_selected_fp8_branch_dma(
            fp8_branch_dma
        ):
            return invoke()

    return invoke_held


def prepare_dsv41_selected_attention(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one paged V4.1 decode/verify attention call.

    Each query attends to its 128-token SWA window and, for compressed layers
    (``compress_ratio`` 1 or 2), up to ``index_topk`` global rows. Every
    request keeps its window in a page-aligned ring of the SWA field and its
    compressed history in a separate global field, as the LCM groups do.

    Optional parameters shape the call as a serving decode step makes it:
    ``output_rope`` (default false) calls ``dsv41_selected_attention_rope``,
    which also applies the inverse RoPE to the output (CDNA4 decode does);
    ``graph_batch`` (default ``batch``) pads the query rows to a captured
    graph bucket of that many requests, whose rows past ``batch`` select
    nothing. ``selected_kernel`` (default ``"default"``: the four-wave kernel
    on gfx950, the registration's own elsewhere) set to ``"waves"`` runs the
    gfx950 registration with the eight-wave DMA-ring kernel's BF16 mode
    (``use_selected_waves``), so one suite times both kernels on one call;
    ``"fp8"`` runs the eight-wave kernel's FP8 operand mode
    (``use_selected_fp8``, the launcher's default decode attention), with
    ``fp8_early_loads`` and ``fp8_branch_dma`` (booleans, default false) its
    steps (``use_selected_fp8_early_loads``, ``use_selected_fp8_branch_dma``).
    Every switch is held as the case says (``_with_selected_kernel``), so a
    case's kernel does not follow the launcher's defaults.
    ``cache_format`` ``"v41"`` (default) fills the caches with the V4.1 rows,
    ``"e4m3"`` with E4M3 rows at unit scale from the same values (with
    selected_kernel ``"fp8"`` only: the FP8 mode reads them in place).
    ``live_rows`` and ``query_rows`` set the live and launched row counts
    exactly (``served_rows``), for row counts that are not a multiple of
    ``q_len_per_req``.
    ``query_rope`` (with ``output_rope``) times the query's RoPE with the
    call: ``"separate"`` launches ``rope_inplace`` on the query before the
    attention (the serving path with ``TOKENSPEED_DSV41_FUSED_ATTN_ROPE=0``),
    ``"fused"`` calls ``dsv41_selected_attention_qo_rope`` (the default),
    whose attention rotates the query in its prologue; the case's
    registration names that op's kernel. ``"prologue"`` passes the forward
    table to ``dsv41_selected_attention_rope`` itself as ``query_cos_sin``
    (main's served decode call: its gfx950 kernel rotates the query in its
    prologue and the output in its epilogue, the query left unchanged).
    ``out_group32`` (boolean, default false; with ``query_rope`` ``"fused"``)
    calls ``dsv41.selected_attention_qo_rope`` with an ``out_group32``
    destination: the output as the FP8 wo_a's group-32 E4M3 codes and UE8M0
    bytes (``TOKENSPEED_DSV41_WO_A_FP8``), written in the kernel's epilogue
    where it can, else quantized after it, as the model's call runs.
    ``mxfp8_out`` (boolean, default false; with ``output_rope`` and
    ``query_rope`` ``"prologue"`` or unset) calls main's
    ``dsv41_selected_attention_rope_mxfp8`` instead, whose gfx950 kernel
    writes the output as group-32 E4M3 codes and UE8M0 scales in its
    epilogue: the CDNA4 decode call whose codes the grouped MXFP8 wo_a reads
    (``TOKENSPEED_DSV41_WO_A_FP8`` at eight groups); validation dequantizes
    them against the same reference (``selected_attention_mxfp8``'s
    tolerance: one more E4M3 rounding).
    ``context_lengths`` (one per request, a comma-separated string) gives
    each request its own context, as a served step's spread; every request
    then keeps its own compressed history (``context_length`` is ignored).
    ``validation`` (``runs``, ``atol``, ``rtol``) checks the live rows'
    output against ``reference_selected_attention``, the query rotated by
    its table first with ``query_rope`` ``"prologue"`` or ``"fused"`` (not
    with ``out_group32``, whose output the reference does not model, nor
    ``"separate"``, which rotates the query in place); with
    ``selected_kernel`` ``"fp8"`` it holds the FP8 mode to its tests' bound
    instead (``runs``, ``min_cosine``, ``max_relative_error``:
    ``VALIDATION_TOLERANCES["selected_attention_fp8"]``).
    """

    config = _resolve_config(request)
    parameters = request.parameters
    batch = _positive(parameters, "batch")
    q_len_per_req = _positive(parameters, "q_len_per_req")
    contexts = _context_lengths(parameters, batch)
    context_length = max(contexts)
    if min(contexts) < q_len_per_req:
        raise _invalid("DSV4.1 context_length must cover the query tokens")
    ratio = _implemented_value(
        "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
    )
    output_rope = parameters.get("output_rope", False)
    if not isinstance(output_rope, bool):
        raise _invalid("DSV4.1 output_rope must be a boolean")
    graph_batch = parameters.get("graph_batch", batch)
    if (
        not isinstance(graph_batch, int)
        or isinstance(graph_batch, bool)
        or graph_batch < batch
    ):
        raise _invalid("DSV4.1 graph_batch must be an integer >= batch")
    live_rows, query_rows = served_rows(
        batch,
        q_len_per_req,
        graph_batch,
        parameters.get("live_rows"),
        parameters.get("query_rows"),
    )
    selected_kernel = parameters.get("selected_kernel", "default")
    if selected_kernel not in _SELECTED_KERNELS:
        raise _invalid(
            f"DSV4.1 selected_kernel must be one of {', '.join(_SELECTED_KERNELS)}"
        )
    fp8_steps = {}
    for name in ("fp8_early_loads", "fp8_branch_dma"):
        value = parameters.get(name, False)
        if not isinstance(value, bool) or (value and selected_kernel != "fp8"):
            raise _invalid(
                f"DSV4.1 {name} must be a boolean, true only with selected_kernel 'fp8'"
            )
        fp8_steps[name] = value
    query_rope = parameters.get("query_rope")
    if query_rope not in (None, "separate", "fused", "prologue") or (
        query_rope is not None and not output_rope
    ):
        raise _invalid(
            "DSV4.1 query_rope must be 'separate', 'fused' or 'prologue', "
            "with output_rope"
        )
    out_group32 = parameters.get("out_group32", False)
    if not isinstance(out_group32, bool) or (out_group32 and query_rope != "fused"):
        raise _invalid(
            "DSV4.1 out_group32 must be a boolean, true only with query_rope 'fused'"
        )
    mxfp8_out = parameters.get("mxfp8_out", False)
    if not isinstance(mxfp8_out, bool) or (
        mxfp8_out and (not output_rope or query_rope not in (None, "prologue"))
    ):
        raise _invalid(
            "DSV4.1 mxfp8_out must be a boolean, true only with output_rope and "
            "query_rope 'prologue' or unset"
        )
    cache_format = parameters.get("cache_format", "v41")
    if cache_format not in _SELECTED_CACHE_FORMATS or (
        cache_format != "v41" and selected_kernel != "fp8"
    ):
        raise _invalid(
            "DSV4.1 cache_format must be 'v41', or 'e4m3' with selected_kernel 'fp8'"
        )
    if query_rope == "separate" or out_group32:
        _no_reference(parameters, f"selected attention with query_rope {query_rope!r}")
    validation_config = _validation_config(
        parameters,
        (
            "selected_attention_fp8"
            if selected_kernel == "fp8"
            else ("selected_attention_mxfp8" if mxfp8_out else "selected_attention")
        ),
    )
    swa_format, global_format = _SELECTED_CACHE_FORMATS[cache_format]
    spec, kernel = _select(
        request,
        platform,
        (
            "dsv41_selected_attention_qo_rope"
            if query_rope == "fused"
            else (
                (
                    "dsv41_selected_attention_rope_mxfp8"
                    if mxfp8_out
                    else "dsv41_selected_attention_rope"
                )
                if output_rope
                else "dsv41_selected_attention"
            )
        ),
        {"x": torch.bfloat16},
        {} if output_rope else {"flashmla_eligible": False},
    )
    # The ring holds the window plus the verified tokens without aliasing.
    ring_rows = (
        math.ceil((config.swa_window + q_len_per_req) / _PAGE_ROWS) + 1
    ) * _PAGE_ROWS
    request_global_rows = [
        math.ceil(c // ratio / _PAGE_ROWS) * _PAGE_ROWS if ratio else 0
        for c in contexts
    ]
    # main's rope op takes the query's table as its last argument (None: the
    # query is already rotated); the final build's takes none.
    takes_query_table = output_rope and _takes_query_table(kernel)
    if query_rope == "prologue" and not takes_query_table:
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"query_rope 'prologue' needs a {spec.name!r} that takes query_cos_sin",
        )

    def build(seed: int) -> dict[str, Any]:
        """One call's tensors from ``seed``; every run draws them afresh."""
        generator = _generator(seed)
        positions, requests = _request_positions(contexts, q_len_per_req)
        tokens = positions.numel()
        q = _randn((tokens, config.local_heads, _HEAD_DIM), generator=generator)
        attn_sink = _randn(
            (config.local_heads,), generator=generator, dtype=torch.float32
        )
        swa_cache = _filled_cache(swa_format, batch * ring_rows, generator=generator)
        # Valid window slots form a prefix, oldest first.
        swa_lens = (positions + 1).clamp_max(config.swa_window)
        column = torch.arange(config.swa_window, dtype=torch.int64, device="cuda")
        window_positions = (positions - swa_lens + 1)[:, None] + column[None, :]
        swa_slots = (
            (requests[:, None] * ring_rows + window_positions.remainder(ring_rows))
            .masked_fill(column[None, :] >= swa_lens[:, None], -1)
            .to(torch.int32)
        )
        swa_lens = swa_lens.to(torch.int32)
        global_cache = global_slots = global_lens = None
        if ratio:
            first = torch.tensor(
                [sum(request_global_rows[:r]) for r in range(batch)],
                dtype=torch.int64,
                device="cuda",
            )
            global_cache = _filled_cache(
                global_format,
                max(sum(request_global_rows), _PAGE_ROWS),
                generator=generator,
            )
            rows, global_lens = spread_rows((positions + 1) // ratio, config.index_topk)
            global_slots = torch.where(
                rows >= 0, rows + first[requests][:, None].to(torch.int32), -1
            ).to(torch.int32)
        if (live_rows, query_rows) != (tokens, tokens):
            q = fit_query_rows(q, live_rows, query_rows, 0.0)
            positions = fit_query_rows(positions, live_rows, query_rows, 0)
            swa_slots = fit_query_rows(swa_slots, live_rows, query_rows, -1)
            swa_lens = fit_query_rows(swa_lens, live_rows, query_rows, 0)
            if ratio:
                global_slots = fit_query_rows(global_slots, live_rows, query_rows, -1)
                global_lens = fit_query_rows(global_lens, live_rows, query_rows, 0)
        tensors = {
            "q": q,
            "attn_sink": attn_sink,
            "positions": positions,
            "swa": (swa_cache, swa_slots, swa_lens),
            "global": (global_cache, global_slots, global_lens),
            "out": torch.empty_like(q),
            "rope_cos_sin": None,
            "query_cos_sin": None,
        }
        if output_rope:
            # The inverse RoPE table [positions, rope_dim] the decode epilogue
            # reads; its values do not change the work.
            tensors["rope_cos_sin"] = _randn(
                (context_length, 64), generator=generator, dtype=torch.float32
            )
            if query_rope is not None:
                # The forward table the query's RoPE reads; a rotation keeps
                # the query's norms, so repeated in-place calls do not change
                # the work.
                tensors["query_cos_sin"] = _randn(
                    (context_length, 64), generator=generator, dtype=torch.float32
                )
        return tensors

    def call(t: dict[str, Any]):
        """The case's call on tensors ``t`` (``build``'s)."""
        q, attn_sink, positions = t["q"], t["attn_sink"], t["positions"]
        swa_cache, swa_slots, swa_lens = t["swa"]
        global_cache, global_slots, global_lens = t["global"]
        rope_cos_sin, query_cos_sin = t["rope_cos_sin"], t["query_cos_sin"]
        paged = (
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            config.softmax_scale,
        )
        if not output_rope:

            def invoke() -> object:
                return kernel(*paged, t["out"], _DECODE_QUERY_TILE, None, None, None)

            return invoke

        def invoke_rope() -> object:
            if takes_query_table:
                prologue = query_cos_sin if query_rope == "prologue" else None
                return kernel(*paged, None, positions, rope_cos_sin, prologue)
            return kernel(*paged, None, positions, rope_cos_sin)

        if query_rope in (None, "prologue"):
            return invoke_rope
        from tokenspeed_kernel.ops.attention import dsv41

        if query_rope == "separate":
            attend = invoke_rope

            def invoke_separate() -> object:
                dsv41.rope_inplace(q, positions, query_cos_sin, None)
                return attend()

            return invoke_separate
        if out_group32:
            group32 = (
                torch.empty(
                    (q.shape[0], q.shape[1] * _HEAD_DIM),
                    dtype=torch.float8_e4m3fn,
                    device=q.device,
                ),
                torch.empty(
                    (q.shape[0], q.shape[1] * _HEAD_DIM // 32),
                    dtype=torch.uint8,
                    device=q.device,
                ),
            )

            def invoke_group32() -> object:
                return dsv41.selected_attention_qo_rope(
                    *paged, None, None, None, positions, query_cos_sin,
                    rope_cos_sin, out_group32=group32,
                )  # fmt: skip

            return invoke_group32

        def invoke_fused() -> object:
            return kernel(
                *paged, None, None, None, None, positions, query_cos_sin,
                rope_cos_sin,
            )  # fmt: skip

        return invoke_fused

    performance = build(request.seed)
    chosen = _with_selected_kernel(
        spec.name, call(performance), selected_kernel, **fp8_steps
    )

    def prepare_validation_run(run_index: int) -> ValidationInvocation:
        tensors = build(request.seed + run_index + 1)
        candidate = _with_selected_kernel(
            spec.name, call(tensors), selected_kernel, **fp8_steps
        )
        swa_cache, swa_slots, swa_lens = tensors["swa"]
        global_cache, global_slots, global_lens = tensors["global"]
        segments = [(swa_cache, swa_slots, swa_lens, swa_format)]
        if ratio:
            segments.append((global_cache, global_slots, global_lens, global_format))

        def reference() -> tuple[object, ...]:
            expected = reference_selected_attention(
                tensors["q"],
                segments,
                tensors["attn_sink"],
                config.softmax_scale,
                tensors["positions"],
                (
                    tensors["query_cos_sin"]
                    if query_rope in ("prologue", "fused")
                    else None
                ),
                tensors["rope_cos_sin"],
            )
            if mxfp8_out:
                return (expected[:live_rows].float(),)
            return (expected[:live_rows],)

        def actual() -> tuple[object, ...]:
            out = candidate()
            if mxfp8_out:
                codes, scales = out
                group = torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
                values = codes.float() * group.view(codes.shape)
                return (values[:live_rows],)
            return (out[:live_rows],)

        return ValidationInvocation(candidate=actual, reference=reference)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=chosen),
        parameters={
            **_common_parameters(config),
            "batch": batch,
            "q_len_per_req": q_len_per_req,
            "context_length": context_length,
            **(
                {"context_lengths": ",".join(str(c) for c in contexts)}
                if "context_lengths" in parameters
                else {}
            ),
            "compress_ratio": ratio,
            "output_rope": output_rope,
            "query_rope": query_rope,
            **({"out_group32": True} if out_group32 else {}),
            **({"mxfp8_out": True} if mxfp8_out else {}),
            "graph_batch": graph_batch,
            "selected_kernel": selected_kernel,
            "cache_format": cache_format,
            "query_rows": query_rows,
            "live_rows": live_rows,
            "swa_ring_rows_per_request": ring_rows,
            "global_rows_per_request": max(request_global_rows),
            "selected_width": config.swa_window + (config.index_topk if ratio else 0),
            **(
                {"validation": validation_config}
                if validation_config is not None
                else {}
            ),
        },
        validation=_prepared_validation(validation_config, prepare_validation_run),
    )


def prefill_swa_indices(
    positions: torch.Tensor, prefix_begin: int, swa_window: int
) -> torch.Tensor:
    """Workspace rows of each query's SWA window, oldest first, -1 when absent.

    The workspace starts with the retained prefix rows from ``prefix_begin``
    followed by the current chunk, so a position's row is its offset from
    ``prefix_begin``.
    """
    wanted = positions[:, None] - torch.arange(
        swa_window - 1, -1, -1, dtype=positions.dtype, device=positions.device
    )
    return (
        (wanted - prefix_begin).masked_fill(wanted < prefix_begin, -1).to(torch.int32)
    )


_KV_DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}


def parse_prefill_requests(value: object) -> list[tuple[int, int]]:
    """A served prefill batch: ``"PREFIX:TOKENS,PREFIX:TOKENS,..."``, one pair a
    request (cached tokens before its chunk, chunk tokens), as a string so a
    suite keeps it one case."""
    if not isinstance(value, str) or not value:
        raise _invalid("DSV4.1 requests must be a 'PREFIX:TOKENS,...' string")
    pairs = []
    for item in value.split(","):
        try:
            prefix, tokens = (int(x) for x in item.split(":"))
        except ValueError:
            raise _invalid(f"DSV4.1 requests: {item!r} is not PREFIX:TOKENS")
        if prefix < 0 or tokens <= 0:
            raise _invalid("DSV4.1 requests need PREFIX >= 0 and TOKENS > 0")
        pairs.append((prefix, tokens))
    return pairs


_PREFILL_SELECTIONS = frozenset({"spread", "shared"})


def prefill_batch_layout(
    requests: list[tuple[int, int]],
    swa_window: int,
    index_topk: int,
    ratio: int,
    device: torch.device | str = "cpu",
    selection: str = "spread",
) -> dict[str, Any]:
    """The backend's batched prefill workspace for ``requests``.

    Rows are [every request's compressed history | every request's SWA keys
    (retained prefix, then its chunk)], as ``V41PrefillBatch``; each query
    selects its 128-row window (-1 before position 0) then up to
    ``index_topk`` history rows spread over its visible history (-1 padded),
    shifted to its request's rows. Returns the int32 ``indices`` [tokens,
    width], ``positions`` [tokens], the per-request ``history_rows`` and
    ``swa_rows`` and the totals.

    ``selection`` bounds the selections' reuse: ``spread`` spreads each
    query's rows over its own visible history, so neighbouring queries share
    few rows once the history outgrows the width (no reuse: every query reads
    new rows); ``shared`` gives every query of a request the rows spread over
    the history visible to its chunk's first query (causal for the whole
    chunk), the full reuse of a chunk whose queries select alike.
    """
    if selection not in _PREFILL_SELECTIONS:
        raise ValueError(f"selection must be one of {sorted(_PREFILL_SELECTIONS)}")
    histories = [(p + t) // ratio if ratio else 0 for p, t in requests]
    begins = [max(0, p - (swa_window - 1)) for p, _ in requests]
    swa = [p - b + t for (p, t), b in zip(requests, begins, strict=True)]
    history_rows = sum(histories)
    parts, all_positions = [], []
    history_base, swa_base = 0, history_rows
    for (prefix, tokens), begin, hist, swa_rows in zip(
        requests, begins, histories, swa, strict=True
    ):
        positions = torch.arange(
            prefix, prefix + tokens, dtype=torch.int64, device=device
        )
        window = prefill_swa_indices(positions, begin, swa_window)
        window = torch.where(window >= 0, window + swa_base, -1)
        if ratio:
            visible = (positions + 1) // ratio
            if selection == "shared":
                visible = visible[:1].expand_as(visible)
            selected, _ = spread_rows(visible, index_topk)
            selected = torch.where(selected >= 0, selected + history_base, -1)
            window = torch.cat((window, selected), dim=-1)
        parts.append(window.to(torch.int32))
        all_positions.append(positions)
        history_base += hist
        swa_base += swa_rows
    return {
        "indices": torch.cat(parts).contiguous(),
        "positions": torch.cat(all_positions),
        "history_rows": histories,
        "swa_rows": swa,
        "workspace_history_rows": history_rows,
        "workspace_rows": history_rows + sum(swa),
    }


def _prefill_requests_case(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    config: _DSV41Config,
    ratio: int,
    kv_dtype: str,
) -> PreparedBenchmark:
    """``prepare_dsv41_dense_prefill`` for a served batch of ``requests``."""
    requests = parse_prefill_requests(request.parameters["requests"])
    qo_rope = request.parameters.get("qo_rope")
    if qo_rope not in (None, "separate", "fused", "op", "op_mixed"):
        raise _invalid("DSV4.1 qo_rope must be 'separate', 'fused', 'op' or 'op_mixed'")
    out_group32 = request.parameters.get("out_group32", False)
    if qo_rope == "separate" or out_group32 is True:
        _no_reference(
            request.parameters,
            f"prefill with qo_rope {qo_rope!r}"
            + (" and out_group32" if out_group32 is True else ""),
        )
    validation_config = _validation_config(
        request.parameters,
        "selected_attention_fp8" if kv_dtype == "fp8" else "selected_attention",
    )
    if not isinstance(out_group32, bool) or (out_group32 and qo_rope != "fused"):
        raise _invalid(
            "DSV4.1 out_group32 must be a boolean, true only with qo_rope 'fused'"
        )
    width = config.swa_window + (config.index_topk if ratio else 0)
    spec, _ = _select(
        request,
        platform,
        "dsv41_dense_prefill",
        {"q": torch.bfloat16, "kv": _KV_DTYPES[kv_dtype]},
        {
            "num_q_heads": config.local_heads,
            "head_dim": _HEAD_DIM,
            "selected_width": width,
            "cache_layout": "dense_workspace",
            "metadata_dtypes": frozenset({torch.int32}),
            "sinks": True,
        },
    )
    selection = _implemented_value(
        "selection", request.parameters.get("selection", "spread"), _PREFILL_SELECTIONS
    )
    if qo_rope == "fused":
        spec, _ = _select(
            request,
            platform,
            "dsv41_selected_attention_qo_rope",
            {"x": torch.bfloat16},
            {},
        )
    elif qo_rope in ("op", "op_mixed"):
        # The op main's prefill calls each batch: a registered kernel that
        # rotates in its prologue and epilogue where one serves the shape,
        # else rope_inplace, selected_attention, rope_inplace.
        spec, _ = _select(
            request,
            platform,
            "dsv41_selected_prefill_attention_rope",
            {"x": torch.bfloat16},
            {},
        )
    layout = prefill_batch_layout(
        requests, config.swa_window, config.index_topk, ratio, "cuda", selection
    )
    generator = _generator(request.seed)
    tokens = layout["indices"].shape[0]
    rows = layout["workspace_rows"]
    first_swa = layout["workspace_history_rows"]
    q = _randn((tokens, config.local_heads, _HEAD_DIM), generator=generator)
    kv = _randn((rows, 1, _HEAD_DIM), generator=generator)
    attn_sink = _randn((config.local_heads,), generator=generator, dtype=torch.float32)
    indices = layout["indices"]
    lens = torch.full((tokens,), width, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    cast = None
    if kv_dtype == "fp8":
        # The backend writes each layer's SWA keys in BF16 and casts them into
        # the E4M3 workspace before the attention: timed with the call.
        swa_bf16 = kv[first_swa:].clone()
        kv = kv.to(torch.float8_e4m3fn)

        def cast() -> None:
            kv[first_swa:].copy_(swa_bf16.clamp(-448.0, 448.0))

    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

    def attend() -> object:
        return dense_prefill(
            q=q,
            kv=kv,
            indices=indices,
            lens=lens,
            attn_sink=attn_sink,
            softmax_scale=config.softmax_scale,
            out=out,
            lse=None,
            override=spec.name,
            solution=None,
        )

    if qo_rope is not None:
        # The query's RoPE before the call and the output's inverse RoPE
        # after it, at the batch's positions; rotations keep the norms, so
        # repeated in-place calls do not change the work.
        positions = layout["positions"]
        table_rows = int(positions.max().item()) + 1
        query_cos_sin = _randn(
            (table_rows, 64), generator=generator, dtype=torch.float32
        )
        # The inverse table: the same cosines, the negated sines.
        out_cos_sin = torch.cat((query_cos_sin[:, :32], -query_cos_sin[:, 32:]), dim=1)
        if qo_rope == "separate":
            plain = attend

            def attend() -> object:
                dsv41.rope_inplace(q, positions, query_cos_sin, None)
                plain()
                return dsv41.rope_inplace(out, positions, out_cos_sin, None)

        elif qo_rope in ("op", "op_mixed"):
            # A one-page SWA cache: the op reads the rows from the workspace.
            swa_cache = _filled_cache("swa", _PAGE_ROWS, generator=generator)

            def attend() -> object:
                if qo_rope == "op_mixed":
                    # A Mix pass rotates the query in the model first.
                    dsv41.rope_inplace(q, positions, query_cos_sin, None)
                return dsv41.selected_prefill_attention_rope(
                    q, swa_cache, None, attn_sink, config.softmax_scale, out,
                    tokens, kv, indices, positions,
                    query_cos_sin if qo_rope == "op" else None, out_cos_sin,
                )  # fmt: skip

        elif out_group32:
            # The FP8 wo_a's input (TOKENSPEED_DSV41_WO_A_FP8): group-32
            # E4M3 codes and UE8M0 bytes in place of the BF16 rows.
            group32 = (
                torch.empty(
                    (tokens, q.shape[1] * _HEAD_DIM),
                    dtype=torch.float8_e4m3fn,
                    device=q.device,
                ),
                torch.empty(
                    (tokens, q.shape[1] * _HEAD_DIM // 32),
                    dtype=torch.uint8,
                    device=q.device,
                ),
            )

            def attend() -> object:
                return dsv41.selected_attention_qo_rope(
                    q, None, None, None, None, None, None, attn_sink,
                    config.softmax_scale, None, kv, indices, positions,
                    query_cos_sin, out_cos_sin, out_group32=group32,
                )  # fmt: skip

        else:

            def attend() -> object:
                return dsv41.selected_attention_qo_rope(
                    q, None, None, None, None, None, None, attn_sink,
                    config.softmax_scale, None, kv, indices, positions,
                    query_cos_sin, out_cos_sin, out=out,
                )  # fmt: skip

    def invoke() -> object:
        if cast is not None:
            cast()
        return attend()

    def prepare_validation_run(run_index: int) -> ValidationInvocation:
        from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
            torch_dsv41_dense_attention,
        )

        # Fresh inputs of the same shapes; the indices and positions are the
        # batch's own.
        run_generator = _generator(request.seed + run_index + 1)
        run_q = _randn(tuple(q.shape), generator=run_generator)
        run_kv = _randn(tuple(kv.shape), generator=run_generator)
        if kv_dtype == "fp8":
            # The E4M3 workspace; the reference attends its exact values.
            run_kv = run_kv.to(torch.float8_e4m3fn)
        run_sink = _randn(
            tuple(attn_sink.shape), generator=run_generator, dtype=torch.float32
        )
        run_out = torch.empty_like(run_q)
        positions = layout["positions"]
        tables = None
        if qo_rope is not None:
            query_table = _randn(
                (int(positions.max().item()) + 1, 64),
                generator=run_generator,
                dtype=torch.float32,
            )
            tables = (
                query_table,
                torch.cat((query_table[:, :32], -query_table[:, 32:]), dim=1),
            )

        def reference() -> tuple[object, ...]:
            from tokenspeed_kernel.ops.attention import dsv41

            query = run_q.clone()
            if tables is not None:
                dsv41.rope_inplace(query, positions, tables[0], None)
            expected, _ = torch_dsv41_dense_attention(
                query,
                run_kv.to(torch.bfloat16),
                indices,
                lens,
                run_sink,
                config.softmax_scale,
            )
            if tables is not None:
                dsv41.rope_inplace(expected, positions, tables[1], None)
            return (expected,)

        def actual() -> tuple[object, ...]:
            from tokenspeed_kernel.ops.attention import dsv41
            from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

            query = run_q.clone()
            if qo_rope is None:
                return (
                    dense_prefill(
                        q=query, kv=run_kv, indices=indices, lens=lens,
                        attn_sink=run_sink, softmax_scale=config.softmax_scale,
                        out=run_out, lse=None, override=spec.name, solution=None,
                    ),
                )  # fmt: skip
            if qo_rope == "fused":
                return (
                    dsv41.selected_attention_qo_rope(
                        query, None, None, None, None, None, None, run_sink,
                        config.softmax_scale, None, run_kv, indices, positions,
                        tables[0], tables[1], out=run_out,
                    ),
                )  # fmt: skip
            if qo_rope == "op_mixed":
                dsv41.rope_inplace(query, positions, tables[0], None)
            return (
                dsv41.selected_prefill_attention_rope(
                    query, swa_cache, None, run_sink, config.softmax_scale,
                    run_out, tokens, run_kv, indices, positions,
                    tables[0] if qo_rope == "op" else None, tables[1],
                ),
            )  # fmt: skip

        return ValidationInvocation(candidate=actual, reference=reference)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "requests": request.parameters["requests"],
            "tokens": tokens,
            "compress_ratio": ratio,
            "selected_width": width,
            "kv_dtype": kv_dtype,
            "selection": selection,
            "qo_rope": qo_rope,
            **({"out_group32": True} if out_group32 else {}),
            "workspace_rows": rows,
            **(
                {"validation": validation_config}
                if validation_config is not None
                else {}
            ),
        },
        validation=_prepared_validation(validation_config, prepare_validation_run),
    )


def prepare_dsv41_cache_gather(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare the prefill workspace's history gather of a served batch.

    ``requests`` (as ``prepare_dsv41_dense_prefill``) and ``compress_ratio``
    (1 or 2) give each request's compressed history, ``(prefix + tokens) //
    ratio`` rows; ``cache_gather`` dequantizes them from a packed global cache
    whose 64-row pages are shuffled (``seed``) into the workspace's history
    rows, BF16 or (``out_dtype: fp8``) E4M3 as the opt-in FP8 prefill does.
    ``cache_format`` ``"e4m3"`` fills the cache with E4M3 rows at unit scale
    (TOKENSPEED_DSV41_KV_E4M3=1's global rows) instead of the V4.1 FP4 rows.
    """
    config = _resolve_config(request)
    parameters = request.parameters
    _no_reference(parameters, "cache_gather (the cache codec's own data movement)")
    ratio = _implemented_value("compress_ratio", parameters["compress_ratio"], {1, 2})
    out_dtype = _implemented_value(
        "out_dtype", parameters.get("out_dtype", "bf16"), _KV_DTYPES
    )
    requests = parse_prefill_requests(parameters["requests"])
    cache_format = parameters.get("cache_format", "v41")
    if cache_format not in _SELECTED_CACHE_FORMATS:
        raise _invalid("DSV4.1 cache_format must be 'v41' or 'e4m3'")
    global_format = _SELECTED_CACHE_FORMATS[cache_format][1]
    spec, _ = _select(request, platform, "dsv41_cache_gather", {"x": torch.uint8}, {})
    rows = sum((p + t) // ratio for p, t in requests)
    generator = _generator(request.seed)
    cache = _filled_cache(global_format, rows, generator=generator)
    pages = cache.shape[0]
    order = torch.randperm(pages, device="cuda", generator=generator)
    logical = torch.arange(rows, dtype=torch.int64, device="cuda")
    slots = order[logical // _PAGE_ROWS] * _PAGE_ROWS + logical % _PAGE_ROWS
    out = torch.empty((rows, _HEAD_DIM), dtype=_KV_DTYPES[out_dtype], device="cuda")

    from tokenspeed_kernel.ops.attention import dsv41

    def invoke() -> object:
        return dsv41.cache_gather(cache, slots, global_format, out)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "requests": parameters["requests"],
            "compress_ratio": ratio,
            "out_dtype": out_dtype,
            "cache_format": cache_format,
            "history_rows": rows,
        },
        validation=None,
    )


def prepare_dsv41_cache_insert(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a decode step's attention cache inserts of one layer.

    ``writer`` ``"swa"``: the SWA rows' insert (``swa_rope_scatter``:
    kv_norm, RoPE, the cache codec and the scatter, one row a query row; the
    served decode's ``_swa_rope_insert``) of ``rows`` rows; ``"swa_query"``:
    the same insert fused with the query RoPE of ``local_heads`` heads
    (``rope_pad_query_swa_scatter``); ``"global"``: the compressor's global
    rows (``cache_scatter``). Rows go to distinct slots of 64-row pages
    shuffled (``seed``) over a cache of ``pages`` pages (default the rows'
    own and a null page 0), ``page_stride`` bytes apart (default the rows'
    bytes; the served arena's fields are far wider: e.g. 1,612,800 bytes for
    a V4.1 SWA page with DSpark). ``cache_format`` ``"v41"`` (default) writes
    the V4.1 rows (MXFP8 SWA, FP4 global), ``"e4m3"`` E4M3 rows at unit scale
    (TOKENSPEED_DSV41_KV_E4M3=1).
    """
    config = _resolve_config(request)
    parameters = request.parameters
    _no_reference(parameters, "cache_insert (the cache codec's own data movement)")
    writer = _implemented_value(
        "writer", parameters["writer"], {"swa", "swa_query", "global"}
    )
    rows = parameters["rows"]
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
        raise _invalid("DSV4.1 cache insert rows must be a positive integer")
    cache_format = parameters.get("cache_format", "v41")
    if cache_format not in _SELECTED_CACHE_FORMATS:
        raise _invalid("DSV4.1 cache_format must be 'v41' or 'e4m3'")
    fmt = _SELECTED_CACHE_FORMATS[cache_format][0 if writer != "global" else 1]
    pages = parameters.get("pages", math.ceil(rows / _PAGE_ROWS) + 1)
    if not isinstance(pages, int) or pages * _PAGE_ROWS < rows + _PAGE_ROWS:
        raise _invalid("DSV4.1 cache insert pages must hold the rows past page 0")
    page_bytes = _PAGE_ROWS * _ROW_BYTES[fmt]
    page_stride = parameters.get("page_stride", page_bytes)
    if (
        not isinstance(page_stride, int)
        or isinstance(page_stride, bool)
        or page_stride < page_bytes
        or page_stride % 512
    ):
        raise _invalid(
            "DSV4.1 cache insert page_stride must be a multiple of 512 bytes "
            "holding a page"
        )
    generator = _generator(request.seed)
    cache = torch.zeros(
        pages * page_stride, dtype=torch.uint8, device="cuda"
    ).as_strided(
        (pages, _PAGE_ROWS, _ROW_BYTES[fmt]), (page_stride, _ROW_BYTES[fmt], 1)
    )
    # Page 0 is the null page; the rows land on distinct slots of the rest.
    order = 1 + torch.randperm(pages - 1, device="cuda", generator=generator)
    logical = torch.arange(rows, dtype=torch.int64, device="cuda")
    slots = order[logical // _PAGE_ROWS] * _PAGE_ROWS + logical % _PAGE_ROWS
    values = _randn((rows, _HEAD_DIM), generator=generator)

    from tokenspeed_kernel.ops.attention import dsv41

    if writer == "swa":
        spec, _ = _select(
            request, platform, "dsv41_swa_rope_scatter", {"x": torch.bfloat16}, {}
        )
        positions = torch.randint(0, 65536, (rows,), device="cuda", generator=generator)
        rope = _randn((65536, 64), generator=generator, dtype=torch.float32)
        weight = _randn((_HEAD_DIM,), generator=generator)

        def invoke() -> object:
            return dsv41.swa_rope_scatter(
                values, positions, rope, cache, slots, fmt, None, weight, 1e-6
            )

    elif writer == "swa_query":
        spec, _ = _select(
            request,
            platform,
            "dsv41_rope_pad_query_swa_scatter",
            {"values": torch.bfloat16},
            {},
        )
        q = _randn((rows, config.local_heads, _HEAD_DIM), generator=generator)
        positions = torch.randint(0, 65536, (rows,), device="cuda", generator=generator)
        rope = _randn((65536, 64), generator=generator, dtype=torch.float32)
        weight = _randn((_HEAD_DIM,), generator=generator)

        def invoke() -> object:
            return dsv41.rope_pad_query_swa_scatter(
                q, positions, rope, values, positions, rope, cache, slots, fmt,
                weight, 1e-6, None, None,
            )  # fmt: skip

    else:
        spec, _ = _select(
            request, platform, "dsv41_cache_scatter", {"x": torch.bfloat16}, {}
        )

        def invoke() -> object:
            return dsv41.cache_scatter(values, cache, slots, fmt)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "writer": writer,
            "rows": rows,
            "pages": pages,
            "page_stride": page_stride,
            "cache_format": cache_format,
        },
        validation=None,
    )


def prepare_dsv41_dense_prefill(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one V4.1 prefill selected-attention call over a dense workspace.

    One request contributes ``tokens`` queries after ``prefix_tokens`` cached
    tokens. The BF16 workspace holds the retained SWA prefix, the current
    chunk and, for compressed layers, the whole compressed history; indices
    concatenate the 128-row window with up to ``index_topk`` selected history
    rows, as the backend builds them.

    ``requests`` (``"PREFIX:TOKENS,..."``) instead times a served batch of
    several requests in the backend's workspace order
    (``prefill_batch_layout``). ``kv_dtype: fp8`` (with ``requests``) times the
    opt-in E4M3 workspace: the call also casts the SWA keys into it, as the
    backend does each layer.

    With ``requests``, ``qo_rope`` adds the query's RoPE before and the
    output's inverse RoPE after: ``"separate"`` as ``rope_inplace`` launches,
    ``"fused"`` through ``dsv41_selected_attention_qo_rope``, ``"op"`` /
    ``"op_mixed"`` through main's ``selected_prefill_attention_rope`` (both
    tables, or the output's only after the model's query rotation), over
    either workspace. ``validation`` checks the output against the torch
    attention over the workspace's values (not with ``"separate"`` or
    ``out_group32``); over the E4M3 workspace with the FP8 kernels' bound
    (``VALIDATION_TOLERANCES["selected_attention_fp8"]``).
    """

    config = _resolve_config(request)
    parameters = request.parameters
    kv_dtype = _implemented_value(
        "kv_dtype", parameters.get("kv_dtype", "bf16"), _KV_DTYPES
    )
    if "requests" in parameters:
        ratio = _implemented_value(
            "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
        )
        return _prefill_requests_case(request, platform, config, ratio, kv_dtype)
    if kv_dtype != "bf16":
        raise _invalid("DSV4.1 kv_dtype fp8 needs requests")
    _no_reference(parameters, "single-request dense_prefill (use requests)")
    prefix_tokens = _nonnegative(parameters, "prefix_tokens")
    tokens = _positive(parameters, "tokens")
    ratio = _implemented_value(
        "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
    )
    width = config.swa_window + (config.index_topk if ratio else 0)
    spec, _ = _select(
        request,
        platform,
        "dsv41_dense_prefill",
        {"q": torch.bfloat16, "kv": torch.bfloat16},
        {
            "num_q_heads": config.local_heads,
            "head_dim": _HEAD_DIM,
            "selected_width": width,
            "cache_layout": "dense_workspace",
            "metadata_dtypes": frozenset({torch.int32}),
            "sinks": True,
        },
    )

    generator = _generator(request.seed)
    prefix_begin = max(0, prefix_tokens - (config.swa_window - 1))
    swa_rows = prefix_tokens - prefix_begin + tokens
    last_position = prefix_tokens + tokens - 1
    history_rows = (last_position + 1) // ratio if ratio else 0
    q = _randn((tokens, config.local_heads, _HEAD_DIM), generator=generator)
    kv = _randn((swa_rows + history_rows, 1, _HEAD_DIM), generator=generator)
    attn_sink = _randn((config.local_heads,), generator=generator, dtype=torch.float32)
    positions = torch.arange(
        prefix_tokens, prefix_tokens + tokens, dtype=torch.int64, device="cuda"
    )
    indices = prefill_swa_indices(positions, prefix_begin, config.swa_window)
    if ratio:
        selected, _ = spread_rows((positions + 1) // ratio, config.index_topk)
        indices = torch.cat(
            (indices, torch.where(selected >= 0, selected + swa_rows, -1)), dim=-1
        )
    indices = indices.to(torch.int32).contiguous()
    lens = torch.full((tokens,), width, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

    def invoke() -> object:
        return dense_prefill(
            q=q,
            kv=kv,
            indices=indices,
            lens=lens,
            attn_sink=attn_sink,
            softmax_scale=config.softmax_scale,
            out=out,
            lse=None,
            override=spec.name,
            solution=None,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "prefix_tokens": prefix_tokens,
            "tokens": tokens,
            "compress_ratio": ratio,
            "selected_width": width,
            "workspace_rows": swa_rows + history_rows,
        },
        validation=None,
    )


def _context_lengths(parameters: dict[str, Any], batch: int) -> list[int]:
    """Each request's context: ``context_lengths`` (one per request, the served
    step's spread; a comma-separated string in a suite, whose lists expand into
    cases) or ``context_length`` for every request."""
    contexts = parameters.get("context_lengths")
    if contexts is None:
        return [_positive(parameters, "context_length")] * batch
    if isinstance(contexts, str):
        try:
            contexts = [int(c) for c in contexts.split(",")]
        except ValueError:
            raise _invalid(
                "DSV4.1 context_lengths must hold one positive integer a request"
            )
    if (
        not isinstance(contexts, (list, tuple))
        or len(contexts) != batch
        or any(
            not isinstance(c, int) or isinstance(c, bool) or c <= 0 for c in contexts
        )
    ):
        raise _invalid(
            "DSV4.1 context_lengths must hold one positive integer a request"
        )
    return list(contexts)


def index_topk_inputs(
    config: _DSV41Config,
    contexts: list[int],
    q_len_per_req: int,
    ratio: int,
    selection: str,
    table_pages: int,
    seed: int,
    *,
    shared_table: bool = False,
) -> dict[str, Any]:
    """The tensors of one V4.1 indexer call (``prepare_dsv41_index_topk``).

    Request r has ``contexts[r]`` tokens and its last ``q_len_per_req``
    positions query; its ``contexts[r] // ratio`` compressed rows fill its own
    pages after the null page 0, and its page-table row holds them then -1 up
    to ``table_pages`` columns. Importable so a kernel test or bench builds the
    same inputs the suite times.
    """
    batch = len(contexts)
    if min(contexts) < q_len_per_req:
        raise _invalid("DSV4.1 context_length must cover the query tokens")
    generator = _generator(seed)
    offsets = torch.arange(q_len_per_req, dtype=torch.int64, device="cuda")
    ctx = torch.tensor(contexts, dtype=torch.int64, device="cuda")
    positions = (ctx[:, None] - q_len_per_req + offsets[None, :]).reshape(-1)
    requests = torch.arange(batch, dtype=torch.int64, device="cuda").repeat_interleave(
        q_len_per_req
    )
    tokens = positions.numel()
    index_q = _randn((tokens, config.index_heads, _INDEX_HEAD_DIM), generator=generator)
    weights = _randn((tokens, config.index_heads), generator=generator).mul_(
        config.index_weight_scale
    )
    pages = [math.ceil(c // ratio / _PAGE_ROWS) for c in contexts]
    # Page zero is the null page; request r owns pages[r] live pages.
    first = [1 + sum(pages[:r]) for r in range(batch)]
    index_cache = _filled_cache(
        "index", (1 + sum(pages)) * _PAGE_ROWS, generator=generator
    )
    column = torch.arange(table_pages, dtype=torch.int32, device="cuda")
    request_pages = torch.tensor(pages, dtype=torch.int32, device="cuda")
    request_first = torch.tensor(first, dtype=torch.int32, device="cuda")
    request_tables = torch.where(
        column[None, :] < request_pages[:, None],
        request_first[:, None] + column[None, :],
        -1,
    )
    if shared_table:
        # Canonical prefill windows score one request: the runtime broadcasts
        # that request's page table row over the window's queries.
        if batch != 1:
            raise _invalid("DSV4.1 shared_table requires a single request")
        page_table = request_tables[:1].expand(tokens, -1)
    else:
        page_table = request_tables[requests].contiguous()
    visible = ((positions + 1) // ratio).to(torch.int32)
    candidate_blocks = None
    candidate_topk = 0
    if selection == "reindex":
        candidate_blocks, _ = spread_rows(
            (visible + config.candidate_block_size - 1) // config.candidate_block_size,
            config.candidate_topk_blocks,
        )
    elif selection == "full_candidates":
        candidate_topk = min(
            config.candidate_topk_blocks,
            table_pages * _PAGE_ROWS // config.candidate_block_size,
        )
    return {
        "index_q": index_q,
        "weights": weights,
        "index_cache": index_cache,
        "page_table": page_table,
        "visible": visible,
        "positions": positions,
        "requests": requests,
        "candidate_blocks": candidate_blocks,
        "candidate_topk": candidate_topk,
    }


def prepare_dsv41_index_topk(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one V4.1 indexer call: score index rows and select the top rows.

    ``selection`` picks the indexer layer kind: ``full`` scans the visible
    history, ``full_candidates`` also emits source candidate blocks (the
    candidate-source layer), and ``reindex`` scores only the source's
    ``candidate_topk_blocks`` 8-row blocks. Every query reads its request's
    page table of ``table_pages`` columns; decode tables are sized by the
    serving context capacity rather than by the live history, and the scored
    width follows the table.

    ``query_prep`` (unset: the call on rotated BF16 queries) times only the
    call's query preparation instead, the call's queries and weights taken
    pre-RoPE: ``"rope"`` the served sequence, ``rope_weights_inplace`` (in
    place, weight scale 1 so repeated calls keep the weights) then the
    scorer's own pack as the call makes it (``_prepared_index_q``: the pack
    zeroes the block lengths); ``"rope_pack"`` ``rope_index_query`` (the RoPE
    and the pack in one launch where the platform folds them) then the same
    (a packed query: the block lengths zeroed alone). The selection is not
    run, so the in-place rotation's drift over repeated calls cannot change
    the timing of a data-dependent select.

    ``request_metadata`` (boolean, default false) passes the call
    ``new_index_metadata(page_table, visible, request_indices)`` with each
    query row's request index, as the serving decode builds it for paged
    scoring: consecutive rows of one request then share one history walk
    (main's grouped scorer). Without it the call gets no metadata and scores
    every row alone.
    ``validation`` checks the selected rows (``dsv41_topk_scores``) against
    the portable ``index_score``'s scores of every row the query may select
    (its visible history; with ``reindex`` only the candidate blocks' rows).
    A ``full_candidates`` call's candidate blocks are not checked, and a
    ``query_prep`` case has no reference.
    """

    config = _resolve_config(request)
    parameters = request.parameters
    batch = _positive(parameters, "batch")
    q_len_per_req = _positive(parameters, "q_len_per_req")
    contexts = _context_lengths(parameters, batch)
    context_length = max(contexts)
    ratio = _implemented_value(
        "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
    )
    if ratio == 0:
        raise _invalid("DSV4.1 indexer layers compress their history")
    selection = _implemented_value(
        "selection", parameters["selection"], _IMPLEMENTED_SELECTIONS
    )
    table_pages = _positive(parameters, "table_pages")
    query_chunk_size = _positive(parameters, "query_chunk_size")
    history_pages = math.ceil(context_length // ratio / _PAGE_ROWS)
    if table_pages < history_pages:
        raise _invalid("DSV4.1 table_pages must cover the compressed history")
    request_metadata = parameters.get("request_metadata", False)
    shared_table = parameters.get("shared_table", False)
    if not isinstance(request_metadata, bool) or (request_metadata and shared_table):
        raise _invalid(
            "DSV4.1 request_metadata must be a boolean, not with shared_table"
        )
    if parameters.get("query_prep") is not None:
        _no_reference(parameters, "index query_prep")
    validation_config = _validation_config(parameters, "index_topk")
    spec, kernel = _select(
        request,
        platform,
        "dsv41_index_topk",
        {"x": torch.bfloat16},
        {
            "index_heads": config.index_heads,
            "index_k_format": "mxfp4",
            "index_shards": 1,
            "native_indexer": False,
        },
    )
    inputs = index_topk_inputs(
        config,
        contexts,
        q_len_per_req,
        ratio,
        selection,
        table_pages,
        request.seed,
        shared_table=parameters.get("shared_table", False),
    )
    query_prep = parameters.get("query_prep")
    if query_prep not in (None, "rope", "rope_pack"):
        raise _invalid("DSV4.1 query_prep must be rope or rope_pack")
    index_q = inputs["index_q"]
    weights = inputs["weights"]
    if query_prep is not None:
        positions = inputs["positions"]
        rope_table = _randn(
            (int(positions.max()) + 1, 64),
            generator=_generator(request.seed + 1),
            dtype=torch.float32,
        )
    index_cache = inputs["index_cache"]
    page_table = inputs["page_table"]
    visible = inputs["visible"]
    candidate_blocks = inputs["candidate_blocks"]
    candidate_topk = inputs["candidate_topk"]
    tokens = visible.numel()
    out = (
        torch.empty((tokens, config.index_topk), dtype=torch.int32, device="cuda"),
        torch.empty((tokens,), dtype=torch.int32, device="cuda"),
        torch.empty((tokens, candidate_topk), dtype=torch.int32, device="cuda"),
        torch.empty((tokens,), dtype=torch.int32, device="cuda"),
    )

    # Kernels that resolve slots themselves take a trailing slots argument.
    slots = (None,) if True in spec.traits.get("supports_selection_slots", ()) else ()

    request_indices = inputs["requests"].to(torch.int32).contiguous()

    def invoke() -> object:
        from tokenspeed_kernel.ops.attention import dsv41
        from tokenspeed_kernel.ops.attention.dsv41 import new_index_metadata

        # Shared tables are one prefill request (dense); others score paged.
        metadata = (
            new_index_metadata(page_table, visible, None, history_rows=(tokens,))
            if shared_table
            else (
                new_index_metadata(
                    page_table, visible, request_indices, history_rows=None
                )
                if request_metadata
                else None
            )
        )
        if query_prep is not None:
            from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (
                _prepared_index_q,
            )

            if query_prep == "rope":
                query, query_weights = dsv41.rope_weights_inplace(
                    index_q, positions, rope_table, weights, 1.0, None
                )
            else:
                query, query_weights = dsv41.rope_index_query(
                    index_q, positions, rope_table, weights, 1.0
                )
            return _prepared_index_q(query, query_weights, out[3])
        return kernel(
            index_q,
            weights,
            index_cache,
            page_table,
            visible,
            candidate_blocks,
            config.index_topk,
            candidate_topk,
            config.candidate_block_size,
            query_chunk_size,
            _SCORE_CHUNK_SIZE,
            None,
            out,
            metadata,
            *slots,
        )

    def prepare_validation_run(run_index: int) -> ValidationInvocation:
        from tokenspeed_kernel.ops.attention import dsv41
        from tokenspeed_kernel.ops.attention.dsv41 import new_index_metadata

        run = index_topk_inputs(
            config,
            contexts,
            q_len_per_req,
            ratio,
            selection,
            table_pages,
            request.seed + run_index + 1,
            shared_table=shared_table,
        )
        rows = run["visible"].numel()
        run_out = (
            torch.empty((rows, config.index_topk), dtype=torch.int32, device="cuda"),
            torch.empty((rows,), dtype=torch.int32, device="cuda"),
            torch.empty(
                (rows, run["candidate_topk"]), dtype=torch.int32, device="cuda"
            ),
            torch.empty((rows,), dtype=torch.int32, device="cuda"),
        )

        checked = int(validation_config.get("query_rows", rows))
        last = slice(max(0, rows - checked), rows)

        def actual() -> tuple[object, ...]:
            # The timed call's table and metadata (invoke): a shared table is
            # one prefill window.
            metadata = (
                new_index_metadata(
                    run["page_table"], run["visible"], None, history_rows=(rows,)
                )
                if shared_table
                else (
                    new_index_metadata(
                        run["page_table"],
                        run["visible"],
                        run["requests"].to(torch.int32).contiguous(),
                        history_rows=None,
                    )
                    if request_metadata
                    else None
                )
            )
            kernel(
                run["index_q"], run["weights"], run["index_cache"],
                run["page_table"], run["visible"], run["candidate_blocks"],
                config.index_topk, run["candidate_topk"],
                config.candidate_block_size, query_chunk_size,
                _SCORE_CHUNK_SIZE, None, run_out, metadata, *slots,
            )  # fmt: skip
            return ((run_out[0][last], run_out[1][last]),)

        def reference() -> tuple[object, ...]:
            per_row = (
                "index_q",
                "weights",
                "page_table",
                "visible",
                "candidate_blocks",
            )
            rows_checked = {
                key: (value[last] if key in per_row and value is not None else value)
                for key, value in run.items()
            }
            return (
                reference_index_scores(
                    dsv41,
                    rows_checked,
                    config.candidate_block_size,
                    int(rows_checked["visible"].max()),
                ),
            )

        return ValidationInvocation(candidate=actual, reference=reference)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "batch": batch,
            "q_len_per_req": q_len_per_req,
            "context_length": context_length,
            "context_lengths": ",".join(str(c) for c in contexts),
            "compress_ratio": ratio,
            "selection": selection,
            "table_pages": table_pages,
            "history_pages": history_pages,
            "query_chunk_size": query_chunk_size,
            "score_chunk_size": _SCORE_CHUNK_SIZE,
            "candidate_topk": candidate_topk,
            "query_prep": query_prep,
            **({"request_metadata": True} if request_metadata else {}),
            **(
                {"validation": validation_config}
                if validation_config is not None
                else {}
            ),
        },
        validation=_prepared_validation(
            validation_config, prepare_validation_run, ("dsv41_topk_scores",)
        ),
    )


# Query rows scored per index_score call of the reference.
_REFERENCE_SCORE_ROWS = 16


def reference_index_scores(
    dsv41, inputs: dict[str, Any], candidate_block_size: int, columns: int
) -> torch.Tensor:
    """FP32 ``[T, columns]`` reference scores of every logical index row each
    query may select: the portable ``index_score`` (reference rounding) of
    the row ``page_table`` maps it to, ``-inf`` past the query's visible rows,
    on a missing page and, with candidate blocks, outside them."""
    table = inputs["page_table"].long()
    visible = inputs["visible"].long()
    blocks = inputs["candidate_blocks"]
    column = torch.arange(columns, dtype=torch.int64, device=table.device)
    scores = torch.empty(
        (table.shape[0], columns), dtype=torch.float32, device=table.device
    )
    for start in range(0, table.shape[0], _REFERENCE_SCORE_ROWS):
        stop = min(start + _REFERENCE_SCORE_ROWS, table.shape[0])
        page = table[start:stop].gather(
            1,
            (column // _PAGE_ROWS)
            .clamp_max(table.shape[1] - 1)[None, :]
            .expand(stop - start, -1),
        )
        valid = (column[None, :] < visible[start:stop, None]) & (page >= 0)
        if blocks is not None:
            allowed = torch.zeros(
                (stop - start, columns // candidate_block_size + 1),
                dtype=torch.bool,
                device=table.device,
            )
            chosen = blocks[start:stop].long()
            row, slot = (chosen >= 0).nonzero(as_tuple=True)
            allowed[row, chosen[row, slot].clamp_max(allowed.shape[1] - 1)] = True
            valid &= allowed.gather(
                1,
                (column // candidate_block_size)[None, :].expand(stop - start, -1),
            )
        slots = torch.where(valid, page * _PAGE_ROWS + column % _PAGE_ROWS, -1)
        part = dsv41.index_score(
            inputs["index_q"][start:stop],
            inputs["weights"][start:stop],
            inputs["index_cache"],
            slots,
            None,
            None,
        )
        scores[start:stop] = part.float().masked_fill(~valid, -torch.inf)
    return scores


_Q_NORM_PARTS = ("fused", "q_norm")
_Q_NORM_SCALE_LAYOUTS = ("canonical", "swizzled", "packed", "packed_int16")


def prepare_dsv41_q_norm_swa_scatter(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare a decode step's q-latent norm with its SWA rows' insert.

    ``part`` ``"fused"`` (default) times
    ``rmsnorm_quantize_fp8_group32_swa_scatter``: the q latent's RMSNorm and
    group-32 E4M3 quantize (``wq_b``'s input) and the SWA rows' kv_norm, RoPE
    and cache insert in one launch, as main's decode writes them
    (``write_decode_swa_with_q_norm``). ``"q_norm"`` times
    ``rmsnorm_quantize_fp8_group32`` of the same rows alone (the Triton
    solution the model falls back to), the share of the fused launch that
    another implementation runs as its own launch.

    ``rows`` query rows are launched (a captured graph's bucket, its padding
    rows included) and the first ``live_rows`` (default ``rows``) write SWA
    rows, to distinct slots of shuffled 64-row pages past a null page 0;
    padding rows carry slot -1 and write nothing. Pages are ``page_stride``
    bytes apart (default the page's bytes; the served arena's are wider, as
    ``prepare_dsv41_cache_insert`` takes it). ``q_lora_rank`` (default
    1280) is the latent's width; ``scale_layout`` (default ``"canonical"``)
    and ``return_normalized`` (default false) are the model's arguments.
    ``cache_format`` ``"v41"`` (default) writes the V4.1 SWA rows, ``"e4m3"``
    the E4M3 rows at unit scale (``TOKENSPEED_DSV41_KV_E4M3=1``'s format,
    which the same launch writes when the backend's SWA format is it).

    ``validation`` (``"fused"`` only) checks the codes, the scales and every
    cache byte against the separate ``rmsnorm_quantize_fp8_group32`` and
    ``swa_rope_scatter``, bit for bit.
    """
    config = _resolve_config(request)
    parameters = request.parameters
    part = _implemented_value("part", parameters.get("part", "fused"), _Q_NORM_PARTS)
    rows = _positive(parameters, "rows")
    live = parameters.get("live_rows", rows)
    if not isinstance(live, int) or isinstance(live, bool) or not 0 < live <= rows:
        raise _invalid("DSV4.1 live_rows must be an integer in [1, rows]")
    width = parameters.get("q_lora_rank", 1280)
    if not isinstance(width, int) or isinstance(width, bool) or width % 128:
        raise _invalid("DSV4.1 q_lora_rank must be a multiple of 128")
    scale_layout = _implemented_value(
        "scale_layout",
        parameters.get("scale_layout", "canonical"),
        _Q_NORM_SCALE_LAYOUTS,
    )
    return_normalized = parameters.get("return_normalized", False)
    if not isinstance(return_normalized, bool):
        raise _invalid("DSV4.1 return_normalized must be a boolean")
    cache_format = parameters.get("cache_format", "v41")
    if cache_format not in _SELECTED_CACHE_FORMATS:
        raise _invalid("DSV4.1 cache_format must be 'v41' or 'e4m3'")
    swa_format = _SELECTED_CACHE_FORMATS[cache_format][0]
    page_bytes = _PAGE_ROWS * _ROW_BYTES[swa_format]
    page_stride = parameters.get("page_stride", page_bytes)
    if (
        not isinstance(page_stride, int)
        or isinstance(page_stride, bool)
        or page_stride < page_bytes
        or page_stride % 512
    ):
        raise _invalid(
            "DSV4.1 page_stride must be a multiple of 512 bytes holding a page"
        )
    if part != "fused":
        _no_reference(parameters, "q_norm part (the fused writer's own reference)")
    validation_config = _validation_config(parameters, "q_norm_swa_scatter")
    if part == "fused":
        spec, kernel = _select(
            request,
            platform,
            "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
            {"values": torch.bfloat16},
            {},
        )
    else:
        spec, kernel = _select(
            request,
            platform,
            "rmsnorm_fp8_group32_ue8m0",
            {"x": torch.bfloat16},
            {},
            family="quantization",
            solution="triton",
        )
    pages = math.ceil(live / _PAGE_ROWS) + 1
    eps = 1e-6

    def build(seed: int) -> dict[str, Any]:
        generator = _generator(seed)
        order = 1 + torch.randperm(pages - 1, device="cuda", generator=generator)
        logical = torch.arange(rows, dtype=torch.int64, device="cuda")
        slots = (order[logical // _PAGE_ROWS % (pages - 1)] * _PAGE_ROWS) + (
            logical % _PAGE_ROWS
        )
        return {
            "values": _randn((rows, width), generator=generator),
            "weight": _randn((width,), generator=generator),
            "swa": _randn((rows, _HEAD_DIM), generator=generator),
            "positions": torch.randint(
                0, 65536, (rows,), device="cuda", generator=generator
            ),
            "cos_sin": _randn((65536, 64), generator=generator, dtype=torch.float32),
            "cache": torch.zeros(
                pages * page_stride, dtype=torch.uint8, device="cuda"
            ).as_strided(
                (pages, _PAGE_ROWS, _ROW_BYTES[swa_format]),
                (page_stride, _ROW_BYTES[swa_format], 1),
            ),
            "slots": slots.masked_fill(logical >= live, -1),
            "norm_weight": _randn((_HEAD_DIM,), generator=generator),
        }

    def call(t: dict[str, Any]):
        if part == "q_norm":
            return lambda: kernel(
                t["values"],
                t["weight"],
                eps,
                scale_layout=scale_layout,
                return_normalized=return_normalized,
            )
        return lambda: kernel(
            t["values"], t["weight"], eps, scale_layout, return_normalized,
            t["swa"], t["positions"], t["cos_sin"], t["cache"], t["slots"],
            swa_format, t["norm_weight"], eps,
        )  # fmt: skip

    def prepare_validation_run(run_index: int) -> ValidationInvocation:
        from tokenspeed_kernel.ops.attention import dsv41
        from tokenspeed_kernel.ops.quantization import rmsnorm_quantize_fp8_group32

        t = build(request.seed + run_index + 1)
        reference_cache = torch.zeros(
            pages * page_stride, dtype=torch.uint8, device="cuda"
        ).as_strided(t["cache"].shape, t["cache"].stride())
        candidate = call(t)

        def as_bytes(codes, scales, cache) -> tuple[object, ...]:
            return tuple(
                x.contiguous().view(torch.uint8).float() for x in (codes, scales, cache)
            )

        def reference() -> tuple[object, ...]:
            _, codes, scales = rmsnorm_quantize_fp8_group32(
                t["values"],
                t["weight"],
                eps,
                scale_layout=scale_layout,
                return_normalized=False,
                override=None,
                solution="triton",
            )
            dsv41.swa_rope_scatter(
                t["swa"], t["positions"], t["cos_sin"], reference_cache,
                t["slots"], swa_format, None, t["norm_weight"], eps,
            )  # fmt: skip
            return as_bytes(codes, scales, reference_cache)

        def actual() -> tuple[object, ...]:
            _, codes, scales = candidate()
            return as_bytes(codes, scales, t["cache"])

        return ValidationInvocation(candidate=actual, reference=reference)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=call(build(request.seed))),
        parameters={
            **_common_parameters(config),
            "part": part,
            "rows": rows,
            "live_rows": live,
            "q_lora_rank": width,
            "scale_layout": scale_layout,
            "return_normalized": return_normalized,
            "cache_format": cache_format,
            "page_stride": page_stride,
            **(
                {"validation": validation_config}
                if validation_config is not None
                else {}
            ),
        },
        validation=_prepared_validation(
            validation_config, prepare_validation_run, ("close", "close", "close")
        ),
    )
