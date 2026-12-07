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
)
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, load_builtin_kernels
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "prepare_dsv41_index_topk",
    "prepare_dsv41_selected_attention",
    "prepare_dsv4_prefill",
]


_IMPLEMENTED_MODEL_PROFILES = frozenset({"dsv41_flash_tp4"})
_IMPLEMENTED_COMPRESS_RATIOS = frozenset({0, 1, 2})
_IMPLEMENTED_SELECTIONS = frozenset({"full", "full_candidates", "reindex"})
# The AMD indexer's two-level selection mode (TOKENSPEED_DSV41_INDEX_TWO_LEVEL)
# a case may pin; absent, the process's mode applies.
_IMPLEMENTED_TWO_LEVEL = frozenset({"decode", "all", "off"})
_HEAD_DIM = 512
_INDEX_HEAD_DIM = 128
_PAGE_ROWS = 64
_ROW_BYTES = {"swa": 528, "global": 288, "index": 68}
_ROW_DIMS = {"swa": _HEAD_DIM, "global": _HEAD_DIM, "index": _INDEX_HEAD_DIM}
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
    if parameters.get("validation") is not None:
        raise _invalid("DSV4.1 benchmark correctness validation is not implemented")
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


def _select(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    mode: str,
    signature_roles: dict[str, torch.dtype],
    traits: dict[str, object],
) -> tuple[KernelSpec, Any]:
    load_builtin_kernels()
    signature = format_signature(
        **{role: dense_tensor_format(dtype) for role, dtype in signature_roles.items()}
    )
    try:
        selected = select_kernel(
            "attention",
            mode,
            signature,
            platform=platform,
            traits=traits,
            solution=request.solution,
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


def _query_positions(
    batch: int, q_len_per_req: int, context_length: int, contexts=None
) -> tuple[torch.Tensor, torch.Tensor]:
    if context_length < q_len_per_req:
        raise _invalid("DSV4.1 context_length must cover the query tokens")
    offsets = torch.arange(q_len_per_req, dtype=torch.int64, device="cuda")
    if contexts is None:
        positions = (context_length - q_len_per_req + offsets).repeat(batch)
    else:
        # One context per request: each request's rows end at its context.
        ends = torch.tensor(contexts, dtype=torch.int64, device="cuda")
        positions = (ends[:, None] - q_len_per_req + offsets[None, :]).flatten()
    requests = torch.arange(batch, dtype=torch.int64, device="cuda")
    return positions, requests.repeat_interleave(q_len_per_req)


# Per-request context profiles of an indexer case: ``uniform`` gives every
# request ``context_length``; ``spread16`` cycles requests through 16 shares
# of ``context_length`` (the longest request's context), so one request in 16
# holds the longest context and the shares' mean is 0.244 of it (the longest
# is 4.1x the mean). It stands for a DEP8 rank's decode batch, whose requests'
# contexts span an order of magnitude (agentic sessions of 3k to 470k prompt
# tokens): at context_length 655,360 the mean context is 160k, the gate-off
# Mix kinds' 160-167k decode context.
_CONTEXT_PROFILES = {
    "uniform": (1.0,),
    "spread16": (
        1.0,
        0.45,
        0.35,
        0.3,
        0.27,
        0.24,
        0.22,
        0.2,
        0.18,
        0.16,
        0.14,
        0.12,
        0.1,
        0.08,
        0.06,
        0.04,
    ),
}


def request_contexts(
    batch: int, q_len_per_req: int, context_length: int, profile: str
) -> list[int]:
    """Each request's context under ``profile``: request i takes share
    ``i % len(shares)`` of ``context_length``, rounded down, at least
    ``q_len_per_req``."""
    shares = _CONTEXT_PROFILES[
        _implemented_value("context_profile", profile, frozenset(_CONTEXT_PROFILES))
    ]
    return [
        max(q_len_per_req, int(context_length * shares[i % len(shares)]))
        for i in range(batch)
    ]


_INDEX_SELECTS = ("default", "balanced")


def _with_index_select(registration: str, choice: str, invoke):
    """``invoke`` with the gfx950 CSA2 row selector's balanced slices on
    (``index_select`` ``balanced``) or as the process has them (``default``).

    Only the gfx950 registration has the balanced choice; another
    registration is not applicable. The switch is held while the call
    launches, so an eager warmup and a graph capture both record it.
    """
    choice = _implemented_value("index_select", choice, frozenset(_INDEX_SELECTS))
    if choice == "default":
        return invoke
    if not registration.endswith("_gfx950"):
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"index_select 'balanced' needs a gfx950 registration, not {registration}",
        )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        use_balanced_select,
    )

    def invoke_balanced() -> object:
        with use_balanced_select(True):
            return invoke()

    return invoke_balanced


_SELECTED_KERNELS = ("default", "waves")


def _with_selected_waves(registration: str, invoke):
    """``invoke`` with the gfx950 selected attention's eight-wave kernel on.

    Only the gfx950 registrations have that kernel; any other registration is
    not applicable. The switch is held while the call launches, so an eager
    warmup and a graph capture both record the eight-wave kernel.
    """
    if not registration.endswith("_gfx950"):
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"selected_kernel 'waves' needs a gfx950 registration, not {registration}",
        )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected import (
        use_selected_waves,
    )

    def invoke_waves() -> object:
        with use_selected_waves(True):
            return invoke()

    return invoke_waves


_INDEX_SCORES = {"default": None, "balanced": 32768, "balanced-64k": 65536}


def _with_index_score(registration: str, choice: str, invoke):
    """``invoke`` with the gfx950 per-row CSA2 scorer's balanced CTA budget on
    (``index_score`` ``balanced``: 32,768 CTAs a launch, ``balanced-64k``:
    65,536) or as the process has it (``default``).

    Only the gfx950 registration has the balanced budget; another
    registration is not applicable. The switch is held while the call
    launches, so an eager warmup and a graph capture both record it.
    """
    choice = _implemented_value("index_score", choice, frozenset(_INDEX_SCORES))
    if choice == "default":
        return invoke
    if not registration.endswith("_gfx950"):
        raise BenchmarkCaseError(
            BenchmarkStatus.NOT_APPLICABLE,
            f"index_score {choice!r} needs a gfx950 registration, not {registration}",
        )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        use_balanced_score,
    )

    def invoke_balanced() -> object:
        with use_balanced_score(True, _INDEX_SCORES[choice]):
            return invoke()

    return invoke_balanced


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
    nothing. ``selected_kernel`` (default ``"default"``) set to ``"waves"``
    runs the gfx950 registration with its opt-in eight-wave DMA-ring kernel
    (``use_selected_waves``), so one suite times both kernels on one call.
    """

    config = _resolve_config(request)
    parameters = request.parameters
    batch = _positive(parameters, "batch")
    q_len_per_req = _positive(parameters, "q_len_per_req")
    context_length = _positive(parameters, "context_length")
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
    selected_kernel = parameters.get("selected_kernel", "default")
    if selected_kernel not in _SELECTED_KERNELS:
        raise _invalid(
            f"DSV4.1 selected_kernel must be one of {', '.join(_SELECTED_KERNELS)}"
        )
    spec, kernel = _select(
        request,
        platform,
        "dsv41_selected_attention_rope" if output_rope else "dsv41_selected_attention",
        {"x": torch.bfloat16},
        {} if output_rope else {"flashmla_eligible": False},
    )

    generator = _generator(request.seed)
    positions, requests = _query_positions(batch, q_len_per_req, context_length)
    tokens = positions.numel()
    q = _randn((tokens, config.local_heads, _HEAD_DIM), generator=generator)
    attn_sink = _randn((config.local_heads,), generator=generator, dtype=torch.float32)

    # The ring holds the window plus the verified tokens without aliasing.
    ring_rows = (
        math.ceil((config.swa_window + q_len_per_req) / _PAGE_ROWS) + 1
    ) * _PAGE_ROWS
    swa_cache = _filled_cache("swa", batch * ring_rows, generator=generator)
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
    global_rows = 0
    if ratio:
        global_rows = math.ceil(context_length // ratio / _PAGE_ROWS) * _PAGE_ROWS
        global_cache = _filled_cache(
            "global", batch * max(global_rows, _PAGE_ROWS), generator=generator
        )
        rows, global_lens = spread_rows((positions + 1) // ratio, config.index_topk)
        global_slots = torch.where(
            rows >= 0, rows + (requests * global_rows)[:, None].to(torch.int32), -1
        ).to(torch.int32)

    query_rows = graph_batch * q_len_per_req
    if query_rows > tokens:
        q = pad_query_rows(q, query_rows, 0.0)
        positions = pad_query_rows(positions, query_rows, 0)
        swa_slots = pad_query_rows(swa_slots, query_rows, -1)
        swa_lens = pad_query_rows(swa_lens, query_rows, 0)
        if ratio:
            global_slots = pad_query_rows(global_slots, query_rows, -1)
            global_lens = pad_query_rows(global_lens, query_rows, 0)

    out = torch.empty_like(q)

    if output_rope:
        # The inverse RoPE table [positions, rope_dim] the decode epilogue
        # reads; its values do not change the work.
        rope_cos_sin = _randn(
            (context_length, 64), generator=generator, dtype=torch.float32
        )

        def invoke_rope() -> object:
            return kernel(
                q,
                swa_cache,
                swa_slots,
                swa_lens,
                global_cache,
                global_slots,
                global_lens,
                attn_sink,
                config.softmax_scale,
                None,
                positions,
                rope_cos_sin,
            )

    def invoke() -> object:
        return kernel(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            config.softmax_scale,
            out,
            _DECODE_QUERY_TILE,
            None,
            None,
            None,
        )

    chosen = invoke_rope if output_rope else invoke
    if selected_kernel == "waves":
        chosen = _with_selected_waves(spec.name, chosen)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=chosen),
        parameters={
            **_common_parameters(config),
            "batch": batch,
            "q_len_per_req": q_len_per_req,
            "context_length": context_length,
            "compress_ratio": ratio,
            "output_rope": output_rope,
            "graph_batch": graph_batch,
            "selected_kernel": selected_kernel,
            "query_rows": query_rows,
            "swa_ring_rows_per_request": ring_rows,
            "global_rows_per_request": global_rows,
            "selected_width": config.swa_window + (config.index_topk if ratio else 0),
        },
        validation=None,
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


def prepare_dsv4_prefill(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one V4.1 prefill selected-attention call over a dense workspace.

    One request contributes ``tokens`` queries after ``prefix_tokens`` cached
    tokens. The BF16 workspace holds the retained SWA prefix, the current
    chunk and, for compressed layers, the whole compressed history; indices
    concatenate the 128-row window with up to ``index_topk`` selected history
    rows, as the backend builds them.
    """

    config = _resolve_config(request)
    parameters = request.parameters
    prefix_tokens = _nonnegative(parameters, "prefix_tokens")
    tokens = _positive(parameters, "tokens")
    ratio = _implemented_value(
        "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
    )
    width = config.swa_window + (config.index_topk if ratio else 0)
    spec, _ = _select(
        request,
        platform,
        "dsv4_prefill",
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

    from tokenspeed_kernel.ops.attention.dsv4 import dsv4_prefill

    def invoke() -> object:
        return dsv4_prefill(
            q=q,
            kv=kv,
            indices=indices,
            lens=lens,
            attn_sink=attn_sink,
            softmax_scale=config.softmax_scale,
            out=out,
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
    width follows the table. Like the runtime, a decode case passes index
    metadata with per-row request ids and no prefill history runs, and a
    ``shared_table`` case one history run. ``index_two_level`` (optional:
    ``decode``, ``all`` or ``off``) pins the AMD indexer's two-level mode for
    the call, so one suite compares the block-maxima chain with one level.
    """

    config = _resolve_config(request)
    parameters = request.parameters
    batch = _positive(parameters, "batch")
    q_len_per_req = _positive(parameters, "q_len_per_req")
    context_length = _positive(parameters, "context_length")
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
    two_level = parameters.get("index_two_level")
    if two_level is not None:
        two_level = _implemented_value(
            "index_two_level", two_level, _IMPLEMENTED_TWO_LEVEL
        )
    history_pages = math.ceil(context_length // ratio / _PAGE_ROWS)
    if table_pages < history_pages:
        raise _invalid("DSV4.1 table_pages must cover the compressed history")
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

    generator = _generator(request.seed)
    # context_length is the longest request's context; context_profile
    # (default uniform) spreads the others below it.
    context_profile = parameters.get("context_profile", "uniform")
    positions, requests = _query_positions(
        batch,
        q_len_per_req,
        context_length,
        request_contexts(batch, q_len_per_req, context_length, context_profile),
    )
    tokens = positions.numel()
    index_q = _randn((tokens, config.index_heads, _INDEX_HEAD_DIM), generator=generator)
    weights = _randn((tokens, config.index_heads), generator=generator).mul_(
        config.index_weight_scale
    )
    # Page zero is the null page; each request owns history_pages live pages.
    index_cache = _filled_cache(
        "index", (1 + batch * history_pages) * _PAGE_ROWS, generator=generator
    )
    column = torch.arange(table_pages, dtype=torch.int32, device="cuda")
    request_tables = torch.where(
        column[None, :] < history_pages,
        1
        + torch.arange(batch, dtype=torch.int32, device="cuda")[:, None] * history_pages
        + column[None, :],
        -1,
    )
    if parameters.get("shared_table", False):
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
    out = (
        torch.empty((tokens, config.index_topk), dtype=torch.int32, device="cuda"),
        torch.empty((tokens,), dtype=torch.int32, device="cuda"),
        torch.empty((tokens, candidate_topk), dtype=torch.int32, device="cuda"),
        torch.empty((tokens,), dtype=torch.int32, device="cuda"),
    )

    request_ids = requests.to(torch.int32).contiguous()

    def invoke() -> object:
        from tokenspeed_kernel.ops.attention.dsv41 import new_index_metadata

        # Shared tables are one prefill request (dense); others are the
        # served decode/verify geometry: request ids, no history runs.
        metadata = (
            new_index_metadata(page_table, visible, None, history_rows=(tokens,))
            if parameters.get("shared_table", False)
            else new_index_metadata(page_table, visible, request_ids, history_rows=None)
        )
        if two_level is None:
            return call(metadata)
        from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer

        saved = indexer._TWO_LEVEL_MODE
        indexer._TWO_LEVEL_MODE = two_level
        try:
            return call(metadata)
        finally:
            indexer._TWO_LEVEL_MODE = saved

    def call(metadata) -> object:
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
            index_metadata=metadata,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(
            invoke=_with_index_score(
                spec.name,
                parameters.get("index_score", "default"),
                _with_index_select(
                    spec.name, parameters.get("index_select", "default"), invoke
                ),
            )
        ),
        parameters={
            **_common_parameters(config),
            "batch": batch,
            "q_len_per_req": q_len_per_req,
            "context_length": context_length,
            "context_profile": context_profile,
            "index_select": parameters.get("index_select", "default"),
            "index_score": parameters.get("index_score", "default"),
            "compress_ratio": ratio,
            "selection": selection,
            "table_pages": table_pages,
            "history_pages": history_pages,
            "query_chunk_size": query_chunk_size,
            "score_chunk_size": _SCORE_CHUNK_SIZE,
            "candidate_topk": candidate_topk,
            **({} if two_level is None else {"index_two_level": two_level}),
        },
        validation=None,
    )
