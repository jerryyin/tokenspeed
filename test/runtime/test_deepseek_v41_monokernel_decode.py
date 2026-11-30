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

"""DeepSeek V4.1 decode with ``--decode-monokernel`` equals the regular decode
bit for bit (the real checkpoint, TP4 on 4 GPUs or TP2 on 2).

Two headless TokenSpeed engines serve the same checkpoint one after the
other, the regular one and one with ``--decode-monokernel``, and each
generates greedily from the same prompts in one batch (decode steps of 1-4
rows: every layer's K1 / K2 launches, the regular indexer chain between
them and the regular MoE). The generated token ids and every generated
token's logprob must be equal (the logprob compares the whole decode step's
logits bit for bit through the LM head), in eager mode and with CUDA graphs.
Prefill runs the regular code in both, so the KV caches the decode steps
start from are the same; the monokernel's SWA records then flow into the
caches the next steps read, so a wrong record shows as a later mismatch.

This is the model-level form of the design's layer test: TokenSpeed's V4.1
loader checks the checkpoint's 40-layer coverage, so a few-layer model of the
real weights needs a loader option first; every layer here is a monokernel
layer, which a few-layer test would only sample.

Environment: ``DSV41_MONOKERNEL_MODEL`` (the checkpoint directory; the test
skips without it), ``DSV41_MONOKERNEL_ARGS`` (more server arguments, for
example the serving recipe's, shell-quoted) and ``DSV41_MONOKERNEL_TP`` (the
engines' tensor-parallel size, 4 by default or 2: attention TP over MoE TP,
the layouts ``--decode-monokernel`` serves). The engines run on the first
``DSV41_MONOKERNEL_TP`` visible GPUs.

``test_chained_moe_decode_equals_regular_decode`` (TP4 or TP2) starts the
monokernel engine with ``TOKENSPEED_DSV41_MONOKERNEL_MOE=1``, which chains
the MoE into every layer's K2 launch (build step 5), against the same
regular engine. ``test_k2i_decode_equals_regular_decode`` (TP4 or TP2) starts
it with ``TOKENSPEED_DSV41_MONOKERNEL_K2I=1``, which scores and selects on
every index source (layers 2, 8, 14, 20, 24-36) with one K2i launch (build
step 6) instead of the regular indexer kernels."""

from __future__ import annotations

import os
import shlex
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=1800, suite="runtime-4gpu")

MODEL = os.environ.get("DSV41_MONOKERNEL_MODEL")
if not MODEL:
    pytest.skip("DSV41_MONOKERNEL_MODEL is not set", allow_module_level=True)

from tokenspeed.runtime.entrypoints.wire_driver import (  # noqa: E402
    WireDriver,
    generate_request,
)

PROMPTS = (
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Explain in one sentence why the sky is blue.",
    "12 * 17 =",
)
GREEDY = {"temperature": 0.0, "max_new_tokens": 24, "ignore_eos": True}
TP = int(os.environ.get("DSV41_MONOKERNEL_TP", "4"))
if TP not in (2, 4):
    raise ValueError(f"DSV41_MONOKERNEL_TP={TP}: the monokernels serve TP4 or TP2")
MODES = {
    "eager": ["--enforce-eager"],
    "graph": ["--cudagraph-capture-sizes", "1", "2", "4"],
}


def engine_args(
    mode_args: list[str],
    monokernel: bool,
    max_model_len: int = 4096,
    logprobs: bool = True,
    tp: int | None = None,
) -> list[str]:
    """The engine command line of this test's engines at tensor-parallel
    size ``tp`` (``DSV41_MONOKERNEL_TP`` when None): ``mode_args``
    (``MODES``' values or other graph flags), ``DSV41_MONOKERNEL_ARGS`` and
    ``--decode-monokernel`` when ``monokernel``; ``logprobs=False`` drops
    ``--enable-output-logprobs`` (synthetic acceptance refuses it). The
    decode-step bench
    (``tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/
    decode_step_bench.py``) builds its engines with it too."""
    args = [
        "--model",
        MODEL,
        "--tensor-parallel-size",
        str(TP if tp is None else tp),
        "--max-model-len",
        str(max_model_len),
        # The checkpoint's tokenizer runs its encoding/encoding.py.
        "--trust-remote-code",
        # Without it the engine refuses (aborts) a request for logprobs.
        *(["--enable-output-logprobs"] if logprobs else []),
        *mode_args,
        *shlex.split(os.environ.get("DSV41_MONOKERNEL_ARGS", "")),
    ]
    if monokernel:
        args.append("--decode-monokernel")
    return args


def _generate(mode: str, monokernel: bool, prompts) -> list[tuple[list, list]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    args = engine_args(MODES[mode], monokernel)
    with WireDriver(
        args, num_engines=1, routing="round_robin", startup_timeout_s=3600
    ) as driver:
        completions = driver.generate(
            [
                generate_request(tokenizer.encode(p), GREEDY, return_logprob=True)
                for p in prompts
            ]
        )
    for c in completions:
        # A refused or cut request has no tokens to compare: equal empty
        # outputs would pass the comparison without a single decode step.
        assert c.finish_reason == "length", (c.finish_reason, c.finish_details)
        assert len(c.output_ids) == GREEDY["max_new_tokens"], c.output_ids
        assert len(c.output_token_logprobs) == len(c.output_ids)
    return [(c.output_ids, c.output_token_logprobs) for c in completions]


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("batch", [1, 4])
def test_monokernel_decode_equals_regular_decode(mode: str, batch: int) -> None:
    prompts = PROMPTS[:batch]
    regular = _generate(mode, False, prompts)
    monokernel = _generate(mode, True, prompts)
    for i, ((ids, logprobs), (mk_ids, mk_logprobs)) in enumerate(
        zip(regular, monokernel)
    ):
        assert mk_ids == ids, (mode, batch, i, ids, mk_ids)
        assert mk_logprobs == logprobs, (mode, batch, i, logprobs, mk_logprobs)


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("batch", [1, 4])
def test_chained_moe_decode_equals_regular_decode(
    mode: str, batch: int, monkeypatch
) -> None:
    """The monokernel engine with the MoE chained into K2 (the switch in
    its environment) against the regular engine."""
    prompts = PROMPTS[:batch]
    regular = _generate(mode, False, prompts)
    monkeypatch.setenv("TOKENSPEED_DSV41_MONOKERNEL_MOE", "1")
    monokernel = _generate(mode, True, prompts)
    for i, ((ids, logprobs), (mk_ids, mk_logprobs)) in enumerate(
        zip(regular, monokernel)
    ):
        assert mk_ids == ids, (mode, batch, i, ids, mk_ids)
        assert mk_logprobs == logprobs, (mode, batch, i, logprobs, mk_logprobs)


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("batch", [1, 4])
def test_k2i_decode_equals_regular_decode(mode: str, batch: int, monkeypatch) -> None:
    """The monokernel engine with K2i on the index sources (the switch in
    its environment) against the regular engine."""
    prompts = PROMPTS[:batch]
    regular = _generate(mode, False, prompts)
    monkeypatch.setenv("TOKENSPEED_DSV41_MONOKERNEL_K2I", "1")
    monokernel = _generate(mode, True, prompts)
    for i, ((ids, logprobs), (mk_ids, mk_logprobs)) in enumerate(
        zip(regular, monokernel)
    ):
        assert mk_ids == ids, (mode, batch, i, ids, mk_ids)
        assert mk_logprobs == logprobs, (mode, batch, i, logprobs, mk_logprobs)
