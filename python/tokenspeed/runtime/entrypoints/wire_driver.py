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

"""Drive a headless engine over its msgpack wire, for tests and tools.

``WireDriver`` starts the headless launcher (``entrypoints/engine.py``) and
binds the frontend sockets its ranks dial with the Rust client
(``tokenspeed_engine.FrontendListener``, ``ts-client``). It submits token-id
requests and gathers their outputs, and runs control operations on every
engine. It is no serving frontend: it has no tokenizer, detokenizer, stop
strings, n > 1 or HTTP surface, which are SMG's and Dynamo's.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import signal
import subprocess
import sys
import threading
import time
import uuid

from tokenspeed_engine import FrontendListener

from tokenspeed.runtime.engine import zmq_wire
from tokenspeed.runtime.engine.io_struct import (
    MsgpackEncoder,
    TokenizedGenerateReqInput,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils.process import STOP_WITH_PARENT_ENV

# How long one message may wait for an engine's socket.
_SEND_TIMEOUT_S = 60.0
# How long the launcher may take to stop its ranks before it is killed with
# them (it gives a rank 30 s to exit itself).
_SHUTDOWN_GRACE_S = 60.0


def generate_request(
    input_ids: list[int], sampling_params: dict, **fields
) -> TokenizedGenerateReqInput:
    """A generate request as the engines take it, with a fresh request id.

    Args:
        input_ids: The prompt.
        sampling_params: ``SamplingParams``' fields.
        **fields: Any other ``TokenizedGenerateReqInput`` field: logprobs,
            the PD bootstrap, multimodal inputs, a DP pin, ...
    """
    return TokenizedGenerateReqInput(
        rid=uuid.uuid4().hex,
        input_ids=list(input_ids),
        sampling_params=SamplingParams(**sampling_params),
        **fields,
    )


@dataclasses.dataclass
class Completion:
    """A finished request's outputs, gathered from its chunks."""

    output_ids: list[int] = dataclasses.field(default_factory=list)
    # "stop", "length" or "abort".
    finish_reason: str | None = None
    # The finish reason in full: the matched token, an abort's message.
    finish_details: dict | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Reasoning tokens generated so far, excluding structural markers.
    reasoning_tokens: int = 0
    # Prompt tokens served from the prefix cache.
    cached_tokens: int = 0
    output_token_logprobs: list[float] = dataclasses.field(default_factory=list)
    # Selected-token cumulative probability diagnostics, parallel to logprobs.
    output_token_cumulative_probs: list[float] = dataclasses.field(default_factory=list)
    # The prompt logprobs (None for the first position) and their tokens.
    input_token_logprobs: tuple[list[float | None], list[int]] | None = None
    # With speculative decoding: verify rounds, and accepted tokens per round.
    spec_verify_ct: int | None = None
    accept_draft_tokens: float | None = None
    # time.monotonic() when the driver received each chunk (one a decode
    # round with stream_interval 1), for benches timing the rounds.
    chunk_times: list[float] = dataclasses.field(default_factory=list)

    def add(self, chunk: dict) -> None:
        cumulative_probs = chunk["output_token_cumulative_probs"]
        if cumulative_probs and (
            len(cumulative_probs) != len(chunk["output_ids"])
            or len(cumulative_probs) != len(chunk["output_token_logprobs"])
        ):
            raise ValueError(
                "Cumulative probabilities must match the chunk's tokens and logprobs"
            )
        self.output_ids.extend(chunk["output_ids"])
        self.output_token_logprobs.extend(chunk["output_token_logprobs"])
        self.output_token_cumulative_probs.extend(cumulative_probs)
        self.finish_reason = chunk["finish_reason"]
        self.finish_details = chunk["finish_details"]
        self.prompt_tokens = chunk["prompt_tokens"]
        self.completion_tokens = chunk["completion_tokens"]
        self.reasoning_tokens = chunk["reasoning_tokens"]
        self.cached_tokens = chunk["cached_tokens"]
        if chunk["input_token_logprobs"] is not None:
            self.input_token_logprobs = chunk["input_token_logprobs"]
        self.spec_verify_ct = chunk["spec_verify_ct"]
        self.accept_draft_tokens = chunk["accept_draft_tokens"]


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_process_group(process: subprocess.Popen, grace_s: float) -> None:
    """Stop a launcher that leads its own process group, and every rank in it.

    SIGTERM goes to the launcher first, then to whatever is left of its group,
    and both get ``grace_s`` (one budget) to exit before the group is
    SIGKILLed: a rank running under a profiler such as rocprofv3 writes its
    traces when it exits on SIGTERM, and a SIGKILL right after the launcher
    exits would lose them."""
    deadline = time.monotonic() + grace_s
    pgid = process.pid
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    # The launcher is reaped by poll(), so the group is gone once its ranks are.
    while process.poll() is not None and _group_alive(pgid) and time.monotonic() < deadline:
        time.sleep(0.2)
    # Whatever is left of the process group: ranks that did not stop in the
    # grace, or all of it when the launcher itself did not stop.
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


class WireDriver:
    """A headless engine and the frontend connection to it.

    Not thread-safe: one call at a time per driver. Drivers of the two
    roles of a disaggregated deployment run their calls on two threads.
    """

    def __init__(
        self,
        server_args: list[str],
        *,
        num_engines: int,
        routing: str,
        startup_timeout_s: float,
        env: dict[str, str] | None = None,
    ):
        """Start the engine and wait until every engine registered.

        The engine stops when the thread that constructs the driver exits
        (``PR_SET_PDEATHSIG``), so construct it on a thread that outlives the
        driver: the main thread, or a pool kept open until ``shutdown()``.

        Args:
            server_args: The engine's command line (``ServerArgs``), without
                the frontend address, which the driver adds.
            num_engines: The engine's attention-DP ranks.
            routing: How requests are placed on them: ``"round_robin"``,
                ``"least_in_flight"`` or ``"minimum_cache_usage"``, or
                ``"bootstrap_room"`` for a disaggregated role.
            startup_timeout_s: How long the engine may take to register.
            env: Variables to set for the engine's processes over this
                process's environment, such as ``CUDA_VISIBLE_DEVICES``.

        Raises:
            RuntimeError: the engine exited, or did not register in time.
        """
        listener = FrontendListener.bind(
            handshake_address="tcp://127.0.0.1:0",
            input_address="tcp://127.0.0.1:0",
            output_address="tcp://127.0.0.1:0",
            first_engine_index=0,
            num_engines=num_engines,
            routing=routing,
            handshake_timeout_s=startup_timeout_s,
            send_timeout_s=_SEND_TIMEOUT_S,
        )
        handshake_port = listener.handshake_address.rsplit(":", 1)[1]
        pending = listener.accept()
        # What the engine was started with, for callers that borrow it.
        self.server_args = list(server_args)
        self.num_engines = num_engines
        self.routing = routing
        self.startup_timeout_s = startup_timeout_s
        self._encoder = MsgpackEncoder()
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tokenspeed.runtime.entrypoints.engine",
                *server_args,
                "--data-parallel-address",
                "127.0.0.1",
                "--data-parallel-rpc-port",
                handshake_port,
                "--zmq-engine-index",
                "0",
            ],
            # The launcher gets SIGTERM when this process dies, even by a
            # signal that skips shutdown() (a killed pytest), so its ranks
            # do not outlive the caller on the GPUs.
            env={**os.environ, **(env or {}), STOP_WITH_PARENT_ENV: str(os.getpid())},
            # Its own process group, so a shutdown reaches every rank.
            start_new_session=True,
        )
        accepted: dict = {}

        def accept() -> None:
            try:
                accepted["frontend"] = pending.wait()
            except Exception as error:  # noqa: BLE001 - re-raised below
                accepted["error"] = error

        waiter = threading.Thread(target=accept, daemon=True)
        waiter.start()
        try:
            while waiter.is_alive():
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"the engine exited with rc={self.process.returncode} "
                        "before it registered"
                    )
                waiter.join(timeout=0.5)
            if "error" in accepted:
                raise RuntimeError(
                    f"the engine did not register: {accepted['error']}"
                ) from accepted["error"]
        except BaseException:
            self._stop_process()
            raise
        self.frontend = accepted["frontend"]

    def engines(self) -> list[dict]:
        """The engines as they registered: index, ``max_model_len``, DP rank
        and size, ``kv_cache_size_tokens`` (the tokens its cache holds)."""
        return list(self.frontend.engines())

    def generate(self, requests: list[TokenizedGenerateReqInput]) -> list[Completion]:
        """Run ``requests`` together; their completions, in order.

        A request the engine refuses completes with an ``"abort"`` finish
        reason and the refusal in its ``finish_details``.
        """
        return asyncio.run(self._generate(requests))

    async def _generate(self, requests):
        completions = {request.rid: Completion() for request in requests}
        for request in requests:
            frames = [bytes(frame) for frame in self._encoder.encode(request)]
            await self.frontend.generate(frames)
        unfinished = set(completions)
        while unfinished:
            for rid, chunk in await self.frontend.next_outputs():
                if rid not in completions:
                    # A request of an earlier call that did not finish.
                    continue
                if isinstance(chunk, Exception):
                    raise chunk
                completions[rid].add(chunk)
                completions[rid].chunk_times.append(time.monotonic())
                if chunk["finish_reason"] is not None:
                    unfinished.discard(rid)
        return [completions[request.rid] for request in requests]

    def control(self, operation) -> list:
        """Run a control operation (``zmq_wire.CONTROL_REQUESTS``) on every
        engine; each engine's reply."""

        async def run():
            replies = await self.frontend.control([zmq_wire.encode_control(operation)])
            return [zmq_wire.decode_control_output(frames[0]) for frames in replies]

        return asyncio.run(run())

    def shutdown(self) -> None:
        """Stop the engine; its ranks stop with the launcher."""
        self._stop_process()

    def _stop_process(self) -> None:
        stop_process_group(self.process, _SHUTDOWN_GRACE_S)

    def __enter__(self) -> WireDriver:
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()
