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

"""The native frontend keeps diagnostics aligned while joining output chunks."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.entrypoints.wire_driver import Completion


def _chunk(ids, logprobs, cumulative_probs, reason, reasoning_tokens=0):
    return {
        "output_ids": ids,
        "output_token_logprobs": logprobs,
        "output_token_cumulative_probs": cumulative_probs,
        "finish_reason": reason,
        "finish_details": None if reason is None else {"type": reason},
        "prompt_tokens": 3,
        "completion_tokens": 3,
        "reasoning_tokens": reasoning_tokens,
        "cached_tokens": 0,
        "input_token_logprobs": None,
        "spec_verify_ct": None,
        "accept_draft_tokens": None,
    }


def test_completion_joins_diagnostics_with_their_tokens_and_logprobs():
    completion = Completion()
    completion.add(_chunk([4, 9], [-0.2, -2.0], [0.8, 0.99], None, reasoning_tokens=2))
    completion.add(_chunk([2], [-0.4], [0.9], "stop", reasoning_tokens=5))
    assert completion.output_ids == [4, 9, 2]
    assert completion.output_token_logprobs == [-0.2, -2.0, -0.4]
    assert completion.output_token_cumulative_probs == [0.8, 0.99, 0.9]
    assert completion.reasoning_tokens == 5
    assert completion.finish_reason == "stop"


def test_empty_finish_chunk_does_not_repeat_diagnostics():
    completion = Completion()
    completion.add(_chunk([4], [-0.2], [0.8], None))
    completion.add(_chunk([], [], [], "length"))
    assert completion.output_ids == [4]
    assert completion.output_token_logprobs == [-0.2]
    assert completion.output_token_cumulative_probs == [0.8]
    assert completion.finish_reason == "length"


def test_completion_without_diagnostics_keeps_the_column_empty():
    completion = Completion()
    completion.add(_chunk([4], [-0.2], [], "length"))
    assert completion.output_token_cumulative_probs == []


@pytest.mark.parametrize("logprobs,probs", [([-0.2], [0.8, 0.9]), ([], [0.8])])
def test_completion_rejects_misaligned_diagnostics_before_adding_tokens(
    logprobs, probs
):
    completion = Completion()
    with pytest.raises(ValueError, match="must match"):
        completion.add(_chunk([4], logprobs, probs, "length"))
    assert completion.output_ids == []
    assert completion.output_token_logprobs == []
    assert completion.output_token_cumulative_probs == []


def test_stop_process_group_lets_ranks_exit_on_sigterm_before_the_sigkill(tmp_path):
    """A rank that writes something on SIGTERM (a profiled rank's traces) gets
    to write it after its launcher exits; the group is gone afterwards."""
    import os
    import subprocess
    import time

    from tokenspeed.runtime.entrypoints.wire_driver import stop_process_group

    marker = tmp_path / "trace-written"
    rank = (
        "import signal, sys, time\n"
        "def term(*_):\n"
        "    time.sleep(1)\n"
        f"    open({str(marker)!r}, 'w').close()\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, term)\n"
        f"open({str(tmp_path / 'rank-ready')!r}, 'w').close()\n"
        "while True:\n"
        "    time.sleep(0.1)\n"
    )
    launcher = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {rank!r}])\n"
        "while True:\n"
        "    time.sleep(0.1)\n"
    )
    process = subprocess.Popen([sys.executable, "-c", launcher], start_new_session=True)
    for _ in range(100):
        if (tmp_path / "rank-ready").exists():
            break
        time.sleep(0.05)
    stop_process_group(process, grace_s=20.0)
    assert marker.exists()
    try:
        os.killpg(process.pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive
