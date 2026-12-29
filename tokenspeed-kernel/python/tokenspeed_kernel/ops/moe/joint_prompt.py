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

"""Scoped EP8 prompt EXPERIMENT. The launcher owns fusion eligibility."""

from contextlib import contextmanager
from contextvars import ContextVar


def eligible(config, rows, minimum, maximum, common):
    from lib.moe.rocm.mega_moe import _MegaMoESolution

    adapter = _MegaMoESolution(config._solution_id_for_tokens(rows))
    return config.logical_inter_dim == 2304 and adapter.PromptForRound(
        rows, config.logical_inter_dim, True, minimum, maximum, common
    )


_ACTIVE = ContextVar("joint_prompt", default=None)


@contextmanager
def force(arm, rows, *, common, packed=()):
    """Select the EXPERIMENT for this rank's padded extent outside capture."""
    if (
        arm not in ("unchanged", "prologue", "shared", "joint")
        or type(common) is not bool
    ):
        raise ValueError("Expected a joint prompt EXPERIMENT arm and boolean policy")
    if _ACTIVE.get() is not None:
        raise RuntimeError("Nested joint prompt EXPERIMENT")
    token = _ACTIVE.set((arm, rows, common, packed))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def policy(rows, default):
    active = _ACTIVE.get()
    if active is None or active[1] != rows:
        return default, False
    arm, _, common, _ = active
    return common, arm in ("prologue", "joint")


def packed_for(mlp, rows, minimum, maximum):
    active = _ACTIVE.get()
    if active is None or not active[3]:
        return False
    bounds, fixtures = active[3]
    if mlp not in fixtures:
        return False
    if (rows, minimum, maximum) != bounds:
        raise ValueError("Packed EXPERIMENT fixture used outside its prompt round")
    return True
