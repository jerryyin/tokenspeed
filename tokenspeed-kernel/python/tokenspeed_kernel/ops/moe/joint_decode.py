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

"""Controlled EP8 decode EXPERIMENT. No process or serving default."""

from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE = ContextVar("joint_decode", default=("off", 0, ()))
ROWS = range(432, 499, 6)


def selected(rows):
    arm, launched, _ = _ACTIVE.get()
    return arm if rows == launched else "off"


@contextmanager
def force(arm, rows, *, packed=()):
    """Scope the experiment to one uniform padded decode bucket."""
    if arm not in ("off", "routed", "shared", "joint"):
        raise ValueError(f"Unknown joint decode EXPERIMENT arm {arm!r}")
    mode = arm if rows in ROWS else "off"
    if _ACTIVE.get()[0] != "off":
        raise RuntimeError("Nested joint decode EXPERIMENT")
    token = _ACTIVE.set((mode, rows, packed))
    try:
        yield mode
    finally:
        _ACTIVE.reset(token)


def packed_for(mlp, rows):
    arm, launched, packed = _ACTIVE.get()
    if not packed or mlp not in packed:
        return False
    if launched != rows or arm not in ("shared", "joint"):
        raise ValueError("Packed EXPERIMENT fixture used outside its decode bucket")
    return True
