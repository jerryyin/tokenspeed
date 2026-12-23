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

"""Skip markers for generator options that need kernel-side code only some
trees carry (the DeepSeek V4.1 DEP8 final build's kernels).

The benchmark generators keep those options for the trees that have the
kernels; on a tree without them a case using one is not applicable, and the
tests of the option skip here with the symbol they need.
"""

from __future__ import annotations

import importlib

import pytest

__all__ = ["requires"]


def _has(module: str, name: str) -> bool:
    try:
        owner = importlib.import_module(module)
    except ImportError:
        return False
    return hasattr(owner, name)


def requires(module: str, name: str) -> pytest.MarkDecorator:
    """Skip unless ``module`` imports and has ``name``."""
    return pytest.mark.skipif(
        not _has(module, name), reason=f"this tree has no {module}.{name}"
    )
