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

"""Compile the GFX950 DeepSeek V4.1 CSA2 index scorers without an AMD GPU.

Arguments are typed as a decode launch specializes them: int32 tables and
lengths, 16-byte aligned tensors, 16-divisible strides, unit head-weight
stride.
"""

import re

import pytest
from tokenspeed_kernel._triton import gluon, triton

_TARGET = ("hip", "gfx950", 64)
_POINTERS = {
    "q": "*u8",
    "q_scales": "*u8",
    "weights": "*fp32",
    "index_k_cache": "*u8",
    "visible": "*i32",
    "page_table": "*i32",
    "candidates": "*i32",
    "logits": "*fp32",
    "block_max": "*fp32",
    "block_count": "*i32",
}
# Integer arguments a decode launch passes as multiples of 16.
_DIVISIBLE = {
    "stride_q_token",
    "stride_q_head",
    "stride_q_scale_token",
    "stride_w_token",
    "page_stride_bytes",
}


def _compile(fn, constants, options, unit=()):
    constants = dict(constants)
    for name in unit:
        constants[name] = 1
    signature = {name: "i32" for name in fn.arg_names if name not in constants}
    signature.update(
        {name: kind for name, kind in _POINTERS.items() if name in signature}
    )
    attrs = {
        (fn.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in signature
        if signature[name].startswith("*") or name in _DIVISIBLE
    }
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constants, attrs=attrs
    )
    compiled = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget(*_TARGET),
        options=options,
    )
    assert compiled.asm["hsaco"]
    return compiled


def _indexer():
    return pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer"
    )


_SCORER_OPTIONS = {
    "num_warps": 2,
    "waves_per_eu": 4,
    "enable_fp_fusion": False,
    "llvm_cl_opts": "vectorize-slp=false",
}


@pytest.mark.parametrize("rows", [1, 6, 8])
def test_gluon_dsv41_index_block_scores_compiles(rows):
    """The two-level walk: ``rows`` query rows a workgroup."""
    indexer = _indexer()
    options = dict(_SCORER_OPTIONS)
    del options["waves_per_eu"]
    compiled = _compile(
        indexer.gluon_dsv41_index_block_scores_gfx950,
        {"ROWS": rows, "CHUNK_N": indexer._WALK_CHUNK_N, "NUM_WARPS": 2},
        options,
        unit=("stride_w_head",),
    )
    # No VGPR spills or scratch, and two waves a SIMD at most rows.
    asm = compiled.asm["amdgcn"]
    assert re.search(r"\.vgpr_spill_count:\s+0\b", asm)
    assert re.search(r"; ScratchSize: 0\b", asm)
    occupancy = int(re.search(r"; Occupancy: (\d+)", asm).group(1))
    assert occupancy >= 2


def test_gluon_dsv41_index_pin_newest_block_compiles():
    indexer = _indexer()
    _compile(
        indexer.gluon_dsv41_index_pin_newest_block_gfx950,
        {"BLOCK": 256, "NUM_WARPS": 4},
        {"num_warps": 4},
    )


@pytest.mark.parametrize("candidates", [-1, 512, 2048])
def test_gluon_dsv41_index_logits_compiles(candidates):
    """The per-row scorer: Full (-1) and candidate columns (the two-level
    rescoring of 512 blocks, Reindex's 2048)."""
    indexer = _indexer()
    _compile(
        indexer.gluon_dsv41_index_topk_gfx950,
        {
            "NUM_HEADS": 32,
            "PAGE_SIZE": 64,
            "CANDIDATES": candidates,
            "SCORE_CHUNK": 128,
            "BLOCK_N": 32,
            "CHUNK_N": 128,
            "NUM_WARPS": 2,
        },
        _SCORER_OPTIONS,
        unit=("stride_w_head",),
    )


def test_gluon_dsv41_index_qtile_compiles():
    """The shared-table scorer (prefill windows)."""
    indexer = _indexer()
    _compile(
        indexer.gluon_dsv41_index_qtile_gfx950,
        {"CHUNK_N": 256, "NUM_WARPS": 2},
        {"num_warps": 2, "waves_per_eu": 4, "enable_fp_fusion": False},
        unit=("stride_w_head",),
    )
