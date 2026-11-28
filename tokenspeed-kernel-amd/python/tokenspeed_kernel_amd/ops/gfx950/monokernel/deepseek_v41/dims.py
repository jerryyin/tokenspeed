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

"""The per-rank dimensions of a DeepSeek V4.1 decoder layer that its
monokernel serves.

The constants are the architecture of the DeepSeek V4.1 Flash checkpoints
(``config.json`` ``text_config``); :func:`config_mismatches` names each field
of a checkpoint that differs, and the runtime seam refuses such a checkpoint.
:class:`Dims` is one rank's share under a deployment: the attention heads and
wo_a groups split over the ``tp`` ranks of the attention group, the routed and
shared experts split along their intermediate width over the ``moe_tp`` ranks
of the MoE all-reduce group (``moe_tp == tp`` under attention TP;
``moe_tp == tp * attn_dp`` under attention DP over MoE TP, where each DP rank
brings its own rows to the MoE). wq_a, wkv, the compressor and the indexer are
replicated on every rank, as TokenSpeed's model builds them
(``models/deepseek_v41.py`` ``_replicated``), so K1 and K2i need no
cross-rank traffic; only K2's two all-reduces do.

A plan carries its :class:`Dims` (``Plan.dims``), so every geometry compiles
its own launches from one kernel source, as Inkling2's plans do.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

# The model's full widths (DeepSeek-V4.1-Flash text_config).
HIDDEN = 5120  # hidden_size
HC = 4  # hc_mult: hyper-connection streams
MIX_HC = (2 + HC) * HC  # 24 mixes a seam: pre (4), post (4), comb (16)
SINKHORN_ITERS = 20  # hc_sinkhorn_iters
Q_RANK = 1280  # q_lora_rank
HEAD_DIM = 512  # head_dim: the latent KV row and a query head
ROPE_DIM = 64  # qk_rope_head_dim (the last 64 of the 512)
Q_HEADS = 64  # num_attention_heads
O_GROUPS = 8  # o_groups: wo_a's groups
O_RANK = 1024  # o_lora_rank: wo_a's output rows a group
ROUTED = 384  # n_routed_experts
TOPK = 6  # num_experts_per_tok
MOE_INTER = 2304  # moe_intermediate_size (routed and shared expert alike)
SWIGLU_LIMIT = 10.0  # swiglu_limit
ROUTED_SCALE = 1.5  # routed_scaling_factor
SWA = 128  # sliding_window
INDEX_HEADS = 32  # index_n_heads (replicated on every rank)
INDEX_DIM = 128  # index_head_dim
INDEX_TOPK = 512  # index_topk
CANDIDATE_BLOCKS = 2048  # candidate_topk_blocks
CANDIDATE_BLOCK_ROWS = 8  # candidate_block_size
# The DSpark draft's MoE (dspark_n_routed_experts, dspark_num_experts_per_tok)
# and its block (dspark_block_size).
DRAFT_ROUTED = 128
DRAFT_TOPK = 3
DRAFT_BLOCK = 5

# Decode steps the kernels serve: at most 8 requests of a DSpark verify chain
# (the token and its 5 drafts), the bound every reference monokernel uses.
VERIFY_CHAIN = 1 + DRAFT_BLOCK
MAX_ROWS = 8 * VERIFY_CHAIN

# TokenSpeed's decode KV records (``ops/gfx950/attention/dsv41/selected.py``):
# an SWA row is E4M3 values with E8M0 scales, a compressed (global) row E2M1
# values with E4M3 scales, both in 64-row pages. The attention stage reads them
# in place.
SWA_RECORD_BYTES = 528
GLOBAL_RECORD_BYTES = 288
KV_PAGE_ROWS = 64
# A token's attention keys at most: its window and its selection.
ATTENTION_KEYS_MAX = SWA + INDEX_TOPK

# Work granularity of the stages (the gfx950 GEMV and MFMA tiles).
GEMV_ROWS = 16  # output rows a GEMV task
FP8_BLOCK = 32  # the FP8 weights' 32 x 32 UE8M0 scale blocks
WOA_ROWS = FP8_BLOCK  # a wo_a task's rows: one FP8 scale block of its output
HEAD_TILE = 16  # query heads an attention MFMA takes
UG_PART = 32  # intermediate columns an expert gate/up task part: one FP4 group

# The architecture fields the kernels are built for, and their values.
ARCHITECTURE = {
    "hidden_size": HIDDEN,
    "hc_mult": HC,
    "hc_sinkhorn_iters": SINKHORN_ITERS,
    "q_lora_rank": Q_RANK,
    "head_dim": HEAD_DIM,
    "qk_rope_head_dim": ROPE_DIM,
    "num_attention_heads": Q_HEADS,
    "num_key_value_heads": 1,
    "o_groups": O_GROUPS,
    "o_lora_rank": O_RANK,
    "n_routed_experts": ROUTED,
    "n_shared_experts": 1,
    "num_experts_per_tok": TOPK,
    "moe_intermediate_size": MOE_INTER,
    "hidden_act": "silu",
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": ROUTED_SCALE,
    "swiglu_limit": SWIGLU_LIMIT,
    "sliding_window": SWA,
    "index_n_heads": INDEX_HEADS,
    "index_head_dim": INDEX_DIM,
    "index_topk": INDEX_TOPK,
    "candidate_topk_blocks": CANDIDATE_BLOCKS,
    "candidate_block_size": CANDIDATE_BLOCK_ROWS,
    "dspark_n_routed_experts": DRAFT_ROUTED,
    "dspark_num_experts_per_tok": DRAFT_TOPK,
    "dspark_block_size": DRAFT_BLOCK,
}


def config_mismatches(text_config: Mapping) -> list[str]:
    """The fields of a checkpoint's ``text_config`` that differ from the
    architecture the kernels are built for, as ``"field: got X, kernels Y"``
    (empty when the kernels serve it). A missing field is a mismatch.

    V4.1 routes every layer by its learned gate (no hash-routed layers, which
    TokenSpeed's model also refuses), so a ``num_hash_layers`` other than 0 is
    a mismatch too; the field is absent from the V4.1 checkpoints.
    """
    out = []
    for name, want in ARCHITECTURE.items():
        got = text_config.get(name, "<missing>")
        if got != want:
            out.append(f"{name}: got {got!r}, kernels {want!r}")
    hashed = text_config.get("num_hash_layers", 0)
    if hashed:
        out.append(f"num_hash_layers: got {hashed!r}, kernels 0 (no hash routing)")
    return out


def inter(tp: int) -> int:
    """A routed or shared expert's intermediate columns on a rank at MoE
    tensor parallel ``tp`` (TokenSpeed splits the shared expert over the MoE
    group like the routed experts)."""
    return MOE_INTER // tp


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class Dims:
    """One rank's share of a DeepSeek V4.1 decoder layer.

    Args:
        tp: Ranks the attention heads split over (attention TP).
        moe_tp: Ranks of the MoE all-reduce group, which the routed and the
            shared expert split their intermediate width over: ``tp`` under
            attention TP, ``tp * attn_dp`` under attention DP over MoE TP.
        routed: Routed experts of the layer (the DSpark draft's: 128).
        topk: Routed experts a token (the DSpark draft's: 3).
    """

    tp: int
    moe_tp: int
    routed: int = ROUTED
    topk: int = TOPK

    def __post_init__(self) -> None:
        problems = []
        if self.tp < 1 or Q_HEADS % self.tp or O_GROUPS % self.tp:
            problems.append(
                f"{Q_HEADS} heads and {O_GROUPS} wo_a groups over TP {self.tp}"
            )
        if self.moe_tp < self.tp or self.moe_tp % self.tp:
            problems.append(
                f"MoE TP {self.moe_tp} is not a multiple of attention TP {self.tp}"
            )
        elif MOE_INTER % self.moe_tp or (MOE_INTER // self.moe_tp) % UG_PART:
            problems.append(
                f"expert intermediate {MOE_INTER} over MoE TP {self.moe_tp} is not "
                f"whole {UG_PART}-column FP4 groups"
            )
        if not 1 <= self.topk <= self.routed:
            problems.append(f"top-{self.topk} of {self.routed} experts")
        if problems:
            raise ValueError(
                "no DeepSeek V4.1 monokernel geometry: " + "; ".join(problems)
            )

    @property
    def attn_dp(self) -> int:
        """Attention DP ranks whose rows meet in the MoE (1 under attention TP)."""
        return self.moe_tp // self.tp

    @property
    def heads(self) -> int:
        """Query heads a rank."""
        return Q_HEADS // self.tp

    @property
    def head_tiles(self) -> int:
        """A rank's heads in attention MFMA tiles (the last one padded)."""
        return _cdiv(self.heads, HEAD_TILE)

    @property
    def groups(self) -> int:
        """wo_a groups a rank."""
        return O_GROUPS // self.tp

    @property
    def group_k(self) -> int:
        """wo_a's K a group: its heads' attention outputs (4096 at any TP)."""
        return Q_HEADS // O_GROUPS * HEAD_DIM

    @property
    def o_rows(self) -> int:
        """wo_a's output rows on a rank (wo_b's K on a rank)."""
        return self.groups * O_RANK

    @property
    def qkv_a_rows(self) -> int:
        """The replicated wq_a + wkv projection's output rows (TokenSpeed's
        merged ``wq_a_wkv``): the q latent and the latent KV row, its RoPE
        dims included."""
        return Q_RANK + HEAD_DIM

    @property
    def qkv_a_tasks(self) -> int:
        return _cdiv(self.qkv_a_rows, GEMV_ROWS)

    @property
    def q_rows(self) -> int:
        """wq_b's output rows on a rank: the rank's heads' query rows."""
        return self.heads * HEAD_DIM

    @property
    def wqb_tasks(self) -> int:
        return self.q_rows // GEMV_ROWS

    @property
    def woa_tasks(self) -> int:
        return self.o_rows // WOA_ROWS

    @property
    def wob_tasks(self) -> int:
        """wo_b tasks: the full hidden row, a partial sum over this rank's K."""
        return HIDDEN // GEMV_ROWS

    @property
    def index_q_rows(self) -> int:
        """The replicated indexer wq_b's output rows (all index heads)."""
        return INDEX_HEADS * INDEX_DIM

    @property
    def router_tasks(self) -> int:
        return _cdiv(self.routed, GEMV_ROWS)

    @property
    def inter(self) -> int:
        """A routed expert's intermediate columns on a rank."""
        return inter(self.moe_tp)

    @property
    def ug_parts(self) -> int:
        """Gate/up tasks a picked expert: one FP4 group of its columns each."""
        return self.inter // UG_PART

    @property
    def shared_inter(self) -> int:
        """The shared expert's intermediate columns on a rank (``inter``)."""
        return self.inter

    @property
    def shared_tasks(self) -> int:
        return _cdiv(self.shared_inter, GEMV_ROWS)

    @property
    def down_tasks(self) -> int:
        """Down-projection tasks: the full hidden row, a partial over this
        rank's intermediate columns, routed picks and shared expert summed."""
        return HIDDEN // GEMV_ROWS

    def check_rows(self, rows: int) -> int:
        """``rows`` when a launch serves that many rows a rank, else raise."""
        if not 1 <= rows <= MAX_ROWS:
            raise ValueError(f"a launch serves 1..{MAX_ROWS} rows, not {rows}")
        return rows

    def moe_rows(self, rows: int) -> int:
        """Rows the MoE serves for a launch of ``rows`` rows a rank: every
        attention DP rank's rows meet there."""
        return self.check_rows(rows) * self.attn_dp

    def expert_picks(self, rows: int) -> int:
        """The most distinct experts a launch of ``rows`` rows can route to
        (the union over the MoE's rows), which bounds the gate/up tasks."""
        return min(self.routed, self.moe_rows(rows) * self.topk)

    def attn_reduce_words(self, rows: int) -> int:
        """32-bit words one rank pushes to each peer of the attention group
        in the attention all-reduce of ``rows`` rows (BF16 wo_b partials)."""
        return self.check_rows(rows) * HIDDEN // 2

    def moe_reduce_words(self, rows: int) -> int:
        """32-bit words one rank pushes to each peer of the MoE group in the
        MoE all-reduce of a launch of ``rows`` rows (BF16 down partials of
        every DP rank's rows)."""
        return self.moe_rows(rows) * HIDDEN // 2

    def summary(self) -> dict[str, int]:
        """The per-rank widths the design README tabulates."""
        return {
            "tp": self.tp,
            "moe_tp": self.moe_tp,
            "heads": self.heads,
            "head_tiles": self.head_tiles,
            "wo_a_groups": self.groups,
            "q_rows": self.q_rows,
            "o_rows": self.o_rows,
            "qkv_a_rows": self.qkv_a_rows,
            "index_q_rows": self.index_q_rows,
            "inter": self.inter,
            "ug_parts": self.ug_parts,
            "shared_inter": self.shared_inter,
            "wqb_tasks": self.wqb_tasks,
            "woa_tasks": self.woa_tasks,
            "wob_tasks": self.wob_tasks,
            "picks_48": self.expert_picks(MAX_ROWS),
        }


def tp(world: int) -> Dims:
    """The target's dimensions at attention TP ``world`` (MoE TP alike)."""
    return Dims(world, world)


def dp_attention(dp: int, attn_tp: int = 1) -> Dims:
    """The target's dimensions under attention DP ``dp`` over MoE TP
    ``dp * attn_tp``."""
    return Dims(attn_tp, dp * attn_tp)


def draft(world: int) -> Dims:
    """The DSpark draft's dimensions at TP ``world``."""
    return Dims(world, world, DRAFT_ROUTED, DRAFT_TOPK)


__all__ = [
    "ARCHITECTURE",
    "ATTENTION_KEYS_MAX",
    "Dims",
    "HC",
    "HIDDEN",
    "MAX_ROWS",
    "MIX_HC",
    "VERIFY_CHAIN",
    "config_mismatches",
    "dp_attention",
    "draft",
    "inter",
    "tp",
]
