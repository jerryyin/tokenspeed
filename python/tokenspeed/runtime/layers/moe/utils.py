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

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import TYPE_CHECKING

from tokenspeed_kernel.platform import current_platform
from transformers import PretrainedConfig

from tokenspeed.runtime.utils.hf_transformers_utils import resolve_architecture

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.utils.server_args import ServerArgs

logger = logging.getLogger(__name__)


class RoutingMethodType(IntEnum):
    Default = 0
    Renormalize = 1
    DeepSeekV3 = 2
    Llama4 = 3
    RenormalizeNaive = 4
    TopK = 5
    SigmoidRenorm = 6
    MiniMax2 = 7
    Unspecified = 8


class All2AllBackend(Enum):

    NONE = "none"
    AGRS = "agrs"
    DEEPEP = "deepep"
    FLASHINFER = "flashinfer"
    GLUON_PETIT = "gluon_petit"

    @classmethod
    def _missing_(cls, value):
        if value is None:
            return cls.NONE
        for member in cls:
            if value == member.value:
                return member
        raise ValueError(f"No {cls.__name__} member for value {value}")

    def is_none(self):
        return self == All2AllBackend.NONE

    def is_deepep(self):
        return self == All2AllBackend.DEEPEP

    def is_gluon_petit(self):
        return self == All2AllBackend.GLUON_PETIT


class MoeBackend(Enum):

    AUTO = "auto"
    TRITON = "triton"
    GLUON = "gluon"
    MARLIN = "marlin"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    GLUON_PETIT = "gluon_petit"

    DEEP_GEMM = "deep_gemm"
    DEEP_GEMM_MEGA_MOE = "deep_gemm_mega_moe"
    MEGA_MOE = "mega_moe"

    @classmethod
    def _missing_(cls, value):
        # Built-in names describe runner-specific behavior. Plugin providers
        # participate through registration and need no new enum member here.
        from tokenspeed_kernel.registry import KernelRegistry

        if not isinstance(value, str) or not KernelRegistry.get().get_for_operator(
            "moe", "apply", solution=value
        ):
            return None
        member = object.__new__(cls)
        member._name_ = value
        member._value_ = value
        return cls._value2member_map_.setdefault(value, member)

    def is_auto(self):
        return self == MoeBackend.AUTO

    def is_triton(self):
        return self == MoeBackend.TRITON

    def is_gluon(self):
        return self == MoeBackend.GLUON

    def is_marlin(self):
        return self == MoeBackend.MARLIN

    def is_flashinfer_trtllm(self):
        return self == MoeBackend.FLASHINFER_TRTLLM

    def is_flashinfer_cutlass(self):
        return self == MoeBackend.FLASHINFER_CUTLASS

    def is_flashinfer_cutedsl(self):
        return self == MoeBackend.FLASHINFER_CUTEDSL

    def is_gluon_petit(self):
        return self == MoeBackend.GLUON_PETIT

    def is_deep_gemm(self):
        return self == MoeBackend.DEEP_GEMM

    def is_deep_gemm_mega_moe(self):
        return self == MoeBackend.DEEP_GEMM_MEGA_MOE

    def is_mega_moe(self):
        return self in (MoeBackend.MEGA_MOE, MoeBackend.DEEP_GEMM_MEGA_MOE)


class DeepEPMode(Enum):
    """Which DeepEP dispatch/combine legs a deployment may use.

    ``AUTO`` allocates both and lets every forward choose through
    :func:`use_deepep_low_latency`.
    """

    NORMAL = "normal"
    LOW_LATENCY = "low_latency"
    AUTO = "auto"

    def enable_normal(self) -> bool:
        return self in [DeepEPMode.NORMAL, DeepEPMode.AUTO]

    def enable_low_latency(self) -> bool:
        return self in [DeepEPMode.LOW_LATENCY, DeepEPMode.AUTO]

    def is_normal(self) -> bool:
        return self == DeepEPMode.NORMAL

    def is_low_latency(self) -> bool:
        return self == DeepEPMode.LOW_LATENCY

    def is_auto(self) -> bool:
        return self == DeepEPMode.AUTO


def use_deepep_low_latency(ctx: ForwardContext, attn_dp_size: int) -> bool:
    """Whether this forward should take DeepEP's low-latency legs.

    The low-latency dispatch is bounded by a preallocated per-GPU capacity
    (``--low-latency-max-num-tokens-per-gpu``), so only decode-shaped forwards
    fit; extend-shaped ones need the normal legs. The two are separate
    collectives, so every rank of the EP group must reach the same answer.

    Without DP attention the whole EP group forwards one batch, so the local
    ``forward_mode`` already is that shared answer. With DP attention each rank
    has its own batch and its own mode, and the only agreed-upon value is the
    replicated ``all_decode_or_idle`` flag -- so a single extending rank moves
    the entire group onto the normal legs.

    Args:
        ctx: Forward context for the current forward.
        attn_dp_size: Attention data-parallel degree, i.e. whether per-rank
            forward modes can diverge at all.

    Returns:
        True for the low-latency legs, False for the normal legs.
    """
    # A pinned mode leaves no choice: only AUTO allocates both legs, and a
    # low_latency-only deployment has no normal buffers to fall back to.
    mode = get_deepep_mode()
    if mode is DeepEPMode.LOW_LATENCY:
        return True
    if mode is DeepEPMode.NORMAL:
        return False
    if attn_dp_size > 1:
        return ctx.all_decode_or_idle
    return ctx.forward_mode is not None and ctx.forward_mode.is_decode_or_idle()


ALL2ALL_BACKEND: All2AllBackend | None = None
MOE_BACKEND: MoeBackend | None = None
DEEPEP_MODE: DeepEPMode | None = None
DISABLE_FLASHINFER_CUTLASS_MOE_FP4_ALLGATHER: bool | None = None


def initialize_moe_config(server_args: ServerArgs):
    global ALL2ALL_BACKEND
    global MOE_BACKEND
    global DEEPEP_MODE
    global DISABLE_FLASHINFER_CUTLASS_MOE_FP4_ALLGATHER

    ALL2ALL_BACKEND = All2AllBackend(server_args.all2all_backend)
    MOE_BACKEND = MoeBackend(server_args.moe_backend)
    DEEPEP_MODE = DeepEPMode(server_args.deepep_mode)
    DISABLE_FLASHINFER_CUTLASS_MOE_FP4_ALLGATHER = (
        server_args.disable_flashinfer_cutlass_moe_fp4_allgather
    )


def get_all2all_backend() -> All2AllBackend:
    global ALL2ALL_BACKEND
    if ALL2ALL_BACKEND is None:
        logger.warning("ALL2ALL_BACKEND is not initialized, using default backend")
        ALL2ALL_BACKEND = All2AllBackend.NONE
    return ALL2ALL_BACKEND


def get_moe_backend() -> MoeBackend:
    global MOE_BACKEND
    if MOE_BACKEND is None:
        logger.warning("MOE_BACKEND is not initialized, using auto backend")
        MOE_BACKEND = MoeBackend.AUTO
    return MOE_BACKEND


def get_deepep_mode() -> DeepEPMode:
    global DEEPEP_MODE
    if DEEPEP_MODE is None:
        logger.warning("DEEPEP_MODE is not initialized, using auto mode")
        DEEPEP_MODE = DeepEPMode.AUTO
    return DEEPEP_MODE


def decode_tokens_per_rank(
    max_num_seqs: int,
    attn_dp_size: int,
    speculative_algorithm: str | None,
    speculative_num_draft_tokens: int | None,
) -> int:
    """Tokens one attention-DP rank feeds a full decode step: its share of
    --max-num-seqs, each request at the speculative verify width."""
    verify_tokens = (
        speculative_num_draft_tokens if speculative_algorithm is not None else 1
    )
    return max_num_seqs // attn_dp_size * verify_tokens


@dataclass(frozen=True)
class PetitMoeShape:
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int


def _petit_shape_deepseek_v41(text: PretrainedConfig) -> PetitMoeShape:
    return PetitMoeShape(
        text.n_routed_experts,
        text.num_experts_per_tok,
        text.hidden_size,
        text.moe_intermediate_size,
    )


def _petit_shape_kimi_k3(text: PretrainedConfig) -> PetitMoeShape:
    # Latent MoE: routed experts run at routed_expert_hidden_size.
    return PetitMoeShape(
        text.num_experts,
        text.num_experts_per_token,
        (
            text.routed_expert_hidden_size
            if text.routed_expert_hidden_size is not None
            else text.hidden_size
        ),
        text.moe_intermediate_size,
    )


def _petit_shape_muse_spark(text: PretrainedConfig) -> PetitMoeShape:
    return PetitMoeShape(
        text.num_local_experts,
        text.num_experts_per_tok,
        text.moe_hidden_size,
        text.moe_intermediate_size,
    )


def _petit_shape_gpt_oss(text: PretrainedConfig) -> PetitMoeShape:
    return PetitMoeShape(
        text.num_local_experts,
        text.num_experts_per_tok,
        text.hidden_size,
        text.intermediate_size,
    )


# Architectures that serve Gluon Petit, and the routed-expert shape each passes
# to MoELayer.
_PETIT_TARGET_SHAPES: dict[str, Callable[[PretrainedConfig], PetitMoeShape]] = {
    "DeepseekV41ForCausalLM": _petit_shape_deepseek_v41,
    "KimiK3ForConditionalGeneration": _petit_shape_kimi_k3,
    # Kimi K3.1 adds a DSA indexer to K3's attention and keeps its MoE.
    "KimiK31ForConditionalGeneration": _petit_shape_kimi_k3,
    "MuseSparkForConditionalGeneration": _petit_shape_muse_spark,
    "GptOssForCausalLM": _petit_shape_gpt_oss,
}


def petit_moe_shapes(
    model_config, speculative_algorithm: str | None
) -> tuple[PetitMoeShape, ...] | None:
    """The routed-expert shapes a Petit server builds for ``model_config``.

    Returns the target's shape, then the DSpark draft's when it speculates with
    DSpark (other drafts reuse the target's MoE); None for an architecture not
    in ``_PETIT_TARGET_SHAPES``.
    """
    read = _PETIT_TARGET_SHAPES.get(resolve_architecture(model_config.hf_config))
    if read is None:
        return None
    text = model_config.hf_text_config
    shapes = (read(text),)
    if speculative_algorithm == "DSPARK" and read is _petit_shape_deepseek_v41:
        # DeepseekV41ForCausalLMDSpark swaps in the dspark_* expert counts.
        shapes += (
            PetitMoeShape(
                text.dspark_n_routed_experts,
                text.dspark_num_experts_per_tok,
                text.hidden_size,
                text.moe_intermediate_size,
            ),
        )
    return shapes


def gluon_petit_model_capacity(model_config, server_args: ServerArgs):
    """Gluon Petit's per-rank token capacity for this checkpoint, or None.

    The smallest capacity among the checkpoint's routed-expert shapes at this
    EP size. None without Petit on CDNA4, or for a model or EP size Petit does
    not serve.
    """
    if server_args.all2all_backend != "gluon_petit" or not current_platform().is_cdna4:
        return None
    # A capacity query for the selected backend, not a kernel call: no plan to
    # select through the registry exists before the model is built.
    from tokenspeed_kernel.ops.moe.gluon import gluon_petit_capacity

    shapes = petit_moe_shapes(model_config, server_args.speculative_algorithm)
    capacities = [
        gluon_petit_capacity(
            shape.num_experts,
            shape.top_k,
            shape.hidden_size,
            shape.intermediate_size,
            server_args.mapping.moe.ep_size,
        )
        for shape in shapes or ()
    ]
    if not capacities or None in capacities:
        return None
    return min(capacities, key=lambda capacity: capacity.max_tokens_per_rank)
