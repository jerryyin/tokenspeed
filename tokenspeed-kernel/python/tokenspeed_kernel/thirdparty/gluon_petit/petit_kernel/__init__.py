"""Tensor Gluon MegaMoE API."""

import enum
from dataclasses import dataclass, field

import torch
from lib.moe.rocm.mega_moe import MegaMoEReadyTiles, MegaMoEShareInput
from petit_kernel import ops
from petit_kernel.moe_mxfp4 import (
    MoeKernelLayout,
    repack_moe_kernel_layout,
)


class DataType(enum.Enum):
    int4 = 0
    float8_e4m3fn = 1
    float4_e2m1 = 2
    float16 = 3
    bfloat16 = 4
    float8_e5m2fn = 5
    mxfloat4_e2m1 = 6


class _FusedMoeDataType(enum.IntEnum):
    none = 0
    mxfp4 = 1
    nvfp4 = 2
    channel_scale_fp8 = 3
    blockscale_fp8 = 4
    bf16 = 5


class _FusedMoeWeightOrdering(enum.IntEnum):
    native_mxfp4 = 0
    petit_mxfp4 = 1
    petit_fp8 = 2


class _FusedMoeStages(enum.IntEnum):
    one_stage = 0
    two_stage = 1


class _FusedMoeMfmaShape(enum.IntEnum):
    mfma_fp8_16x16x32 = 0
    mfma_bf16_mxfp4 = 1
    mfma_scale_fp4_mxfp4 = 2


class _FusedMoeActivationFunction(enum.IntEnum):
    silu_dot = 0
    openai_swiglu = 1
    kimi_situ = 2
    clamped_silu_dot = 3


class _FusedMoeStage1Buffering(enum.IntEnum):
    single_buffer = 0
    double_buffer = 1


class _FusedMoeWeightLoadPolicy(enum.IntEnum):
    cached = 0
    non_temporal = 1


class MegaMoeActivation(enum.Enum):
    bf16 = "bf16"
    mxfp4 = "mxfp4"


class MegaMoeActivationFunction(enum.Enum):
    silu = "silu"
    swiglu = "swiglu"
    kimi_situ = "kimi_situ"
    silu_clamped = "silu_clamped"


class MegaMoeStages(enum.IntEnum):
    one_stage = 0
    two_stage = 1


class _MegaMoeTileShape(enum.IntEnum):
    n256 = 0
    n128 = 1


# MegaMoE sorts routed tokens in 32-row blocks; capacities are multiples of it,
# up to the 11-bit block count the solution id carries.
MEGA_MOE_SORTED_TOKEN_BLOCK = 32
MEGA_MOE_MAX_TOKENS_PER_RANK = 0x7FF * MEGA_MOE_SORTED_TOKEN_BLOCK


class _MegaMoeProducerGeometry(enum.IntEnum):
    cta56 = 0
    cta64 = 1
    cta128 = 2
    cta192 = 3


def _make_fused_moe_base_solution_id(
    activation_type: _FusedMoeDataType | int,
    weight_type: _FusedMoeDataType | int,
    bias_type: _FusedMoeDataType | int,
    weight_ordering: _FusedMoeWeightOrdering | int,
    mfma: _FusedMoeMfmaShape | int,
    stages: _FusedMoeStages | int,
    activation: _FusedMoeActivationFunction | int,
    stage1_buffering: _FusedMoeStage1Buffering | int,
    weight_load_policy: _FusedMoeWeightLoadPolicy | int = (
        _FusedMoeWeightLoadPolicy.cached
    ),
) -> int:
    return (
        (int(_FusedMoeDataType(activation_type)) & 0xF)
        | ((int(_FusedMoeDataType(weight_type)) & 0xF) << 4)
        | ((int(_FusedMoeDataType(bias_type)) & 0xF) << 8)
        | ((int(_FusedMoeWeightOrdering(weight_ordering)) & 0x3) << 12)
        | ((int(_FusedMoeMfmaShape(mfma)) & 0x3) << 14)
        | ((int(_FusedMoeStages(stages)) & 0xF) << 16)
        | ((int(_FusedMoeActivationFunction(activation)) & 0x7) << 20)
        | ((int(_FusedMoeStage1Buffering(stage1_buffering)) & 0x1) << 23)
        | ((int(_FusedMoeWeightLoadPolicy(weight_load_policy)) & 0x1) << 40)
    )


def _make_mega_moe_solution_id(
    activation_type: _FusedMoeDataType | int,
    num_ranks: int,
    num_experts: int,
    topk: int,
    hidden_size: int,
    *,
    inter_dim: int,
    producer_geometry: _MegaMoeProducerGeometry | int,
    stages: _FusedMoeStages | int = _FusedMoeStages.one_stage,
    w2_tile_shape: _MegaMoeTileShape | int = _MegaMoeTileShape.n256,
    activation_function: _FusedMoeActivationFunction | int = (
        _FusedMoeActivationFunction.openai_swiglu
    ),
    has_bias: bool = True,
    max_tokens_per_rank: int,
) -> int:
    activation_type = _FusedMoeDataType(activation_type)
    stages = _FusedMoeStages(stages)
    w2_tile_shape = _MegaMoeTileShape(w2_tile_shape)
    producer_geometry = _MegaMoeProducerGeometry(producer_geometry)
    if activation_type not in (_FusedMoeDataType.bf16, _FusedMoeDataType.mxfp4):
        raise ValueError("MegaMoE activation type must be bf16 or mxfp4")
    if num_ranks not in (2, 4, 8):
        raise ValueError("MegaMoE num_ranks must be one of 2, 4, 8")
    if (
        num_experts < 32
        or num_experts > 1024
        or num_experts % 32
        or num_experts % num_ranks
    ):
        raise ValueError(
            "MegaMoE num_experts must be a 32 multiple in [32, 1024] "
            "and be divisible by ranks"
        )
    if topk <= 0 or topk > 31 or topk > num_experts:
        raise ValueError("MegaMoE topk must be in [1, min(31, num_experts)]")
    if hidden_size <= 0 or hidden_size % 64 or hidden_size // 64 > 255:
        raise ValueError("MegaMoE hidden_size must be a positive 64 multiple")
    if inter_dim <= 0 or inter_dim % 512 or inter_dim // 512 > 32:
        raise ValueError(
            "MegaMoE inter_dim must be a positive 512 multiple at most 16384"
        )
    if (
        max_tokens_per_rank <= 0
        or max_tokens_per_rank % MEGA_MOE_SORTED_TOKEN_BLOCK
        or max_tokens_per_rank > MEGA_MOE_MAX_TOKENS_PER_RANK
    ):
        raise ValueError(
            "MegaMoE max_tokens_per_rank must be a positive multiple of "
            f"{MEGA_MOE_SORTED_TOKEN_BLOCK} at most {MEGA_MOE_MAX_TOKENS_PER_RANK}; "
            f"got {max_tokens_per_rank}"
        )
    activation_function = _FusedMoeActivationFunction(activation_function)
    mfma = (
        _FusedMoeMfmaShape.mfma_bf16_mxfp4
        if activation_type == _FusedMoeDataType.bf16
        else _FusedMoeMfmaShape.mfma_scale_fp4_mxfp4
    )
    base = _make_fused_moe_base_solution_id(
        activation_type,
        _FusedMoeDataType.mxfp4,
        _FusedMoeDataType.bf16 if has_bias else _FusedMoeDataType.none,
        _FusedMoeWeightOrdering.native_mxfp4,
        mfma,
        _FusedMoeStages(stages),
        activation_function,
        _FusedMoeStage1Buffering.double_buffer,
    )
    return (
        base
        | ((num_ranks.bit_length() - 1) << 24)
        | (((num_experts // 32 - 1) & 15) << 26)
        | (((num_experts // 32 - 1) >> 4) << 50)
        | ((topk & 15) << 30)
        | ((topk >> 4) << 51)
        | ((hidden_size // 64) << 34)
        | (int(w2_tile_shape) << 42)
        | ((inter_dim // 512 - 1) << 43)
        | (int(producer_geometry) << 48)
        | ((max_tokens_per_rank // MEGA_MOE_SORTED_TOKEN_BLOCK) << 52)
    )


def _with_mega_moe_producer_geometry(
    solution_id: int, producer_geometry: _MegaMoeProducerGeometry | int
) -> int:
    producer_geometry = _MegaMoeProducerGeometry(producer_geometry)
    mask = 0x3 << 48
    return (int(solution_id) & ~mask) | (int(producer_geometry) << 48)


def _select_mega_moe_producer_geometry(
    num_experts: int,
    activation_function: MegaMoeActivationFunction | str,
    num_tokens: int,
) -> _MegaMoeProducerGeometry:
    activation_function = MegaMoeActivationFunction(activation_function)
    if activation_function is MegaMoeActivationFunction.kimi_situ:
        return _MegaMoeProducerGeometry.cta56
    if num_experts <= 56:
        return _MegaMoeProducerGeometry.cta56
    if activation_function in (
        MegaMoeActivationFunction.silu,
        MegaMoeActivationFunction.silu_clamped,
    ):
        if num_experts == 256 and 12 <= num_tokens < 1024:
            return _MegaMoeProducerGeometry.cta192
        # 416: DeepSeek V4.1 Flash's 384 experts with 32 replicas, whose
        # dispatch sends the same rows a rank as the 384 slots.
        if num_experts in (384, 416) and num_tokens < 512:
            return _MegaMoeProducerGeometry.cta192
    if num_tokens < 12:
        return _MegaMoeProducerGeometry.cta128
    if num_tokens < 24:
        return _MegaMoeProducerGeometry.cta64
    return _MegaMoeProducerGeometry.cta56


def _triton_int_class(value: int) -> str:
    """Name Triton's specialization of a plain integer kernel argument.

    Triton compiles a separate kernel for an int argument equal to 1 (folded
    to a constant), for one divisible by 16 (0 included; an alignment
    attribute) and for any other 32-bit value, so a launch's per-rank
    ``num_tokens`` selects one of these classes as well as its tile. If a
    Triton upgrade changes these classes, the distributed startup-warmup test
    sees the serving compiles this enumeration then misses.
    """
    value = int(value)
    if value == 1:
        return "one"
    return "div16" if value % 16 == 0 else "plain"


def _triton_storage_class(num_bytes: int) -> str:
    """Name Triton's specialization of a tensor kernel argument by its size.

    With buffer ops enabled, Triton on AMD compiles a separate kernel for a
    tensor whose storage holds at most 2^31 - 1 bytes (a 32-bit pointer range
    attribute) and for a larger one.
    """
    return "within_2gb" if num_bytes <= 2**31 - 1 else "beyond_2gb"


def create_vmm_symmetric_heap(world_size: int):
    """Collectively create an intra-node VMM symmetric heap."""
    return ops.VmmSymmetricHeap(int(world_size))


@dataclass(frozen=True)
class MegaMoeInputViews:
    tokens: torch.Tensor
    scales: torch.Tensor | None
    expert_ids: torch.Tensor
    expert_weights: torch.Tensor


@dataclass(frozen=True)
class MegaMoeConfig:
    world_size: int
    num_experts: int
    topk: int
    model_dim: int
    activation: MegaMoeActivation
    activation_function: MegaMoeActivationFunction = MegaMoeActivationFunction.swiglu
    stages: MegaMoeStages = MegaMoeStages.two_stage
    inter_dim: int = 3072
    has_bias: bool = True
    # Rows one rank may send per call; sizes the symmetric heap.
    max_tokens_per_rank: int = field(kw_only=True)
    # The model's intermediate width when the weights are zero-padded to
    # inter_dim (0: inter_dim). Calls the decode modes cover compute only it,
    # rounded up to 256 columns.
    logical_inter_dim: int = field(default=0, kw_only=True)
    _solution_id: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        activation = MegaMoeActivation(self.activation)
        activation_function = MegaMoeActivationFunction(self.activation_function)
        stages = MegaMoeStages(self.stages)
        object.__setattr__(self, "activation", activation)
        object.__setattr__(self, "activation_function", activation_function)
        object.__setattr__(self, "stages", stages)
        if self.world_size not in (2, 4, 8):
            raise ValueError("MegaMoE world_size must be one of 2, 4, 8")
        gpt_oss = (
            self.num_experts == 32
            and self.topk == 4
            and self.model_dim == 2880
            and self.inter_dim == 3072
        )
        gpt_oss_120b = (
            self.world_size == 8
            and self.num_experts == 128
            and self.topk == 4
            and self.model_dim == 2880
            and self.inter_dim == 3072
        )
        deepseek_v32 = (
            self.world_size == 8
            and self.num_experts == 256
            and self.topk == 8
            and self.model_dim == 7168
            and self.inter_dim == 2048
        )
        deepseek_v4 = (
            self.world_size == 8
            and self.num_experts == 384
            and self.topk == 6
            and self.model_dim == 7168
            and self.inter_dim == 3072
        )
        gpt_oss_config = (
            (gpt_oss or gpt_oss_120b)
            and activation_function is MegaMoeActivationFunction.swiglu
            and self.has_bias
        )
        deepseek_config = (
            (deepseek_v32 or deepseek_v4)
            and activation_function is MegaMoeActivationFunction.silu
            and not self.has_bias
        )
        kimi_config = (
            self.world_size == 8
            and self.num_experts == 896
            and self.topk == 16
            and self.model_dim == 3584
            and self.inter_dim == 3072
            and not self.has_bias
            and activation_function is MegaMoeActivationFunction.kimi_situ
        )
        muse_spark_config = (
            self.world_size == 8
            and self.num_experts == 256
            and self.topk == 8
            and self.model_dim == 4096
            and self.inter_dim == 4096
            and not self.has_bias
            and activation_function is MegaMoeActivationFunction.silu
        )
        deepseek_v41_config = (
            (
                (
                    self.world_size in (4, 8)
                    and (self.num_experts, self.topk) in ((384, 6), (128, 3))
                )
                # The target's 384 experts with 32 redundant slots, EP8 only.
                or (self.world_size == 8 and (self.num_experts, self.topk) == (416, 6))
            )
            and self.model_dim == 5120
            and self.inter_dim == 2560
            and not self.has_bias
            and activation_function is MegaMoeActivationFunction.silu_clamped
        )
        supported = (
            stages is MegaMoeStages.two_stage
            and activation is MegaMoeActivation.mxfp4
            and (
                gpt_oss_config
                or deepseek_config
                or kimi_config
                or deepseek_v41_config
                or muse_spark_config
            )
        )
        if not supported:
            raise ValueError("unsupported registered MegaMoE configuration")
        if not 0 <= self.logical_inter_dim <= self.inter_dim:
            raise ValueError("MegaMoE logical_inter_dim must be in [0, inter_dim]")
        object.__setattr__(
            self,
            "_solution_id",
            _make_mega_moe_solution_id(
                (
                    _FusedMoeDataType.bf16
                    if activation is MegaMoeActivation.bf16
                    else _FusedMoeDataType.mxfp4
                ),
                self.world_size,
                self.num_experts,
                self.topk,
                self.model_dim,
                inter_dim=self.inter_dim,
                producer_geometry=_MegaMoeProducerGeometry.cta56,
                stages=_FusedMoeStages(stages),
                w2_tile_shape=_MegaMoeTileShape.n256,
                activation_function=(
                    _FusedMoeActivationFunction.clamped_silu_dot
                    if activation_function is MegaMoeActivationFunction.silu_clamped
                    else (
                        _FusedMoeActivationFunction.silu_dot
                        if activation_function is MegaMoeActivationFunction.silu
                        else (
                            _FusedMoeActivationFunction.kimi_situ
                            if activation_function
                            is MegaMoeActivationFunction.kimi_situ
                            else _FusedMoeActivationFunction.openai_swiglu
                        )
                    )
                ),
                has_bias=self.has_bias,
                max_tokens_per_rank=self.max_tokens_per_rank,
            ),
        )
        # Fail here, not at heap allocation, when the workspace cannot fit.
        ops.mega_moe_workspace_info(0, self._solution_id)

    def variant_key(
        self, num_tokens: int, *, reduce_routes: bool, round_capable: bool = False
    ) -> tuple[str, str, str, str]:
        """Return ``(producer geometry, stage-1 tile, num_tokens class, output class)``.

        Launches with equal keys on one rank reuse one set of compiled
        MegaMoE kernels (stage 1, stage 2 and combine; the rank and the
        external-input choice are fixed per caller). The output class is the
        size class of the combine's output: ``[num_tokens, model_dim]`` rows
        when ``reduce_routes``, else ``[num_tokens, topk, model_dim]`` routes.
        ``round_capable``: the call's round builds its stage twos to return
        8-bit rows (``round_capable(round_rows)``), a stage-two kernel of its
        own (``/c8``).
        """
        geometry = _select_mega_moe_producer_geometry(
            self.num_experts, self.activation_function, num_tokens
        )
        solution_id = self._solution_id_for_tokens(num_tokens)
        tile_args = (solution_id, num_tokens, self.logical_inter_dim, reduce_routes)
        tile = ops.mega_moe_stage1_tile(*tile_args)
        # The decode modes run stage two in the stage-1 launch: its own
        # stage-1 kernel.
        if ops.mega_moe_stage2_tile(*tile_args) == "fused":
            tile += "/f12"
            # PR 6's shared W2 tickets: the fused launch's own stage-1
            # kernel, whose stage-two tickets share W2 across two blocks.
            if ops.mega_moe_stage2_share_w2(solution_id, num_tokens):
                tile += "/w2"
            # PR 6's weight policy: the fused launch's own stage-1
            # kernel, whose tickets pick their weight loads' cache policy.
            if ops.mega_moe_weight_policy(solution_id, num_tokens):
                tile += "/wp"
            # Petit's decode combine (its table): the fused launch's own
            # stage-1 kernel, which runs the combine of a reduced call (never
            # in a round whose stage twos return 8-bit rows).
            if (
                reduce_routes
                and not round_capable
                and ops.mega_moe_decode_combine(solution_id, num_tokens)
            ):
                tile += "/fc"
            # Petit's decode returns (its table): the fused launch's own
            # stage-1 kernel, whose stage two loads its rows' destinations
            # ahead and returns them as 16-byte stores (never in a round whose
            # stage twos return 8-bit rows).
            if not round_capable and ops.mega_moe_decode_returns(
                solution_id, num_tokens
            ):
                tile += "/dr"
        # The decode modes' pipelined dispatch: its own stage-1 kernel.
        if ops.mega_moe_pipelined_dispatch(solution_id, num_tokens):
            tile += "/pd"
        # The logical width (a decode mode, or the prompt rows' table):
        # stage-1 and stage-2 kernels of their own, computing only the
        # logical intermediate columns.
        if self.logical_inter_dim and ops.mega_moe_compute_inter_dim(*tile_args):
            tile += "/li"
        # The prompt rows' stage two (its table): a stage-2 kernel of its
        # own, with batched route-output stores and a resident grid.
        if ops.mega_moe_prompt_stage2(solution_id, num_tokens):
            tile += "/ps2"
        # The prompt rows' 128-row stage-1 tile (its table): a stage-1
        # kernel and a stage-2 kernel (waiting for its 128-column tiles) of
        # their own.
        if ops.mega_moe_prompt_stage1_m128(solution_id, num_tokens):
            tile += "/m128"
        # The prompt rows' early stage two (its table): a stage-1 kernel that
        # runs stage-two tickets and a stage-2 kernel that claims the rest,
        # of their own.
        if ops.mega_moe_prompt_early_stage2(solution_id, num_tokens):
            tile += "/es2"
        # 8-bit route returns (their table): a stage-1 kernel that flags its
        # rows and a combine of 8-bit rows of their own (only in a capable
        # round: a call they select makes its round capable).
        if ops.mega_moe_prompt_route_i8(solution_id, num_tokens):
            tile += "/r8"
        # A round whose stage twos return flagged rows in 8 bits: a stage-two
        # epilogue (in the fused launch, the stage-1 kernel) of its own.
        if round_capable:
            tile += "/c8"
        # The prompt rows' combine (its table): a combine kernel of its own,
        # on every CU with unrolled route reads.
        if ops.mega_moe_prompt_combine(solution_id, num_tokens):
            tile += "/pc"
        if MegaMoEShareInput(solution_id):
            tile += "/si"
        if MegaMoEReadyTiles(solution_id, num_tokens):
            tile += "/ready"
        rows = num_tokens if reduce_routes else num_tokens * self.topk
        return (
            geometry.name,
            tile,
            _triton_int_class(num_tokens),
            _triton_storage_class(rows * self.model_dim * 2),
        )

    def variant_token_counts(self, *, reduce_routes: bool) -> tuple[int, ...]:
        """Return one per-rank row count for each kernel variant a rank can launch.

        Scans every count from 0 to ``max_tokens_per_rank`` through the same
        selectors a launch with this ``reduce_routes`` uses (``variant_key``)
        and keeps the smallest count of each distinct key, ascending.
        """
        first: dict[tuple[str, str, str, str], int] = {}
        for num_tokens in range(self.max_tokens_per_rank + 1):
            key = self.variant_key(num_tokens, reduce_routes=reduce_routes)
            first.setdefault(key, num_tokens)
        return tuple(sorted(first.values()))

    def route_i8_round_rows(self) -> int:
        """The fewest rows a round's busiest rank carries for the round's stage
        twos to return 8-bit rows (``RouteI8RoundRows``): 0 every round, -1
        none."""
        return int(ops.mega_moe_route_i8_round_rows(self._solution_id))

    def round_capable(self, round_rows: int) -> bool:
        """Whether a round whose busiest rank carries ``round_rows`` rows (-1:
        unknown) builds its stage twos to return 8-bit rows."""
        return bool(ops.mega_moe_round_route_i8(self._solution_id, int(round_rows)))

    def variant_launches(self, *, reduce_routes: bool) -> tuple[tuple[int, int], ...]:
        """Return one ``(num_tokens, round_rows)`` launch for each kernel
        variant a rank can launch: each count of ``variant_token_counts`` in a
        round that keeps main's stage two (the round of its own rows, below
        ``route_i8_round_rows``: decode-only and out-of-region rounds), then
        each in a round whose stage twos return 8-bit rows (the busiest rank
        at least ``route_i8_round_rows``), where the process has one."""
        counts = self.variant_token_counts(reduce_routes=reduce_routes)
        fewest = self.route_i8_round_rows()
        launches = []
        if fewest != 0:
            launches += [(n, n) for n in counts if fewest < 0 or n < fewest]
        if fewest >= 0:
            launches += [(n, max(n, fewest)) for n in counts]
        return tuple(launches)

    def compile_variants(
        self,
        heap: object,
        w13: torch.Tensor,
        w2: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2_scale: torch.Tensor,
        *,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        inputs: MegaMoeInputViews,
        input_bf16: bool = False,
    ) -> None:
        """Compile, without launching, every kernel variant this rank can launch.

        Each launch of ``variant_launches`` (a count of
        ``variant_token_counts`` in each kind of round it can run in), reduced
        and as routes, is prepared exactly as ``run``/``run_routes`` prepare
        it with external ``inputs`` views, and its kernels are compiled but
        not launched:
        nothing is a collective, no buffer is written, and ranks may call this
        independently. Compiles hit Triton's cache after the first process.
        A count whose output exceeds 2 GiB allocates that output for the
        compile and frees it afterwards. ``input_bf16`` compiles the launches
        ``run(..., input_bf16=True)`` makes with BF16 ``inputs.tokens``.
        """
        for reduce in (True, False):
            for num_tokens, round_rows in self.variant_launches(reduce_routes=reduce):
                views = MegaMoeInputViews(
                    inputs.tokens[:num_tokens],
                    None if inputs.scales is None else inputs.scales[:num_tokens],
                    inputs.expert_ids[:num_tokens],
                    inputs.expert_weights[:num_tokens],
                )
                # A reduced launch writes [num_tokens, model_dim] rows, as
                # TokenSpeed's adapter allocates them; routes allocate their own.
                out = (
                    torch.empty(
                        (num_tokens, self.model_dim),
                        dtype=torch.bfloat16,
                        device=inputs.tokens.device,
                    )
                    if reduce
                    else None
                )
                self._launch(
                    heap,
                    w13,
                    w2,
                    fc1_scale,
                    fc2_scale,
                    num_tokens,
                    reduce_routes=reduce,
                    w13_bias=w13_bias,
                    w2_bias=w2_bias,
                    out=out,
                    inputs=views,
                    compile_only=True,
                    input_bf16=input_bf16,
                    round_rows=round_rows,
                    min_round_rows=num_tokens,
                )

    @property
    def compute_model_dim(self) -> int:
        return ((self.model_dim + 511) // 512) * 512

    def decode_modes(self, num_tokens: int) -> bool:
        """Whether one rank's call of ``num_tokens`` rows runs Petit's
        decode modes (``PETIT_DECODE_REGIONS`` or its forcing switch,
        TOKENSPEED_PETIT_DECODE_MODES): the fused stage two, the pipelined
        dispatch and the logical intermediate width in the launch, and a
        finalized call's router ids, weights and BF16 rows handed to Stage1
        as they are (tokenspeed_kernel.ops.moe.gluon)."""
        num_tokens = int(num_tokens)
        return num_tokens > 0 and bool(
            ops.mega_moe_decode_modes(
                self._solution_id_for_tokens(num_tokens), num_tokens
            )
        )

    def decode_combine(self, num_tokens: int, round_rows: int | None = None) -> bool:
        """Whether one rank's finalized call of ``num_tokens`` rows runs
        Petit's decode combine (``PETIT_DECODE_COMBINE_REGIONS`` or its forcing
        switch, TOKENSPEED_PETIT_DECODE_COMBINE): the combine inside its fused
        stage-1 launch, which also writes the padded replay's filler rows as
        zeros, so the call needs no zeroing launch
        (tokenspeed_kernel.ops.moe.gluon). ``round_rows`` as ``run``'s: a
        round whose stage twos return 8-bit rows keeps the separate combine."""
        num_tokens = int(num_tokens)
        return num_tokens > 0 and bool(
            ops.mega_moe_decode_combine(
                self._solution_id_for_tokens(num_tokens), num_tokens, round_rows
            )
        )

    def _solution_id_for_tokens(self, num_tokens: int) -> int:
        return _with_mega_moe_producer_geometry(
            self._solution_id,
            _select_mega_moe_producer_geometry(
                self.num_experts, self.activation_function, num_tokens
            ),
        )

    def check_input_protocol(self) -> None:
        """Agree on the 416-slot input layout and return capability before heap setup."""
        if self.num_experts == 416:
            local = (
                self.max_tokens_per_rank,
                MegaMoEShareInput(self._solution_id),
                self.route_i8_round_rows(),
            )
            protocols = [None] * self.world_size
            torch.distributed.all_gather_object(protocols, local)
            if any(peer != local for peer in protocols):
                raise RuntimeError(f"Inconsistent Petit input protocols: {protocols}")

    def input_views(self, heap: object, max_tokens: int) -> MegaMoeInputViews:
        max_tokens = int(max_tokens)
        if max_tokens <= 0 or max_tokens > self.max_tokens_per_rank:
            raise ValueError("invalid MegaMoE token capacity")
        tokens, scales, expert_ids, expert_weights = ops.mega_moe_workspace_input_views(
            heap, max_tokens, self._solution_id
        )
        return MegaMoeInputViews(
            tokens,
            None if scales is None else scales,
            expert_ids,
            expert_weights,
        )

    def quantize(
        self,
        input: torch.Tensor,
        *,
        out: MegaMoeInputViews | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.activation is not MegaMoeActivation.mxfp4:
            raise ValueError("quantize requires MXFP4 activation")
        if input.ndim != 2 or input.shape[1] != self.model_dim:
            raise ValueError("input must have shape [num_tokens, model_dim]")
        if out is not None and out.scales is None:
            raise ValueError("MXFP4 output must include scales")
        return ops.mega_moe_quantize_mxfp4(
            input,
            None if out is None else out.tokens,
            None if out is None else out.scales,
        )

    def run(
        self,
        heap: object,
        w13: torch.Tensor,
        w2: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2_scale: torch.Tensor,
        num_tokens: int,
        *,
        w13_bias: torch.Tensor | None = None,
        w2_bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        inputs: MegaMoeInputViews | None = None,
        input_bf16: bool = False,
        round_rows: int | None = None,
        min_round_rows: int | None = None,
    ) -> torch.Tensor:
        """Run the reduced MegaMoE. ``round_rows``: the most rows any rank's
        call of this round carries, the same on every rank (None:
        ``num_tokens``, every rank's call this size; -1: unknown), which
        decides whether the round's stage twos return 8-bit rows (P6r-d).
        ``min_round_rows`` is the smallest current extent, if known.
        ``input_bf16``: ``inputs.tokens`` holds the
        BF16 ``[num_tokens, model_dim]`` rows themselves (no scales), which
        stage 1's producer blocks quantize as ``quantize`` would, so the
        separate quantize launch is not needed; the output is bit-identical.
        The producers' flags take the first words of the workspace's top-k id
        rows, so ``inputs`` must bring its own ids and weights."""
        return self._launch(
            heap,
            w13,
            w2,
            fc1_scale,
            fc2_scale,
            num_tokens,
            reduce_routes=True,
            w13_bias=w13_bias,
            w2_bias=w2_bias,
            out=out,
            inputs=inputs,
            compile_only=False,
            input_bf16=input_bf16,
            round_rows=round_rows,
            min_round_rows=min_round_rows,
        )

    def run_routes(
        self,
        heap: object,
        w13: torch.Tensor,
        w2: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2_scale: torch.Tensor,
        num_tokens: int,
        *,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        inputs: MegaMoeInputViews,
        round_rows: int | None = None,
    ) -> torch.Tensor:
        """Run dispatch and both stages, returning each token's routes unsummed.

        Returns ``[num_tokens, topk, model_dim]`` BF16 routes in ``topk``
        order, each the expert output scaled by its expert weight.
        ``round_rows`` as ``run``'s.
        """
        return self._launch(
            heap,
            w13,
            w2,
            fc1_scale,
            fc2_scale,
            num_tokens,
            reduce_routes=False,
            w13_bias=w13_bias,
            w2_bias=w2_bias,
            out=None,
            inputs=inputs,
            compile_only=False,
            round_rows=round_rows,
        )

    def _launch(
        self,
        heap: object,
        w13: torch.Tensor,
        w2: torch.Tensor,
        fc1_scale: torch.Tensor,
        fc2_scale: torch.Tensor,
        num_tokens: int,
        *,
        reduce_routes: bool,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        out: torch.Tensor | None,
        inputs: MegaMoeInputViews | None,
        compile_only: bool,
        input_bf16: bool = False,
        round_rows: int | None = None,
        min_round_rows: int | None = None,
    ) -> torch.Tensor:
        num_tokens = int(num_tokens)
        if num_tokens < 0 or num_tokens > self.max_tokens_per_rank:
            raise ValueError("invalid MegaMoE token count")
        valid_output_shapes = (
            (num_tokens, self.model_dim),
            (num_tokens, self.compute_model_dim),
        )
        if out is not None and out.shape not in valid_output_shapes:
            raise ValueError(
                "out must have shape [num_tokens, model_dim] or "
                "[num_tokens, compute_model_dim]"
            )
        input_tokens = None
        input_topk_ids = None
        input_topk_weights = None
        if input_bf16 and (
            inputs is None
            or inputs.tokens.dtype != torch.bfloat16
            or inputs.tokens.shape != (num_tokens, self.model_dim)
        ):
            raise ValueError("BF16 inputs must be [num_tokens, model_dim] rows")
        if input_bf16:
            if inputs.expert_ids.dtype != torch.int32:
                raise ValueError("input_topk_ids has invalid dtype")
            input_tokens = inputs.tokens
            input_topk_ids = inputs.expert_ids
            input_topk_weights = inputs.expert_weights
        elif inputs is not None:
            if self.activation is not MegaMoeActivation.mxfp4:
                raise ValueError("external inputs require MXFP4 activation")
            if inputs.scales is None:
                raise ValueError("MXFP4 inputs must include scales")
            if inputs.expert_ids.dtype != torch.int32:
                raise ValueError("input_topk_ids has invalid dtype")
            if (
                (
                    num_tokens > 0
                    and inputs.scales.data_ptr()
                    != inputs.tokens.data_ptr() + self.model_dim // 2
                )
                or inputs.scales.stride(0) != inputs.tokens.stride(0)
                or inputs.scales.stride(1) != 1
            ):
                raise ValueError("scales must be a view into the input rows")
            input_tokens = inputs.tokens
            input_topk_ids = inputs.expert_ids
            input_topk_weights = inputs.expert_weights
        return ops.mega_moe(
            heap,
            w13,
            w2,
            fc1_scale,
            fc2_scale,
            num_tokens,
            self._solution_id_for_tokens(num_tokens),
            reduce_routes,
            w13_bias,
            w2_bias,
            out,
            input_tokens,
            input_topk_ids,
            input_topk_weights,
            compile_only=compile_only,
            **({"input_bf16": True} if input_bf16 else {}),
            **(
                {"logical_inter_dim": self.logical_inter_dim}
                if self.logical_inter_dim
                else {}
            ),
            **({} if round_rows is None else {"round_rows": int(round_rows)}),
            **(
                {}
                if min_round_rows is None
                else {"min_round_rows": int(min_round_rows)}
            ),
        )
