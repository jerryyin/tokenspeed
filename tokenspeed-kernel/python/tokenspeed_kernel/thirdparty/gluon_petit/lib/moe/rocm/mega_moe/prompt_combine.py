"""The prompt rows' combine (P6f's first step): main's combine on the whole
grid, each wave keeping several lane steps of a token's routes in flight.

MegaMoECombineKernel runs 128 CTAs (half of gfx950's 256 CUs) of 8 waves, and
each wave loads one 64-vector lane step of a token's top-k route rows, sums
them and stores the output before it loads the next step: at prompt rows
(tens of thousands of tokens a rank) its time is that chain's latency, not
HBM bandwidth. MegaMoEPromptCombineKernel runs the same handshake and the
same per-value arithmetic on kPromptCombineCtasPerCu CTAs a CU, and its
reducer (SourceRouteReducerUnrolled) issues every route's loads of
kPromptCombineUnroll lane steps before it decodes, sums or stores any of
them, as the reference's fused combine keeps U x top-k loads in flight
(aiter FlyDSL mega_moe_large_m.py's C_U; a design, no code of it is used).
"""

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    amdgcn_cvt_pk_bf16_f32,
    amdgcn_pk_add_f32,
    amdgcn_readfirstlane,
    amdgcn_sched_barrier,
)
from lib.moe.rocm.mega_moe.mega_moe_two_stage_kernel import MegaMoECombineKernel
from lib.moe.rocm.ops.mega_moe.route_output import (
    RouteI8Dequantize,
    SourceRouteReducer,
)
from lib.tal.device import device_method
from lib.tal.tensor_ops import load_words, store_vector4
from tokenspeed_kernel._triton import gl as l

# CTAs a CU of the prompt rows' combine (MegaMoECombineKernel: 128 CTAs, half
# the CUs) and the 64-vector lane steps each of its waves loads before it
# reduces any: 2,048 waves of 5 x top-k loads in flight against main's 1,024
# of top-k. Five steps are half of a 5,120-column row's ten, so a token takes
# two iterations; each iteration starts with one wait for the previous one's
# output stores (gfx950 counts stores in vmcnt, and the next iteration's
# address arithmetic reuses their data registers), which five steps share
# (two shared it at 82 VGPRs; five take 152, 129 with 8-bit rows: occupancy
# 3, two waves a SIMD launched).
kPromptCombineCtasPerCu = 1
kPromptCombineUnroll = 5


class SourceRouteReducerUnrolled(SourceRouteReducer):
    """SourceRouteReducer whose waves load kUnroll lane steps of a token's
    routes before they reduce or store any of them.

    The wave tasks, the token and columns each task reads, the loads' cache
    policy and the per-value arithmetic (routes in top-k order, FP32 pk_add
    from zero, one BF16 rounding; P6r's 8-bit rows dequantized exactly) are
    SourceRouteReducer's, so every stored word equals main's. Only
    multi-rank solutions (the per-token task split; main's single-rank
    mapping is not repeated here).
    """

    def __init__(
        self,
        Config,
        kGridBlocks,
        kBlockThreads,
        kReduceRoutes,
        kRouteI8=False,
        kUnroll=kPromptCombineUnroll,
    ):
        super().__init__(
            Config,
            kGridBlocks,
            kBlockThreads,
            kReduceRoutes,
            **({"kRouteI8": True} if kRouteI8 else {}),
        )
        assert self.kNumRanks > 1 and kUnroll >= 1
        self._key += (("unroll", kUnroll),)
        self.kUnroll = kUnroll

    @device_method
    def Run(self, workspace, output, num_tokens, output_row_stride, sm_id, wid, wtid):
        num_tokens = (l.full((), 0, l.uint32) + num_tokens).to(l.uint32)
        output_row_stride = (l.full((), 0, l.uint32) + output_row_stride).to(l.uint32)
        kWarpsPerBlock: l.constexpr = self.kThreads // 64
        kTotalWaves: l.constexpr = self.kNumSMs * kWarpsPerBlock
        kPackedElements: l.constexpr = self.kElementsPerVec // 2
        kStepVecs: l.constexpr = 64 * self.kUnroll
        if num_tokens == 0:
            return
        global_wave = sm_id * kWarpsPerBlock + wid
        waves_per_token = (kTotalWaves + num_tokens - 1) // num_tokens
        vecs_per_wave = (self.kVecCols + waves_per_token - 1) // waves_per_token
        total_wave_tasks = num_tokens * waves_per_token
        block_wave_base = sm_id * kWarpsPerBlock
        for task_base in range(block_wave_base, total_wave_tasks, kTotalWaves):
            wave_task = task_base + global_wave - block_wave_base
            task_valid = wave_task < total_wave_tasks
            token = wave_task // waves_per_token
            wave_in_token = wave_task % waves_per_token
            token_routes = self.Workspace.RouteOutputRows(
                workspace,
                workspace.rank_id_,
                amdgcn_readfirstlane(token * self.kTopK),
                self.kTopK,
            )
            for vec_base in range(0, vecs_per_wave, kStepVecs):
                # Every route's loads of the kUnroll lane steps first.
                steps = ()
                for step in l.static_range(self.kUnroll):
                    vec_in_wave = vec_base + step * 64 + wtid
                    valid = (
                        task_valid
                        & (vec_in_wave < vecs_per_wave)
                        & (wave_in_token * vecs_per_wave + vec_in_wave < self.kVecCols)
                    )
                    vec_col = wave_in_token * vecs_per_wave + vec_in_wave
                    route_values = ()
                    for topk in l.static_range(self.kTopK):
                        if self.kRouteI8:
                            # 8 values (2 words) at vec_col * 8 and the E8M0
                            # byte of their 32-column group in the word at
                            # kHiddenSize + (vec_col // 16) * 4.
                            route_values += (
                                (
                                    load_words(
                                        token_routes,
                                        vec_col * 8,
                                        topk * self.kHiddenSize * 2,
                                        2,
                                        BufferResource.kSC1Bit | BufferResource.kNTBit,
                                        valid,
                                    ),
                                    load_words(
                                        token_routes,
                                        self.kHiddenSize + (vec_col // 16) * 4,
                                        topk * self.kHiddenSize * 2,
                                        1,
                                        BufferResource.kSC1Bit | BufferResource.kNTBit,
                                        valid,
                                    ),
                                ),
                            )
                        else:
                            route_values += (
                                load_words(
                                    token_routes,
                                    vec_col * 16,
                                    topk * self.kHiddenSize * 2,
                                    4,
                                    BufferResource.kSC1Bit | BufferResource.kNTBit,
                                    valid,
                                ),
                            )
                    steps += ((vec_col, valid, route_values),)
                # Then each step's values, summed or copied, as main's. The
                # scheduling barrier keeps every load above it: without it
                # the machine scheduler sinks the later steps' loads below
                # the first step's decode, one step's loads in flight again.
                amdgcn_sched_barrier(0)
                for step in l.static_range(self.kUnroll):
                    vec_col, valid, route_values = steps[step]
                    if self.kRouteI8:
                        scale_shift = ((vec_col // 4) % 4) * 8
                        values = ()
                        for topk in l.static_range(self.kTopK):
                            words, scale_word = route_values[topk]
                            scale = (scale_word >> scale_shift) & 0xFF
                            values += (
                                RouteI8Dequantize(words[0], scale)
                                + RouteI8Dequantize(words[1], scale),
                            )
                    else:
                        values = ()
                        for topk in l.static_range(self.kTopK):
                            bf16 = ()
                            for pair in l.static_range(kPackedElements):
                                word = route_values[topk][pair]
                                bf16 += (
                                    (word << 16).to(l.float32, bitcast=True),
                                    (word & 0xFFFF0000).to(l.float32, bitcast=True),
                                )
                            values += (bf16,)
                    if self.kReduceRoutes:
                        zero = l.full((), 0.0, l.float32)
                        accum = ((zero, zero),) * kPackedElements
                        for topk in l.static_range(self.kTopK):
                            for pair in l.static_range(kPackedElements):
                                value = amdgcn_pk_add_f32(
                                    accum[pair],
                                    (
                                        values[topk][2 * pair],
                                        values[topk][2 * pair + 1],
                                    ),
                                )
                                accum = accum[:pair] + (value,) + accum[pair + 1 :]
                        packed_output = ()
                        for pair in l.static_range(kPackedElements):
                            packed_output += (
                                amdgcn_cvt_pk_bf16_f32(accum[pair][0], accum[pair][1]),
                            )
                        store_vector4(
                            output.to(l.pointer_type(l.uint32))
                            + (
                                token * (output_row_stride // self.kElementsPerVec)
                                + vec_col
                            )
                            * 4,
                            packed_output,
                            valid,
                        )
                    else:
                        # Each route row keeps output_row_stride elements:
                        # main's BF16 words, or the dequantized 8-bit values
                        # in BF16 (exact: 8 significant bits).
                        for topk in l.static_range(self.kTopK):
                            if self.kRouteI8:
                                packed_route = ()
                                for pair in l.static_range(kPackedElements):
                                    packed_route += (
                                        amdgcn_cvt_pk_bf16_f32(
                                            values[topk][2 * pair],
                                            values[topk][2 * pair + 1],
                                        ),
                                    )
                            else:
                                packed_route = route_values[topk]
                            store_vector4(
                                output.to(l.pointer_type(l.uint32))
                                + (
                                    (token * self.kTopK + topk)
                                    * (output_row_stride // self.kElementsPerVec)
                                    + vec_col
                                )
                                * 4,
                                packed_route,
                                valid,
                            )


class MegaMoEPromptCombineKernel(MegaMoECombineKernel):
    """MegaMoECombineKernel on kPromptCombineCtasPerCu CTAs a CU of the
    solution's kNumSMs (gfx950: 256 CTAs, every CU, against main's 128) with
    SourceRouteReducerUnrolled's reads. The handshake is main's: the CTAs'
    grid sync (its counter returns to the same value whatever the grid, so
    calls of either kernel may follow each other), the epoch signal to every
    peer and the wait for every peer's, so a rank running it and a rank
    running main's combine (decode rows beside prompt rows) agree. Every
    output word equals main's."""

    def __init__(self, Config, kReduceRoutes, kRouteI8=False):
        super().__init__(
            Config, kReduceRoutes, **({"kRouteI8": True} if kRouteI8 else {})
        )
        self.kNumSMs = Config.kNumSMs * kPromptCombineCtasPerCu
        self._key += (("prompt_combine", self.kNumSMs, kPromptCombineUnroll),)
        self.Reducer = SourceRouteReducerUnrolled(
            Config,
            self.kNumSMs,
            self.kThreads,
            kReduceRoutes,
            **({"kRouteI8": True} if kRouteI8 else {}),
            kUnroll=kPromptCombineUnroll,
        )
