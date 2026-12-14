"""Native solution selectors and registrations."""

from lib.moe.rocm.fused_moe import (
    FusedMoEActivationFunction,
    FusedMoEDataType,
    FusedMoEMfmaShape,
    FusedMoESolutionId,
    FusedMoEStage1Buffering,
    FusedMoEStages,
    FusedMoEWeightOrdering,
)

kMegaMoETwoStageMxFp4SolutionId = FusedMoESolutionId.MakeMegaBase(
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kBf16,
    FusedMoEWeightOrdering.kNativeMxFp4,
    FusedMoEMfmaShape.kMfmaScaleFp4MxFp4,
    FusedMoEStages.kTwoStage,
    FusedMoEActivationFunction.kOpenAISwiGLU,
    FusedMoEStage1Buffering.kDoubleBuffer,
)

kMegaMoETwoStageMxFp4SiluSolutionId = FusedMoESolutionId.MakeMegaBase(
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kNone,
    FusedMoEWeightOrdering.kNativeMxFp4,
    FusedMoEMfmaShape.kMfmaScaleFp4MxFp4,
    FusedMoEStages.kTwoStage,
    FusedMoEActivationFunction.kSiluDot,
    FusedMoEStage1Buffering.kDoubleBuffer,
)

kMegaMoETwoStageMxFp4KimiSituSolutionId = FusedMoESolutionId.MakeMegaBase(
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kNone,
    FusedMoEWeightOrdering.kNativeMxFp4,
    FusedMoEMfmaShape.kMfmaScaleFp4MxFp4,
    FusedMoEStages.kTwoStage,
    FusedMoEActivationFunction.kKimiSitu,
    FusedMoEStage1Buffering.kDoubleBuffer,
)


kMegaMoETwoStageMxFp4ClampedSiluSolutionId = FusedMoESolutionId.MakeMegaBase(
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kMxFp4,
    FusedMoEDataType.kNone,
    FusedMoEWeightOrdering.kNativeMxFp4,
    FusedMoEMfmaShape.kMfmaScaleFp4MxFp4,
    FusedMoEStages.kTwoStage,
    FusedMoEActivationFunction.kClampedSiluDot,
    FusedMoEStage1Buffering.kDoubleBuffer,
)


from lib.moe.rocm.fused_moe import MegaMoETileShape
from lib.moe.rocm.mem.bias import (
    Bf16BiasLayout,
    MxFp4BiasLayout,
    MxFp4BiasLayoutM64N256W8,
    NoopBiasLayout,
)
from lib.moe.rocm.mem.input_mxfp4_packed import MxFp4InputPacked
from lib.moe.rocm.mem.weight_mxfp4 import MxFp4Weights
from lib.moe.rocm.memory_ops import BufferResource, MxFp4TileShape
from lib.moe.rocm.ops.activation import (
    ClampedSiluDotOp,
    KimiSituOp,
    OpenAISwiGLUOp,
    SiluDotOp,
)
from lib.moe.rocm.ops.op_stages import (
    OnestageFusedMoEStage1DoubleBufferOp,
    OnestageFusedMoEStage1SingleBufferOp,
    W2TileSchedule,
    W13TileSchedule,
)
from lib.moe.rocm.ops.schedule_tiles import NativeMxFp4TileOps
from lib.tal.device import DeviceTemplate


class MegaMoEConfigSelector(DeviceTemplate):
    def __init__(self, Solution, kTrace=False):
        self._key = Solution.Repr()
        if kTrace:
            # TOKENSPEED_PETIT_TRACE: in the key (and the instance) only when
            # on, so switch-off keys and kernels are unchanged.
            self._key = (self._key, "trace")
            self.kTrace = True
        self.kSolution = Solution
        self.kGroupM, self.kStage1GroupN = 32, 256
        self.kGroupN = 128 if Solution.W2TileShape() == MegaMoETileShape.kN128 else 256
        self.kGroupDim, self.kTokenBatch = 256, 8
        self.kStage2GroupM, self.kStage2TokenBatch = 32, 8
        self.kNumWarps, self.kStage1WarpsM, self.kStage1WarpsN = 4, 1, 4
        self.kThreads, self.kNumSMs, self.kGridSyncSlots = 256, 256, 5
        self.kStage2GroupInterDim = self.kGroupDim
        self.kNumRanks, self.kNumExperts, self.kTopK = (
            1 << Solution.NumRanksLog2(),
            Solution.NumExperts(),
            Solution.TopK(),
        )
        self.kM64MinTokens = 128 if self.kNumExperts == 256 else 256
        self.kM64W8MinTokens = 1024 if self.kNumExperts == 128 else self.kM64MinTokens
        # DSv4.1 Flash / DSpark at EP4: Since each expert gets half the rows it
        # gets at EP8, it is retuned to pick a larger threshold for the two
        # constants for transition point.
        if self.kNumRanks == 4 and self.kNumExperts in (384, 128):
            self.kM64MinTokens = 480 if self.kNumExperts == 384 else 352
            self.kM64W8MinTokens = 1008 if self.kNumExperts == 384 else 704

        self.kHiddenSize = Solution.HiddenSizeDiv64() * 64
        self.kComputeHiddenSize = (self.kHiddenSize + 511) // 512 * 512
        self.kDim, self.kInterDim = (
            self.kComputeHiddenSize,
            Solution.MegaInterDimDiv64() * 64,
        )
        self.kProducerBlocks = min(Solution.ProducerBlocks(), self.kNumExperts)
        self.kMaxTokensPerRank, self.kSortedTokenBlock, self.kWeightScaleBlockSize = (
            Solution.MaxTokensPerRank(),
            32,
            128,
        )
        self.kWeightLoadAux = BufferResource.kNone
        self.kInputTokenBytes = (
            (self.kHiddenSize // 2 + self.kHiddenSize // 32 + 15) // 16 * 16
        )
        self.kMaxExpertsPerToken = min(self.kTopK, self.kNumExperts // self.kNumRanks)
        self.kRouteOutputBufferBytes = self.kTopK * self.kHiddenSize * 2
        self.kActDType, self.kWeightDType, self.kMfmaShape = (
            Solution.act_dtype,
            Solution.weight_dtype,
            Solution.mfma,
        )
        self.kValidateExpertIds = False
        self.kW13TileShape = MxFp4TileShape.kN256
        self.kW2TileShape = (
            MxFp4TileShape.kN128
            if Solution.W2TileShape() == MegaMoETileShape.kN128
            else MxFp4TileShape.kN256
        )
        assert self.kNumExperts and self.kTopK and self.kHiddenSize and self.kInterDim
        assert (
            Solution.stages == FusedMoEStages.kTwoStage
            and self.kActDType == FusedMoEDataType.kMxFp4
        )
        assert self.kNumRanks in (2, 4, 8) and self.kNumExperts % self.kNumRanks == 0
        assert self.kTopK <= self.kNumExperts and self.kInterDim % 512 == 0
        self.ActivationOp = {
            FusedMoEActivationFunction.kSiluDot: SiluDotOp,
            FusedMoEActivationFunction.kClampedSiluDot: ClampedSiluDotOp,
            FusedMoEActivationFunction.kOpenAISwiGLU: OpenAISwiGLUOp,
            FusedMoEActivationFunction.kKimiSitu: KimiSituOp,
        }[Solution.activation]
        self.Input, self.Weight = MxFp4InputPacked(self), MxFp4Weights(self)
        self.W13Weights, self.W2Weights = self.Weight.W13Weights, self.Weight.W2Weights
        self.W13, self.W2 = self.Weight.W13, self.Weight.W2
        self.Bias = (
            NoopBiasLayout(4, 256)
            if Solution.bias_dtype == FusedMoEDataType.kNone
            else Bf16BiasLayout(4, 256, MxFp4BiasLayout(32, 256), 4)
        )
        self.Stage2Bias = (
            NoopBiasLayout(4, self.kGroupN)
            if Solution.bias_dtype == FusedMoEDataType.kNone
            else Bf16BiasLayout(
                4, self.kGroupN, MxFp4BiasLayout(32, self.kGroupN), self.kGroupN // 64
            )
        )
        self.Stage1Tiles = W13TileSchedule(NativeMxFp4TileOps(self, self.W13))
        self.Stage2Tiles = W2TileSchedule(NativeMxFp4TileOps(self, self.W2))
        self.Stage1Op = (
            OnestageFusedMoEStage1DoubleBufferOp
            if Solution.stage1_buffering == FusedMoEStage1Buffering.kDoubleBuffer
            else OnestageFusedMoEStage1SingleBufferOp
        )(self.Stage1Tiles)


class MegaMoEStage1M64W4Config(DeviceTemplate):
    def __init__(self, Base):
        self.__dict__.update(Base.__dict__)
        self._key = Base.cache_key
        self.kGroupM, self.kStage1GroupN, self.kTokenBatch = 64, 256, 16
        self.kNumWarps, self.kStage1WarpsM, self.kStage1WarpsN, self.kThreads = (
            4,
            2,
            2,
            256,
        )
        self.kW13TileShape = MxFp4TileShape.kM64N256
        self.Input, self.Weight = MxFp4InputPacked(self), MxFp4Weights(self)
        self.W13Weights, self.W13 = self.Weight.W13Weights, self.Weight.W13
        self.Bias = (
            NoopBiasLayout(4, 256)
            if Base.kSolution.bias_dtype == FusedMoEDataType.kNone
            else Bf16BiasLayout(4, 256, MxFp4BiasLayout(64, 256), 8)
        )
        self.Stage1Tiles = W13TileSchedule(NativeMxFp4TileOps(self, self.W13))
        self.Stage1Op = (
            OnestageFusedMoEStage1DoubleBufferOp
            if Base.kSolution.stage1_buffering == FusedMoEStage1Buffering.kDoubleBuffer
            else OnestageFusedMoEStage1SingleBufferOp
        )(self.Stage1Tiles)


class MegaMoEStage1M64W8Config(DeviceTemplate):
    def __init__(self, Base):
        self.__dict__.update(Base.__dict__)
        self._key = Base.cache_key
        self.kGroupM, self.kStage1GroupN, self.kTokenBatch = 64, 256, 8
        self.kNumWarps, self.kStage1WarpsM, self.kStage1WarpsN, self.kThreads = (
            8,
            2,
            4,
            512,
        )
        self.kStage1WaveM64 = True
        self.kW13TileShape = MxFp4TileShape.kM64N256W8
        self.Input, self.Weight = MxFp4InputPacked(self), MxFp4Weights(self)
        self.W13Weights, self.W13 = self.Weight.W13Weights, self.Weight.W13
        self.Bias = (
            NoopBiasLayout(8, 256)
            if Base.kSolution.bias_dtype == FusedMoEDataType.kNone
            else Bf16BiasLayout(8, 256, MxFp4BiasLayoutM64N256W8, 2, 4)
        )
        self.Stage1Tiles = W13TileSchedule(NativeMxFp4TileOps(self, self.W13))
        self.Stage1Op = (
            OnestageFusedMoEStage1DoubleBufferOp
            if Base.kSolution.stage1_buffering == FusedMoEStage1Buffering.kDoubleBuffer
            else OnestageFusedMoEStage1SingleBufferOp
        )(self.Stage1Tiles)


class MegaMoEStage2M64Config(DeviceTemplate):
    """Stage 2 pairing an expert's adjacent 32-row blocks (opt-in, decode).

    Replaces only the stage-2 kernel's config: stage 1 and the combine keep
    the base config, and so do the pool layout (32-row sorted-token blocks),
    the W2 tile (32 x 256 per MFMA pass) and the epilogue. A stage-2 ticket
    takes up to two adjacent blocks of one expert (64 rows) and one 256-column
    W2 tile, and streams that tile's 256 x kInterDim MXFP4 slice once for
    both blocks; an expert with at most 32 rows in the pair runs the base
    32-row ticket. Each block keeps its own accumulators and the base
    sequence of scaled MFMAs, bias, route weight and BF16 conversion, so
    every output row equals the base stage 2's bit for bit.
    """

    def __init__(self, Base):
        self.__dict__.update(Base.__dict__)
        self._key = Base.cache_key
        assert Base.kGroupN == 256 and Base.kStage2GroupM == 32
        assert Base.kNumWarps == 4 and Base.kSortedTokenBlock == 32
        self.kStage2PairBlocks = True
        # Stage-1 and stage-2 tile fields are the base's objects, not rebuilt.
        assert self.W13 is Base.W13 and self.Stage2Tiles is Base.Stage2Tiles


class MegaMoEStreamWeightsConfig(DeviceTemplate):
    """A tile config whose weight tiles stream non-temporally (opt-in,
    decode: TOKENSPEED_PETIT_WEIGHT_POLICY).

    The base's fields, with ``kWeightLoadAux`` the non-temporal policy
    (``BufferResource.kNTBit``, CDNA4's TargetWeightLoadPolicy) instead of
    the cached one, and the stage-1 and stage-2 tile schedules (and the
    stage-1 op) rebuilt on it, so only the W13 and W2 value loads' cache
    bits differ: the same loads, MFMAs and epilogues in the same order, so
    every output equals the cached tiles' bit for bit. A fused launch runs
    an expert's lone block on these tiles and an expert's several blocks on
    the base's, as vLLM's fused EP kernel (amd-kernels
    ``fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``, ``kernel.py`` 528-533 and
    716-727) runs a lone block's loads non-temporally (``run(2)``) and
    several blocks' through the cache (``run(0)``), so concurrent blocks of
    a hot expert share its weights in L2 while lone blocks do not evict
    them.
    """

    def __init__(self, Base):
        self.__dict__.update(Base.__dict__)
        self._key = (Base.cache_key, "stream_weights")
        self.kWeightLoadAux = BufferResource.kNTBit
        self.Stage1Tiles = W13TileSchedule(NativeMxFp4TileOps(self, self.W13))
        self.Stage2Tiles = W2TileSchedule(NativeMxFp4TileOps(self, self.W2))
        self.Stage1Op = type(Base.Stage1Op)(self.Stage1Tiles)


class MegaMoEComputeInterConfig(DeviceTemplate):
    """Stage one and two computing only an expert's first kComputeInterDim
    intermediate columns (opt-in, decode: TOKENSPEED_PETIT_LOGICAL_INTER).

    A model whose logical intermediate width is below the registered
    kInterDim (DeepSeek V4.1 Flash: 2,304 of 2,560) has its weights padded
    with zero rows of W13 and zero columns of W2 (both scales zero too), so
    the padded stage-1 tiles produce zero activations and the padded
    stage-2 K steps add exact zeros. This config keeps every layout of the
    base (weight, scale and pool strides at kInterDim, so prefill's kernels
    share the weights) and bounds only the work: kComputeInterDim //
    kStage1GroupN stage-1 tiles a block (9 instead of 10) and as many
    256-column K steps in stage two (each block's arrival mask waits for
    those tiles only). The tiles and K steps it keeps run exactly the base's
    code in the base's order, so every output equals the base path's bit
    for bit; the padded weight bytes are no longer streamed.
    """

    def __init__(self, Base, kComputeInterDim):
        self.__dict__.update(Base.__dict__)
        self._key = (Base.cache_key, kComputeInterDim)
        assert kComputeInterDim % Base.kGroupDim == 0
        assert kComputeInterDim % Base.kStage1GroupN == 0
        assert 2 * Base.kGroupDim <= kComputeInterDim < Base.kInterDim
        self.kComputeInterDim = kComputeInterDim
        # Stage-1 and stage-2 tile fields are the base's objects, not rebuilt.
        assert self.W13 is Base.W13 and self.Stage2Tiles is Base.Stage2Tiles
