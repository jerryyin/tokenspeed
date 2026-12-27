"""Tensor MegaMoE bindings."""

from lib.moe.rocm.mega_moe import GetMegaMoEWorkspaceInfo as mega_moe_workspace_info
from lib.moe.rocm.mega_moe import MegaMoEComputeInterDim as mega_moe_compute_inter_dim
from lib.moe.rocm.mega_moe import MegaMoEDecodeCombine as mega_moe_decode_combine
from lib.moe.rocm.mega_moe import MegaMoEDecodeModes as mega_moe_decode_modes
from lib.moe.rocm.mega_moe import MegaMoEDecodeReturns as mega_moe_decode_returns
from lib.moe.rocm.mega_moe import MegaMoELiveRows as mega_moe_live_rows
from lib.moe.rocm.mega_moe import (
    MegaMoEPipelinedDispatch as mega_moe_pipelined_dispatch,
)
from lib.moe.rocm.mega_moe import MegaMoEPromptCombine as mega_moe_prompt_combine
from lib.moe.rocm.mega_moe import (
    MegaMoEPromptEarlyStage2 as mega_moe_prompt_early_stage2,
)
from lib.moe.rocm.mega_moe import MegaMoEPromptRouteI8 as mega_moe_prompt_route_i8
from lib.moe.rocm.mega_moe import MegaMoEPromptStage1M128 as mega_moe_prompt_stage1_m128
from lib.moe.rocm.mega_moe import MegaMoEPromptStage2 as mega_moe_prompt_stage2
from lib.moe.rocm.mega_moe import MegaMoERoundRouteI8 as mega_moe_round_route_i8
from lib.moe.rocm.mega_moe import MegaMoERouteI8Capable as mega_moe_route_i8_capable
from lib.moe.rocm.mega_moe import (
    MegaMoERouteI8RoundRows as mega_moe_route_i8_round_rows,
)
from lib.moe.rocm.mega_moe import MegaMoEStage1Tile as mega_moe_stage1_tile
from lib.moe.rocm.mega_moe import MegaMoEStage2ShareW2 as mega_moe_stage2_share_w2
from lib.moe.rocm.mega_moe import MegaMoEStage2Tile as mega_moe_stage2_tile
from lib.moe.rocm.mega_moe import MegaMoEWeightPolicy as mega_moe_weight_policy
from lib.moe.rocm.mega_moe.workspace import (
    MegaMoEWorkspaceTooLarge as MegaMoeWorkspaceTooLarge,
)
from lib.pybind.mega_moe import MegaMoe as mega_moe
from lib.pybind.mega_moe import MegaMoeQuantizeMxFp4 as mega_moe_quantize_mxfp4
from lib.pybind.mega_moe import (
    MegaMoeWorkspaceInputViews as mega_moe_workspace_input_views,
)
from lib.pybind.vmm_symmetric_heap import create_vmm_symmetric_heap as VmmSymmetricHeap
