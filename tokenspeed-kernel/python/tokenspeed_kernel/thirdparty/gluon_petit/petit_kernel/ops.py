"""Tensor MegaMoE bindings."""

from lib.moe.rocm.mega_moe import GetMegaMoEWorkspaceInfo as mega_moe_workspace_info
from lib.moe.rocm.mega_moe import MegaMoELiveRows as mega_moe_live_rows
from lib.moe.rocm.mega_moe import MegaMoEStage1Tile as mega_moe_stage1_tile
from lib.moe.rocm.mega_moe import MegaMoEStage2Tile as mega_moe_stage2_tile
from lib.moe.rocm.mega_moe import MegaMoEPipelinedDispatch as mega_moe_pipelined_dispatch
from lib.moe.rocm.mega_moe import MegaMoEComputeInterDim as mega_moe_compute_inter_dim
from lib.moe.rocm.mega_moe import DecodeModesDefault as mega_moe_decode_modes_default
from lib.moe.rocm.mega_moe import (
    kDecodeModesDefaultRows as mega_moe_decode_modes_default_rows,
)
from lib.moe.rocm.mega_moe import MegaMoECombineZeroFiller as mega_moe_combine_zero_filler
from lib.moe.rocm.mega_moe import MegaMoEStage2ShareW2 as mega_moe_stage2_share_w2
from lib.moe.rocm.mega_moe import MegaMoEPushListsAhead as mega_moe_push_lists_ahead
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
