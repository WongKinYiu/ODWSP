"""
IR-PEWSP: Inverse-Reparameterized Weight-Space Programming for Pose Estimators.
Added in ODWSP v0.1.2 (strictly zero-gradient, zero external NMS / OKS-NMS).
"""

from .consensus import (
    apply_dormant_rle_synergy,
    conjugate_hflip_covariance,
    fuse_dual_geom_cholesky_infofilter,
    pairwise_box_iou_gpu,
    pairwise_oks_gpu,
    skeleton_envelope_boxes,
)
from .continuum import (
    get_pewsp_continuum_table,
    normalize_pewsp_budget_cli_argv,
    parse_pewsp_budget_spec,
    resolve_pewsp_budget_config,
)
from .ir_operators import (
    COCO_FLIP_IDX,
    COCO_KPT_SIGMAS,
    COCO_LR_PAIRS,
    COCO_SKELETON_EDGES,
    ExpandedDCTConv2d,
    ExpandedKeypointAffineIR,
    ExpandedStemWhitenConv2d,
    apply_manifold_decoupled_svd,
    apply_skeleton_laplacian_prox,
    apply_svd_temper,
    apply_zero_data_kpt_symmetry,
    build_coco_skeleton_laplacian,
    compute_fdr_fisher_shift,
    compute_fdr_logit_shift,
    compute_inverse_sigmoid_logit_shift,
    solve_mm_fw_ridge,
    solve_stiefel_procrustes,
)
from .models import (
    COCO_KEYPOINT_NAMES,
    LoadedPoseEstimator,
    PEWSP_PAPER_MODELS,
    PoseEstimatorSpec,
    compute_sha256,
    instantiate_pose_estimator,
    load_pewsp_estimator,
    make_yolo26_pose_arch_cfg,
    normalize_pewsp_model_key,
    safe_load_checkpoint,
)
from .zero_grad_guard import enforce_no_gradients, max_ieee_fp32_diff

__version__ = "0.1.2"

__all__ = [
    "__version__",
    "COCO_FLIP_IDX",
    "COCO_KEYPOINT_NAMES",
    "COCO_KPT_SIGMAS",
    "COCO_LR_PAIRS",
    "COCO_SKELETON_EDGES",
    "ExpandedDCTConv2d",
    "ExpandedKeypointAffineIR",
    "ExpandedStemWhitenConv2d",
    "LoadedPoseEstimator",
    "PEWSP_PAPER_MODELS",
    "PoseEstimatorSpec",
    "apply_dormant_rle_synergy",
    "apply_manifold_decoupled_svd",
    "apply_skeleton_laplacian_prox",
    "apply_svd_temper",
    "apply_zero_data_kpt_symmetry",
    "build_coco_skeleton_laplacian",
    "compute_fdr_fisher_shift",
    "compute_fdr_logit_shift",
    "compute_inverse_sigmoid_logit_shift",
    "compute_sha256",
    "conjugate_hflip_covariance",
    "enforce_no_gradients",
    "fuse_dual_geom_cholesky_infofilter",
    "get_pewsp_continuum_table",
    "instantiate_pose_estimator",
    "load_pewsp_estimator",
    "make_yolo26_pose_arch_cfg",
    "max_ieee_fp32_diff",
    "normalize_pewsp_budget_cli_argv",
    "normalize_pewsp_model_key",
    "pairwise_box_iou_gpu",
    "pairwise_oks_gpu",
    "parse_pewsp_budget_spec",
    "resolve_pewsp_budget_config",
    "safe_load_checkpoint",
    "skeleton_envelope_boxes",
    "solve_mm_fw_ridge",
    "solve_stiefel_procrustes",
]
