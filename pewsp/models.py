"""
Safe (`weights_only=True`) Pose Estimator Loaders and Unified Zero-Gradient Inference Pipeline
across all 14 Official IR-PEWSP Models.

Supports:
  - YOLO26-Pose (5 scales: N, S, M, L, X — native end2end=True CNN + Pose26 + dormant RLE sigma)
  - EdgeCrafter-Pose / ECPose (4 Pure-COCO + 4 O365->COCO: S, M, L, X — 33-bin FDR DETR)
  - RF-DETR-Keypoint (XLarge, 576 — DINOv2 windowed ViT + GroupPose + 2x2 log-Cholesky head)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from .consensus import (
    apply_dormant_rle_synergy,
    fuse_dual_geom_cholesky_infofilter,
    skeleton_envelope_boxes,
)
from .zero_grad_guard import enforce_no_gradients

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

YOLO26_POSE_BASE_CFG: dict[str, Any] = {
    "nc": 1,
    "end2end": True,
    "reg_max": 1,
    "kpt_shape": [17, 3],
    "scales": {
        "n": [0.5, 0.25, 1024],
        "s": [0.5, 0.5, 1024],
        "m": [0.5, 1.0, 512],
        "l": [1.0, 1.0, 512],
        "x": [1.0, 1.5, 512],
    },
    "scale": "s",
    "channels": 3,
    "backbone": [
        [-1, 1, "Conv", [64, 3, 2]],
        [-1, 1, "Conv", [128, 3, 2]],
        [-1, 2, "C3k2", [256, False, 0.25]],
        [-1, 1, "Conv", [256, 3, 2]],
        [-1, 2, "C3k2", [512, False, 0.25]],
        [-1, 1, "Conv", [512, 3, 2]],
        [-1, 2, "C3k2", [512, True]],
        [-1, 1, "Conv", [1024, 3, 2]],
        [-1, 2, "C3k2", [1024, True]],
        [-1, 1, "SPPF", [1024, 5, 3, True]],
        [-1, 2, "C2PSA", [1024]],
    ],
    "head": [
        [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],
        [[-1, 6], 1, "Concat", [1]],
        [-1, 2, "C3k2", [512, True]],
        [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],
        [[-1, 4], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, True]],
        [-1, 1, "Conv", [256, 3, 2]],
        [[-1, 13], 1, "Concat", [1]],
        [-1, 2, "C3k2", [512, True]],
        [-1, 1, "Conv", [512, 3, 2]],
        [[-1, 10], 1, "Concat", [1]],
        [-1, 1, "C3k2", [1024, True, 0.5, True]],
        [[16, 19, 22], 1, "Pose26", ["nc", "kpt_shape"]],
    ],
}


def make_yolo26_pose_arch_cfg(scale: str) -> dict[str, Any]:
    cfg = copy.deepcopy(YOLO26_POSE_BASE_CFG)
    cfg["scale"] = scale.lower()
    return cfg


@dataclass(frozen=True)
class PoseEstimatorSpec:
    model_key: str
    family: str  # "yolo26_pose" | "ecpose" | "rfdetr_kp"
    scale: str
    display_name: str
    resolution: int
    params_m: float
    box_type: str  # "explicit_bbox" | "skeleton_envelope"
    ecpose_cfg_rel: str | None = None
    release_asset: str = ""


PEWSP_PAPER_MODELS: dict[str, PoseEstimatorSpec] = {
    "yolo26n_pose": PoseEstimatorSpec("yolo26n_pose", "yolo26_pose", "n", "YOLO26-N-Pose", 640, 3.68, "explicit_bbox", None, "yolo26n-pose-pewsp.pt"),
    "yolo26s_pose": PoseEstimatorSpec("yolo26s_pose", "yolo26_pose", "s", "YOLO26-S-Pose", 640, 11.81, "explicit_bbox", None, "yolo26s-pose-pewsp.pt"),
    "yolo26m_pose": PoseEstimatorSpec("yolo26m_pose", "yolo26_pose", "m", "YOLO26-M-Pose", 640, 24.22, "explicit_bbox", None, "yolo26m-pose-pewsp.pt"),
    "yolo26l_pose": PoseEstimatorSpec("yolo26l_pose", "yolo26_pose", "l", "YOLO26-L-Pose", 640, 28.63, "explicit_bbox", None, "yolo26l-pose-pewsp.pt"),
    "yolo26x_pose": PoseEstimatorSpec("yolo26x_pose", "yolo26_pose", "x", "YOLO26-X-Pose", 640, 62.73, "explicit_bbox", None, "yolo26x-pose-pewsp.pt"),
    "ecpose_s": PoseEstimatorSpec("ecpose_s", "ecpose", "s", "ECPose-S", 640, 9.99, "skeleton_envelope", "configs/ecpose/ecpose_s_coco.yml", "ecpose-s-pewsp.pt"),
    "ecpose_m": PoseEstimatorSpec("ecpose_m", "ecpose", "m", "ECPose-M", 640, 19.98, "skeleton_envelope", "configs/ecpose/ecpose_m_coco.yml", "ecpose-m-pewsp.pt"),
    "ecpose_l": PoseEstimatorSpec("ecpose_l", "ecpose", "l", "ECPose-L", 640, 34.57, "skeleton_envelope", "configs/ecpose/ecpose_l_coco.yml", "ecpose-l-pewsp.pt"),
    "ecpose_x": PoseEstimatorSpec("ecpose_x", "ecpose", "x", "ECPose-X", 640, 51.54, "skeleton_envelope", "configs/ecpose/ecpose_x_coco.yml", "ecpose-x-pewsp.pt"),
    "ecpose_o365_s": PoseEstimatorSpec("ecpose_o365_s", "ecpose", "s", "ECPose-O365-S", 640, 9.99, "skeleton_envelope", "configs/ecpose/ecpose_s_coco.yml", "ecpose-o365coco-s-pewsp.pt"),
    "ecpose_o365_m": PoseEstimatorSpec("ecpose_o365_m", "ecpose", "m", "ECPose-O365-M", 640, 19.98, "skeleton_envelope", "configs/ecpose/ecpose_m_coco.yml", "ecpose-o365coco-m-pewsp.pt"),
    "ecpose_o365_l": PoseEstimatorSpec("ecpose_o365_l", "ecpose", "l", "ECPose-O365-L", 640, 34.57, "skeleton_envelope", "configs/ecpose/ecpose_l_coco.yml", "ecpose-o365coco-l-pewsp.pt"),
    "ecpose_o365_x": PoseEstimatorSpec("ecpose_o365_x", "ecpose", "x", "ECPose-O365-X", 640, 51.54, "skeleton_envelope", "configs/ecpose/ecpose_x_coco.yml", "ecpose-o365coco-x-pewsp.pt"),
    "rfdetr_kp_xl": PoseEstimatorSpec("rfdetr_kp_xl", "rfdetr_kp", "xl", "RF-DETR-KP-XL", 576, 40.72, "explicit_bbox", None, "rfdetr-kp-xl-pewsp.pt"),
}


def normalize_pewsp_model_key(model_key: str) -> str:
    key = (
        model_key.strip()
        .lower()
        .replace("-", "_")
        .replace("ecpose_o365coco_", "ecpose_o365_")
        .replace("ecpose_o3652coco_", "ecpose_o365_")
        .replace("rfdetr_keypoint_xl", "rfdetr_kp_xl")
    )
    if key not in PEWSP_PAPER_MODELS:
        raise KeyError(f"Unknown PEWSP model_key '{model_key}'. Supported: {sorted(PEWSP_PAPER_MODELS)}")
    return key


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_load_checkpoint(
    ckpt_path: str | Path,
    map_location: torch.device | str = "cpu",
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Strictly loads an IR-PEWSP checkpoint with `weights_only=True` (zero arbitrary pickle
    code execution) and optional SHA-256 cryptographic digest verification.
    """
    resolved = Path(ckpt_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resolved}")
    if expected_sha256 is not None:
        actual = compute_sha256(resolved)
        if actual.lower() != expected_sha256.strip().lower():
            raise ValueError(
                f"SHA-256 mismatch for {resolved.name}: expected {expected_sha256}, got {actual}"
            )
    obj = torch.load(resolved, map_location=map_location, weights_only=True)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict checkpoint in {resolved.name}, got {type(obj).__name__}")
    return obj


def instantiate_pose_estimator(
    spec: PoseEstimatorSpec,
    state_dict: dict[str, torch.Tensor],
    device: torch.device,
    edgecrafter_root: Path | None = None,
    arch_yaml: dict[str, Any] | None = None,
) -> tuple[nn.Module, Any]:
    """Instantiates a bare pose estimator architecture and loads `state_dict` safely (`weights_only=True`)."""
    enforce_no_gradients()

    if spec.family == "yolo26_pose":
        from ultralytics.nn.tasks import PoseModel

        cfg_dict = copy.deepcopy(arch_yaml) if isinstance(arch_yaml, dict) else make_yolo26_pose_arch_cfg(spec.scale)
        base_m = PoseModel(cfg=cfg_dict, ch=3, nc=1, verbose=False)
        missing, _ = base_m.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(f"Missing YOLO26-Pose state_dict keys ({len(missing)}): {missing[:5]}")
        base_m.end2end = True
        if hasattr(base_m.model[-1], "end2end"):
            base_m.model[-1].end2end = True
        base_m.eval().requires_grad_(False).to(device)
        return base_m, None

    if spec.family == "rfdetr_kp":
        from rfdetr import RFDETRKeypointPreview

        n_cls = int(state_dict["class_embed.weight"].shape[0] - 1) if "class_embed.weight" in state_dict else 1
        wrapper = RFDETRKeypointPreview(pretrain_weights=None, num_classes=n_cls, device=str(device))
        model = wrapper.model.model
        if "_kp_active_mask" in state_dict and hasattr(model, "reinitialize_keypoint_head"):
            kp_schema = [int(v) for v in state_dict["_kp_active_mask"].sum(dim=1).tolist()]
            model.reinitialize_keypoint_head(kp_schema)
        model.load_state_dict(state_dict, strict=True)
        model.eval().requires_grad_(False).to(device)
        raw_post = getattr(wrapper.model, "postprocess", None)
        post = raw_post.to(device).eval() if isinstance(raw_post, nn.Module) else raw_post
        return model, post

    ec_root = edgecrafter_root
    if ec_root is None:
        raise ValueError(
            "EdgeCrafter-Pose (ecpose_*) models require `--edgecrafter-root /path/to/EdgeCrafter` "
            "(clone from https://github.com/Intellindust-AI-Lab/EdgeCrafter)."
        )
    ec_resolved = Path(ec_root).resolve()
    if (ec_resolved / "ecpose").is_dir():
        ec_resolved = ec_resolved / "ecpose"
    if str(ec_resolved) not in sys.path:
        sys.path.insert(0, str(ec_resolved))

    old_cwd = os.getcwd()
    try:
        os.chdir(str(ec_resolved))
        from engine.core import YAMLConfig
        from engine.core.yaml_utils import load_config as _ec_load_config

        if _ec_load_config.__defaults__ and isinstance(_ec_load_config.__defaults__[0], dict):
            _ec_load_config.__defaults__[0].clear()
        assert spec.ecpose_cfg_rel is not None
        cfg = YAMLConfig(str(ec_resolved / spec.ecpose_cfg_rel))
        if isinstance(cfg.yaml_cfg.get("ViTAdapter"), dict):
            cfg.yaml_cfg["ViTAdapter"]["skip_load_backbone"] = True
        model = cfg.model
        model.load_state_dict(state_dict, strict=True)
        post = cfg.postprocessor
        model.eval().requires_grad_(False).to(device)
        if isinstance(post, nn.Module):
            post.eval().to(device)
        return model, post
    finally:
        os.chdir(old_cwd)


def _letterbox_yolo_single(im_bgr: np.ndarray, res: int) -> tuple[np.ndarray, float, float, float, int, int]:
    h0, w0 = im_bgr.shape[:2]
    r = min(res / float(h0), res / float(w0))
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (res - nw) / 2.0, (res - nh) / 2.0
    if (w0, h0) != (nw, nh):
        im_r = cv2.resize(im_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        im_r = im_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im_pad = cv2.copyMakeBorder(im_r, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im_pad, r, float(left), float(top), h0, w0


def _yolo_forward_with_rle(model: nn.Module, tensors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Runs YOLO26-Pose forward and extracts dormant `one2one_cv4_sigma` uncertainties when present."""
    head = model.model[-1]
    has_sigma = hasattr(head, "one2one_cv4_sigma") and hasattr(head, "one2one_cv4_kpts")
    if not has_sigma:
        out = model(tensors)
        y = out[0] if isinstance(out, (tuple, list)) else out
        return y.float(), None

    cap_k: list[torch.Tensor | None] = [None, None, None]
    hks = [
        head.one2one_cv4_kpts[l].register_forward_pre_hook(
            lambda _m, inp, _l=l: cap_k.__setitem__(_l, inp[0].detach())
        )
        for l in range(3)
    ]
    try:
        out = model(tensors)
    finally:
        for h in hks:
            h.remove()

    y = (out[0] if isinstance(out, (tuple, list)) else out).float()
    if not (isinstance(out, (tuple, list)) and len(out) > 1 and isinstance(out[1], dict) and "one2one" in out[1]):
        return y, None
    sig_all = torch.sigmoid(
        torch.cat([head.one2one_cv4_sigma[l](cap_k[l]).flatten(2) for l in range(3)], dim=2)
    ).permute(0, 2, 1)
    idx_top = torch.topk(torch.sigmoid(out[1]["one2one"]["scores"][:, 0, :]), k=y.shape[1], dim=1).indices
    sig_top = torch.gather(sig_all, 1, idx_top.unsqueeze(-1).expand(-1, -1, 34)).view(
        y.shape[0], y.shape[1], 17, 2
    ).clamp(0.05, 0.98)
    return y, sig_top


@dataclass
class LoadedPoseEstimator:
    spec: PoseEstimatorSpec
    model: nn.Module
    postprocessor: Any
    device: torch.device
    metadata: dict[str, Any]
    use_rle_syn: bool = False
    use_dual_geom: bool = False
    decouple_box_score: bool = True

    def predict_image(
        self,
        img_path: Path,
        conf_thr: float = 0.25,
        max_det: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Runs zero-gradient multi-person pose estimation on one image and returns person boxes,
        keypoint & box confidence scores, and 17x3 COCO keypoints `[x, y, vis]`.
        """
        enforce_no_gradients()
        res = self.spec.resolution

        if self.spec.family == "yolo26_pose":
            im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if im is None:
                with Image.open(img_path) as pil_im:
                    im = np.array(pil_im.convert("RGB"), copy=True)[..., ::-1]
            im_pad, r_sc, left, top, h0, w0 = _letterbox_yolo_single(im, res)
            t = (
                torch.from_numpy(np.ascontiguousarray(im_pad[..., ::-1].transpose(2, 0, 1)))
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .to(self.device)
            )

            with torch.no_grad():
                if self.use_dual_geom:
                    x_cat = torch.cat([t, torch.flip(t, dims=[-1])], dim=0)
                    y_b2, sig_b2 = _yolo_forward_with_rle(self.model, x_cat)
                    yp, ya = y_b2[0], y_b2[1]
                    pb_in, ps_in, pk_in = yp[:, :4], yp[:, 4], yp[:, 6:57].view(-1, 17, 3)
                    ab_in, as_in, ak_in = ya[:, :4], ya[:, 4], ya[:, 6:57].view(-1, 17, 3)
                    sig_p = sig_b2[0] if sig_b2 is not None else None
                    sig_a = sig_b2[1] if sig_b2 is not None else None
                    boxes_in, kpt_sc, kpts_in = fuse_dual_geom_cholesky_infofilter(
                        pb_in, ps_in, pk_in, ab_in, as_in, ak_in,
                        img_w=float(res),
                        aux_is_hflip=True,
                        prim_rle_sigma=sig_p,
                        aux_rle_sigma=sig_a,
                    )
                    box_sc = kpt_sc
                else:
                    y_b1, sig_b1 = _yolo_forward_with_rle(self.model, t)
                    yp = y_b1[0]
                    boxes_in, ps_in, kpts_in = yp[:, :4], yp[:, 4], yp[:, 6:57].view(-1, 17, 3)
                    if self.use_rle_syn:
                        boxes_in, kpt_sc, box_sc = apply_dormant_rle_synergy(
                            boxes_in, ps_in, kpts_in,
                            rle_sigma=sig_b1[0] if sig_b1 is not None else None,
                            decouple_box_score=self.decouple_box_score,
                        )
                    else:
                        kpt_sc, box_sc = ps_in, ps_in

            keep = torch.maximum(kpt_sc, box_sc) >= conf_thr
            if not keep.any():
                return []
            boxes_in = boxes_in[keep]
            kpt_sc = kpt_sc[keep]
            box_sc = box_sc[keep]
            kpts_in = kpts_in[keep]
            order = torch.argsort(kpt_sc, descending=True)[:max_det]
            boxes_in, kpt_sc, box_sc, kpts_in = boxes_in[order], kpt_sc[order], box_sc[order], kpts_in[order]

            boxes = boxes_in.clone()
            boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / r_sc).clamp(0.0, float(w0))
            boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / r_sc).clamp(0.0, float(h0))
            kpts = kpts_in.clone()
            kpts[:, :, 0] = ((kpts[:, :, 0] - left) / r_sc).clamp(0.0, float(w0))
            kpts[:, :, 1] = ((kpts[:, :, 1] - top) / r_sc).clamp(0.0, float(h0))

            boxes_np = boxes.cpu().numpy()
            ksc_np = kpt_sc.cpu().numpy()
            bsc_np = box_sc.cpu().numpy()
            kpts_np = kpts.cpu().numpy()
            return [
                {
                    "bbox_xyxy": [float(v) for v in boxes_np[i]],
                    "score": float(ksc_np[i]),
                    "score_box": float(bsc_np[i]),
                    "category_id": 1,
                    "label": "person",
                    "keypoints": kpts_np[i].tolist(),
                }
                for i in range(len(ksc_np))
            ]

        import torchvision
        import torchvision.transforms.v2.functional as F_v2
        from torchvision.transforms import InterpolationMode

        with Image.open(img_path) as pil_im:
            pil_rgb = pil_im.convert("RGB")
        orig_w, orig_h = pil_rgb.size
        im_r = F_v2.resize(pil_rgb, [res, res], interpolation=InterpolationMode.BILINEAR, antialias=True)
        t = F_v2.pil_to_tensor(im_r).float().div_(255.0)
        t = F_v2.normalize(t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).unsqueeze(0).to(self.device)

        if self.spec.family == "rfdetr_kp":
            with torch.no_grad():
                out_p = self.model(t)
                p_log = out_p["pred_logits"][0].float()
                p_box_cx = out_p["pred_boxes"][0].float()
                p_kp_raw = out_p["pred_keypoints"][0].float()
                ps = torch.sigmoid(p_log[:, 1])
                scale_b = torch.tensor([orig_w, orig_h, orig_w, orig_h], device=self.device, dtype=torch.float32)
                pb = torchvision.ops.box_convert(p_box_cx, in_fmt="cxcywh", out_fmt="xyxy") * scale_b
                pk_xy = p_kp_raw[:, 17:34, :2].clone()
                pk_xy[..., 0] *= float(orig_w)
                pk_xy[..., 1] *= float(orig_h)
                pk_vis = torch.sigmoid(p_kp_raw[:, 17:34, 2:3]) if p_kp_raw.shape[-1] >= 3 else torch.ones_like(pk_xy[..., :1])
                pk = torch.cat([pk_xy, pk_vis], dim=-1)
                p_chol = p_kp_raw[:, 17:34, 4:7] if p_kp_raw.shape[-1] >= 7 else None

                if self.use_dual_geom:
                    out_a = self.model(torch.flip(t, dims=[-1]))
                    a_log = out_a["pred_logits"][0].float()
                    a_box_cx = out_a["pred_boxes"][0].float()
                    a_kp_raw = out_a["pred_keypoints"][0].float()
                    a_sc = torch.sigmoid(a_log[:, 1])
                    ab = torchvision.ops.box_convert(a_box_cx, in_fmt="cxcywh", out_fmt="xyxy") * scale_b
                    ak_xy = a_kp_raw[:, 17:34, :2].clone()
                    ak_xy[..., 0] *= float(orig_w)
                    ak_xy[..., 1] *= float(orig_h)
                    ak_vis = torch.sigmoid(a_kp_raw[:, 17:34, 2:3]) if a_kp_raw.shape[-1] >= 3 else torch.ones_like(ak_xy[..., :1])
                    ak = torch.cat([ak_xy, ak_vis], dim=-1)
                    a_chol = a_kp_raw[:, 17:34, 4:7] if a_kp_raw.shape[-1] >= 7 else None
                    pb, ps, pk = fuse_dual_geom_cholesky_infofilter(
                        pb, ps, pk, ab, a_sc, ak,
                        img_w=float(orig_w),
                        aux_is_hflip=True,
                        prim_chol=p_chol,
                        aux_chol=a_chol,
                    )

            pb[:, [0, 2]] = pb[:, [0, 2]].clamp(0.0, float(orig_w))
            pb[:, [1, 3]] = pb[:, [1, 3]].clamp(0.0, float(orig_h))
            pk[:, :, 0] = pk[:, :, 0].clamp(0.0, float(orig_w))
            pk[:, :, 1] = pk[:, :, 1].clamp(0.0, float(orig_h))
            keep = ps >= conf_thr
            if not keep.any():
                return []
            pb, ps, pk = pb[keep], ps[keep], pk[keep]
            order = torch.argsort(ps, descending=True)[:max_det]
            pb_np, ps_np, pk_np = pb[order].cpu().numpy(), ps[order].cpu().numpy(), pk[order].cpu().numpy()
            return [
                {
                    "bbox_xyxy": [float(v) for v in pb_np[i]],
                    "score": float(ps_np[i]),
                    "score_box": float(ps_np[i]),
                    "category_id": 1,
                    "label": "person",
                    "keypoints": pk_np[i].tolist(),
                }
                for i in range(len(ps_np))
            ]

        # EdgeCrafter-Pose (ECPose): box-free 33-bin FDR DETR
        with torch.no_grad():
            if self.use_dual_geom:
                raw_b2 = self.model(torch.cat([t, torch.flip(t, dims=[-1])], dim=0))
                p_log, a_log = raw_b2["pred_logits"][0].float(), raw_b2["pred_logits"][1].float()
                p_kp_n = raw_b2["pred_keypoints"][0].float().view(-1, 17, 2)
                a_kp_n = raw_b2["pred_keypoints"][1].float().view(-1, 17, 2)
                ps = torch.sigmoid(p_log).max(dim=-1).values
                a_sc = torch.sigmoid(a_log).max(dim=-1).values
                pk_xy = torch.stack([p_kp_n[..., 0] * float(orig_w), p_kp_n[..., 1] * float(orig_h)], dim=-1)
                ak_xy = torch.stack([a_kp_n[..., 0] * float(orig_w), a_kp_n[..., 1] * float(orig_h)], dim=-1)
                pk = torch.cat([pk_xy, torch.ones_like(pk_xy[..., :1])], dim=-1)
                ak = torch.cat([ak_xy, torch.ones_like(ak_xy[..., :1])], dim=-1)
                pb = skeleton_envelope_boxes(pk, img_w=float(orig_w), img_h=float(orig_h))
                ab = skeleton_envelope_boxes(ak, img_w=float(orig_w), img_h=float(orig_h))
                pb, ps, pk = fuse_dual_geom_cholesky_infofilter(
                    pb, ps, pk, ab, a_sc, ak,
                    img_w=float(orig_w),
                    aux_is_hflip=True,
                )
            else:
                raw = self.model(t)
                tgt = torch.tensor([[orig_w, orig_h]], device=self.device, dtype=torch.float32)
                res_list = self.postprocessor(raw, tgt)
                ps = res_list[0]["scores"].float()
                kp_flat = res_list[0]["keypoints"].float()
                pk = kp_flat.view(-1, 17, 3) if kp_flat.shape[-1] == 51 else torch.cat(
                    [kp_flat.view(-1, 17, 2), torch.ones((kp_flat.shape[0], 17, 1), device=self.device)], dim=-1
                )
                pb = skeleton_envelope_boxes(pk, img_w=float(orig_w), img_h=float(orig_h))

        keep = ps >= conf_thr
        if not keep.any():
            return []
        pb, ps, pk = pb[keep], ps[keep], pk[keep]
        order = torch.argsort(ps, descending=True)[:max_det]
        pb_np, ps_np, pk_np = pb[order].cpu().numpy(), ps[order].cpu().numpy(), pk[order].cpu().numpy()
        return [
            {
                "bbox_xyxy": [float(v) for v in pb_np[i]],
                "score": float(ps_np[i]),
                "score_box": float(ps_np[i]),
                "category_id": 1,
                "label": "person",
                "keypoints": pk_np[i].tolist(),
            }
            for i in range(len(ps_np))
        ]


def load_pewsp_estimator(
    model_key: str,
    weights_path: str | Path,
    device: torch.device | str = "cuda:0",
    edgecrafter_root: Path | None = None,
    expected_sha256: str | None = None,
    use_rle_syn: bool = False,
    use_dual_geom: bool = False,
    decouple_box_score: bool = True,
) -> LoadedPoseEstimator:
    """
    Safely loads any `v0.1.2` IR-PEWSP checkpoint (`weights_only=True`) across YOLO26-Pose,
    EdgeCrafter-Pose (ECPose), and RF-DETR-Keypoint with zero untrusted pickle execution.
    """
    enforce_no_gradients()
    key = normalize_pewsp_model_key(model_key)
    spec = PEWSP_PAPER_MODELS[key]
    dev = torch.device(device)

    pkg = safe_load_checkpoint(weights_path, map_location="cpu", expected_sha256=expected_sha256)
    sd: dict[str, torch.Tensor] = pkg["state_dict"] if "state_dict" in pkg else pkg["model"]
    meta = {k: v for k, v in pkg.items() if k not in ("state_dict", "model", "arch_yaml")}

    model, post = instantiate_pose_estimator(
        spec=spec,
        state_dict=sd,
        device=dev,
        edgecrafter_root=edgecrafter_root,
        arch_yaml=pkg.get("arch_yaml") if isinstance(pkg.get("arch_yaml"), dict) else None,
    )
    return LoadedPoseEstimator(
        spec=spec,
        model=model,
        postprocessor=post,
        device=dev,
        metadata=meta,
        use_rle_syn=use_rle_syn,
        use_dual_geom=use_dual_geom,
        decouple_box_score=decouple_box_score,
    )
