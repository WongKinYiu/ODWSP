#!/usr/bin/env python3
"""
Visual Multi-Person Pose Estimation Inference CLI for IR-PEWSP (`pose.py`).

Draws 17-joint MS COCO human skeletons, limb connections, person bounding boxes, and
confidence labels strictly with zero backpropagation (`weights_only=True`, zero external OKS-NMS).

Examples:
  python pose.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --source ./images --conf 0.25 --device 0
  python pose.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --rle-syn --source ./images --device 0
  python pose.py --model rfdetr_kp_xl --weights ./rfdetr-kp-xl-pewsp.pt --dual-geom --source ./images --device 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pewsp import COCO_SKELETON_EDGES, enforce_no_gradients, load_pewsp_estimator

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PALETTE_BGR = [
    (94, 197, 34),
    (246, 130, 59),
    (22, 115, 249),
    (247, 85, 168),
    (166, 184, 20),
    (8, 179, 234),
    (153, 72, 236),
    (212, 182, 6),
]


def draw_poses(img_bgr: np.ndarray, predictions: list[dict], kpt_thr: float = 0.25) -> np.ndarray:
    out = img_bgr.copy()
    for i, pred in enumerate(predictions):
        col = PALETTE_BGR[i % len(PALETTE_BGR)]
        x1, y1, x2, y2 = [int(round(v)) for v in pred["bbox_xyxy"]]
        label_txt = f"person {pred['score']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        y_top = max(y1, th + 6)
        cv2.rectangle(out, (x1, y_top - th - 6), (x1 + tw + 6, y_top), col, -1)
        cv2.putText(out, label_txt, (x1 + 3, y_top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        kpts = np.asarray(pred["keypoints"], dtype=np.float32)
        for u, v in COCO_SKELETON_EDGES:
            if kpts[u, 2] >= kpt_thr and kpts[v, 2] >= kpt_thr:
                pt_u = (int(round(kpts[u, 0])), int(round(kpts[u, 1])))
                pt_v = (int(round(kpts[v, 0])), int(round(kpts[v, 1])))
                cv2.line(out, pt_u, pt_v, col, 2, cv2.LINE_AA)
        for j in range(17):
            if kpts[j, 2] >= kpt_thr:
                pt = (int(round(kpts[j, 0])), int(round(kpts[j, 1])))
                cv2.circle(out, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(out, pt, 2, col, -1, cv2.LINE_AA)
    return out


def main() -> None:
    enforce_no_gradients()
    ap = argparse.ArgumentParser(description="IR-PEWSP Visual Multi-Person Pose Inference CLI")
    ap.add_argument("--model", type=str, required=True, help="Model key (e.g., yolo26x_pose, ecpose_l, rfdetr_kp_xl)")
    ap.add_argument("--weights", type=Path, required=True, help="Path to v0.1.2 IR-PEWSP checkpoint (.pt)")
    ap.add_argument("--rle-syn", action="store_true", help="Enable single-pass Dormant RLE Box <-> Pose synergy")
    ap.add_argument("--dual-geom", action="store_true", help="Enable Zero-NMS Dual-Geom 2x2 Cholesky InfoFilter")
    ap.add_argument("--source", type=Path, required=True, help="Path to input image or folder of images")
    ap.add_argument("--edgecrafter-root", type=Path, default=None, help="Path to EdgeCrafter repo (required for ecpose_*)")
    ap.add_argument("--sha256", type=str, default=None, help="Optional expected SHA-256 hex digest")
    ap.add_argument("--conf", type=float, default=0.25, help="Person confidence threshold")
    ap.add_argument("--kpt-thr", type=float, default=0.25, help="Keypoint visibility threshold for skeleton drawing")
    ap.add_argument("--device", type=str, default="0", help="CUDA device index (e.g., 0) or 'cpu'")
    ap.add_argument("--output", type=Path, default=Path("./runs/pose"), help="Directory to save visual predictions")
    args = ap.parse_args()

    dev_str = f"cuda:{args.device}" if args.device.isdigit() and torch.cuda.is_available() else args.device
    est = load_pewsp_estimator(
        model_key=args.model,
        weights_path=args.weights,
        device=dev_str,
        edgecrafter_root=args.edgecrafter_root,
        expected_sha256=args.sha256,
        use_rle_syn=args.rle_syn,
        use_dual_geom=args.dual_geom,
    )

    src = args.source.resolve()
    if src.is_file():
        img_files = [src]
    elif src.is_dir():
        img_files = [p for p in sorted(src.iterdir()) if p.suffix.lower() in IMG_EXTS]
    else:
        raise FileNotFoundError(f"Source not found: {src}")

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for img_p in img_files:
        preds = est.predict_image(img_p, conf_thr=args.conf)
        im_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if im_bgr is not None:
            vis = draw_poses(im_bgr, preds, kpt_thr=args.kpt_thr)
            cv2.imwrite(str(out_dir / img_p.name), vis)
        summary.append({"image": img_p.name, "num_persons": len(preds), "persons": preds})

    (out_dir / "predictions.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(img_files)} pose image(s) to {out_dir}")


if __name__ == "__main__":
    main()
