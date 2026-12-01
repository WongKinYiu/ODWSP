#!/usr/bin/env python3
"""
MS COCO val2017 Multi-Person Pose Estimation Evaluation CLI for IR-PEWSP (`val_pewsp.py`).

Evaluates BOTH Keypoint OKS AP (`keypoints`) and Person Box AP (`bbox`, category `person`)
strictly with zero backpropagation (`enforce_no_gradients()`), `weights_only=True`, and zero
external NMS / OKS-NMS.

Examples:
  # 1.00x Zero-Overhead Multi-Task Joint-Fold IR-PEWSP (ΔParams=0%, ΔFLOPs=0%)
  python val_pewsp.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --coco-root /coco --device 0

  # Single-Pass Dormant RLE Box <-> Pose Synergy (IR-PEWSP-Syn, +1.8% TRT1)
  python val_pewsp.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --rle-syn --coco-root /coco --device 0

  # Zero-NMS Dual-Geometry 2x2 Cholesky InfoFilter (RF-DETR-KP-XL or ECPose)
  python val_pewsp.py --model rfdetr_kp_xl --weights ./rfdetr-kp-xl-pewsp.pt --dual-geom --coco-root /coco --device 0
  python val_pewsp.py --model ecpose_o365_x --weights ./ecpose-o365coco-x-pewsp.pt --edgecrafter-root ./EdgeCrafter --coco-root /coco --device 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pewsp import (
    enforce_no_gradients,
    load_pewsp_estimator,
    normalize_pewsp_budget_cli_argv,
)


def evaluate_coco_pose_split(
    est,
    img_dir: Path,
    ann_json: Path,
    conf_thr: float = 0.001,
    max_images: int | None = None,
    full_5000: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluates a loaded IR-PEWSP estimator on COCO `keypoints` (OKS AP) and `bbox` (Person Box AP)."""
    enforce_no_gradients()
    try:
        import faster_coco_eval
        faster_coco_eval.init_as_pycocotools()
    except Exception:
        pass
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(ann_json))
    img_ids = sorted(coco_gt.getImgIds())
    if est.spec.family == "yolo26_pose" and not full_5000:
        # Official Ultralytics coco-pose.yaml split: 2,346 val2017 images with >=1 labeled keypoint person
        kpt_ids = sorted({
            int(a["image_id"])
            for a in coco_gt.dataset["annotations"]
            if not a.get("iscrowd", False) and any((a.get("keypoints") or [])[2::3])
        })
        if kpt_ids:
            img_ids = kpt_ids
    if max_images is not None:
        img_ids = img_ids[:max_images]

    pred_kpts: list[dict[str, Any]] = []
    pred_boxes: list[dict[str, Any]] = []
    for img_id in img_ids:
        info = coco_gt.loadImgs([img_id])[0]
        img_p = img_dir / info["file_name"]
        rows = est.predict_image(img_p, conf_thr=conf_thr, max_det=100)
        rows_kpt = sorted(rows, key=lambda r: -r["score"])[:20]
        rows_box = sorted(rows, key=lambda r: -r["score_box"])[:100]

        for r in rows_kpt:
            if r["score"] < conf_thr:
                continue
            k_flat = [round(float(v), 3) for pt in r["keypoints"] for v in pt]
            pred_kpts.append({
                "image_id": int(img_id),
                "category_id": 1,
                "keypoints": k_flat,
                "score": round(float(r["score"]), 5),
            })

        for r in rows_box:
            if r["score_box"] < conf_thr:
                continue
            x1, y1, x2, y2 = r["bbox_xyxy"]
            w, h = x2 - x1, y2 - y1
            if w <= 0.5 or h <= 0.5:
                continue
            pred_boxes.append({
                "image_id": int(img_id),
                "category_id": 1,
                "bbox": [round(float(x1), 3), round(float(y1), 3), round(float(w), 3), round(float(h), 3)],
                "score": round(float(r["score_box"]), 5),
            })

    def _run_eval(preds: list[dict[str, Any]], iou_type: str) -> dict[str, float]:
        if not preds:
            return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "APm": 0.0, "APl": 0.0}
        coco_dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, coco_dt, iou_type)
        ev.params.imgIds = img_ids
        ev.params.catIds = [1]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        s = np.asarray(ev.stats, dtype=np.float64) * 100.0
        if iou_type == "keypoints":
            return {
                "AP": round(float(s[0]), 3),
                "AP50": round(float(s[1]), 3),
                "AP75": round(float(s[2]), 3),
                "APm": round(float(s[3]), 3),
                "APl": round(float(s[4]), 3),
            }
        return {
            "AP": round(float(s[0]), 3),
            "AP50": round(float(s[1]), 3),
            "AP75": round(float(s[2]), 3),
            "APs": round(float(s[3]), 3),
            "APm": round(float(s[4]), 3),
            "APl": round(float(s[5]), 3),
        }

    return {
        "keypoints": _run_eval(pred_kpts, "keypoints"),
        "person_box": _run_eval(pred_boxes, "bbox"),
    }


def main() -> None:
    enforce_no_gradients()
    ap = argparse.ArgumentParser(description="IR-PEWSP MS COCO Multi-Person Pose Evaluation CLI")
    ap.add_argument("--model", type=str, required=True, help="Model key (e.g., yolo26x_pose, ecpose_l, rfdetr_kp_xl)")
    ap.add_argument("--weights", type=Path, required=True, help="Path to v0.1.2 IR-PEWSP checkpoint (.pt)")
    ap.add_argument("--rle-syn", action="store_true", help="Enable single-pass Dormant RLE Box <-> Pose synergy")
    ap.add_argument("--shared-score", action="store_true", help="Use single shared confidence score for RLE-Syn")
    ap.add_argument("--dual-geom", action="store_true", help="Enable Zero-NMS Dual-Geom 2x2 Cholesky InfoFilter")
    ap.add_argument("--coco-root", type=Path, required=True, help="Path to MS COCO root (containing val2017/ & annotations/)")
    ap.add_argument("--split", type=str, default="val2017", help="COCO split name (default: val2017)")
    ap.add_argument("--full-5000", action="store_true", help="Evaluate YOLO26-Pose on all 5,000 val2017 images")
    ap.add_argument("--max-images", type=int, default=None, help="Optional image cap for quick smoke evaluation")
    ap.add_argument("--edgecrafter-root", type=Path, default=None, help="Path to EdgeCrafter repo (required for ecpose_*)")
    ap.add_argument("--sha256", type=str, default=None, help="Optional expected SHA-256 hex digest for weight verification")
    ap.add_argument("--conf", type=float, default=0.001, help="Confidence threshold for COCO evaluation")
    ap.add_argument("--device", type=str, default="0", help="CUDA device index (e.g., 0) or 'cpu'")
    ap.add_argument("--save-json", type=Path, default=None, help="Optional output path for JSON metrics summary")
    args = ap.parse_args(normalize_pewsp_budget_cli_argv())

    dev_str = f"cuda:{args.device}" if args.device.isdigit() and torch.cuda.is_available() else args.device
    est = load_pewsp_estimator(
        model_key=args.model,
        weights_path=args.weights,
        device=dev_str,
        edgecrafter_root=args.edgecrafter_root,
        expected_sha256=args.sha256,
        use_rle_syn=args.rle_syn,
        use_dual_geom=args.dual_geom,
        decouple_box_score=not args.shared_score,
    )

    coco_root = args.coco_root.resolve()
    metrics = evaluate_coco_pose_split(
        est,
        img_dir=coco_root / args.split,
        ann_json=coco_root / "annotations" / f"person_keypoints_{args.split}.json",
        conf_thr=args.conf,
        max_images=args.max_images,
        full_5000=args.full_5000,
    )
    results = {
        "model": est.spec.model_key,
        "display_name": est.spec.display_name,
        "split": args.split,
        "rle_syn": bool(args.rle_syn),
        "dual_geom": bool(args.dual_geom),
        "checkpoint_metadata": est.metadata,
        "coco_metrics": metrics,
    }
    print(json.dumps(results, indent=2))
    if args.save_json is not None:
        out_p = args.save_json.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
