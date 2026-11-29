# IR-ISWSP — Instance Segmentation Weight-Space Programming (`v0.1.1`)

Official implementation of **Reparameterizing Your Instance Segmenter for Weight Space Programming (`IR-ISWSP`)**, integrated into the [`WongKinYiu/ODWSP`](https://github.com/WongKinYiu/ODWSP) repository starting in release **`v0.1.1`**.

<div align="center">
    <img src="./figure/iswsp_teaser.png" width="95%"/>
</div>

---

## Highlights

- **19 Official Pretrained Instance Segmenters across 3 Heterogeneous Architecture Families** (`0` backpropagation, `0` external NMS / Mask-NMS, strictly disjoint `TH3000` holdout selection, each family evaluated under its exact official evaluation protocol):
  - **YOLO26-Seg** (`N / S / M / L / X`, `640`, native `end2end=True` CNN + `Proto26`, official `rect=True, pad=0.5`, `max_det=300`, `process_mask_native + scale_masks`)
  - **EdgeCrafter-Seg / ECSeg** (`Pure-COCO S / M / L / X` + `O365->COCO S / M / L / X`, `640`, official `PIL BILINEAR` + ImageNet norm, `num_top_queries=300`)
  - **RF-DETR-Seg** (`N / S / M / L / XL / 2XL`, `312–768`, DINOv2 windowed ViT, official `PIL BILINEAR` + ImageNet norm, checkpoint-true query counts `100/100/200/300/300/300`)
- **Theorem 1 — Exact Bilinear Mask-IR Collapse**: Decouples coupled bilinear masks $\hat{M}_i(x,y) = \mathbf{c}_i^\top \mathbf{P}(x,y) + b_0$ into a $(3K{+}1)$ gauge-and-offset lift with exact scalar cross-term cancellation (`< 1e-5` IEEE-754 FP32 diff, `ΔParams=0%`, `ΔFLOPs=0%`).
- **Two-Stage Full-Matrix $\mathbf{W}_q$ Dual-Projection Gauss–Newton (`1.00x`)**: Improves **18/19** segmenters (`+0.161` mean Mask AP, up to `+0.528` on `YOLO26-X-Seg`, `45.200` mean Mask AP) with `0%` extra parameters or latency and `-0.001` Box drift.
- **Bidirectional Box $\leftrightarrow$ Mask Multi-Task Synergy**:
  - **Single-Pass `S2` (`+0.03 ms` TRT1)**: `45.214` Mask AP (`+0.175`) & `53.303` Box AP (`+0.056`, `16/19` Box wins — **8/8 ECSeg** & **6/6 RF-DETR-Seg**).
  - **Dual-Geometry RoI `S3` (`0` External NMS)**: `45.846` Mask AP (`+0.807`) & `53.763` Box AP (`+0.516`), sweeping **19/19** models on both metrics and beating External Batched-NMS (`45.327 / 53.621`) on **14/14** DETR models (`+0.737` DETR Mask AP).
  - **Monolithic Static Graph (`IR-ISWSP-Static`)**: Single packed `[2B]` TensorRT 11.4 `ICudaEngine` unlocks `45.728` Mask AP at `+50%` (`2.27 ms`) and `45.848` Mask AP at `+100%` (`2.54 ms`, `+41.6%` mean relative TRT1).
  - **Unconstrained Ceiling (`IR-ISWSP+`)**: `46.362` Mask AP (`+1.323`) & `54.459` Box AP (`+1.212`), sweeping **19/19** models.
- **Dormant Awakening, Zero-Image Repair & Label-Free OOD Weather**:
  - Dormant `ECSeg blocks[1]` (`8/8`, `+0.297` Mask AP) & `YOLO26 proto.semseg` (`5/5`, `+0.075` pure-stock Mask AP).
  - Zero-Image Corrupted Mask-Head Repair (`0` images, `ΔParams=0%`): `+20.88` AP (`YOLO26-L-Seg`), `+18.33` AP (`ECSeg-L`), `+11.85` AP (`RF-DETR-Seg-L`).
  - Label-Free Night+Fog & Real-World `COCO-O weather` Stem Whitening (`ΔParams=0%`): beats `AdaBN` by `+2.07` Box AP on `COCO-O weather` (`961` images).

---

## Architecture Overview

<div align="center">
    <img src="./figure/iswsp_architecture.png" width="95%"/>
</div>

---

## 19-Model `1.00x` Checkpoints (`v0.1.1` Release Assets)

All checkpoints are saved strictly as pure tensor `state_dict` archives loadable with `torch.load(..., weights_only=True)` (zero untrusted pickle execution) and verified via [`SHA256SUMS_v0.1.1.txt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/SHA256SUMS_v0.1.1.txt).

| Model | Res | Params | Base PT1 / TRT1 (ms) | Official Mask / Box AP | `1.00x` IR-ISWSP Mask AP ($\Delta$) | `S2` Mask / Box AP | `IR-ISWSP+` Mask / Box AP | `1.00x` Weights (`v0.1.1`) | `S1` Synergy Weights (`v0.1.1`) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **YOLO26-N-Seg** | 640 | 3.13M | 7.41 / 0.60 | 33.875 / 39.798 | **34.114** (+0.239) | **34.121** / 39.797 | **35.93 / 41.73** | [`yolo26n-seg-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26n-seg-iswsp.pt) | [`yolo26n-seg-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26n-seg-syn-s1-iswsp.pt) |
| **YOLO26-S-Seg** | 640 | 11.51M | 7.53 / 0.77 | 39.879 / 47.426 | **40.189** (+0.310) | **40.205** / 47.421 | **41.77 / 49.16** | [`yolo26s-seg-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26s-seg-iswsp.pt) | *uses `1.00x`* |
| **YOLO26-M-Seg** | 640 | 27.11M | 8.33 / 1.37 | 43.904 / 52.393 | **44.311** (+0.407) | **44.336** / 52.381 | **45.64 / 53.79** | [`yolo26m-seg-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26m-seg-iswsp.pt) | [`yolo26m-seg-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26m-seg-syn-s1-iswsp.pt) |
| **YOLO26-L-Seg** | 640 | 31.52M | 10.61 / 1.78 | 45.310 / 54.465 | **45.751** (+0.441) | **45.787 / 54.467** | **46.86 / 55.74** | [`yolo26l-seg-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26l-seg-iswsp.pt) | *uses `1.00x`* |
| **YOLO26-X-Seg** | 640 | 70.69M | 11.14 / 2.46 | 46.830 / 56.434 | **47.358** (+0.528) | **47.407 / 56.454** | **48.26 / 57.41** | [`yolo26x-seg-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26x-seg-iswsp.pt) | [`yolo26x-seg-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/yolo26x-seg-syn-s1-iswsp.pt) |
| **ECSeg-S** | 640 | 10.41M | 13.95 / 1.63 | 42.950 / 50.465 | **43.216** (+0.266) | **43.218 / 50.529** | **44.73 / 52.03** | [`ecseg-s-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-s-iswsp.pt) | *uses `1.00x`* |
| **ECSeg-M** | 640 | 20.36M | 13.71 / 1.92 | 45.168 / 52.774 | 45.156 (-0.012) | 45.157 / **52.839** | **46.73 / 54.35** | [`ecseg-m-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-m-iswsp.pt) | [`ecseg-m-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-m-syn-s1-iswsp.pt) |
| **ECSeg-L** | 640 | 33.90M | 14.39 / 2.38 | 47.105 / 55.260 | **47.318** (+0.213) | **47.318 / 55.335** | **48.72 / 56.62** | [`ecseg-l-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-l-iswsp.pt) | [`ecseg-l-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-l-syn-s1-iswsp.pt) |
| **ECSeg-X** | 640 | 50.88M | 14.59 / 2.75 | 48.409 / 56.498 | **48.431** (+0.022) | **48.435 / 56.548** | **49.65 / 57.70** | [`ecseg-x-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-x-iswsp.pt) | [`ecseg-x-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-x-syn-s1-iswsp.pt) |
| **ECSeg-S (O365)** | 640 | 10.41M | 13.73 / 1.62 | 43.866 / 51.582 | **43.991** (+0.125) | **43.986 / 51.640** | **45.05 / 52.53** | [`ecseg-o365coco-s-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-s-iswsp.pt) | [`ecseg-o365coco-s-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-s-syn-s1-iswsp.pt) |
| **ECSeg-M (O365)** | 640 | 20.36M | 13.77 / 1.85 | 46.878 / 55.003 | **46.932** (+0.054) | **46.935 / 55.046** | **47.82 / 55.78** | [`ecseg-o365coco-m-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-m-iswsp.pt) | [`ecseg-o365coco-m-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-m-syn-s1-iswsp.pt) |
| **ECSeg-L (O365)** | 640 | 33.90M | 14.52 / 2.20 | 48.836 / 57.309 | **48.900** (+0.064) | **48.906 / 57.350** | **49.59 / 57.86** | [`ecseg-o365coco-l-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-l-iswsp.pt) | [`ecseg-o365coco-l-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-l-syn-s1-iswsp.pt) |
| **ECSeg-X (O365)** | 640 | 50.88M | 14.50 / 2.69 | 49.759 / 58.140 | **49.760** (+0.001) | **49.761 / 58.190** | **50.42 / 58.70** | [`ecseg-o365coco-x-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-x-iswsp.pt) | [`ecseg-o365coco-x-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/ecseg-o365coco-x-syn-s1-iswsp.pt) |
| **RF-DETR-Seg-N** | 312 | 33.58M | 9.02 / 0.96 | 40.409 / 49.315 | **40.563** (+0.154) | **40.595 / 49.404** | **41.86 / 50.66** | [`rfdetr-seg-n-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-n-iswsp.pt) | [`rfdetr-seg-n-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-n-syn-s1-iswsp.pt) |
| **RF-DETR-Seg-S** | 384 | 33.71M | 9.29 / 1.10 | 43.040 / 51.589 | **43.138** (+0.098) | **43.166 / 51.701** | **44.18 / 52.91** | [`rfdetr-seg-s-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-s-iswsp.pt) | [`rfdetr-seg-s-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-s-syn-s1-iswsp.pt) |
| **RF-DETR-Seg-M** | 432 | 35.69M | 10.03 / 1.24 | 44.888 / 53.711 | **44.983** (+0.095) | **45.003 / 53.773** | **46.12 / 55.08** | [`rfdetr-seg-m-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-m-iswsp.pt) | [`rfdetr-seg-m-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-m-syn-s1-iswsp.pt) |
| **RF-DETR-Seg-L** | 504 | 36.21M | 10.03 / 1.40 | 46.475 / 55.180 | **46.480** (+0.005) | **46.506 / 55.297** | **47.57 / 56.42** | [`rfdetr-seg-l-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-l-iswsp.pt) | [`rfdetr-seg-l-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-l-syn-s1-iswsp.pt) |
| **RF-DETR-Seg-XL** | 624 | 38.11M | 11.04 / 1.98 | 48.419 / 56.634 | **48.446** (+0.027) | **48.463 / 56.753** | **49.38 / 57.69** | [`rfdetr-seg-xl-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-xl-iswsp.pt) | [`rfdetr-seg-xl-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-xl-syn-s1-iswsp.pt) |
| **RF-DETR-Seg-2XL** | 768 | 38.65M | 12.18 / 2.94 | 49.750 / 57.709 | **49.754** (+0.004) | **49.764 / 57.827** | **50.61 / 58.55** | [`rfdetr-seg-2xl-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-2xl-iswsp.pt) | [`rfdetr-seg-2xl-syn-s1-iswsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.1/rfdetr-seg-2xl-syn-s1-iswsp.pt) |
| **19-Model Mean** | — | **31.11M** | **11.57 / 1.77** | **45.039 / 53.247** | **45.200 (+0.161)** | **45.214 / 53.303** | **46.36 / 54.46** | — | — |

---

## Quickstart Commands

```shell
# 1) Run unit tests for BOTH IR-ODWSP and IR-ISWSP
python tests/test_odwsp.py -v
python tests/test_iswsp.py -v

# 2) Evaluate a 1.00x IR-ISWSP checkpoint on MS COCO val2017 (Mask AP + Box AP)
python val_iswsp.py --model yolo26x_seg --weights ./yolo26x-seg-iswsp.pt --coco-root /coco --device 0
python val_iswsp.py --model rfdetr_seg_2xl --weights ./rfdetr-seg-2xl-iswsp.pt --synergy-s2 --coco-root /coco --device 0
python val_iswsp.py --model ecseg_o365_x --weights ./ecseg-o365coco-x-iswsp.pt --edgecrafter-root ./EdgeCrafter --coco-root /coco --device 0

# 3) Visual instance segmentation inference
python segment.py --model yolo26x_seg --weights ./yolo26x-seg-iswsp.pt --source ./images --conf 0.25 --device 0 --output ./runs/segment/1x

# 4) Inspect the 19-model bidirectional continuum & audit checkpoints (weights_only=True)
python deploy_iswsp.py --model rfdetr_seg_2xl --list-budgets
python deploy_iswsp.py --inspect-ckpt ./yolo26x-seg-iswsp.pt
python deploy_iswsp.py --model yolo26x_seg --weights ./yolo26x-seg-iswsp.pt --fp16 --cudagraph --benchmark --device 0

# 5) Zero-gradient ISWSP calibration, Theorem 1 verification, Stem Whitening & Zero-Image Repair
python calibrate_iswsp.py --mode bilinear
python calibrate_iswsp.py --mode full_wq
python calibrate_iswsp.py --mode stem_whiten
python calibrate_iswsp.py --mode repair --model yolo26l_seg --pretrained ./yolo26l-seg-iswsp.pt --out ./runs/calibrate/repaired.pt
```

---

## Qualitative Visual Comparison

<div align="center">
    <img src="./figure/iswsp_qualitative.png" width="95%"/>
</div>
