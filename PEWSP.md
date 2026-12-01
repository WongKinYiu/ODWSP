# IR-PEWSP — Pose Estimation Weight-Space Programming (`v0.1.2`)

Official implementation of **Reparameterizing Your Pose Estimator for Weight Space Programming (`IR-PEWSP`)**, integrated into the [`WongKinYiu/ODWSP`](https://github.com/WongKinYiu/ODWSP) repository starting in release **`v0.1.2`**.

<div align="center">
    <img src="./figure/pewsp_teaser.png" width="95%"/>
</div>

---

## Highlights

- **14 Official Pretrained Multi-Person Pose Estimators across 3 Heterogeneous NMS-Free Families** (`0` backpropagation, `0` external NMS / OKS-NMS, strictly disjoint `Holdout-3k` selection, each family evaluated under its exact official protocol for **both** Keypoint OKS AP and Person Box AP):
  - **YOLO26-Pose** (`N / S / M / L / X`, `640`, native `end2end=True` CNN + `Pose26` + dormant RLE `one2one_cv4_sigma`, official Ultralytics `coco-pose.yaml` split & matched full 5,000-image control)
  - **EdgeCrafter-Pose / ECPose** (`Pure-COCO S / M / L / X` + `O365->COCO S / M / L / X`, `640`, box-free 33-bin FDR DETR, official `PIL BILINEAR` + ImageNet norm, anatomically padded `(10%, 12%, 10%, 8%)` skeleton boxes)
  - **RF-DETR-Keypoint** (`XLarge`, `576`, DINOv2 windowed ViT + GroupPose + $2{\times}2$ log-Cholesky head, official `PIL BILINEAR` + ImageNet norm)
- **Theorem 1 — Exact-Collapse Tri-Family Pose Coordinate IR (`ΔParams=0%`, `ΔFLOPs=0%`)**:
  - **Part 1 (`YOLO26-Pose`)**: Exact anchor-stride affine coordinate lift & collapse into native `one2one_cv4_kpts` and LTRB person-box heads (`ExpandedKeypointAffineIR`).
  - **Part 2 (`ECPose`)**: Exact 33-bin FDR softmax-expectation Jacobian $\mathbf{j}_{\text{FDR}} = \bm{p} \odot (\mathbf{u} - \mu\mathbf{1})$ (`compute_fdr_logit_shift` & `compute_fdr_fisher_shift`).
  - **Part 3 (`RF-DETR-Keypoint`)**: Coordinate-only inverse-sigmoid logit update (`rows 0:2`, `compute_inverse_sigmoid_logit_shift`) that preserves log-Cholesky rows `4:7` untouched, guided by the **Cross-Manifold Spectral Coupling Law** (`+8.69` AP rescue over coupled 8-row SVD).
- **Kinematic Skeleton Graph Laplacian + Multi-Task Joint Folding (`1.00x`, `ΔParams=0%`)**:
  - Lifts **both** Keypoint OKS AP (**70.47**, `+0.131`) and Person Box AP (**38.56**, `+0.088`) across all 14 models with `0%` extra parameters or latency (`5/5` dual wins on `YOLO26-Pose`: `+0.330` OKS / `+0.217` Box).
- **Dormant RLE Awakening & Dual-Win Single-Pass Box $\leftrightarrow$ Pose Synergy (`IR-PEWSP-Syn`, `+1.8%` TRT1)**:
  - Awakens `YOLO26-Pose`'s unused `one2one_cv4_sigma` uncertainty branch with visibility-masked containment and completeness-gated agreement: **70.74** OKS AP (`+0.395`) / **38.57** Box AP (`+0.091`) across all 14 models (**5/5** `YOLO26-Pose` dual wins: `+1.066` OKS / `+0.213` Box decoupled; `+0.813` / `+0.160` single shared score).
- **Zero-NMS Dual-Geometry $2{\times}2$ Cholesky InfoFilter & Monolithic Static Graphs (`IR-PEWSP-Static`)**:
  - Strict 1-to-1 mutual-best matching ($\text{OKS}^{0.70}\cdot\text{IoU}_{\text{box}}^{0.30}$) + exact horizontal-flip covariance conjugation ($\mathbf{J}_{\text{flip}}\bm{\Sigma}\mathbf{J}_{\text{flip}}^\top$, $c_5 \mapsto -c_5$) sweeps **14/14** models on **both** Keypoint OKS AP (**71.13**, `+0.792`) and Person Box AP (**38.82**, `+0.350`), beating full-capacity External Greedy OKS-NMS by `+1.35` OKS / `+0.72` Box.
  - Monolithic packed `[2B]` TensorRT 11.4 `ICudaEngine` (`IR-PEWSP-Static`) achieves **71.00 / 38.77** at `+50%` (`2.09 ms`) and **71.14 / 38.82** at `+100%` (`2.38 ms`, `+42.7%` TRT1), while unconstrained `IR-PEWSP+` reaches **71.74** OKS AP (`+1.402`).
- **Bridged Contraction & Label-Free Adverse-Weather Stem Whitening**:
  - Multi-Task Contraction (`-10%` TRT1, `1.45 ms`) retains **67.89** OKS / **36.38** Box (beating Single-Task Contraction on **9/9 tiers, 27/27 cells**), and rescues `RF-DETR-KP-XL` by **`+54.22` AP** at TRT1 `-40%` (`58.96` vs `4.74`; `+64.26` at `B=8`).
  - Zero-parameter Night+Fog `ExpandedStemWhitenConv2d` (`ΔParams=0%`) wins `3/3` pose families (`+0.44` mean OKS AP) and outperforms `AdaBN` by `+3.45` OKS AP under non-linear depth-fog shift.

---

## Architecture Overview

<div align="center">
    <img src="./figure/pewsp_architecture.png" width="95%"/>
</div>

---

## 14-Model `1.00x` Checkpoints (`v0.1.2` Release Assets)

All checkpoints are saved strictly as pure tensor `state_dict` archives loadable with `torch.load(..., weights_only=True)` (zero untrusted pickle execution) and verified via [`SHA256SUMS_v0.1.2.txt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/SHA256SUMS_v0.1.2.txt). Single-pass `IR-PEWSP-Syn` (`--rle-syn`) and `Dual-Geom InfoFilter` (`--dual-geom`) run directly on top of these exact `1.00x` Multi-Task Joint-Fold checkpoints with zero additional weight files.

| Model | Res | Params | Base PT1 / TRT1 (ms) | Official OKS / Box AP | `1.00x` Joint-Fold OKS ($\Delta$) / Box ($\Delta$) | `RLE-Syn` OKS / Box | `Dual-Geom` OKS / Box | `IR-PEWSP+` OKS / Box | `1.00x` Weights (`v0.1.2`) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **YOLO26-N-Pose** | 640 | 3.68M | 7.51 / 0.57 | 57.17 / 51.46 | **57.44** (+0.28) / 51.64 (+0.18) | **57.97** / 51.65 | **58.88 / 52.23** | **60.06 / 51.61** | [`yolo26n-pose-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/yolo26n-pose-pewsp.pt) |
| **YOLO26-S-Pose** | 640 | 11.81M | 7.59 / 0.68 | 63.05 / 55.54 | **63.37** (+0.31) / 55.71 (+0.17) | **63.87** / 55.68 | **64.39 / 56.14** | **65.29 / 55.55** | [`yolo26s-pose-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/yolo26s-pose-pewsp.pt) |
| **YOLO26-M-Pose** | 640 | 24.22M | 8.05 / 1.11 | 68.75 / 57.66 | **69.11** (+0.36) / 58.01 (+0.36) | **69.91** / 58.01 | **70.11 / 58.33** | **70.29 / 57.63** | [`yolo26m-pose-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/yolo26m-pose-pewsp.pt) |
| **YOLO26-L-Pose** | 640 | 28.63M | 11.75 / 1.45 | 70.35 / 58.42 | **70.73** (+0.38) / 58.53 (+0.11) | **71.51** / 58.53 | **71.52 / 58.79** | **72.01 / 58.31** | [`yolo26l-pose-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/yolo26l-pose-pewsp.pt) |
| **YOLO26-X-Pose** | 640 | 62.73M | 11.78 / 2.22 | 71.63 / 59.14 | **71.94** (+0.31) / 59.41 (+0.27) | **73.01** / 59.41 | **72.61 / 59.66** | **73.17 / 59.06** | [`yolo26x-pose-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/yolo26x-pose-pewsp.pt) |
| **ECPose-S** | 640 | 9.99M | 14.03 / 1.38 | 68.90 / 25.02 | **68.90** (+0.00) / 25.07 (+0.05) | **68.90** / 25.07 | **69.56 / 25.24** | **70.39 / 25.41** | [`ecpose-s-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-s-pewsp.pt) |
| **ECPose-M** | 640 | 19.98M | 15.95 / 1.77 | 72.45 / 25.29 | **72.44** (-0.00) / 25.27 (-0.01) | **72.46** / 25.29 | **72.89 / 25.49** | **73.65 / 25.56** | [`ecpose-m-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-m-pewsp.pt) |
| **ECPose-L** | 640 | 34.57M | 16.60 / 2.06 | 72.56 / 25.67 | **72.50** (-0.07) / 25.79 (+0.13) | **72.50** / 25.79 | **73.06 / 25.96** | **74.00 / 26.02** | [`ecpose-l-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-l-pewsp.pt) |
| **ECPose-X** | 640 | 51.54M | 16.52 / 2.53 | 74.82 / 25.91 | **74.82** (+0.00) / 25.91 (+0.00) | **74.82** / 25.92 | **75.11 / 26.11** | **75.96 / 26.17** | [`ecpose-x-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-x-pewsp.pt) |
| **ECPose-S (O365)** | 640 | 9.99M | 14.30 / 1.37 | 69.71 / 25.42 | **69.71** (+0.00) / 25.42 (+0.00) | **69.71** / 25.44 | **70.41 / 25.60** | **70.81 / 25.53** | [`ecpose-o365coco-s-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-o365coco-s-pewsp.pt) |
| **ECPose-M (O365)** | 640 | 19.98M | 15.87 / 1.68 | 73.12 / 25.59 | **73.13** (+0.01) / 25.59 (+0.00) | **73.15** / 25.60 | **73.56 / 25.82** | **74.10 / 25.85** | [`ecpose-o365coco-m-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-o365coco-m-pewsp.pt) |
| **ECPose-L (O365)** | 640 | 34.57M | 16.62 / 2.04 | 74.46 / 25.99 | **74.46** (+0.00) / 25.99 (+0.00) | **74.46** / 25.99 | **74.88 / 26.17** | **74.92 / 26.11** | [`ecpose-o365coco-l-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-o365coco-l-pewsp.pt) |
| **ECPose-X (O365)** | 640 | 51.54M | 16.75 / 2.42 | 75.95 / 25.91 | **75.97** (+0.02) / 25.90 (-0.01) | **75.97** / 25.90 | **76.28 / 26.06** | **76.27 / 26.12** | [`ecpose-o365coco-x-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/ecpose-o365coco-x-pewsp.pt) |
| **RF-DETR-KP-XL** | 576 | 40.72M | 14.69 / 1.82 | 71.89 / 51.64 | **72.10** (+0.20) / 51.63 (-0.01) | **72.10** / 51.63 | **72.64 / 51.95** | **73.52 / 52.26** | [`rfdetr-kp-xl-pewsp.pt`](https://github.com/WongKinYiu/ODWSP/releases/download/v0.1.2/rfdetr-kp-xl-pewsp.pt) |
| **14-Model Mean** | — | **28.85M** | **13.43 / 1.65** | **70.34 / 38.47** | **70.47 (+0.13) / 38.56 (+0.09)** | **70.74 / 38.57** | **71.13 / 38.82** | **71.74 / 38.66** | — |

---

## Quickstart Commands

```shell
# 1) Run unit tests for IR-ODWSP, IR-ISWSP, and IR-PEWSP
python tests/test_odwsp.py -v
python tests/test_iswsp.py -v
python tests/test_pewsp.py -v

# 2) Evaluate a 1.00x IR-PEWSP checkpoint on MS COCO val2017 (Keypoint OKS AP + Person Box AP)
python val_pewsp.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --coco-root /coco --device 0
python val_pewsp.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --rle-syn --coco-root /coco --device 0
python val_pewsp.py --model rfdetr_kp_xl --weights ./rfdetr-kp-xl-pewsp.pt --dual-geom --coco-root /coco --device 0
python val_pewsp.py --model ecpose_o365_x --weights ./ecpose-o365coco-x-pewsp.pt --edgecrafter-root ./EdgeCrafter --coco-root /coco --device 0

# 3) Visual multi-person pose estimation inference (17-joint skeletons + person boxes)
python pose.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --rle-syn --source ./images --conf 0.25 --device 0 --output ./runs/pose/1x

# 4) Inspect the 14-model bidirectional continuum & audit checkpoints (weights_only=True)
python deploy_pewsp.py --model rfdetr_kp_xl --list-budgets
python deploy_pewsp.py --inspect-ckpt ./yolo26x-pose-pewsp.pt
python deploy_pewsp.py --model yolo26x_pose --weights ./yolo26x-pose-pewsp.pt --fp16 --cudagraph --benchmark --device 0

# 5) Zero-gradient PEWSP Theorem 1 verification, Kinematic Laplacian, Manifold SVD & Stem Whitening
python calibrate_pewsp.py --mode anchor_stride
python calibrate_pewsp.py --mode fdr_jacobian
python calibrate_pewsp.py --mode inv_sigmoid
python calibrate_pewsp.py --mode laplacian
python calibrate_pewsp.py --mode manifold_svd
python calibrate_pewsp.py --mode stem_whiten
```

---

## Qualitative Visual Comparison

<div align="center">
    <img src="./figure/pewsp_qualitative.png" width="95%"/>
</div>
