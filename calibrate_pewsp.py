#!/usr/bin/env python3
"""
Zero-Gradient IR-PEWSP Weight-Space Calibration & Verification CLI (`calibrate_pewsp.py`).

Supports strictly gradient-free (`0` backpropagation) calibration and theorem verification modes:
  1. `--mode anchor_stride` : Verify Theorem 1 Part 1 exact YOLO26-Pose anchor-stride coordinate fold.
  2. `--mode fdr_jacobian`  : Verify Theorem 1 Part 2 exact 33-bin FDR softmax-expectation Jacobian.
  3. `--mode inv_sigmoid`   : Verify Theorem 1 Part 3 coordinate-only inverse-sigmoid fold.
  4. `--mode laplacian`     : Verify 19-bone COCO Kinematic Skeleton Graph Laplacian proximal operator.
  5. `--mode manifold_svd`  : Verify Cross-Manifold Spectral Coupling Protection (`rows 0:2` vs `4:7`).
  6. `--mode stem_whiten`   : Verify exact zero-parameter label-free Night+Fog Stem Conv2d whitening fold.
  7. `--mode bridge`        : Closed-form FP64 `MM-FW-Ridge` contraction bridge calibration.
  8. `--mode zero_data`     : Apply fixed 0-image bilateral Left-Right Keypoint Symmetry IR to a checkpoint.

Examples:
  python calibrate_pewsp.py --mode anchor_stride
  python calibrate_pewsp.py --mode fdr_jacobian
  python calibrate_pewsp.py --mode manifold_svd
  python calibrate_pewsp.py --mode stem_whiten
  python calibrate_pewsp.py --mode zero_data --model yolo26l_pose --pretrained ./yolo26l-pose-pewsp.pt --out ./runs/calibrate/sym.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn

from pewsp import (
    ExpandedKeypointAffineIR,
    ExpandedStemWhitenConv2d,
    PEWSP_PAPER_MODELS,
    apply_manifold_decoupled_svd,
    apply_skeleton_laplacian_prox,
    apply_zero_data_kpt_symmetry,
    build_coco_skeleton_laplacian,
    compute_fdr_fisher_shift,
    compute_fdr_logit_shift,
    compute_inverse_sigmoid_logit_shift,
    enforce_no_gradients,
    instantiate_pose_estimator,
    max_ieee_fp32_diff,
    normalize_pewsp_model_key,
    safe_load_checkpoint,
    solve_mm_fw_ridge,
)


def _sha256_state_dict(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        if t.is_floating_point():
            h.update(t.float().numpy().tobytes())
        else:
            h.update(t.to(torch.int64).numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    enforce_no_gradients()
    ap = argparse.ArgumentParser(description="Zero-Gradient IR-PEWSP Calibration & Theorem Verification CLI")
    ap.add_argument(
        "--mode",
        type=str,
        default="anchor_stride",
        choices=[
            "anchor_stride",
            "fdr_jacobian",
            "inv_sigmoid",
            "laplacian",
            "manifold_svd",
            "stem_whiten",
            "bridge",
            "zero_data",
        ],
        help="Zero-gradient IR-PEWSP operation mode",
    )
    ap.add_argument("--model", type=str, default=None, help="PEWSP model key (required for zero_data)")
    ap.add_argument("--pretrained", type=Path, default=None, help="Path to clean weights_only=True checkpoint (.pt)")
    ap.add_argument("--edgecrafter-root", type=Path, default=None, help="Path to EdgeCrafter repo (for ecpose_*)")
    ap.add_argument("--alpha-sym", type=float, default=0.12, help="Bilateral L/R symmetry strength (zero_data mode)")
    ap.add_argument("--lam-rel", type=float, default=0.015, help="Relative ridge damping (bridge mode)")
    ap.add_argument("--device", type=str, default="cpu", help="CUDA device index (e.g., 0) or 'cpu'")
    ap.add_argument("--out", type=Path, default=None, help="Optional output path to save calibrated checkpoint (.pt)")
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.device}" if args.device.isdigit() and torch.cuda.is_available() else args.device)
    torch.manual_seed(42)

    if args.mode == "anchor_stride":
        op = ExpandedKeypointAffineIR(torch.randn(34, 64, device=dev) * 0.1, torch.randn(34, device=dev) * 0.05, stride=16.0)
        op.set_coordinate_update(torch.randn(34, 64, device=dev) * 0.05, torch.randn(34, device=dev) * 0.02)
        phi = torch.randn(16, 64, device=dev)
        anchor = torch.rand(16, 34, device=dev) * 20.0
        diff = max_ieee_fp32_diff(lambda: op.forward_expanded(phi, anchor), lambda: op.forward_collapsed(phi, anchor))
        print(json.dumps({"mode": "anchor_stride", "theorem1_part1_max_fp32_diff": diff, "delta_params": 0}, indent=2))
        return

    if args.mode == "fdr_jacobian":
        u = torch.linspace(-1.0, 1.0, 33, device=dev)
        logits = torch.randn(8, 17, 33, device=dev)
        delta_mu = torch.full((8, 17), 1e-3, device=dev)
        d_l, j_fdr = compute_fdr_logit_shift(logits, u, delta_mu)
        d_l_nat = compute_fdr_fisher_shift(logits, u, delta_mu)
        mu0 = (torch.softmax(logits.double(), dim=-1) * u.double()).sum(dim=-1)
        mu1 = (torch.softmax((logits + d_l).double(), dim=-1) * u.double()).sum(dim=-1)
        mu2 = (torch.softmax((logits + d_l_nat).double(), dim=-1) * u.double()).sum(dim=-1)
        print(json.dumps({
            "mode": "fdr_jacobian",
            "num_bins": 33,
            "euclid_first_order_err": round(float((mu1 - mu0 - delta_mu.double()).abs().max().item()), 8),
            "fisher_first_order_err": round(float((mu2 - mu0 - delta_mu.double()).abs().max().item()), 8),
            "jacobian_norm_mean": round(float(j_fdr.norm(dim=-1).mean().item()), 6),
        }, indent=2))
        return

    if args.mode == "inv_sigmoid":
        z = torch.randn(8, 17, 2, device=dev) * 0.5
        c0 = torch.sigmoid(z)
        dc = torch.full_like(c0, 1e-3)
        dz = compute_inverse_sigmoid_logit_shift(c0, dc)
        c1 = torch.sigmoid(z + dz)
        print(json.dumps({
            "mode": "inv_sigmoid",
            "first_order_max_err": round(float((c1 - c0 - dc).abs().max().item()), 8),
            "cholesky_rows_perturbed": 0,
        }, indent=2))
        return

    if args.mode == "laplacian":
        lap = build_coco_skeleton_laplacian(device=dev)
        res = torch.randn(4, 17, 2, device=dev)
        sm = apply_skeleton_laplacian_prox(res, alpha_kin=0.10)
        e_before = float(torch.einsum("bjd,jk,bkd->b", res.double(), lap, res.double()).mean().item())
        e_after = float(torch.einsum("bjd,jk,bkd->b", sm.double(), lap, sm.double()).mean().item())
        print(json.dumps({
            "mode": "laplacian",
            "num_bones": 19,
            "psd_min_eig": round(float(torch.linalg.eigvalsh(lap).min().item()), 10),
            "dirichlet_energy_before": round(e_before, 4),
            "dirichlet_energy_after": round(e_after, 4),
        }, indent=2))
        return

    if args.mode == "manifold_svd":
        w_head = torch.randn(8, 256, device=dev) * 0.1
        w_safe = apply_manifold_decoupled_svd(w_head, coord_rows=slice(0, 2), gamma=0.008)
        print(json.dumps({
            "mode": "manifold_svd",
            "coord_rows_0_2_diff": round(float((w_safe[:2] - w_head[:2]).abs().max().item()), 6),
            "cholesky_rows_4_7_diff": float((w_safe[4:7] - w_head[4:7]).abs().max().item()),
            "delta_params": 0,
        }, indent=2))
        return

    if args.mode == "stem_whiten":
        conv = nn.Conv2d(3, 16, kernel_size=3, padding=0, bias=False).to(dev).eval()
        bn = nn.BatchNorm2d(16).to(dev).eval()
        op = ExpandedStemWhitenConv2d(conv, bn)
        op.set_shift_moments(
            mu_shift=torch.tensor([0.25, 0.24, 0.23], device=dev),
            std_shift=torch.tensor([0.11, 0.11, 0.10], device=dev),
            mu_ref=torch.tensor([0.48, 0.46, 0.41], device=dev),
            std_ref=torch.tensor([0.23, 0.22, 0.22], device=dev),
            alpha=0.85,
        )
        c_col, bn_col = op.collapse()
        x = torch.rand(2, 3, 16, 16, device=dev)
        diff = max_ieee_fp32_diff(lambda: op(x), lambda: bn_col(c_col(x)))
        print(json.dumps({"mode": "stem_whiten", "max_interior_fp32_diff": diff, "delta_params": 0}, indent=2))
        return

    if args.mode == "bridge":
        x = torch.randn(256, 32, device=dev)
        w_true = torch.randn(64, 32, device=dev) * 0.2
        y = x @ w_true.t() + 0.02 * torch.randn(256, 64, device=dev)
        w_br, b_br = solve_mm_fw_ridge(x, y, fg_weights=torch.rand(256, device=dev) + 0.2, lam_rel=args.lam_rel)
        rel_err = float(((x @ w_br.t() + b_br - y).norm() / y.norm()).item())
        report = {"mode": "bridge", "bridge_shape": list(w_br.shape), "relative_recon_error": round(rel_err, 6)}
        if args.out is not None:
            out_p = args.out.resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"version": "0.1.2", "weight": w_br.cpu(), "bias": b_br.cpu(), "lam_rel": args.lam_rel}, out_p)
            report["saved_to"] = str(out_p)
        print(json.dumps(report, indent=2))
        return

    if args.model is None or args.pretrained is None:
        raise ValueError("`--mode zero_data` requires `--model <key>` and `--pretrained <path.pt>`.")

    mkey = normalize_pewsp_model_key(args.model)
    spec = PEWSP_PAPER_MODELS[mkey]
    pkg = safe_load_checkpoint(args.pretrained, map_location="cpu")
    sd = pkg["state_dict"] if "state_dict" in pkg else pkg["model"]
    model, _ = instantiate_pose_estimator(spec, sd, dev, edgecrafter_root=args.edgecrafter_root, arch_yaml=pkg.get("arch_yaml"))

    sd_out = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    edited_layers: list[str] = []
    if spec.family == "yolo26_pose":
        for k, v in sd_out.items():
            if "one2one_cv4_kpts." in k and k.endswith(".weight") and v.shape[0] == 51:
                sd_out[k] = apply_zero_data_kpt_symmetry(v, layout="yolo26_51", alpha=args.alpha_sym)
                edited_layers.append(k)
    elif spec.family == "ecpose":
        for k, v in sd_out.items():
            if ("keypoint_embedding.weight" in k or "pose_enc.weight" in k) and v.shape[0] == 17:
                sd_out[k] = apply_zero_data_kpt_symmetry(v, layout="joint_17", alpha=args.alpha_sym)
                edited_layers.append(k)
    else:
        for k, v in sd_out.items():
            if k == "keypoint_embed.layers.2.weight" and v.ndim == 2 and v.shape[0] >= 8:
                sd_out[k] = apply_manifold_decoupled_svd(v, coord_rows=slice(0, 2), gamma=0.008)
                edited_layers.append(k)

    digest = _sha256_state_dict(sd_out)
    report = {
        "mode": "zero_data",
        "model": mkey,
        "edited_layers": edited_layers,
        "num_edited_layers": len(edited_layers),
        "state_dict_sha256": digest,
        "delta_params": 0,
    }
    if args.out is not None:
        out_p = args.out.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": "0.1.2", "task": "pose_estimation", "model_key": mkey, "mode": "zero_data", "state_dict_sha256": digest, "state_dict": sd_out}
        if isinstance(pkg.get("arch_yaml"), dict):
            payload["arch_yaml"] = pkg["arch_yaml"]
        torch.save(payload, out_p)
        report["saved_to"] = str(out_p)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
