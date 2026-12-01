#!/usr/bin/env python3
"""
Unit tests verifying IR-PEWSP mathematical invariants, zero-gradient guards,
Theorem 1 tri-family pose coordinate IR (anchor-stride, 33-bin FDR Jacobian, inverse-sigmoid),
19-bone Kinematic Skeleton Graph Laplacian, Cross-Manifold Spectral Coupling Protection,
Zero-Data Bilateral Keypoint Symmetry, Label-Free Stem Conv2d Whitening,
strict `weights_only=True` security, Dormant RLE Synergy, 2x2 Cholesky InfoFilter
(with exact HFlip covariance conjugation), and 14-model continuum resolution.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from pewsp import (
    COCO_FLIP_IDX,
    COCO_SKELETON_EDGES,
    ExpandedDCTConv2d,
    ExpandedKeypointAffineIR,
    ExpandedStemWhitenConv2d,
    PEWSP_PAPER_MODELS,
    apply_dormant_rle_synergy,
    apply_manifold_decoupled_svd,
    apply_skeleton_laplacian_prox,
    apply_zero_data_kpt_symmetry,
    build_coco_skeleton_laplacian,
    compute_fdr_fisher_shift,
    compute_fdr_logit_shift,
    compute_inverse_sigmoid_logit_shift,
    conjugate_hflip_covariance,
    enforce_no_gradients,
    fuse_dual_geom_cholesky_infofilter,
    max_ieee_fp32_diff,
    parse_pewsp_budget_spec,
    resolve_pewsp_budget_config,
    safe_load_checkpoint,
    skeleton_envelope_boxes,
    solve_mm_fw_ridge,
    solve_stiefel_procrustes,
)


class _DummyUnsafePayload:
    pass


class TestPEWSP(unittest.TestCase):
    def setUp(self) -> None:
        enforce_no_gradients()
        torch.manual_seed(42)

    def test_zero_gradient_guard(self) -> None:
        self.assertFalse(torch.is_grad_enabled())
        t = torch.randn(4)
        with self.assertRaises(RuntimeError):
            t.backward()

    def test_theorem1_tri_family_pose_coordinate_ir(self) -> None:
        # Part 1: YOLO26-Pose exact anchor-stride coordinate affine lift & collapse
        op = ExpandedKeypointAffineIR(torch.randn(34, 64) * 0.1, torch.randn(34) * 0.05, stride=16.0)
        op.set_coordinate_update(torch.randn(34, 64) * 0.05, torch.randn(34) * 0.02)
        phi = torch.randn(12, 64)
        anchor = torch.rand(12, 34) * 16.0
        diff = max_ieee_fp32_diff(lambda: op.forward_expanded(phi, anchor), lambda: op.forward_collapsed(phi, anchor))
        # At pixel scale ~256px, 1 IEEE-754 FP32 ULP is 2^-15 ~= 3.05e-5
        self.assertLess(diff, 1e-4)

        # Part 2: ECPose 33-bin FDR softmax-expectation Jacobian (Euclidean & Fisher)
        u = torch.linspace(-1.0, 1.0, 33)
        logits = torch.randn(4, 17, 33)
        d_mu = torch.full((4, 17), 1e-3)
        dl_euc, j_fdr = compute_fdr_logit_shift(logits, u, d_mu)
        dl_nat = compute_fdr_fisher_shift(logits, u, d_mu)
        mu0 = (torch.softmax(logits.double(), dim=-1) * u.double()).sum(dim=-1)
        mu_euc = (torch.softmax((logits + dl_euc).double(), dim=-1) * u.double()).sum(dim=-1)
        mu_nat = (torch.softmax((logits + dl_nat).double(), dim=-1) * u.double()).sum(dim=-1)
        self.assertLess(float((mu_euc - mu0 - d_mu.double()).abs().max().item()), 1e-4)
        self.assertLess(float((mu_nat - mu0 - d_mu.double()).abs().max().item()), 1e-4)
        self.assertEqual(tuple(j_fdr.shape), (4, 17, 33))

        # Part 3: RF-DETR-Keypoint inverse-sigmoid first-order coordinate fold
        z = torch.randn(4, 17, 2) * 0.5
        c0 = torch.sigmoid(z)
        dc = torch.full_like(c0, 1e-3)
        dz = compute_inverse_sigmoid_logit_shift(c0, dc)
        c1 = torch.sigmoid(z + dz)
        self.assertLess(float((c1 - c0 - dc).abs().max().item()), 1e-5)

    def test_skeleton_laplacian_manifold_svd_and_zero_data_symmetry(self) -> None:
        self.assertEqual(len(COCO_SKELETON_EDGES), 19)
        lap = build_coco_skeleton_laplacian()
        self.assertEqual(tuple(lap.shape), (17, 17))
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(lap).min().item()), -1e-12)
        self.assertLess(float(lap.sum(dim=1).abs().max().item()), 1e-12)

        res = torch.randn(4, 17, 2)
        sm = apply_skeleton_laplacian_prox(res, alpha_kin=0.15)
        e_before = float(torch.einsum("bjd,jk,bkd->b", res.double(), lap, res.double()).mean().item())
        e_after = float(torch.einsum("bjd,jk,bkd->b", sm.double(), lap, sm.double()).mean().item())
        self.assertLess(e_after, e_before)

        # Manifold-decoupled SVD MUST freeze log-Cholesky rows 4:7 bit-identically
        w8 = torch.randn(8, 128) * 0.1
        w8_safe = apply_manifold_decoupled_svd(w8, coord_rows=slice(0, 2), gamma=0.01)
        self.assertGreater(float((w8_safe[:2] - w8[:2]).abs().max().item()), 0.0)
        self.assertEqual(float((w8_safe[2:] - w8[2:]).abs().max().item()), 0.0)

        # Zero-data bilateral L/R symmetry reduces L/R norm gap at 0 images
        w51 = torch.randn(51, 32, 1, 1) * 0.1
        w51[3:6] *= 2.0
        w51_sym = apply_zero_data_kpt_symmetry(w51, layout="yolo26_51", alpha=1.0)
        v_sym = w51_sym.view(17, 3, -1)
        self.assertAlmostEqual(float(v_sym[1, 0].norm().item()), float(v_sym[2, 0].norm().item()), places=5)

    def test_exact_collapse_dct_stem_whiten_and_strict_weights_only_security(self) -> None:
        conv = nn.Conv2d(8, 12, kernel_size=3, padding=1).eval()
        edct = ExpandedDCTConv2d(conv)
        x_c = torch.randn(2, 8, 8, 8)
        self.assertLess(max_ieee_fp32_diff(lambda: edct(x_c), lambda: conv(x_c)), 1e-6)
        edct.set_frequency_band_scales(1.0, 1.02, 1.04)
        conv_col = edct.collapse()
        self.assertLess(max_ieee_fp32_diff(lambda: edct(x_c), lambda: conv_col(x_c)), 1e-5)

        stem = nn.Conv2d(3, 12, kernel_size=3, padding=0, bias=False).eval()
        stem_bn = nn.BatchNorm2d(12).eval()
        ew = ExpandedStemWhitenConv2d(stem, stem_bn)
        ew.set_shift_moments(
            torch.tensor([0.24, 0.23, 0.22]),
            torch.tensor([0.11, 0.10, 0.10]),
            torch.tensor([0.48, 0.45, 0.41]),
            torch.tensor([0.23, 0.22, 0.22]),
            alpha=0.85,
        )
        c_col, b_col = ew.collapse()
        x_rgb = torch.rand(2, 3, 10, 10)
        self.assertLess(max_ieee_fp32_diff(lambda: ew(x_rgb), lambda: b_col(c_col(x_rgb))), 1e-5)

        m_tgt = torch.randn(16, 32)
        q_orth, _ = torch.linalg.qr(torch.randn(32, 32))
        q_rec, _, cos_sim = solve_stiefel_procrustes(m_tgt @ q_orth.t(), m_tgt)
        self.assertEqual(tuple(q_rec.shape), (32, 32))
        self.assertGreater(cos_sim, 0.999)

        x = torch.randn(128, 24)
        w_true = torch.randn(16, 24)
        y = x @ w_true.t() + 0.02 * torch.randn(128, 16)
        w_br, b_br = solve_mm_fw_ridge(x, y, fg_weights=torch.rand(128) + 0.2)
        self.assertEqual(tuple(w_br.shape), (16, 24))
        self.assertEqual(tuple(b_br.shape), (16,))

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "clean.pt"
            torch.save({"version": "0.1.2", "state_dict": {"w": torch.randn(4, 4)}}, ckpt)
            self.assertEqual(safe_load_checkpoint(ckpt)["version"], "0.1.2")

            # Security check: untrusted custom class pickle MUST be rejected by weights_only=True
            bad = Path(td) / "unsafe.pt"
            torch.save({"payload": _DummyUnsafePayload()}, bad)
            with self.assertRaises(Exception):
                safe_load_checkpoint(bad)

    def test_rle_synergy_and_dual_geom_cholesky_infofilter(self) -> None:
        boxes = torch.tensor([[100.0, 80.0, 220.0, 320.0]])
        scores = torch.tensor([0.82])
        kpts = torch.zeros((1, 17, 3))
        kpts[0, :, 0] = torch.linspace(120.0, 200.0, 17)
        kpts[0, :, 1] = torch.linspace(100.0, 300.0, 17)
        kpts[0, :, 2] = 0.90
        rle_sig = torch.full((1, 17, 2), 0.12)

        env = skeleton_envelope_boxes(kpts, img_w=640.0, img_h=640.0)
        self.assertEqual(tuple(env.shape), (1, 4))

        b_ref, sc_k, sc_b = apply_dormant_rle_synergy(boxes, scores, kpts, rle_sigma=rle_sig, decouple_box_score=True)
        self.assertEqual(tuple(b_ref.shape), (1, 4))
        self.assertGreater(float(sc_k[0].item()), float(scores[0].item()))
        self.assertAlmostEqual(float(sc_b[0].item()), float(scores[0].item()), places=6)

        # Verify exact HFlip covariance conjugation c5 -> -c5 and LR permutation
        chol_p = torch.zeros((1, 17, 3))
        chol_p[0, :, 0] = -1.2
        chol_p[0, :, 1] = 0.35
        chol_p[0, :, 2] = -1.0
        chol_hf = conjugate_hflip_covariance(chol_p, permute_lr=True)
        self.assertAlmostEqual(float(chol_hf[0, 1, 1].item()), -0.35, places=6)

        # Create exact horizontally flipped auxiliary view -> InfoFilter must preserve exact coords
        img_w = 640.0
        fidx = torch.tensor(COCO_FLIP_IDX, dtype=torch.long)
        ab = torch.tensor([[img_w - 220.0, 80.0, img_w - 100.0, 320.0]])
        ak = kpts.clone()
        ak[:, :, 0] = img_w - ak[:, :, 0]
        ak = ak.index_select(dim=1, index=fidx)
        fb, fs, fk = fuse_dual_geom_cholesky_infofilter(
            boxes, scores, kpts, ab, scores, ak,
            img_w=img_w, aux_is_hflip=True, prim_chol=chol_p, aux_chol=chol_hf,
        )
        self.assertEqual(tuple(fk.shape), (1, 17, 3))
        self.assertLess(float((fk[:, :, :2] - kpts[:, :, :2]).abs().max().item()), 1e-4)
        self.assertLess(float((fb - boxes).abs().max().item()), 1e-4)

    def test_pewsp_14_model_continuum_resolution(self) -> None:
        self.assertEqual(len(PEWSP_PAPER_MODELS), 14)
        self.assertEqual(parse_pewsp_budget_spec("0%")[0], "zero")
        self.assertEqual(parse_pewsp_budget_spec("rle_syn")[0], "synergy")
        self.assertEqual(parse_pewsp_budget_spec("dual_geom")[0], "dual_geom")
        self.assertEqual(parse_pewsp_budget_spec("-25%")[2], "-20%")
        self.assertEqual(parse_pewsp_budget_spec("full")[0], "unconstrained")

        for mkey in PEWSP_PAPER_MODELS:
            for b in ("-60%", "-30%", "-10%", "0%", "rle_syn", "+10%", "+50%", "+100%", "dual_geom", "full"):
                cfg = resolve_pewsp_budget_config(mkey, budget=b)
                self.assertEqual(cfg["model_key"], mkey)
                self.assertIn("operating_point", cfg)


if __name__ == "__main__":
    unittest.main()
