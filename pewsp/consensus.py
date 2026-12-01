"""
Single-Pass Dormant RLE Box <-> Pose Synergy (`IR-PEWSP-Syn`) and Zero-External-NMS Strict 1-to-1
Dual-Geometry 2x2 Cholesky Information Filter Consensus (`Dual-Geom InfoFilter`) for IR-PEWSP.

Preserves exact primary query cardinality (`0` duplicate person detections, `0` external NMS,
`0` external OKS-NMS) while coupling person bounding boxes, 17-joint human skeletons, and
per-joint heteroscedastic uncertainty across all 3 pose families.
"""

from __future__ import annotations

import torch
import torchvision

from .ir_operators import COCO_FLIP_IDX, COCO_KPT_SIGMAS
from .zero_grad_guard import enforce_no_gradients

enforce_no_gradients()


@torch.no_grad()
def pairwise_box_iou_gpu(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Computes pairwise XYXY box IoU between `[N1, 4]` and `[N2, 4]` tensors."""
    if b1.numel() == 0 or b2.numel() == 0:
        return torch.zeros((b1.shape[0], b2.shape[0]), device=b1.device, dtype=torch.float32)
    return torch.nan_to_num(torchvision.ops.box_iou(b1.float(), b2.float()), nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def pairwise_oks_gpu(k1: torch.Tensor, k2: torch.Tensor) -> torch.Tensor:
    """
    Computes pairwise MS COCO Object Keypoint Similarity (OKS) between `[N1, 17, 2]` and
    `[N2, 17, 2]` skeletons using each primary pose's bounding-envelope area proxy.
    """
    n1, n2 = int(k1.shape[0]), int(k2.shape[0])
    if n1 == 0 or n2 == 0:
        return torch.zeros((n1, n2), device=k1.device, dtype=torch.float32)
    dev = k1.device
    sig = torch.tensor(COCO_KPT_SIGMAS, device=dev, dtype=torch.float32)
    vars_k = (2.0 * sig) ** 2
    w1 = k1[:, :, 0].max(dim=1).values - k1[:, :, 0].min(dim=1).values
    h1 = k1[:, :, 1].max(dim=1).values - k1[:, :, 1].min(dim=1).values
    area = (w1 * h1 * 0.53).clamp(min=100.0)
    dx = k1[:, None, :, 0] - k2[None, :, :, 0]
    dy = k1[:, None, :, 1] - k2[None, :, :, 1]
    e = (dx * dx + dy * dy) / (2.0 * area[:, None, None] * vars_k[None, None, :])
    return torch.nan_to_num(torch.exp(-e).mean(dim=-1), nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def skeleton_envelope_boxes(
    kpts_xyv: torch.Tensor,
    vis_thr: float = 0.35,
    pad_ltrb: tuple[float, float, float, float] = (0.10, 0.12, 0.10, 0.08),
    img_w: float | None = None,
    img_h: float | None = None,
) -> torch.Tensor:
    """
    Extracts anatomically padded person bounding boxes from 17-joint skeletons `[N, 17, 3]` or `[N, 17, 2]`.
    Uses default `(10% left, 12% top, 10% right, 8% bottom)` anatomical envelope padding.
    """
    enforce_no_gradients()
    if kpts_xyv.shape[0] == 0:
        return torch.zeros((0, 4), device=kpts_xyv.device, dtype=torch.float32)
    kx = kpts_xyv[:, :, 0].float()
    ky = kpts_xyv[:, :, 1].float()
    if kpts_xyv.shape[-1] >= 3:
        vis_m = kpts_xyv[:, :, 2].float() > float(vis_thr)
        has_v = vis_m.sum(dim=1) >= 3
        ex1 = torch.where(vis_m, kx, torch.full_like(kx, 1e6)).min(dim=1).values
        ey1 = torch.where(vis_m, ky, torch.full_like(ky, 1e6)).min(dim=1).values
        ex2 = torch.where(vis_m, kx, torch.full_like(kx, -1e6)).max(dim=1).values
        ey2 = torch.where(vis_m, ky, torch.full_like(ky, -1e6)).max(dim=1).values
        ex1 = torch.where(has_v, ex1, kx.min(dim=1).values)
        ey1 = torch.where(has_v, ey1, ky.min(dim=1).values)
        ex2 = torch.where(has_v, ex2, kx.max(dim=1).values)
        ey2 = torch.where(has_v, ey2, ky.max(dim=1).values)
    else:
        ex1, ey1 = kx.min(dim=1).values, ky.min(dim=1).values
        ex2, ey2 = kx.max(dim=1).values, ky.max(dim=1).values

    ew = (ex2 - ex1).clamp(min=2.0)
    eh = (ey2 - ey1).clamp(min=2.0)
    pl, pt, pr, pb = pad_ltrb
    boxes = torch.stack([ex1 - pl * ew, ey1 - pt * eh, ex2 + pr * ew, ey2 + pb * eh], dim=-1)
    if img_w is not None:
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(img_w))
    if img_h is not None:
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(img_h))
    return boxes


@torch.no_grad()
def apply_dormant_rle_synergy(
    boxes_xyxy: torch.Tensor,
    scores: torch.Tensor,
    kpts_xyv: torch.Tensor,
    rle_sigma: torch.Tensor | None = None,
    gamma_agree: float = 0.08,
    gamma_vis: float = 0.12,
    floor_mult: float = 0.78,
    box_expand: float = 0.15,
    decouple_box_score: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single-Pass Dormant RLE Box <-> Pose Synergy (`IR-PEWSP-Syn`, `1x`, `0` external OKS-NMS):
      1. Visibility-masked skeleton containment so off-frame/occluded joints never depress boxes.
      2. Completeness-gated anatomically padded `(10%, 12%, 10%, 8%)` Box <-> Skeleton agreement.
      3. Visibility-weighted dormant RLE log-precision sharpness (`-log sigma`) with soft floor.
      4. Optional high-certainty Pose -> Box boundary expansion when sharp visible joints protrude.

    Returns:
      `(refined_boxes_xyxy, kpt_scores, box_scores)`:
        - When `decouple_box_score=True` (default): `box_scores` keeps the calibrated Joint-Fold
          person-box score while `kpt_scores` receives the full RLE uncertainty boost.
        - When `decouple_box_score=False`: strictly one shared score (`box_scores == kpt_scores`)
          with visibility-weighted completeness gating for simultaneous dual-metric gains.
    """
    enforce_no_gradients()
    n = int(boxes_xyxy.shape[0])
    if n == 0:
        return boxes_xyxy.clone(), scores.clone(), scores.clone()

    pb = boxes_xyxy.float().clone()
    sc_orig = scores.float().clone()
    kp = kpts_xyv.float()
    kx, ky = kp[:, :, 0], kp[:, :, 1]
    vis_w = kp[:, :, 2].clamp(0.0, 1.0) if kp.shape[-1] >= 3 else torch.ones_like(kx)
    vis_frac = vis_w.mean(dim=1).clamp(0.0, 1.0)
    bw = (pb[:, 2] - pb[:, 0]).clamp(min=4.0).unsqueeze(1)
    bh = (pb[:, 3] - pb[:, 1]).clamp(min=4.0).unsqueeze(1)

    if rle_sigma is not None and box_expand > 0.0:
        sig_j = rle_sigma.float().clamp(0.05, 0.98).mean(dim=-1)
        sharp_vis = (vis_w > 0.60) & (sig_j < 0.35)
        has_sv = sharp_vis.any(dim=1)
        sx1 = torch.where(sharp_vis, kx, torch.full_like(kx, 1e6)).min(dim=1).values
        sy1 = torch.where(sharp_vis, ky, torch.full_like(ky, 1e6)).min(dim=1).values
        sx2 = torch.where(sharp_vis, kx, torch.full_like(kx, -1e6)).max(dim=1).values
        sy2 = torch.where(sharp_vis, ky, torch.full_like(ky, -1e6)).max(dim=1).values
        dx1 = torch.minimum((pb[:, 0] - sx1).clamp(min=0.0), 0.10 * bw[:, 0])
        dy1 = torch.minimum((pb[:, 1] - sy1).clamp(min=0.0), 0.10 * bh[:, 0])
        dx2 = torch.minimum((sx2 - pb[:, 2]).clamp(min=0.0), 0.10 * bw[:, 0])
        dy2 = torch.minimum((sy2 - pb[:, 3]).clamp(min=0.0), 0.10 * bh[:, 0])
        mf = has_sv.float() * float(box_expand)
        pb = torch.stack([pb[:, 0] - mf * dx1, pb[:, 1] - mf * dy1, pb[:, 2] + mf * dx2, pb[:, 3] + mf * dy2], dim=-1)
        bw = (pb[:, 2] - pb[:, 0]).clamp(min=4.0).unsqueeze(1)
        bh = (pb[:, 3] - pb[:, 1]).clamp(min=4.0).unsqueeze(1)

    env = skeleton_envelope_boxes(kp, vis_thr=0.35)
    ix1 = torch.maximum(pb[:, 0], env[:, 0])
    iy1 = torch.maximum(pb[:, 1], env[:, 1])
    ix2 = torch.minimum(pb[:, 2], env[:, 2])
    iy2 = torch.minimum(pb[:, 3], env[:, 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    a_b = (pb[:, 2] - pb[:, 0]).clamp(min=1.0) * (pb[:, 3] - pb[:, 1]).clamp(min=1.0)
    a_e = (env[:, 2] - env[:, 0]).clamp(min=1.0) * (env[:, 3] - env[:, 1]).clamp(min=1.0)
    agree = (inter / (a_b + a_e - inter).clamp(min=1.0)).clamp(0.20, 1.0)
    agree = agree.pow(vis_frac.clamp(0.15, 1.0))

    inside = (
        (kx >= pb[:, 0:1] - 0.10 * bw)
        & (kx <= pb[:, 2:3] + 0.10 * bw)
        & (ky >= pb[:, 1:2] - 0.10 * bh)
        & (ky <= pb[:, 3:4] + 0.10 * bh)
    ).float()
    w_in = vis_w.clamp(min=0.05)
    in_b = ((inside * w_in).sum(dim=1) / w_in.sum(dim=1)).clamp(0.25, 1.0)

    if rle_sigma is not None:
        sig_cl = rle_sigma.float().clamp(0.05, 0.98)
        log_prec = (-torch.log(sig_cl)).mean(dim=-1)
        sharp_vis = (log_prec * w_in).sum(dim=1) / w_in.sum(dim=1)
        rle_term = torch.exp(float(gamma_vis) * (sharp_vis - 0.7)).clamp(float(floor_mult), 1.25)
    else:
        rle_term = torch.ones_like(sc_orig)

    mult = (agree.pow(float(gamma_agree) * 0.5) * in_b.pow(float(gamma_agree)) * rle_term).clamp(float(floor_mult), 1.25)
    kpt_scores = (sc_orig * mult).clamp(0.0, 1.0)
    box_scores = sc_orig if decouple_box_score else kpt_scores
    return pb, kpt_scores, box_scores


@torch.no_grad()
def conjugate_hflip_covariance(chol_params: torch.Tensor, permute_lr: bool = True) -> torch.Tensor:
    """
    Exact horizontal-flip covariance conjugation `J_flip Sigma J_flip^T` with `J_flip = diag(-1, 1)`
    on lower-triangular log-Cholesky parameters `(c4, c5, c6)` (`L = [[exp(c4), 0], [c5, exp(c6)]]`):
        L_flip = [[exp(c4), 0], [-c5, exp(c6)]]   (off-diagonal c5 -> -c5),
    followed by MS COCO bilateral Left-Right joint permutation `pi_LR` when `permute_lr=True`.
    """
    enforce_no_gradients()
    out = chol_params.float().clone()
    out[..., 1] = -out[..., 1]
    if permute_lr and out.ndim >= 2 and out.shape[-2] == 17:
        fidx = torch.tensor(COCO_FLIP_IDX, device=out.device, dtype=torch.long)
        out = out.index_select(dim=-2, index=fidx)
    return out


def _chol_to_precision_2x2(ch: torch.Tensor, eps_chol: float = 1e-4) -> torch.Tensor:
    """Maps lower-triangular log-Cholesky `(c4, c5, c6)` -> symmetric 2x2 precision `(lam00, lam01, lam11)`."""
    l00 = torch.exp(ch[..., 0].clamp(-4.0, 2.0))
    l10 = ch[..., 1].clamp(-2.5, 2.5)
    l11 = torch.exp(ch[..., 2].clamp(-4.0, 2.0))
    s00 = l00 * l00 + float(eps_chol)
    s01 = l00 * l10
    s11 = l10 * l10 + l11 * l11 + float(eps_chol)
    det = (s00 * s11 - s01 * s01).clamp(min=1e-6)
    return torch.stack([s11 / det, -s01 / det, s00 / det], dim=-1)


@torch.no_grad()
def fuse_dual_geom_cholesky_infofilter(
    prim_boxes: torch.Tensor,
    prim_scores: torch.Tensor,
    prim_kpts: torch.Tensor,
    aux_boxes: torch.Tensor,
    aux_scores: torch.Tensor,
    aux_kpts: torch.Tensor,
    img_w: float,
    aux_is_hflip: bool = True,
    prim_chol: torch.Tensor | None = None,
    aux_chol: torch.Tensor | None = None,
    prim_rle_sigma: torch.Tensor | None = None,
    aux_rle_sigma: torch.Tensor | None = None,
    oks_thr: float = 0.50,
    box_iou_thr: float = 0.40,
    score_scale: float = 0.45,
    box_scale: float = 0.60,
    kpt_scale: float = 0.85,
    unmatched_damp: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Strict 1-to-1 Mutual-Best Zero-External-NMS Dual-Geometry Information Filter Fusion:
      - Un-flips auxiliary boxes, keypoints, COCO Left-Right joint indices, and Cholesky/RLE
        uncertainties (`c5 -> -c5` for `J_flip Sigma J_flip^T`) when `aux_is_hflip=True`.
      - Matches queries exclusively 1-to-1 via joint affinity `OKS^{0.70} * IoU_box^{0.30}`
        (preserving exact primary cardinality `N_p`, `0` duplicates, `0` external OKS-NMS).
      - Fuses joint coordinates via exact 2x2 Cholesky Information Filter (`prim_chol`/`aux_chol`),
        diagonal RLE inverse-variance precision (`prim_rle_sigma`/`aux_rle_sigma`), or scalar
        affinity-weighted fusion when neither uncertainty tensor is provided.
    """
    enforce_no_gradients()
    np_cnt = int(prim_scores.shape[0])
    na_cnt = int(aux_scores.shape[0])
    if np_cnt == 0 or na_cnt == 0:
        return prim_boxes.clone(), prim_scores.clone(), prim_kpts.clone()

    dev = prim_scores.device
    fidx = torch.tensor(COCO_FLIP_IDX, device=dev, dtype=torch.long)

    pb = prim_boxes.float().clone()
    ps = prim_scores.float().clone()
    pk = prim_kpts.float().clone()

    ab = aux_boxes.float().clone()
    a_sc = aux_scores.float().clone()
    ak = aux_kpts.float().clone()
    ac = aux_chol.float().clone() if aux_chol is not None else None
    asig = aux_rle_sigma.float().clone() if aux_rle_sigma is not None else None

    if aux_is_hflip:
        ax1, ax2 = float(img_w) - ab[:, 2], float(img_w) - ab[:, 0]
        ab[:, 0], ab[:, 2] = ax1, ax2
        ak[:, :, 0] = float(img_w) - ak[:, :, 0]
        ak = ak.index_select(dim=1, index=fidx)
        if ac is not None:
            ac = conjugate_hflip_covariance(ac, permute_lr=True)
        if asig is not None:
            asig = asig.index_select(dim=1, index=fidx)

    biou = pairwise_box_iou_gpu(pb, ab)
    oks = pairwise_oks_gpu(pk[:, :, :2], ak[:, :, :2])
    joint = oks.pow(0.70) * biou.clamp(min=1e-4).pow(0.30)

    valid = (oks >= float(oks_thr)) & (biou >= float(box_iou_thr)) & (ps.unsqueeze(1) >= 0.005) & (a_sc.unsqueeze(0) >= 0.01)
    aff = joint * torch.sqrt(a_sc.clamp(min=1e-6)).unsqueeze(0) * valid.float()

    ar = torch.arange(np_cnt, device=dev)
    ba_val, ba_idx = aff.max(dim=1)
    has_c = ba_val > 0.0
    claim = torch.zeros_like(aff)
    claim[ar[has_c], ba_idx[has_c]] = ps[has_c] + 1e-4
    _, bp_for_a = claim.max(dim=0)
    matched = has_c & (bp_for_a[ba_idx] == ar)

    w_eff = (0.95 * joint[ar, ba_idx] * matched.float()).clamp(0.0, 1.0)
    ws = float(score_scale) * w_eff
    unm = torch.where(~matched & (ps >= 0.005), 1.0 - float(unmatched_damp), 1.0)
    out_scores = (((ps + ws * a_sc[ba_idx]) / (1.0 + ws)) * unm).clamp(0.0, 1.0)

    wb = (float(box_scale) * w_eff).unsqueeze(-1)
    out_boxes = (pb + wb * ab[ba_idx]) / (1.0 + wb)

    out_kpts = pk.clone()
    wk_val = float(kpt_scale) * w_eff
    if prim_chol is not None and ac is not None:
        lp = _chol_to_precision_2x2(prim_chol.float())
        la = _chol_to_precision_2x2(ac[ba_idx])
        wk = wk_val.view(np_cnt, 1, 1)
        ltot = lp + wk * la
        a0, b0, c0 = ltot[..., 0], ltot[..., 1], ltot[..., 2]
        det_t = (a0 * c0 - b0 * b0).clamp(min=1e-6)
        rx = lp[..., 0] * pk[..., 0] + lp[..., 1] * pk[..., 1] + wk.squeeze(-1) * (la[..., 0] * ak[ba_idx, :, 0] + la[..., 1] * ak[ba_idx, :, 1])
        ry = lp[..., 1] * pk[..., 0] + lp[..., 2] * pk[..., 1] + wk.squeeze(-1) * (la[..., 1] * ak[ba_idx, :, 0] + la[..., 2] * ak[ba_idx, :, 1])
        out_kpts[..., 0] = (c0 * rx - b0 * ry) / det_t
        out_kpts[..., 1] = (-b0 * rx + a0 * ry) / det_t
    elif prim_rle_sigma is not None and asig is not None:
        sp = prim_rle_sigma.float().clamp(0.05, 10.0)
        sa = asig[ba_idx].clamp(0.05, 10.0)
        prec_p = 1.0 / (sp * sp)
        prec_a = wk_val.view(np_cnt, 1, 1) / (sa * sa)
        out_kpts[..., :2] = (prec_p * pk[..., :2] + prec_a * ak[ba_idx, :, :2]) / (prec_p + prec_a)
    else:
        wk = wk_val.view(np_cnt, 1, 1)
        out_kpts[..., :2] = (pk[..., :2] + wk * ak[ba_idx, :, :2]) / (1.0 + wk)

    if pk.shape[-1] >= 3:
        wv = wk_val.view(np_cnt, 1)
        out_kpts[..., 2] = (pk[..., 2] + wv * ak[ba_idx, :, 2]) / (1.0 + wv)

    return out_boxes, out_scores, out_kpts
