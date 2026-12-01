"""
Exact Function-Preserving Inverse Reparameterization (E -> Solve -> C) Operators for IR-PEWSP.

Covers the complete zero-gradient operator stack in Reparameterizing Your Pose Estimator for
Weight Space Programming (`IR-PEWSP`, ODWSP v0.1.2):
  1. Theorem 1 Part 1 — `ExpandedKeypointAffineIR`: Exact anchor-stride coordinate affine lift & collapse
     for YOLO26-Pose (`one2one_cv4_kpts`, `ΔParams=0%`, `ΔFLOPs=0%`).
  2. Theorem 1 Part 2 — `compute_fdr_logit_shift` & `compute_fdr_fisher_shift`: Exact 33-bin FDR
     softmax-expectation Jacobian (`j_FDR = p * (u - mu)`) for EdgeCrafter-Pose (`ECPose`).
  3. Theorem 1 Part 3 — `compute_inverse_sigmoid_logit_shift`: Coordinate-only inverse-sigmoid
     readout update (`rows 0:2`) for RF-DETR-Keypoint without perturbing log-Cholesky rows `4:7`.
  4. Kinematic Skeleton Graph Laplacian (`build_coco_skeleton_laplacian`, `apply_skeleton_laplacian_prox`)
     over the 19 MS COCO anatomical bones for anatomically coherent OKS-Hessian joint folding.
  5. Cross-Manifold Spectral Coupling Protection (`apply_manifold_decoupled_svd`): safely tempers
     coordinate slices (`rows 0:2`) while freezing heterogeneous uncertainty/Cholesky rows (`4:7`).
  6. Zero-Data Anatomical Left-Right Keypoint Symmetry (`apply_zero_data_kpt_symmetry`) at 0 images.
  7. `ExpandedDCTConv2d` (2D-DCT spatial frequency-band IR) & `ExpandedStemWhitenConv2d` (exact
     interior-pixel label-free Night+Fog affine whitening, `ΔParams=0%`).
  8. `solve_stiefel_procrustes` & `solve_mm_fw_ridge` (FP64 `torch.linalg.solve` contraction bridge).
"""

from __future__ import annotations

import copy
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .zero_grad_guard import enforce_no_gradients

enforce_no_gradients()

# Official MS COCO 17-keypoint OKS sigmas, Left-Right flip permutation, and 19 skeleton bones
COCO_KPT_SIGMAS: tuple[float, ...] = (
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
    0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
)

COCO_FLIP_IDX: tuple[int, ...] = (
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
)

COCO_LR_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
)

# 19 canonical COCO human skeleton edges (0-indexed over the 17 COCO keypoints)
COCO_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4), (1, 2),
    (3, 5), (4, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def _dct_matrix_1d(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    i = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)
    c = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    c[0] *= 1.0 / math.sqrt(n)
    if n > 1:
        c[1:] *= math.sqrt(2.0 / n)
    return c


def build_coco_skeleton_laplacian(
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    Constructs the positive semidefinite 17x17 MS COCO Kinematic Skeleton Graph Laplacian
    `L_skel = D_skel - A_skel` over all 19 anatomical bone connections.
    """
    adj = torch.zeros((17, 17), device=device, dtype=dtype)
    for u, v in COCO_SKELETON_EDGES:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    deg = torch.diag(adj.sum(dim=1))
    return deg - adj


@torch.no_grad()
def apply_skeleton_laplacian_prox(
    joint_residuals: torch.Tensor,
    alpha_kin: float = 0.08,
) -> torch.Tensor:
    """
    Applies the closed-form proximal operator `(I + alpha_kin * L_skel)^{-1}` to per-joint
    coordinate residuals `[..., 17, 2]` in FP64 so bone-vector coherence is preserved.
    """
    enforce_no_gradients()
    if joint_residuals.shape[-2] != 17:
        raise ValueError(f"Expected 17 joints on dim -2, got shape {tuple(joint_residuals.shape)}")
    dev = joint_residuals.device
    lap = build_coco_skeleton_laplacian(device=dev, dtype=torch.float64)
    op = torch.eye(17, device=dev, dtype=torch.float64) + float(alpha_kin) * lap
    orig_shape = joint_residuals.shape
    flat = joint_residuals.double().reshape(-1, 17, orig_shape[-1])
    solved = torch.linalg.solve(op.unsqueeze(0), flat)
    return solved.reshape(orig_shape).to(dtype=joint_residuals.dtype)


class ExpandedKeypointAffineIR(nn.Module):
    """
    Theorem 1 (Part 1): Exact Anchor-Stride Keypoint Coordinate IR (`YOLO26-Pose`, ΔParams=0%).

    Decoded coordinates at FPN level `l` with stride `s_l in {8, 16, 32}` and anchor `a_i` satisfy:
        k_hat_{i,j} = s_l * (a_i + W_kpt * phi_i + b_kpt).
    Applying a lifted coordinate-space update `Delta Theta = [Delta W_coord, Delta b_coord]`
    folds algebraically into native readout weights via:
        W_kpt* = W_kpt + (1 / s_l) * Delta W_coord,
        b_kpt* = b_kpt + (1 / s_l) * Delta b_coord,
    yielding exact functional equivalence (`< 1e-5` IEEE-754 FP32 diff) at 0% extra parameters.
    """

    def __init__(self, w_kpt: torch.Tensor, b_kpt: torch.Tensor, stride: float = 16.0):
        super().__init__()
        if w_kpt.ndim != 2:
            raise ValueError(f"Expected 2D readout weight [2*J, D], got {tuple(w_kpt.shape)}")
        self.stride = float(stride)
        self.register_buffer("w_kpt", w_kpt.detach().float().clone())
        self.register_buffer("b_kpt", b_kpt.detach().float().clone())
        self.register_buffer("dw_coord", torch.zeros_like(self.w_kpt))
        self.register_buffer("db_coord", torch.zeros_like(self.b_kpt))

    @torch.no_grad()
    def set_coordinate_update(self, dw_coord: torch.Tensor, db_coord: torch.Tensor) -> None:
        self.dw_coord.copy_(dw_coord.float().to(self.w_kpt.device))
        self.db_coord.copy_(db_coord.float().to(self.b_kpt.device))

    @torch.no_grad()
    def forward_expanded(self, phi: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        """Evaluates the lifted coordinate update directly for exact equivalence verification."""
        raw = F.linear(phi.float(), self.w_kpt, self.b_kpt)
        base_k = self.stride * (anchor.float() + raw)
        delta_k = F.linear(phi.float(), self.dw_coord, self.db_coord)
        return base_k + delta_k

    @torch.no_grad()
    def collapse_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Folds coordinate update algebraically into native `(W_kpt*, b_kpt*)`."""
        inv_s = 1.0 / self.stride
        w_star = self.w_kpt + inv_s * self.dw_coord
        b_star = self.b_kpt + inv_s * self.db_coord
        return w_star, b_star

    @torch.no_grad()
    def forward_collapsed(self, phi: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        w_star, b_star = self.collapse_weights()
        return self.stride * (anchor.float() + F.linear(phi.float(), w_star, b_star))


@torch.no_grad()
def compute_fdr_logit_shift(
    logits: torch.Tensor,
    bin_centers: torch.Tensor,
    delta_mu: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Theorem 1 (Part 2): 33-Bin FDR Softmax-Expectation Minimum-Norm Logit Update (`ECPose`).

    For `p = softmax(logits)` over bin centers `u` with expectation `mu = u^T p`:
        j_FDR = d(mu) / d(logits) = p * (u - mu),
        Delta logits* = (Delta mu / (||j_FDR||_2^2 + eps)) * j_FDR.

    Returns `(delta_logits, j_fdr)`.
    """
    enforce_no_gradients()
    l64 = logits.double()
    u64 = bin_centers.double().to(l64.device)
    p = torch.softmax(l64, dim=-1)
    mu = (p * u64).sum(dim=-1, keepdim=True)
    j_fdr = p * (u64 - mu)
    denom = (j_fdr * j_fdr).sum(dim=-1, keepdim=True) + float(eps)
    d_mu = delta_mu.double().to(l64.device)
    if d_mu.ndim < l64.ndim:
        d_mu = d_mu.unsqueeze(-1)
    delta_logits = (d_mu / denom) * j_fdr
    return delta_logits.to(dtype=logits.dtype), j_fdr.to(dtype=logits.dtype)


@torch.no_grad()
def compute_fdr_fisher_shift(
    logits: torch.Tensor,
    bin_centers: torch.Tensor,
    delta_mu: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Fisher-information natural-metric counterpart for 33-bin FDR expectation shift:
        Delta logits_nat* = (Delta mu / (sigma^2 + eps)) * (u - mu),
    satisfying `j_FDR^T Delta logits_nat* ~= Delta mu`.
    """
    enforce_no_gradients()
    l64 = logits.double()
    u64 = bin_centers.double().to(l64.device)
    p = torch.softmax(l64, dim=-1)
    mu = (p * u64).sum(dim=-1, keepdim=True)
    diff = u64 - mu
    var = (p * diff * diff).sum(dim=-1, keepdim=True) + float(eps)
    d_mu = delta_mu.double().to(l64.device)
    if d_mu.ndim < l64.ndim:
        d_mu = d_mu.unsqueeze(-1)
    return ((d_mu / var) * diff).to(dtype=logits.dtype)


@torch.no_grad()
def compute_inverse_sigmoid_logit_shift(
    pred_coords: torch.Tensor,
    delta_coords: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Theorem 1 (Part 3): Exact first-order Inverse-Sigmoid Coordinate Update (`RF-DETR-Keypoint`).

    For `c_hat = sigmoid(z)`, `dc/dz = c_hat * (1 - c_hat)`, yielding the logit-space step
    `Delta z = Delta c / clamp(c_hat * (1 - c_hat), min=eps)` that folds strictly into
    coordinate rows `0:2` of the 8-row MLP head while leaving log-Cholesky rows `4:7` untouched.
    """
    enforce_no_gradients()
    c = pred_coords.double().clamp(eps, 1.0 - eps)
    jac = (c * (1.0 - c)).clamp(min=float(eps))
    return (delta_coords.double().to(c.device) / jac).to(dtype=pred_coords.dtype)


@torch.no_grad()
def apply_svd_temper(weight: torch.Tensor, gamma: float = 0.015) -> torch.Tensor:
    """Frobenius-norm-preserving anisotropic SVD spectral tempering in FP64."""
    enforce_no_gradients()
    orig_shape = weight.shape
    m = weight.reshape(orig_shape[0], -1).double()
    if min(m.shape) < 2:
        return weight.clone()
    u, s, vh = torch.linalg.svd(m, full_matrices=False)
    s_max = s[0].clamp(min=1e-12)
    s_new = s * (s / s_max).clamp(min=1e-6).pow(-float(gamma))
    s_new = s_new * (s.norm() / s_new.norm().clamp(min=1e-12))
    return ((u * s_new.unsqueeze(0)) @ vh).reshape(orig_shape).to(dtype=weight.dtype)


@torch.no_grad()
def apply_manifold_decoupled_svd(
    head_weight: torch.Tensor,
    coord_rows: slice = slice(0, 2),
    gamma: float = 0.008,
) -> torch.Tensor:
    """
    Cross-Manifold Spectral Coupling Protection for mixed pose readouts (e.g., RF-DETR-KP-XL's
    8-row head packing `[x, y, v_lo, v_hi, log_l00, l10, log_l11, aux]`).

    Restricts spectral tempering strictly to `coord_rows` (default `0:2`) so visibility and
    log-Cholesky rows `4:7` remain bit-identical (`0.0` perturbation).
    """
    enforce_no_gradients()
    if head_weight.ndim != 2 or head_weight.shape[0] < 2:
        raise ValueError(f"Expected 2D readout weight [R>=2, D], got {tuple(head_weight.shape)}")
    out = head_weight.clone()
    out[coord_rows] = apply_svd_temper(out[coord_rows], gamma=gamma)
    return out


@torch.no_grad()
def apply_zero_data_kpt_symmetry(
    weight: torch.Tensor,
    layout: str = "yolo26_51",
    alpha: float = 0.12,
) -> torch.Tensor:
    """
    Zero-Data Anatomical Left-Right Keypoint Gauge IR (`0` images, `ΔParams=0%`, `ΔFLOPs=0%`).

    Harmonizes the L2 norm of symmetric bilateral anatomical joint pairs (L/R eye, ear,
    shoulder, elbow, wrist, hip, knee, ankle) without swapping spatial direction:
      - `layout="yolo26_51"`: `[51, C, 1, 1]` or `[51, C]` readout (`17 x (x, y, vis)`).
      - `layout="joint_17"` : `[17, D]` keypoint embedding table (`ECPose`).
    """
    enforce_no_gradients()
    w = weight.float().clone()
    a = float(alpha)
    if layout == "yolo26_51":
        if w.shape[0] != 51:
            raise ValueError(f"Expected 51 output rows for yolo26_51, got {w.shape[0]}")
        v = w.view(17, 3, -1)
        for li, ri in COCO_LR_PAIRS:
            for c_idx in (0, 1):
                nl = v[li, c_idx].norm().clamp(min=1e-6)
                nr = v[ri, c_idx].norm().clamp(min=1e-6)
                n_avg = 0.5 * (nl + nr)
                v[li, c_idx] *= (1.0 - a) + a * (n_avg / nl)
                v[ri, c_idx] *= (1.0 - a) + a * (n_avg / nr)
        return v.view_as(weight).to(dtype=weight.dtype)

    if layout == "joint_17":
        if w.shape[0] != 17:
            raise ValueError(f"Expected 17 rows for joint_17, got {w.shape[0]}")
        for li, ri in COCO_LR_PAIRS:
            nl = w[li].norm().clamp(min=1e-6)
            nr = w[ri].norm().clamp(min=1e-6)
            n_avg = 0.5 * (nl + nr)
            w[li] *= (1.0 - a) + a * (n_avg / nl)
            w[ri] *= (1.0 - a) + a * (n_avg / nr)
        return w.to(dtype=weight.dtype)

    raise ValueError(f"Unsupported symmetry layout '{layout}'. Choose 'yolo26_51' or 'joint_17'.")


class ExpandedDCTConv2d(nn.Module):
    """Exact 2D-DCT frequency-band Inverse Reparameterization for KxK Conv2d layers."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = copy.deepcopy(conv).eval()
        kh, kw = conv.kernel_size
        dev, dt = conv.weight.device, torch.float64
        self.register_buffer("dh", _dct_matrix_1d(kh, dev, dt))
        self.register_buffer("dw", _dct_matrix_1d(kw, dev, dt))
        self.register_buffer("band_gain", torch.ones((kh, kw), device=dev, dtype=dt))

    def set_frequency_band_scales(self, g_dc: float = 1.0, g_mid: float = 1.0, g_hi: float = 1.0) -> None:
        kh, kw = self.band_gain.shape
        g = torch.ones_like(self.band_gain)
        for u in range(kh):
            for v in range(kw):
                r = u + v
                if r == 0:
                    g[u, v] = g_dc
                elif r <= max(1, (kh + kw) // 2 - 1):
                    g[u, v] = g_mid
                else:
                    g[u, v] = g_hi
        self.band_gain.copy_(g)

    @torch.no_grad()
    def _effective_weight(self) -> torch.Tensor:
        w = self.conv.weight.double()
        dh = self.dh.double()
        dw = self.dw.double()
        bg = self.band_gain.double()
        w_dct = torch.einsum("ab,oibc,dc->oiad", dh, w, dw)
        w_mod = w_dct * bg.view(1, 1, *bg.shape)
        w_rec = torch.einsum("ab,oiad,dc->oibc", dh, w_mod, dw)
        return w_rec.to(self.conv.weight.dtype)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self._effective_weight(),
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )

    @torch.no_grad()
    def collapse(self) -> nn.Conv2d:
        out = copy.deepcopy(self.conv).eval()
        out.weight.copy_(self._effective_weight())
        return out


class ExpandedStemWhitenConv2d(nn.Module):
    """
    Exact Label-Free Stem Conv2d Affine Whitening (`IR-StemWhiten`, ΔParams=0%).

    Folds damped per-channel restoration `x_hat_c = a_c * x_c + b_c` directly into any 3-channel
    RGB input stem Conv2d (and optional paired BatchNorm2d `running_mean` when `conv.bias` is None),
    yielding exact interior-pixel equivalence under adverse Night+Fog illumination shifts.
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d | None = None):
        super().__init__()
        if conv.in_channels != 3:
            raise ValueError(f"Expected 3-channel RGB stem Conv2d, got in_channels={conv.in_channels}")
        self.conv = copy.deepcopy(conv).eval()
        self.bn = copy.deepcopy(bn).eval() if bn is not None else None
        self.register_buffer("a_c", torch.ones(3))
        self.register_buffer("b_c", torch.zeros(3))

    @torch.no_grad()
    def set_shift_moments(
        self,
        mu_shift: torch.Tensor,
        std_shift: torch.Tensor,
        mu_ref: torch.Tensor,
        std_ref: torch.Tensor,
        alpha: float = 0.85,
    ) -> None:
        ratio = std_ref.double() / std_shift.double().clamp(min=1e-4)
        a = (1.0 - float(alpha)) + float(alpha) * ratio
        b = float(alpha) * (mu_ref.double() - ratio * mu_shift.double())
        self.a_c.copy_(a.to(self.a_c.device, dtype=self.a_c.dtype))
        self.b_c.copy_(b.to(self.b_c.device, dtype=self.b_c.dtype))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_hat = x * self.a_c.view(1, 3, 1, 1) + self.b_c.view(1, 3, 1, 1)
        y = self.conv(x_hat)
        return self.bn(y) if self.bn is not None else y

    @torch.no_grad()
    def collapse(self) -> Tuple[nn.Conv2d, nn.BatchNorm2d | None]:
        out_conv = copy.deepcopy(self.conv).eval()
        out_bn = copy.deepcopy(self.bn).eval() if self.bn is not None else None
        w = out_conv.weight.double()
        a = self.a_c.double()
        b = self.b_c.double()
        w_star = w * a.view(1, 3, 1, 1)
        delta_b = (w.sum(dim=(2, 3)) * b.view(1, 3)).sum(dim=1)
        out_conv.weight.copy_(w_star.to(out_conv.weight.dtype))
        if out_conv.bias is not None:
            out_conv.bias.copy_((out_conv.bias.double() + delta_b).to(out_conv.bias.dtype))
        elif out_bn is not None and out_bn.running_mean is not None:
            out_bn.running_mean.copy_((out_bn.running_mean.double() - delta_b).to(out_bn.running_mean.dtype))
        else:
            out_conv.bias = nn.Parameter(delta_b.to(out_conv.weight.dtype), requires_grad=False)
        return out_conv, out_bn


@torch.no_grad()
def solve_stiefel_procrustes(m_src: torch.Tensor, m_tgt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Closed-form orthogonal Stiefel Procrustes transport `Q* = argmin_{Q in O(D)} ||M_src Q - M_tgt||_F`."""
    enforce_no_gradients()
    a = m_src.double()
    b = m_tgt.double()
    u, _, vh = torch.linalg.svd(a.t() @ b, full_matrices=False)
    q = (u @ vh).float()
    aligned = m_src.float() @ q
    cos_sim = float(F.cosine_similarity(aligned.reshape(1, -1), m_tgt.float().reshape(1, -1)).item())
    return q, aligned, cos_sim


@torch.no_grad()
def solve_mm_fw_ridge(
    x: torch.Tensor,
    y: torch.Tensor,
    fg_weights: torch.Tensor | None = None,
    lam_rel: float = 0.015,
    moment_gain: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Closed-form FP64 Moment-Matched Foreground-Weighted Ridge (`MM-FW-Ridge`) subgraph bridge
    for negative latency-budget contraction (`torch.linalg.solve`, `0` gradients).
    """
    enforce_no_gradients()
    xf = x.double()
    yf = y.double()
    n, d_in = xf.shape
    if fg_weights is None:
        w = torch.ones((n, 1), device=xf.device, dtype=torch.float64)
    else:
        w = fg_weights.double().view(-1, 1).clamp(min=1e-4)
    w = w / w.sum().clamp(min=1e-12)

    mu_x = (w * xf).sum(dim=0, keepdim=True)
    mu_y = (w * yf).sum(dim=0, keepdim=True)
    xc = xf - mu_x
    yc = yf - mu_y

    s_xx = (w * xc).t() @ xc
    s_xy = (w * xc).t() @ yc
    tr = float(torch.trace(s_xx).item())
    lam = max(1e-6, float(lam_rel) * tr / max(1, d_in))
    a_mat = s_xx + lam * torch.eye(d_in, device=xf.device, dtype=torch.float64)
    w_t = torch.linalg.solve(a_mat, s_xy)
    if moment_gain != 1.0:
        w_t = w_t * float(moment_gain)
    b = (mu_y - mu_x @ w_t).squeeze(0)
    return w_t.t().float(), b.float()
