"""Align a grayscale reference and prepare the inputs for ASM and BTI."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hint import TopologyHintPredictor


class AnalyticSimilarityCanonicalizer(nn.Module):
    """Align a grayscale reference using uniform scaling and translation.

    Match the reference foreground box to a target box estimated from the
    corridor hint and image darkness. Return the aligned reference with
    white padding, its foreground map and batch-averaged statistics.
    """

    def __init__(self):
        super().__init__()
        self.last_stats: Dict[str, float] = {
            "scale": 1.0,
            "tx": 0.0,
            "ty": 0.0,
            "aligned_mean": 0.0,
        }

    @staticmethod
    def _bbox_from_map(
        m: torch.Tensor, thr_min: float = 0.10
    ) -> Tuple[float, float, float, float, bool]:
        H, W = m.shape
        maxv = float(m.max().item())
        if maxv < 1e-6:
            return 0.5, 0.5, 0.5, 0.5, False
        thr = max(thr_min, 0.35 * maxv)
        idx = (m > thr).nonzero(as_tuple=False)
        if idx.numel() == 0:
            yy = torch.linspace(0.0, 1.0, H, device=m.device).view(H, 1)
            xx = torch.linspace(0.0, 1.0, W, device=m.device).view(1, W)
            wsum = m.sum().clamp_min(1e-6)
            cy = float((m * yy).sum().item() / wsum.item())
            cx = float((m * xx).sum().item() / wsum.item())
            return cx, cy, 0.5, 0.5, False
        y0 = int(idx[:, 0].min().item())
        y1 = int(idx[:, 0].max().item())
        x0 = int(idx[:, 1].min().item())
        x1 = int(idx[:, 1].max().item())
        cx = ((x0 + x1) / 2.0) / max(1, W - 1)
        cy = ((y0 + y1) / 2.0) / max(1, H - 1)
        bw = max(2, x1 - x0 + 1) / float(W)
        bh = max(2, y1 - y0 + 1) / float(H)
        return float(cx), float(cy), float(bw), float(bh), True

    @staticmethod
    def _to_norm(v01: float) -> float:
        return 2.0 * v01 - 1.0

    def forward(
        self, ref_gray: torch.Tensor, img_rgb: torch.Tensor, hint: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, _, H, W = ref_gray.shape
        ref_fg = (1.0 - ref_gray).clamp(0.0, 1.0)
        img_gray = img_rgb.mean(dim=1, keepdim=True)
        target_support = (0.75 * hint[:, 0:1] + 0.25 * (1.0 - img_gray)).clamp(0.0, 1.0)

        thetas = []
        scales = []
        txs = []
        tys = []
        for b in range(B):
            src_cx, src_cy, src_w, src_h, _ = self._bbox_from_map(ref_fg[b, 0], thr_min=0.08)
            tgt_cx, tgt_cy, tgt_w, tgt_h, tgt_ok = self._bbox_from_map(
                target_support[b, 0], thr_min=0.12
            )
            if not tgt_ok:
                tgt_cx, tgt_cy, tgt_w, tgt_h = src_cx, src_cy, src_w, src_h
            src_w = max(src_w, 1.0 / W)
            src_h = max(src_h, 1.0 / H)
            s = 0.5 * (tgt_w / src_w + tgt_h / src_h)
            s = float(np.clip(s, 0.35, 2.50))
            src_cx_n = self._to_norm(src_cx)
            src_cy_n = self._to_norm(src_cy)
            tgt_cx_n = self._to_norm(tgt_cx)
            tgt_cy_n = self._to_norm(tgt_cy)
            tx = tgt_cx_n - s * src_cx_n
            ty = tgt_cy_n - s * src_cy_n
            a = 1.0 / max(s, 1e-6)
            theta = torch.tensor(
                [[a, 0.0, -tx * a], [0.0, a, -ty * a]],
                dtype=ref_gray.dtype,
                device=ref_gray.device,
            )
            thetas.append(theta)
            scales.append(s)
            txs.append(tx)
            tys.append(ty)

        theta = torch.stack(thetas, dim=0)
        grid = F.affine_grid(theta, size=ref_gray.size(), align_corners=False)
        aligned_fg = F.grid_sample(
            ref_fg, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).clamp(0.0, 1.0)
        valid = F.grid_sample(
            torch.ones_like(ref_gray),
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).clamp(0.0, 1.0)
        aligned_ref = (1.0 - aligned_fg) * valid + (1.0 - valid)
        aligned_ref = aligned_ref.clamp(0.0, 1.0)

        with torch.no_grad():
            self.last_stats["scale"] = float(np.mean(scales))
            self.last_stats["tx"] = float(np.mean(txs))
            self.last_stats["ty"] = float(np.mean(tys))
            self.last_stats["aligned_mean"] = float(aligned_ref.mean().detach().cpu().item())

        stats_t = {
            "scale": torch.tensor(scales, dtype=ref_gray.dtype, device=ref_gray.device).mean(),
            "tx": torch.tensor(txs, dtype=ref_gray.dtype, device=ref_gray.device).mean(),
            "ty": torch.tensor(tys, dtype=ref_gray.dtype, device=ref_gray.device).mean(),
            "aligned_mean": aligned_ref.mean(),
        }
        return aligned_ref, aligned_fg, stats_t


@torch.no_grad()
def _quantile_robust_1d(x_flat: torch.Tensor, q: float) -> torch.Tensor:
    try:
        return torch.quantile(x_flat, q)
    except Exception:
        k = max(1, int(q * (x_flat.numel() - 1)) + 1)
        return torch.kthvalue(x_flat, k).values


@torch.no_grad()
def _adaptive_thr_from_fg(fg_1hw: torch.Tensor) -> float:
    fg = fg_1hw.clamp(0, 1).reshape(-1)
    m = fg.max()
    if float(m.item()) < 1e-6:
        return 0.5
    q = _quantile_robust_1d(fg, 0.995)
    base = torch.maximum(q, 0.5 * m)
    thr = (0.70 * base).clamp(0.08, 0.55)
    return float(thr.item())


@torch.no_grad()
def build_struct_from_ref_batch(ref_1chw: torch.Tensor) -> torch.Tensor:
    """Convert references [B, 1, H, W] into structure maps [B, 2, H, W].

    The first channel is a soft foreground mask. The second records the
    maximum foreground value in a 7 x 7 neighborhood.
    """
    assert ref_1chw.dim() == 4 and ref_1chw.shape[1] == 1, (
        f"Expected [B,1,H,W], got {tuple(ref_1chw.shape)}"
    )
    ref = ref_1chw.clamp(0.0, 1.0)
    fg = (1.0 - ref).clamp(0.0, 1.0)
    tau = 0.035
    prox_s_ks = 7

    outs = []
    B = ref.shape[0]
    for b in range(B):
        fg_b = fg[b : b + 1]  # [1, 1, H, W]
        thr = _adaptive_thr_from_fg(fg_b[0])
        fg_soft = torch.sigmoid((fg_b - thr) / max(tau, 1e-6))
        prox_s = F.max_pool2d(fg_soft, kernel_size=prox_s_ks, stride=1, padding=prox_s_ks // 2)
        struct_b = torch.cat([fg_soft, prox_s], dim=1)
        outs.append(struct_b)
    return torch.cat(outs, dim=0)


class TopologyConditionedCanonicalizationBlock(nn.Module):
    """Prepare dense and sparse cues in one call to build_tcb_condition.

    ASM uses the aligned structure map. BTI receives the original tokens
    and their validity mask through the rtt_condition pair.
    """

    def __init__(self):
        super().__init__()
        self.hint_predictor = TopologyHintPredictor(raw_dim=17, latent_dim=64, splat_hw=(32, 32))
        self.reference_canonicalizer = AnalyticSimilarityCanonicalizer()
        self.last_stats: Dict[str, float] = {}

    @torch.no_grad()
    def build_tcb_condition(
        self,
        image: torch.Tensor,
        reference: Optional[torch.Tensor],
        rtt_tokens: Optional[torch.Tensor],
        rtt_mask: Optional[torch.Tensor],
    ):
        """Build conditions from an RGB input, a grayscale reference and RTT.

        A missing reference gives an all-zero structure map. Passing
        rtt_tokens=None disables both the predicted hint and the BTI cue.
        """
        if rtt_tokens is not None:
            hint, _, _ = self.hint_predictor(image, rtt_tokens, rtt_mask)
            hint_stats = dict(self.hint_predictor.last_stats)
            rtt_condition = (rtt_tokens, rtt_mask)
        else:
            hint = image.new_zeros(image.shape[0], 2, image.shape[2], image.shape[3])
            hint_stats = {"corridor_mean": 0.0, "missing_mean": 0.0}
            rtt_condition = None

        if reference is not None:
            aligned_ref, aligned_fg, _ = self.reference_canonicalizer(reference, image, hint)
            aligned_struct_map = build_struct_from_ref_batch(aligned_ref)
            alignment_stats = dict(self.reference_canonicalizer.last_stats)
        else:
            aligned_ref = image.new_ones(image.shape[0], 1, image.shape[2], image.shape[3])
            aligned_fg = image.new_zeros(image.shape[0], 1, image.shape[2], image.shape[3])
            aligned_struct_map = image.new_zeros(image.shape[0], 2, image.shape[2], image.shape[3])
            alignment_stats = {"scale": 1.0, "tx": 0.0, "ty": 0.0, "aligned_mean": 1.0}

        self.last_stats = {
            **hint_stats,
            **{f"align_{k}": v for k, v in alignment_stats.items()},
        }
        return {
            "hint": hint,
            "aligned_ref": aligned_ref,
            "aligned_fg": aligned_fg,
            "aligned_struct_map": aligned_struct_map,
            "rtt_tokens": rtt_tokens,
            "rtt_mask": rtt_mask,
            "rtt_condition": rtt_condition,
            "tcb_stats": dict(self.last_stats),
        }
