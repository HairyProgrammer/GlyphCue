"""Predict spatial hints from reference topology tokens and an RGB input."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Average RTT while ignoring padded entries."""
    if mask is None:
        return x.mean(dim=1)
    mask = mask.bool()
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
    xw = x * mask.unsqueeze(-1).to(x.dtype)
    pooled = xw.sum(dim=1) / denom
    empty = ~mask.any(dim=1)
    if empty.any():
        pooled = pooled.clone()
        pooled[empty] = 0.0
    return pooled


class MLPBlock(nn.Module):
    """Apply a residual MLP to each token independently."""

    def __init__(self, dim: int, hidden_mult: int = 2):
        super().__init__()
        hidden = dim * hidden_mult
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class RTTEncoder(nn.Module):
    """Encode raw RTT into latent token and global descriptors."""

    def __init__(self, in_dim: int = 17, dim: int = 64, depth: int = 2):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList([MLPBlock(dim) for _ in range(depth)])

    def forward(self, rtt_tokens: torch.Tensor, rtt_mask: Optional[torch.Tensor]):
        z = self.proj(rtt_tokens.float())
        for blk in self.blocks:
            z = blk(z)
        z_global = masked_mean(z, rtt_mask)
        return z, z_global


class RTTRasterizer(nn.Module):
    """Spread token scores over a grid with Gaussian kernels.

    The two channels emphasize stroke corridors and junctions, respectively.
    Masked tokens contribute zero to both channels.
    """

    def __init__(self, grid_hw: Tuple[int, int] = (32, 32), sigma: float = 1.5):
        super().__init__()
        self.grid_hw = grid_hw
        self.sigma = float(sigma)

    def forward(
        self,
        raw_rtt_tokens: torch.Tensor,
        latent_rtt_tokens: torch.Tensor,
        rtt_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        device = raw_rtt_tokens.device
        B, K, _ = raw_rtt_tokens.shape
        H, W = self.grid_hw

        x_rel = raw_rtt_tokens[..., 5].clamp(0.0, 1.0)
        y_rel = raw_rtt_tokens[..., 6].clamp(0.0, 1.0)
        type_edge = raw_rtt_tokens[..., 1].clamp(0.0, 1.0)
        type_node = raw_rtt_tokens[..., 0].clamp(0.0, 1.0)
        degree = raw_rtt_tokens[..., 4].clamp(0.0, 1.0)

        if rtt_mask is None:
            rtt_mask = torch.ones(B, K, device=device, dtype=torch.bool)
        else:
            rtt_mask = rtt_mask.bool()

        yy = torch.linspace(0.0, 1.0, H, device=device).view(1, 1, H, 1)
        xx = torch.linspace(0.0, 1.0, W, device=device).view(1, 1, 1, W)

        x0 = x_rel.view(B, K, 1, 1)
        y0 = y_rel.view(B, K, 1, 1)
        dist2 = (xx - x0) ** 2 + (yy - y0) ** 2
        sigma2 = 2.0 * (self.sigma / max(H, W)) ** 2 + 1e-8
        gauss = torch.exp(-dist2 / sigma2)
        gauss = gauss * rtt_mask.view(B, K, 1, 1).to(gauss.dtype)

        latent_score = torch.sigmoid(latent_rtt_tokens[..., 0])
        edge_like = (0.25 * type_node + 0.75 * type_edge) * latent_score
        junction_like = (0.5 * type_node + 0.5 * degree) * latent_score

        corridor = (gauss * edge_like.view(B, K, 1, 1)).sum(dim=1, keepdim=True)
        bridge = (gauss * junction_like.view(B, K, 1, 1)).sum(dim=1, keepdim=True)
        corridor = corridor / corridor.amax(dim=(2, 3), keepdim=True).clamp(min=1.0)
        bridge = bridge / bridge.amax(dim=(2, 3), keepdim=True).clamp(min=1.0)
        grid = torch.cat([corridor, bridge], dim=1)
        return torch.nan_to_num(grid, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


class ImageContextEncoder(nn.Module):
    """Low-capacity image branch used only as spatial context for hints."""

    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, 1, 1),
            nn.GroupNorm(8, base),
            nn.SiLU(),
            nn.Conv2d(base, base, 3, 2, 1),
            nn.GroupNorm(8, base),
            nn.SiLU(),
            nn.Conv2d(base, base * 2, 3, 2, 1),
            nn.GroupNorm(8, base * 2),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HintDecoder(nn.Module):
    """Decode RTT priors and image context into corridor/missing hints."""

    def __init__(self, grid_ch: int = 2, global_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.to_global = nn.Sequential(
            nn.Linear(global_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.low = nn.Sequential(
            nn.Conv2d(grid_ch + hidden, hidden, 3, 1, 1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
        )
        self.img_encoder = ImageContextEncoder(in_ch=3, base=32)
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden + 64, hidden, 3, 1, 1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(hidden, 2, 3, 1, 1)

    def forward(
        self,
        splat_grid: torch.Tensor,
        z_global: torch.Tensor,
        img: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> torch.Tensor:
        B, _, h, w = splat_grid.shape
        gb = self.to_global(z_global).view(B, -1, 1, 1).expand(B, -1, h, w)
        low = self.low(torch.cat([splat_grid, gb], dim=1))
        low_up = F.interpolate(low, size=out_hw, mode="bilinear", align_corners=False)
        img_feat = self.img_encoder(img)
        img_feat = F.interpolate(img_feat, size=out_hw, mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat([low_up, img_feat], dim=1))
        logits = self.out(feat)
        return torch.sigmoid(torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0))


class TopologyHintPredictor(nn.Module):
    """Predict stroke corridors and missing regions at input resolution.

    The inputs are an RGB image [B, 3, H, W], raw tokens [B, K, D] and
    an optional validity mask [B, K]. The result contains the two-channel
    hint, the latent token sequence and the original mask.
    """

    def __init__(
        self,
        raw_dim: int = 17,
        latent_dim: int = 64,
        splat_hw: Tuple[int, int] = (32, 32),
    ):
        super().__init__()
        self.encoder = RTTEncoder(in_dim=raw_dim, dim=latent_dim, depth=2)
        self.raster = RTTRasterizer(grid_hw=splat_hw, sigma=1.4)
        self.decoder = HintDecoder(grid_ch=2, global_dim=latent_dim, hidden=64)
        self.last_stats = {
            "corridor_mean": 0.0,
            "missing_mean": 0.0,
        }

    def forward(
        self,
        image: torch.Tensor,
        rtt_tokens: torch.Tensor,
        rtt_mask: Optional[torch.Tensor],
    ):
        latent_rtt_tokens, global_rtt = self.encoder(rtt_tokens, rtt_mask)
        rtt_grid = self.raster(rtt_tokens, latent_rtt_tokens, rtt_mask)
        hint = self.decoder(rtt_grid, global_rtt, image, out_hw=image.shape[-2:])
        hint = torch.nan_to_num(hint, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        with torch.no_grad():
            self.last_stats["corridor_mean"] = float(hint[:, 0:1].mean().detach().cpu().item())
            self.last_stats["missing_mean"] = float(hint[:, 1:2].mean().detach().cpu().item())
        return hint, latent_rtt_tokens, rtt_mask
