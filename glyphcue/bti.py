"""Bottleneck topology interaction with sparse reference tokens."""

from typing import Optional

import torch
import torch.nn as nn


class BottleneckTopologyInteraction(nn.Module):
    """Use bottleneck features as queries and raw RTT as keys and values.

    The time embedding and pooled features gate the residual update.
    Each batch element with no valid tokens keeps its input features.
    """

    def __init__(
        self,
        q_ch: int,
        time_ch: int,
        rtt_dim: int = 17,
        num_heads: int = 4,
        dropout: float = 0.0,
        alpha_init: float = 0.10,
        gate_bias_init: float = -2.5,
    ):
        super().__init__()
        assert q_ch % num_heads == 0, f"q_ch={q_ch} must be divisible by num_heads={num_heads}"

        self.q_ch = int(q_ch)
        self.rtt_dim = int(rtt_dim)
        self.num_heads = int(num_heads)

        self.q_norm = nn.LayerNorm(self.q_ch)
        self.kv_norm = nn.LayerNorm(self.rtt_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.q_ch,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
            kdim=self.rtt_dim,
            vdim=self.rtt_dim,
        )
        self.out_proj = nn.Linear(self.q_ch, self.q_ch)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

        self.time_gate = nn.Sequential(nn.SiLU(), nn.Linear(time_ch, 1))
        hidden = max(16, self.q_ch // 4)
        self.feat_gate = nn.Sequential(
            nn.Linear(self.q_ch, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )

        nn.init.zeros_(self.time_gate[-1].weight)
        nn.init.constant_(self.time_gate[-1].bias, float(gate_bias_init))
        nn.init.constant_(self.feat_gate[-1].bias, float(gate_bias_init))
        nn.init.normal_(self.feat_gate[-1].weight, mean=0.0, std=1e-3)

        self.last_stats = {
            "gate_mean": 0.0,
            "alpha": float(alpha_init),
            "delta_abs": 0.0,
            "delta_l2": 0.0,
            "inj_abs": 0.0,
            "rtt_used": 0.0,
        }

    def reset_stats(self):
        with torch.no_grad():
            self.last_stats["gate_mean"] = 0.0
            self.last_stats["alpha"] = float(self.alpha.detach().cpu().item())
            self.last_stats["delta_abs"] = 0.0
            self.last_stats["delta_l2"] = 0.0
            self.last_stats["inj_abs"] = 0.0
            self.last_stats["rtt_used"] = 0.0

    def _forward_attn(
        self,
        h: torch.Tensor,
        t_emb: torch.Tensor,
        rtt_tokens: torch.Tensor,
        rtt_mask: Optional[torch.Tensor] = None,
        strength: float = 1.0,
    ) -> torch.Tensor:
        B, C, H, W = h.shape
        hw = H * W
        h_tokens = h.permute(0, 2, 3, 1).reshape(B, hw, C)
        q = self.q_norm(h_tokens)
        token_features = self.kv_norm(rtt_tokens).to(dtype=q.dtype)
        key_padding_mask = None
        if rtt_mask is not None:
            key_padding_mask = ~rtt_mask.bool()

        attn_out, _ = self.attn(
            q,
            token_features,
            token_features,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        attn_out = torch.nan_to_num(attn_out, nan=0.0, posinf=0.0, neginf=0.0)
        delta = self.out_proj(attn_out)

        h_pool = h.mean(dim=(2, 3))
        g = self.time_gate(t_emb) + self.feat_gate(h_pool)
        g = torch.sigmoid(g).view(B, 1, 1).to(dtype=delta.dtype)

        injection = (float(strength) * self.alpha.to(delta.dtype) * g) * delta
        h_tokens = h_tokens + injection
        h_out = h_tokens.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        with torch.no_grad():
            self.last_stats["gate_mean"] = float(g.mean().detach().cpu().item())
            self.last_stats["alpha"] = float(self.alpha.detach().cpu().item())
            self.last_stats["delta_abs"] = float(delta.abs().mean().detach().cpu().item())
            self.last_stats["delta_l2"] = float(
                torch.sqrt((delta**2).mean()).detach().cpu().item()
            )
            self.last_stats["inj_abs"] = float(injection.abs().mean().detach().cpu().item())
            self.last_stats["rtt_used"] = 1.0
        return h_out

    def forward(
        self,
        h: torch.Tensor,
        t_emb: torch.Tensor,
        rtt_tokens: Optional[torch.Tensor],
        rtt_mask: Optional[torch.Tensor] = None,
        strength: float = 1.0,
    ) -> torch.Tensor:
        """Update features [B, C, H, W] using tokens [B, K, D].

        True entries in the optional mask [B, K] indicate valid tokens.
        The time embedding has shape [B, time_ch].
        """
        if rtt_tokens is None:
            self.reset_stats()
            return h

        if rtt_mask is not None:
            rtt_mask = rtt_mask.bool()
            valid_rows = rtt_mask.sum(dim=1) > 0
            if not valid_rows.any():
                self.reset_stats()
                return h
            if not valid_rows.all():
                h_out = h.clone()
                h_out[valid_rows] = self._forward_attn(
                    h[valid_rows],
                    t_emb[valid_rows],
                    rtt_tokens[valid_rows],
                    rtt_mask[valid_rows],
                    strength=strength,
                )
                return h_out
        return self._forward_attn(h, t_emb, rtt_tokens, rtt_mask=rtt_mask, strength=strength)
