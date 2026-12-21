"""Aligned structure modulation for shallow visual features."""

import torch
import torch.nn as nn


class AlignedStructureModulation(nn.Module):
    """Modulate shallow features with the aligned structure map.

    The map and features share a spatial resolution. A convolutional network
    predicts a scale adjustment and a bias at each location and channel.
    Each adjustment is bounded in magnitude by 0.1.
    """

    def __init__(self, struct_channels: int, feat_channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(struct_channels, hidden, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.SiLU(),
        )
        self.to_gb = nn.Conv2d(hidden, 2 * feat_channels, 3, 1, 1)

    def forward(self, h: torch.Tensor, aligned_struct_map: torch.Tensor):
        gb = self.to_gb(self.net(aligned_struct_map))
        asm_gamma, asm_beta = torch.chunk(gb, 2, dim=1)
        asm_gamma = 0.1 * torch.tanh(asm_gamma)
        asm_beta = 0.1 * torch.tanh(asm_beta)
        return h * (1.0 + asm_gamma) + asm_beta
