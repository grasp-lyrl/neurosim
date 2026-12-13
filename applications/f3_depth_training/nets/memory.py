"""Convolutional GRU memory carried on one scale of F3's encoder."""

import torch
import torch.nn as nn
from torch import Tensor

# sigmoid(2) = 0.88: a fresh model mostly takes the new tick, with gradient left in the gate.
UPDATE_BIAS = 2.0


class ConvGRU(nn.Module):
    """h' = (1 - z) h + z (x + tanh(c([x, r h]))), with z, r = sigmoid(g([x, h])), held in fp32.

    Gates after RAFT's ConvGRU (princeton-vl/RAFT, core/update.py). The candidate is residual around
    this tick's features with a zero-init, tanh-bounded step, so a fresh lane emits x exactly and a
    state carried over thousands of ticks stays within one unit of the features it has seen.
    """

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.gates = nn.Conv2d(2 * channels, 2 * channels, kernel_size, padding=padding)
        self.candidate = nn.Conv2d(2 * channels, channels, kernel_size, padding=padding)
        nn.init.zeros_(self.gates.weight[:channels])
        nn.init.constant_(self.gates.bias[:channels], UPDATE_BIAS)
        nn.init.zeros_(self.candidate.weight)
        nn.init.zeros_(self.candidate.bias)

    def forward(self, x: Tensor, state: Tensor, fresh: Tensor) -> Tensor:
        """This tick's features [B, C, w, h], the carried state, and a [B] restart mask -> the new state."""
        state = torch.where(fresh.view(-1, 1, 1, 1), x.float(), state)
        update, reset = self.gates(torch.cat([x, state], 1)).float().sigmoid().chunk(2, 1)
        step = self.candidate(torch.cat([x, reset * state], 1)).float().tanh()
        return (1 - update) * state + update * (x.float() + step)
