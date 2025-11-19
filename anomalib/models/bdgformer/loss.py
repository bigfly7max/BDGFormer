from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

class BdgformerLoss(nn.Module):
    def __init__(self, temperature, loss_info, sub_dim) -> None:
        super().__init__()

    def forward(self, input: Tensor, output: Tensor, epoch) -> Tensor:
        input= input.view(input.shape[0], -1, 1)
        loss = 1-F.cosine_similarity(input.squeeze(), output.squeeze(), dim=-1)
        return torch.sum(loss)