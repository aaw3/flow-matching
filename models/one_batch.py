"""Temporary model for checking one flow-matching update."""

import torch


class OneBatchModel(torch.nn.Module):
    """Temp model in place of U-Net"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(channels, channels, kernel_size=1)

    def forward(
        self, x_t: torch.Tensor, times: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        return self.conv(x_t)
