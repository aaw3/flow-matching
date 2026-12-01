import torch
from torch import nn
from models.embeddings import TimeClassEmbedding


def _pick_num_groups(channels: int, max_groups: int = 8) -> int:
    """Pick the largest GroupNorm group count (up to max_groups) that divides channels."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ResBlock(nn.Module):
    """Residual convolutional block conditioned on the combined time/class embedding."""

    def __init__(self, in_channels: int, out_channels: int, emb_dim: int) -> None:
        super().__init__()

        # First normalization, activation, and 3x3 convolution
        self.block1 = nn.Sequential(
            nn.GroupNorm(_pick_num_groups(in_channels), in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )

        # Project conditioning vector [B, emb_dim] to match out_channels
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, out_channels),
        )

        # Second normalization, activation, and 3x3 convolution
        self.block2 = nn.Sequential(
            nn.GroupNorm(_pick_num_groups(out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )

        # Match channel counts for the residual shortcut if needed
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        # Broadcast conditioning shift across height and width: [B, C] -> [B, C, 1, 1]
        h = h + self.cond_proj(cond)[:, :, None, None]
        h = self.block2(h)
        return h + self.skip(x)


class FlowUNet(nn.Module):
    """2-stage convolutional U-Net predicting the velocity field v(x_t, t, y)."""

    def __init__(
        self,
        channels: int,
        num_classes: int,
        base_channels: int = 64,
        emb_dim: int = 128,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # Time and class conditioning module
        self.cond_emb = TimeClassEmbedding(emb_dim=emb_dim, num_classes=num_classes)

        # Lift input image channels to base_channels
        self.in_conv = nn.Conv2d(channels, c1, kernel_size=3, padding=1)

        # Encoder: downsample H x W -> H/2 x W/2 -> H/4 x W/4
        self.enc1 = ResBlock(c1, c1, emb_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)

        self.enc2 = ResBlock(c2, c2, emb_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

        # Bottleneck at lowest spatial resolution (7x7 for MNIST, 8x8 for CIFAR-10)
        self.mid1 = ResBlock(c3, c3, emb_dim)
        self.mid2 = ResBlock(c3, c3, emb_dim)

        # Decoder: upsample back to H x W and merge encoder skip connections
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1),
        )
        self.dec2 = ResBlock(c2 * 2, c2, emb_dim)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c1, kernel_size=3, padding=1),
        )
        self.dec1 = ResBlock(c1 * 2, c1, emb_dim)

        # Final velocity projection (unbounded output; no tanh/sigmoid)
        self.out_head = nn.Sequential(
            nn.GroupNorm(_pick_num_groups(c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        times: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Compute shared conditioning vector [B, emb_dim]
        cond = self.cond_emb(times, labels)

        # Encoder pass (save skip features s1 and s2)
        h = self.in_conv(x_t)
        s1 = self.enc1(h, cond)
        h = self.down1(s1)

        s2 = self.enc2(h, cond)
        h = self.down2(s2)

        # Bottleneck pass
        h = self.mid1(h, cond)
        h = self.mid2(h, cond)

        # Decoder pass (concatenate skip connections along the channel dimension)
        h = self.up2(h)
        h = self.dec2(torch.cat([h, s2], dim=1), cond)

        h = self.up1(h)
        h = self.dec1(torch.cat([h, s1], dim=1), cond)

        return self.out_head(h)


def build_model(
    *,
    channels: int,
    num_classes: int,
    base_channels: int = 64,
    emb_dim: int = 128,
) -> FlowUNet:
    """Factory function expected by training/train.py."""
    return FlowUNet(
        channels=channels,
        num_classes=num_classes,
        base_channels=base_channels,
        emb_dim=emb_dim,
    )
