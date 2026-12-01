import math
import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Map scalar times t in [0, 1] to a fixed sinusoidal feature vector."""

    def __init__(self, dim: int, time_scale: float = 1000.0) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError("Sinusoidal embedding dimension must be a positive even integer.")

        self.dim = dim
        self.time_scale = time_scale

        # Precompute geometrically spaced frequencies from 1.0 down to 1e-4
        half_dim = dim // 2
        exponent = torch.arange(half_dim, dtype=torch.float32) / max(half_dim - 1, 1)
        freqs = torch.exp(-math.log(10000.0) * exponent)

        # Register as a buffer so frequencies move to CPU/GPU with the model
        self.register_buffer("freqs", freqs)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        """
        Args:
            times: 1D tensor of shape [B] with values in [0, 1].
        Returns:
            Tensor of shape [B, dim].
        """
        # Scale t to [0, 1000] and multiply by each frequency: [B, 1] * [1, dim/2] -> [B, dim/2]
        angles = times[:, None].float() * self.time_scale * self.freqs[None, :]

        # Concatenate sin and cos features along the last dimension -> [B, dim]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class TimeClassEmbedding(nn.Module):
    """Combine sinusoidal time embeddings and learned class embeddings into one vector."""

    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()

        # Lift scalar time into sinusoidal features, then project with a 2-layer MLP
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(emb_dim, time_scale=time_scale),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        # Learnable lookup table mapping integer class labels (0..num_classes-1) to [emb_dim]
        self.class_emb = nn.Embedding(num_classes, emb_dim)

    def forward(
        self,
        times: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            times: Tensor of shape [B] with float values in [0, 1].
            labels: Optional tensor of shape [B] with integer class indices.
        Returns:
            Combined conditioning tensor of shape [B, emb_dim].
        """
        cond = self.time_mlp(times)

        # Add class embedding if labels are provided (supports unconditional mode if None)
        if labels is not None:
            cond = cond + self.class_emb(labels)

        return cond