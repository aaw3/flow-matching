import torch

def _interpolate(noise: torch.Tensor, images: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    Interpolate between noise and images using the given weights.
    t0 (pure noise) -> t1 (clean image)

    Args:
        noise (torch.Tensor) [B, C, H, W]: The initial noise tensor.
        images (torch.Tensor) [B, C, H, W]: The target image tensor.
        weights (torch.Tensor) [B, 1, 1, 1]: A tensor of weights for interpolation.
    """

    # xt = (1 - t) * x0 + t * x1
    return (1 - weights) * noise + weights * images

def build(noise: torch.Tensor, images: torch.Tensor, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build a flow path from noise to images over time.

    Args:
        noise (torch.Tensor) [B, C, H, W]: The initial noise tensor.
        images (torch.Tensor) [B, C, H, W]: The target image tensor.
        times (torch.Tensor) [B]: A tensor of time steps.

    Returns:
        (torch.Tensor [B, C, H, W], torch.Tensor [B, C, H, W]): A tuple containing the flow path and the corresponding time steps.
    """

    weights = times[:, None, None, None]  # [B, 1, 1, 1]
    x_t = _interpolate(noise, images, weights)
    target_velocity = images - noise # difference between images and noise

    return x_t, target_velocity

