import torch

def mse(predicted_velocities: torch.Tensor, target_velocities: torch.Tensor) -> torch.Tensor:
    """Compute the mean squared error between predicted and target velocities."""
    return torch.mean((predicted_velocities - target_velocities) ** 2)