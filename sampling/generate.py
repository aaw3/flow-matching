from pathlib import Path
import torch
from torch import nn
from models.unet import build_model
from sampling.solvers import solve_ode


# Dataset image shapes (C, H, W) and class counts matching data/datasets.py
DATASET_SPECS = {
    "mnist": {"image_shape": (1, 28, 28), "num_classes": 10},
    "fashion-mnist": {"image_shape": (1, 28, 28), "num_classes": 10},
    "cifar10": {"image_shape": (3, 32, 32), "num_classes": 10},
}


def _get_model_device(model: nn.Module) -> torch.device:
    """Return the device of the model's parameters, defaulting to CPU."""
    first_param = next(model.parameters(), None)
    return first_param.device if first_param is not None else torch.device("cpu")


def sample_noise(
    num_samples: int,
    image_shape: tuple[int, int, int],
    *,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Sample standard Gaussian noise [num_samples, C, H, W].
    Uses a CPU generator when seed is set so results match across CPU and GPU.
    """
    shape = (num_samples, *image_shape)
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(shape, generator=generator, dtype=dtype)
    else:
        noise = torch.randn(shape, dtype=dtype)

    return noise.to(device)


@torch.no_grad()
def generate_images(
    model: nn.Module,
    labels: torch.Tensor | list[int] | None,
    image_shape: tuple[int, int, int] | None = None,
    *,
    method: str = "heun",
    num_steps: int = 50,
    seed: int | None = None,
    noise: torch.Tensor | None = None,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate images by integrating the learned velocity field from t=0 (noise) to t=1 (image).
    Pass either a pre-made `noise` tensor or `image_shape` (with optional `seed`).
    """
    model.eval()
    device = _get_model_device(model)

    # Convert labels to a long tensor on the model's device if provided
    label_tensor = (
        torch.as_tensor(labels, dtype=torch.long, device=device)
        if labels is not None
        else None
    )

    # Prepare starting noise x_0
    if noise is None:
        if image_shape is None or label_tensor is None:
            raise ValueError("Provide either `noise`, or both `labels` and `image_shape`.")
        x_0 = sample_noise(len(label_tensor), image_shape, seed=seed, device=device)
    else:
        x_0 = noise.to(device)
        if label_tensor is not None and len(label_tensor) != x_0.shape[0]:
            raise ValueError("Number of labels must match noise batch size.")

    # Integrate forward from t=0 to t=1
    return solve_ode(
        model,
        x_0,
        label_tensor,
        method=method,
        num_steps=num_steps,
        t_start=0.0,
        t_end=1.0,
        return_trajectory=return_trajectory,
    )


@torch.no_grad()
def invert_images(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor | list[int] | None = None,
    *,
    method: str = "heun",
    num_steps: int = 50,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Map real images back to their latent noise representation by integrating from t=1 to t=0.
    """
    model.eval()
    device = _get_model_device(model)

    x_1 = images.to(device)
    label_tensor = (
        torch.as_tensor(labels, dtype=torch.long, device=device)
        if labels is not None
        else None
    )

    # Integrate backward from t=1 to t=0
    return solve_ode(
        model,
        x_1,
        label_tensor,
        method=method,
        num_steps=num_steps,
        t_start=1.0,
        t_end=0.0,
        return_trajectory=return_trajectory,
    )


def load_model_checkpoint(
    checkpoint_path: str | Path,
    *,
    channels: int,
    num_classes: int,
    base_channels: int = 64,
    emb_dim: int = 128,
    device: torch.device | str | None = None,
    dataset: str | None = None,
) -> nn.Module:
    """
    Build a FlowUNet, load weights from a checkpoint file, and set it to eval mode.
    Handles raw state dicts as well as wrapped dicts with 'model_state_dict' or 'state_dict'.
    """
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Extract model weights (matches 'model_state' key in training/checkpoints.py)
    run_config = checkpoint.get("run_config") if isinstance(checkpoint, dict) else None
    if run_config is not None:
        if dataset is not None and run_config["dataset"] != dataset:
            raise ValueError(f"{checkpoint_path} was trained on {run_config['dataset']}, not {dataset}.")
        model_config = run_config["model_config"]
        if model_config["architecture"] != "unet":
            raise ValueError(f"Expected a U-Net export at {checkpoint_path}.")
        kwargs = model_config["kwargs"]
        if (kwargs["channels"], kwargs["num_classes"]) != (channels, num_classes):
            raise ValueError(f"Model channels or class count do not match {checkpoint_path}.")
        base_channels = kwargs["base_channels"]
        emb_dim = kwargs["emb_dim"]

    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = build_model(
        channels=channels,
        num_classes=num_classes,
        base_channels=base_channels,
        emb_dim=emb_dim,
    ).to(target_device)
    model.load_state_dict(state_dict)
    model.eval()

    return model
