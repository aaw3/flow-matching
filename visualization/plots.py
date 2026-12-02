import math
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from PIL import Image


def _to_display_image(image: torch.Tensor):
    """
    Convert a single image tensor [C, H, W] from [-1, 1] to a [0, 1] numpy array.
    Returns (array, cmap) where cmap is 'gray' for 1-channel images and None for RGB.
    """
    # Rescale from [-1, 1] to [0, 1] and clamp any ODE overshoot
    img = ((image.detach().cpu().float() + 1.0) / 2.0).clamp(0.0, 1.0)

    if img.shape[0] == 1:
        return img.squeeze(0).numpy(), "gray"
    if img.shape[0] == 3:
        return img.permute(1, 2, 0).numpy(), None
    raise ValueError(f"Expected 1 or 3 image channels, got {img.shape[0]}.")


def _finalize_figure(fig: plt.Figure, save_path: str | Path | None) -> plt.Figure:
    """Save figure to disk (creating parent folders if needed) and close it to free memory."""
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_image_grid(
    images: torch.Tensor,
    *,
    nrow: int = 5,
    titles: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot a batch of images [N, C, H, W] in a clean grid.
    `nrow` sets the number of images per row.
    """
    num_images = images.shape[0]
    cols = min(nrow, num_images)
    rows = math.ceil(num_images / cols)

    # squeeze=False guarantees axes is always a 2D array [rows, cols]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.0), squeeze=False)

    for idx in range(rows * cols):
        ax = axes[idx // cols][idx % cols]
        ax.axis("off")

        if idx < num_images:
            img_np, cmap = _to_display_image(images[idx])
            ax.imshow(img_np, cmap=cmap, vmin=0.0, vmax=1.0)
            if titles is not None and idx < len(titles):
                ax.set_title(titles[idx], fontsize=9)

    if title is not None:
        fig.suptitle(title, fontsize=12)

    fig.tight_layout()
    return _finalize_figure(fig, save_path)


def plot_trajectory(
    trajectory: torch.Tensor,
    times: torch.Tensor,
    *,
    num_frames: int = 8,
    row_labels: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot evenly spaced snapshots along an ODE trajectory [T, B, C, H, W].
    Each row is one sample; each column is a time step t.
    """
    total_steps, batch_size = trajectory.shape[0], trajectory.shape[1]
    k = min(num_frames, total_steps)

    # Pick k evenly spaced frame indices from start to end
    frame_indices = torch.linspace(0, total_steps - 1, steps=k).round().long().tolist()

    fig, axes = plt.subplots(batch_size, k, figsize=(k * 1.8, batch_size * 1.8), squeeze=False)

    for row in range(batch_size):
        for col, step_idx in enumerate(frame_indices):
            ax = axes[row][col]
            img_np, cmap = _to_display_image(trajectory[step_idx, row])
            ax.imshow(img_np, cmap=cmap, vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])

            # Show time values along the top row
            if row == 0:
                ax.set_title(f"t = {times[step_idx].item():.2f}", fontsize=9)

            # Show optional sample/class labels along the left column
            if col == 0 and row_labels is not None and row < len(row_labels):
                ax.set_ylabel(row_labels[row], fontsize=9)

    if title is not None:
        fig.suptitle(title, fontsize=12)

    fig.tight_layout()
    return _finalize_figure(fig, save_path)


def plot_comparison_rows(
    rows: Sequence[torch.Tensor],
    row_labels: Sequence[str],
    *,
    col_labels: Sequence[str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Compare multiple conditions side by side (e.g., Euler vs. Heun, epochs, or ODE inversion).
    Each entry in `rows` is a tensor [B, C, H, W] with the same batch size B.
    """
    if len(rows) != len(row_labels):
        raise ValueError("Number of image rows must match number of row_labels.")

    num_rows = len(rows)
    num_cols = rows[0].shape[0]

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 1.8, num_rows * 1.8), squeeze=False)

    for r, (row_images, label) in enumerate(zip(rows, row_labels)):
        if row_images.shape[0] != num_cols:
            raise ValueError("All rows must contain the same number of images.")

        for c in range(num_cols):
            ax = axes[r][c]
            img_np, cmap = _to_display_image(row_images[c])
            ax.imshow(img_np, cmap=cmap, vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])

            if r == 0 and col_labels is not None and c < len(col_labels):
                ax.set_title(col_labels[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(label, fontsize=9)

    if title is not None:
        fig.suptitle(title, fontsize=12)

    fig.tight_layout()
    return _finalize_figure(fig, save_path)


def save_trajectory_gif(
    trajectories: Sequence[torch.Tensor],
    times: torch.Tensor,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    *,
    save_path: Path,
) -> None:
    """Animate up to twelve aligned time points from one or more trajectories."""
    indices = torch.linspace(0, len(times) - 1, steps=min(12, len(times))).round().long()
    frames = []
    for index in indices.tolist():
        figure = plot_comparison_rows(
            [trajectory[index] for trajectory in trajectories],
            row_labels,
            col_labels=col_labels,
            title=f"Sampling time t = {times[index].item():.2f}",
        )
        try:
            with BytesIO() as buffer:
                figure.savefig(buffer, format="png", dpi=90)
                buffer.seek(0)
                with Image.open(buffer) as frame:
                    frames.append(frame.convert("RGB"))
        finally:
            plt.close(figure)

    durations = [140] * len(frames)
    durations[-1] = 900
    frames[0].save(save_path, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0)


def plot_loss_curves(
    train_losses: Sequence[float],
    val_losses: Sequence[float] | None = None,
    *,
    epochs: Sequence[int] | None = None,
    title: str = "Flow Matching Loss",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot training (and optional validation) MSE loss across epochs."""
    if epochs is None:
        epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(epochs, train_losses, marker="o", label="Train MSE")

    if val_losses is not None:
        ax.plot(epochs, val_losses, marker="s", label="Validation MSE")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return _finalize_figure(fig, save_path)
