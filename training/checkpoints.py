import torch
from pathlib import Path

class CheckpointSplitMismatch(ValueError):
    """The saved data split differs from the requested split."""


def load_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    split_seed: int,
    val_fraction: float,
) -> int:
    """Load model and optimizer state from a checkpoint file."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    saved_seed = checkpoint.get("split_seed")
    saved_fraction = checkpoint.get("val_fraction")
    if (saved_seed, saved_fraction) != (split_seed, val_fraction):
        seed_display = "unknown" if saved_seed is None else str(saved_seed)
        fraction_display = "unknown" if saved_fraction is None else str(saved_fraction)
        raise CheckpointSplitMismatch(
            f"Cannot resume from {checkpoint_path}: data split settings differ.\n\n"
            f"{'Setting':<22}{'Saved':>12}{'Requested':>12}\n"
            f"{'Split seed':<22}{seed_display:>12}{split_seed:>12}\n"
            f"{'Validation fraction':<22}{fraction_display:>12}{str(val_fraction):>12}\n\n"
            "Use the saved split settings to resume.\n"
            "For a fresh run that keeps this checkpoint, remove --resume and choose a new --checkpoint-dir.\n"
            "To replace this checkpoint on the next save, remove --resume and keep the same --checkpoint-dir."
        )

    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    return checkpoint['epoch'] + 1

def save_checkpoint(checkpoint_path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, *, split_seed: int, val_fraction: float) -> None:
    """Save model and optimizer state to a checkpoint file."""
    checkpoint = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
        'split_seed': split_seed,
        'val_fraction': val_fraction,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved at epoch {epoch + 1}.")
