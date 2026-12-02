from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

class CheckpointSplitMismatch(ValueError):
    """The saved data split differs from the requested split."""


def save_state(path: Path, state: dict) -> None:
    """Replace the saved state only after the new file has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.close()
            temporary_path.replace(path)
        finally:
            stream.close()
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    split_seed: int,
    val_fraction: float,
    run_config: dict | None = None,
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

    saved_config = checkpoint.get("run_config")
    if run_config is not None and saved_config is not None:
        saved_config.setdefault("val_batch_size", saved_config.get("batch_size"))
        if saved_config != run_config:
            raise CheckpointSplitMismatch(
                f"Cannot resume from {checkpoint_path}: run settings differ.\n"
                f"Saved: {saved_config}\nRequested: {run_config}\n"
                "Use the saved settings or choose a new checkpoint directory."
            )

    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    return checkpoint['epoch'] + 1

def save_checkpoint(
    checkpoint_path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
    epoch: int, *, split_seed: int, val_fraction: float, run_config: dict | None = None,
) -> None:
    """Save model and optimizer state to a checkpoint file."""
    checkpoint = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
        'split_seed': split_seed,
        'val_fraction': val_fraction,
        'run_config': run_config,
    }
    save_state(checkpoint_path, checkpoint)
    print(f"Checkpoint saved at epoch {epoch + 1}.")
