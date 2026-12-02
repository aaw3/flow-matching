"""Shared settings and run paths for the training and archive sweeps."""

from pathlib import Path

DEFAULT_DATASETS = ("mnist", "fashion-mnist", "cifar10")
DEFAULT_BATCH_SIZES = (32, 64, 128)
DEFAULT_RANDOM_SEEDS = (0, 42)
DEFAULT_EXPORT_EPOCHS = (1, 5, 10)


def training_run_dir(dataset: str, batch_size: int, random_seed: int) -> Path:
    """Return the relative directory shared by a run's checkpoints and outputs."""
    return Path(f"{dataset}-bs{batch_size}") / str(random_seed)
