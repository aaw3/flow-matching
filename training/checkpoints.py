import torch
from pathlib import Path

def load_checkpoint(checkpoint_path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    """Load model and optimizer state from a checkpoint file."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    start_epoch = checkpoint['epoch'] + 1
    print(f"Resuming training from epoch {start_epoch + 1}.")
    return start_epoch

def save_checkpoint(checkpoint_path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int) -> None:
    """Save model and optimizer state to a checkpoint file."""
    checkpoint = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved at epoch {epoch + 1}.")