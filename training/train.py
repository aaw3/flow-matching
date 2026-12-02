import argparse
import csv
from time import perf_counter
import torch
from pathlib import Path
from data.datasets import load_dataset, split_dataset, get_dataset_info, DATASET_CLASSES
from flow.paths import build
from flow.loss import mse
from training.checkpoints import (
    CheckpointSplitMismatch,
    load_checkpoint,
    save_checkpoint,
    save_state,
)
from training.sweep_defaults import training_run_dir
from models.unet import build_model
from visualization.plots import plot_loss_curves


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Training script for image datasets.")
    
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_CLASSES.keys(),
                        help="Name of the dataset to use.")
    parser.add_argument("--data-dir", type=str, default="./data_cache",
                        help="Directory where the dataset is stored or will be downloaded.")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Training batch size.")
    parser.add_argument("--val-batch-size", type=int,
                        help="Validation batch size. Defaults to the training batch size.")
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="Fraction of the dataset to use for validation.")
    parser.add_argument("--random-seed", type=int, default=0,
                        help="Random seed for reproducibility.")
    parser.add_argument("--num-epochs", type=int, default=10,
                        help="Number of epochs to train the model.")
    parser.add_argument("--learning-rate", type=float, default=0.001,
                        help="Learning rate for the optimizer.")
    parser.add_argument("--info", action="store_true",
                        help="Print dataset information and sample image details.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"),
                        help="Directory to save model checkpoints.")
    parser.add_argument("--checkpoint-interval", type=int, default=1,
                        help="Interval (in epochs) to save model checkpoints.")
    parser.add_argument("--resume", action="store_true",
                        help="Checkpoint to resuume training from.")
    parser.add_argument("--split-seed", type=int, default=0,
                        help="Random seed for dataset splitting.")
    
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Root directory for model exports and metrics.")
    parser.add_argument("--export-epochs", type=int, nargs="+", default=[],
                        help="Completed epochs to preserve as numbered model exports.")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=128)
    args = parser.parse_args()
    if args.val_batch_size is not None and args.val_batch_size < 1:
        parser.error("--val-batch-size must be positive.")
    if any(epoch < 1 or epoch > args.num_epochs for epoch in args.export_epochs):
        parser.error("--export-epochs must be between 1 and --num-epochs.")
    return args

def compute_flow_loss(model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    noise = torch.randn(images.shape, device=images.device, dtype=images.dtype, generator=generator)

    times = torch.rand(images.shape[0], device=images.device, dtype=images.dtype, generator=generator)

    x_t, target_velocity = build(noise, images, times)
    predicted_velocity = model(x_t, times, labels)

    return mse(predicted_velocity, target_velocity)

def main():
    args = parse_args()

    torch.manual_seed(args.random_seed)

    # Check if a CUDA device is available
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    print(f"Using device: {device}")

    # Load the dataset
    dataset = load_dataset(args.dataset, args.data_dir, train=True, download=True)

    info = get_dataset_info(dataset)

    if args.info:
        print(f"Dataset: {args.dataset}")
        print(f"Image dimensions: {info.channels} channels, {info.height} height, {info.width} width")
        print(f"Number of classes: {info.num_classes}")
        print(f"Class names: {info.class_names}")

    # Split the dataset into training and validation sets
    train_dataset, val_dataset = split_dataset(dataset, val_fraction=args.val_fraction, random_seed=args.split_seed)

    train_rng = torch.Generator(device=device).manual_seed(args.random_seed)

    # enable shuffling - reduce order bias
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    # disable shuffing - deterministic sample ordering for validation
    val_batch_size = args.val_batch_size or args.batch_size
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False)

    # Define the model and optimizer
    model_kwargs = {
        "channels": info.channels,
        "num_classes": info.num_classes,
        "base_channels": args.base_channels,
        "emb_dim": args.emb_dim,
    }
    run_config = {
        "dataset": args.dataset,
        "image_shape": info.image_shape,
        "random_seed": args.random_seed,
        "batch_size": args.batch_size,
        "val_batch_size": val_batch_size,
        "learning_rate": args.learning_rate,
        "split_seed": args.split_seed,
        "val_fraction": args.val_fraction,
        "model_config": {"architecture": "unet", "kwargs": model_kwargs},
    }
    model = build_model(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    # Example model
    # model = OneBatchModel(channels=info.channels).to(device)

    start_epoch = 0
    run_dir = training_run_dir(args.dataset, args.batch_size, args.random_seed)
    checkpoint_path = args.checkpoint_dir / run_dir / "checkpoint.pt"
    output_dir = args.output_dir / run_dir

    print("Starting training with the following parameters:")
    print(f"  - Device: {device}")
    print(f"  - Model: {model}")
    print(f"  - Optimizer: {optimizer}")
    print(f"  - Learning rate: {args.learning_rate}")
    print(f"  - Number of epochs: {args.num_epochs}")
    print(f"  - Split seed: {args.split_seed}")
    print(f"  - Random seed: {args.random_seed}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Checkpoint directory: {args.checkpoint_dir}")
    print(f"  - Checkpoint file: {checkpoint_path}")


    if args.resume:
        if checkpoint_path.is_file():
            try:
                start_epoch = load_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    split_seed=args.split_seed,
                    val_fraction=args.val_fraction,
                    run_config=run_config,
                )
            except CheckpointSplitMismatch as error:
                raise SystemExit(str(error)) from None
            if start_epoch >= args.num_epochs:
                return
            print(f"Resuming training from epoch {start_epoch + 1}.")
        else:
            print(f"Checkpoint file {checkpoint_path} does not exist. Starting training from scratch.")

    if start_epoch >= args.num_epochs:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    history: list[tuple[int, float, float, float]] = []
    if start_epoch and metrics_path.is_file():
        with metrics_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["epoch"]) <= start_epoch:
                    history.append((int(row["epoch"]), float(row["train_mse"]),
                                    float(row["val_mse"]), float(row["seconds"])))
    with metrics_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_mse", "val_mse", "seconds"))
        writer.writerows(history)

    for epoch in range(start_epoch, args.num_epochs):
        epoch_started = perf_counter()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            loss = compute_flow_loss(model, images, labels, train_rng)
            
            if not torch.isfinite(loss).item():
                raise RuntimeError("training loss must be finite.")
            
            loss.backward()
            optimizer.step()

                    

            # Sum running loss
            running_loss += loss.item() * images.size(0)
        
        epoch_loss = running_loss / len(train_dataset)
        
        model.eval()

        val_rng = torch.Generator(device=device).manual_seed(0)

        with torch.no_grad():
            val_sum_loss = 0.0
            val_examples = 0

            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                loss = compute_flow_loss(model, images, labels, val_rng)

                if not torch.isfinite(loss).item():
                    raise RuntimeError("validation loss must be finite.")
                
                val_sum_loss += loss.item() * images.size(0)
                val_examples += images.size(0)


        val_loss = val_sum_loss / val_examples
        elapsed = perf_counter() - epoch_started

        
        print(
        f"Epoch {epoch + 1}/{args.num_epochs} "
        f"| train MSE: {epoch_loss:.4f} | val MSE: {val_loss:.4f} | {elapsed:.1f}s",
        flush=True,
        )

        # Save checkpoint
        completed_epoch = epoch + 1
        metrics = (completed_epoch, epoch_loss, val_loss, elapsed)
        history.append(metrics)
        with metrics_path.open("a", newline="") as stream:
            csv.writer(stream).writerow(metrics)

        if completed_epoch in args.export_epochs or completed_epoch == args.num_epochs:
            filename = f"model_epoch_{completed_epoch:03d}.pt" if completed_epoch in args.export_epochs else "model.pt"
            model_path = output_dir / filename
            save_state(model_path, {
                "model_state": model.state_dict(),
                "completed_epoch": completed_epoch,
                "run_config": run_config,
            })
            print(f"Saved model weights to {model_path}")

        if args.checkpoint_interval > 0 and (completed_epoch % args.checkpoint_interval == 0 or completed_epoch == args.num_epochs):
            save_checkpoint(checkpoint_path, model, optimizer, epoch,
                            split_seed=args.split_seed, val_fraction=args.val_fraction,
                            run_config=run_config)

    epochs, train_losses, val_losses, _ = zip(*history)
    graph_path = output_dir / "loss_curves.png"
    plot_loss_curves(train_losses, val_losses, epochs=epochs, save_path=graph_path)
    print(f"Saved loss graph to {graph_path}")


# entry point
if __name__ == "__main__":
    main()
