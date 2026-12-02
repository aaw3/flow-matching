import argparse
from pathlib import Path
import matplotlib

# Use a non-interactive backend so figures save cleanly on headless cluster nodes
matplotlib.use("Agg")

import torch
from data.datasets import load_dataset
from models.unet import build_model
from sampling.generate import (
    DATASET_SPECS,
    generate_images,
    invert_images,
    load_model_checkpoint,
    sample_noise,
)
from visualization.plots import (
    plot_comparison_rows,
    plot_image_grid,
    plot_trajectory,
    save_trajectory_gif,
)


def parse_args():
    """Parse command line arguments matching training/train.py conventions."""
    parser = argparse.ArgumentParser(description="Run flow-matching sampling and visualization experiments.")
    parser.add_argument("--dataset", type=str, default="mnist", choices=list(DATASET_SPECS.keys()))
    parser.add_argument("--model", "--checkpoint", type=Path,
                        help="Path to a trained model export or checkpoint (.pt).")
    parser.add_argument("--epoch-checkpoints", type=str, nargs="*", default=None,
                        help="Optional list of checkpoint paths to compare across training epochs.")
    parser.add_argument("--data-dir", type=str, default="./data_cache")
    parser.add_argument("--output-dir", type=str, default="./outputs/dry_run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                        help="Sampling device. Auto tries CUDA, then MPS, then CPU.")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--fast", action="store_true",
                        help="Use fewer ODE steps (and smaller model in dry-run) for quick local checks.")
    parser.add_argument("--gifs", action="store_true",
                        help="Save compact sampling and solver animations alongside the PNGs.")
    return parser.parse_args()


def _select_device(requested: str) -> torch.device:
    available = {
        "cuda": torch.cuda.is_available,
        "mps": torch.backends.mps.is_available,
    }
    if requested == "auto":
        return torch.device(next((name for name, check in available.items() if check()), "cpu"))
    if requested in available and not available[requested]():
        raise SystemExit(f"Requested device '{requested}' is unavailable. Use --device auto or --device cpu.")
    return torch.device(requested)


def _load_or_init_model(args, channels: int, num_classes: int, device: torch.device):
    """Load a trained checkpoint if provided; otherwise build an untrained model for a dry run."""
    if args.model is not None:
        return load_model_checkpoint(
            args.model,
            channels=channels,
            num_classes=num_classes,
            base_channels=args.base_channels,
            emb_dim=args.emb_dim,
            device=device,
            dataset=args.dataset,
        )

    # Dry-run mode: use a tiny U-Net when --fast is set so CPU testing takes seconds
    base_ch = 16 if args.fast else args.base_channels
    emb_dim = 32 if args.fast else args.emb_dim
    print("No --model provided; running in dry-run mode with an untrained U-Net.")
    model = build_model(
        channels=channels,
        num_classes=num_classes,
        base_channels=base_ch,
        emb_dim=emb_dim,
    ).to(device)
    model.eval()
    return model


def main():
    args = parse_args()
    device = _select_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = DATASET_SPECS[args.dataset]
    image_shape = spec["image_shape"]
    channels = image_shape[0]
    num_classes = spec["num_classes"]

    model = _load_or_init_model(args, channels, num_classes, device)
    default_steps = 4 if args.fast else 25
    print(f"Running experiments on {args.dataset} using {device} -> saving to {out_dir}")

    # 1. Class-conditioned grid (one generated image per class 0..9)
    all_labels = list(range(num_classes))
    class_imgs = generate_images(
        model, all_labels, image_shape, method="heun", num_steps=default_steps, seed=args.seed
    )
    plot_image_grid(
        class_imgs,
        nrow=5,
        titles=[f"Class {c}" for c in all_labels],
        title=f"{args.dataset} — Generated Samples by Class",
        save_path=out_dir / "class_grid.png",
    )

    # 2. Seed comparison (same class generated from 5 different random seeds)
    seeds = [args.seed + i for i in range(5)]
    seed_imgs = torch.cat(
        [
            generate_images(model, [0], image_shape, method="heun", num_steps=default_steps, seed=s)
            for s in seeds
        ],
        dim=0,
    )
    plot_image_grid(
        seed_imgs,
        nrow=5,
        titles=[f"Seed {s}" for s in seeds],
        title=f"{args.dataset} — Class 0 Across Seeds",
        save_path=out_dir / "seed_comparison.png",
    )

    # 3. Optional: same starting noise integrated under all 10 class labels
    shared_noise = sample_noise(1, image_shape, seed=args.seed, device=device).repeat(num_classes, 1, 1, 1)
    shared_imgs = generate_images(
        model, all_labels, method="heun", num_steps=default_steps, noise=shared_noise
    )
    plot_image_grid(
        shared_imgs,
        nrow=5,
        titles=[f"Class {c}" for c in all_labels],
        title=f"{args.dataset} — Same Noise Seed Across Classes",
        save_path=out_dir / "same_noise_all_classes.png",
    )

    # 4. Noise-to-image trajectory visualization (t = 0.0 -> 1.0)
    traj_labels = [0, 3, 6, 9]
    _, traj, times = generate_images(
        model,
        traj_labels,
        image_shape,
        method="heun",
        num_steps=default_steps,
        seed=args.seed,
        return_trajectory=True,
    )
    plot_trajectory(
        traj,
        times,
        num_frames=min(8, default_steps + 1),
        row_labels=[f"Class {c}" for c in traj_labels],
        title=f"{args.dataset} — Generation Trajectory",
        save_path=out_dir / "trajectory.png",
    )
    if args.gifs:
        save_trajectory_gif(
            [traj], times, ["Heun"], [f"Class {c}" for c in traj_labels],
            save_path=out_dir / "trajectory.gif",
        )

    # 5. Euler vs. Heun comparison (compute-matched by Number of Function Evaluations)
    comp_labels = [0, 2, 4, 6, 8]
    comp_noise = sample_noise(len(comp_labels), image_shape, seed=args.seed, device=device)
    configs = (
        [("euler", 2), ("heun", 1), ("euler", 4), ("heun", 2)]
        if args.fast
        else [("euler", 10), ("heun", 5), ("euler", 20), ("heun", 10), ("heun", 25)]
    )

    solver_rows = []
    solver_labels = []
    solver_trajectories = []
    matched_steps = 2 if args.fast else 10
    for method, steps in configs:
        nfe = steps if method == "euler" else 2 * steps
        animate = args.gifs and nfe == 2 * matched_steps
        result = generate_images(model, comp_labels, method=method, num_steps=steps,
                                 noise=comp_noise, return_trajectory=animate)
        if isinstance(result, tuple):
            imgs, trajectory, _ = result
            stride = 2 if method == "euler" else 1
            solver_trajectories.append(trajectory[::stride, :3].cpu())
        else:
            imgs = result
        solver_rows.append(imgs)
        solver_labels.append(f"{method.title()} ({steps} steps / {nfe} NFE)")

    plot_comparison_rows(
        solver_rows,
        row_labels=solver_labels,
        col_labels=[f"Class {c}" for c in comp_labels],
        title=f"{args.dataset} — Euler vs. Heun Comparison",
        save_path=out_dir / "solver_comparison.png",
    )
    if args.gifs:
        save_trajectory_gif(
            solver_trajectories, torch.linspace(0, 1, matched_steps + 1),
            [f"Euler ({2 * matched_steps} steps)", f"Heun ({matched_steps} steps)"],
            [f"Class {c}" for c in comp_labels[:3]],
            save_path=out_dir / "solver_comparison.gif",
        )

    # 6. Optional: ODE inversion round-trip (Real -> Latent Noise -> Reconstructed)
    test_dataset = load_dataset(args.dataset, args.data_dir, train=False, download=True)
    real_imgs = torch.stack([test_dataset[i][0] for i in range(5)], dim=0)
    real_labels = [test_dataset[i][1] for i in range(5)]

    latent = invert_images(model, real_imgs, real_labels, method="heun", num_steps=default_steps)
    reconstructed = generate_images(model, real_labels, method="heun", num_steps=default_steps, noise=latent)

    plot_comparison_rows(
        [real_imgs, latent, reconstructed],
        row_labels=["Original", "Inverted Latent", "Reconstructed"],
        col_labels=[f"Class {c}" for c in real_labels],
        title=f"{args.dataset} — ODE Inversion Round-Trip",
        save_path=out_dir / "ode_inversion.png",
    )

    # 7. Optional: Epoch progression (when multiple epoch checkpoints are passed)
    if args.epoch_checkpoints:
        epoch_labels = [0, 2, 4, 6, 8]
        epoch_noise = sample_noise(len(epoch_labels), image_shape, seed=args.seed, device=device)
        epoch_rows = []
        row_names = []

        for ckpt_path in args.epoch_checkpoints:
            ckpt_model = load_model_checkpoint(
                ckpt_path,
                channels=channels,
                num_classes=num_classes,
                base_channels=args.base_channels,
                emb_dim=args.emb_dim,
                device=device,
                dataset=args.dataset,
            )
            imgs = generate_images(
                ckpt_model, epoch_labels, method="heun", num_steps=default_steps, noise=epoch_noise
            )
            epoch_rows.append(imgs)
            row_names.append(Path(ckpt_path).stem)

        plot_comparison_rows(
            epoch_rows,
            row_labels=row_names,
            col_labels=[f"Class {c}" for c in epoch_labels],
            title=f"{args.dataset} — Progress Across Epochs",
            save_path=out_dir / "epoch_progression.png",
        )

    print("All figures saved successfully.")


if __name__ == "__main__":
    main()
