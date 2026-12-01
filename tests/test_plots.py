import tempfile
import unittest
from pathlib import Path
import matplotlib

# Use a non-interactive backend so tests run cleanly without a display window
matplotlib.use("Agg")

import torch
from visualization.plots import (
    plot_comparison_rows,
    plot_image_grid,
    plot_loss_curves,
    plot_trajectory,
)


class PlotTests(unittest.TestCase):
    def test_plot_image_grid_saves_grayscale_and_rgb(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            mnist_path = Path(tmp_dir) / "mnist_grid.png"
            cifar_path = Path(tmp_dir) / "cifar_grid.png"

            plot_image_grid(
                torch.randn(6, 1, 28, 28),
                nrow=3,
                titles=[f"Class {i}" for i in range(6)],
                title="MNIST Grid",
                save_path=mnist_path,
            )
            plot_image_grid(
                torch.randn(4, 3, 32, 32),
                nrow=2,
                title="CIFAR-10 Grid",
                save_path=cifar_path,
            )

            self.assertTrue(mnist_path.exists() and mnist_path.stat().st_size > 0)
            self.assertTrue(cifar_path.exists() and cifar_path.stat().st_size > 0)

    def test_plot_trajectory_saves_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "trajectory.png"
            traj = torch.randn(11, 3, 1, 28, 28)
            times = torch.linspace(0.0, 1.0, 11)

            plot_trajectory(
                traj,
                times,
                num_frames=6,
                row_labels=["Digit 0", "Digit 5", "Digit 9"],
                title="Generation Trajectory",
                save_path=out_path,
            )

            self.assertTrue(out_path.exists() and out_path.stat().st_size > 0)

    def test_plot_comparison_rows_saves_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "comparison.png"
            rows = [torch.randn(4, 1, 28, 28), torch.randn(4, 1, 28, 28)]

            plot_comparison_rows(
                rows,
                row_labels=["Euler (20)", "Heun (10)"],
                col_labels=["Seed 0", "Seed 1", "Seed 2", "Seed 3"],
                title="Solver Comparison",
                save_path=out_path,
            )

            self.assertTrue(out_path.exists() and out_path.stat().st_size > 0)

    def test_plot_loss_curves_saves_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "loss.png"
            plot_loss_curves(
                train_losses=[0.9, 0.5, 0.3],
                val_losses=[0.95, 0.55, 0.35],
                save_path=out_path,
            )

            self.assertTrue(out_path.exists() and out_path.stat().st_size > 0)