import tempfile
import unittest
from pathlib import Path
import torch
from models.unet import build_model
from sampling.generate import (
    DATASET_SPECS,
    generate_images,
    invert_images,
    load_model_checkpoint,
    sample_noise,
)


class GenerateTests(unittest.TestCase):
    def setUp(self):
        # Small U-Net so unit tests run quickly on CPU
        self.model = build_model(channels=1, num_classes=10, base_channels=8, emb_dim=16)

    def test_sample_noise_reproducibility(self):
        shape = DATASET_SPECS["mnist"]["image_shape"]
        n1 = sample_noise(4, shape, seed=42)
        n2 = sample_noise(4, shape, seed=42)
        n3 = sample_noise(4, shape, seed=99)

        self.assertEqual(n1.shape, (4, 1, 28, 28))
        torch.testing.assert_close(n1, n2)
        self.assertFalse(torch.allclose(n1, n3))

    def test_generate_images_with_seed_is_reproducible(self):
        labels = [0, 1, 2, 3]
        shape = (1, 28, 28)

        out1 = generate_images(self.model, labels, shape, method="euler", num_steps=3, seed=7)
        out2 = generate_images(self.model, labels, shape, method="euler", num_steps=3, seed=7)

        self.assertEqual(out1.shape, (4, 1, 28, 28))
        self.assertTrue(torch.isfinite(out1).all())
        torch.testing.assert_close(out1, out2)

    def test_generate_images_same_noise_different_classes(self):
        # Repeat one noise sample across 3 different class labels
        single_noise = sample_noise(1, (1, 28, 28), seed=123)
        shared_noise = single_noise.repeat(3, 1, 1, 1)
        labels = [0, 5, 9]

        out = generate_images(self.model, labels, method="heun", num_steps=2, noise=shared_noise)

        self.assertEqual(out.shape, (3, 1, 28, 28))
        self.assertFalse(torch.allclose(out[0], out[1]))

    def test_invert_images_returns_latent_and_trajectory(self):
        images = torch.randn(2, 1, 28, 28)
        labels = [4, 8]

        latent, traj, times = invert_images(
            self.model, images, labels, method="euler", num_steps=4, return_trajectory=True
        )

        self.assertEqual(latent.shape, (2, 1, 28, 28))
        self.assertEqual(traj.shape, (5, 2, 1, 28, 28))
        self.assertAlmostEqual(times[0].item(), 1.0)
        self.assertAlmostEqual(times[-1].item(), 0.0)

    def test_load_model_checkpoint_handles_raw_and_wrapped_dicts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_path = Path(tmp_dir) / "raw.pt"
            wrapped_path = Path(tmp_dir) / "wrapped.pt"

            torch.save(self.model.state_dict(), raw_path)
            torch.save(
                {
                    "model_state": self.model.state_dict(),
                    "epoch": 5,
                    "split_seed": 0,
                    "val_fraction": 0.1,
                },
                wrapped_path,
            )

            loaded_raw = load_model_checkpoint(
                raw_path, channels=1, num_classes=10, base_channels=8, emb_dim=16, device="cpu"
            )
            loaded_wrapped = load_model_checkpoint(
                wrapped_path, channels=1, num_classes=10, base_channels=8, emb_dim=16, device="cpu"
            )

            # Loaded models should produce identical outputs to the original
            x = torch.randn(2, 1, 28, 28)
            t = torch.tensor([0.2, 0.8])
            y = torch.tensor([1, 6])

            self.model.eval()
            with torch.no_grad():
                expected = self.model(x, t, y)
                torch.testing.assert_close(loaded_raw(x, t, y), expected)
                torch.testing.assert_close(loaded_wrapped(x, t, y), expected)