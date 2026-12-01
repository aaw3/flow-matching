import unittest
import torch
from flow.loss import mse
from flow.paths import build
from models import unet
from sampling.generate import generate_images


class IntegrationTests(unittest.TestCase):
    def test_training_step_and_sampling_end_to_end(self):
        # Match the exact build_model(...) call in training/train.py
        model = unet.build_model(channels=1, num_classes=10, base_channels=8, emb_dim=16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # Snapshot one parameter before the step to confirm weights actually update
        weight = next(p for p in model.parameters() if p.requires_grad)
        weight_before = weight.detach().clone()

        # Run one Member A training step: path interpolation -> U-Net -> MSE -> backward -> step
        images = torch.rand(4, 1, 28, 28) * 2.0 - 1.0
        labels = torch.tensor([0, 1, 2, 3])
        noise = torch.randn_like(images)
        times = torch.rand(images.shape[0])

        x_t, target_velocity = build(noise, images, times)
        predicted_velocity = model(x_t, times, labels)
        loss = mse(predicted_velocity, target_velocity)

        self.assertTrue(torch.isfinite(loss).item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Confirm optimizer updated the U-Net weights
        self.assertFalse(torch.allclose(weight, weight_before))

        # Run Member B sampling using the updated model
        samples = generate_images(model, labels, (1, 28, 28), method="heun", num_steps=2, seed=0)
        self.assertEqual(samples.shape, (4, 1, 28, 28))
        self.assertTrue(torch.isfinite(samples).all())