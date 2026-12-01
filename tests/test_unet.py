import unittest
import torch
from models.unet import build_model


class UNetTests(unittest.TestCase):
    def test_mnist_forward_shape(self):
        # Use small base_channels so unit tests run fast on CPU
        model = build_model(channels=1, num_classes=10, base_channels=16, emb_dim=32)
        x_t = torch.randn(4, 1, 28, 28)
        times = torch.rand(4)
        labels = torch.tensor([0, 3, 7, 9])

        out = model(x_t, times, labels)

        self.assertEqual(out.shape, (4, 1, 28, 28))
        self.assertTrue(torch.isfinite(out).all())

    def test_cifar10_forward_shape(self):
        model = build_model(channels=3, num_classes=10, base_channels=16, emb_dim=32)
        x_t = torch.randn(4, 3, 32, 32)
        times = torch.rand(4)
        labels = torch.tensor([1, 2, 5, 8])

        out = model(x_t, times, labels)

        self.assertEqual(out.shape, (4, 3, 32, 32))
        self.assertTrue(torch.isfinite(out).all())

    def test_conditioning_changes_output(self):
        model = build_model(channels=1, num_classes=10, base_channels=16, emb_dim=32)
        model.eval()
        x_t = torch.randn(2, 1, 28, 28)

        # Different times with the same image and labels should give different velocities
        out_t0 = model(x_t, torch.tensor([0.1, 0.1]), torch.tensor([2, 2]))
        out_t1 = model(x_t, torch.tensor([0.9, 0.9]), torch.tensor([2, 2]))
        self.assertFalse(torch.allclose(out_t0, out_t1))

        # Different labels with the same image and time should give different velocities
        out_y0 = model(x_t, torch.tensor([0.5, 0.5]), torch.tensor([0, 0]))
        out_y1 = model(x_t, torch.tensor([0.5, 0.5]), torch.tensor([5, 5]))
        self.assertFalse(torch.allclose(out_y0, out_y1))

    def test_backward_pass_produces_finite_gradients(self):
        model = build_model(channels=1, num_classes=10, base_channels=16, emb_dim=32)
        x_t = torch.randn(2, 1, 28, 28)
        times = torch.rand(2)
        labels = torch.tensor([4, 6])

        # Simulate a single MSE loss step
        pred = model(x_t, times, labels)
        loss = pred.pow(2).mean()
        loss.backward()

        for param in model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())