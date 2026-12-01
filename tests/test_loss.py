import unittest
import torch
from flow.loss import mse


class FlowLossTests(unittest.TestCase):
    def test_mse_loss(self):
        # Test MSE loss function with known input/output
        predicted_velocities = torch.tensor([[[[1.0]]], [[[2.0]]]])
        target_velocities = torch.tensor([[[[1.0]]], [[[3.0]]]])
        expected_loss = torch.tensor(0.5)  # ((1-1)^2 + (2-3)^2) / 2 = (0 + 1)

        loss = mse(predicted_velocities, target_velocities)

        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=1e-6)