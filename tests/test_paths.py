import unittest
import torch
from flow.paths import build


class FlowPathTests(unittest.TestCase):
    def test_endpoints_and_velocity_for_two_images(self):
        # Use two one-pixel images with noise [-1, 0] data values [1, 1] and times [0, 1].
        # Give noise and data shape [2, 1, 1, 1] and times shape [2].
        noise = torch.tensor([[-1.0], [0.0]]).view(2, 1, 1, 1)
        images = torch.tensor([[1.0], [1.0]]).view(2, 1, 1, 1)
        times = torch.tensor([0.0, 1.0])
        x_t, target_velocity = build(noise, images, times)

        expected_x_t = torch.tensor([[[[-1.0]]], [[[1.0]]]])
        expected_velocity = torch.tensor([[[[2.0]]], [[[1.0]]]])

        torch.testing.assert_close(x_t, expected_x_t, rtol=0, atol=0)
        torch.testing.assert_close(target_velocity, expected_velocity, rtol=0, atol=0)

    def test_flow_path_interpolation(self):
        # Test interpolation for a sample case
        noise = torch.tensor([[-1.0], [0.0]]).view(2, 1, 1, 1)
        images = torch.tensor([[1.0], [1.0]]).view(2, 1, 1, 1)
        times = torch.tensor([0.5, 0.5])
        x_t, target_velocity = build(noise, images, times)

        expected_x_t = torch.tensor([[[[0.0]]], [[[0.5]]]])
        expected_velocity = torch.tensor([[[[2.0]]], [[[1.0]]]])

        torch.testing.assert_close(x_t, expected_x_t, rtol=0, atol=0)
        torch.testing.assert_close(target_velocity, expected_velocity, rtol=0, atol=0)