import math
import unittest
import torch
from models.unet import build_model
from sampling.solvers import euler_solve, heun_solve, solve_ode


def _decay_velocity(x: torch.Tensor, times: torch.Tensor, labels: torch.Tensor | None) -> torch.Tensor:
    """Analytical toy ODE: dx/dt = -x, with exact solution x(t) = x(0) * exp(-t)."""
    return -x


class SolverTests(unittest.TestCase):
    def test_convergence_rates_on_analytical_ode(self):
        x0 = torch.ones(2, 1, 2, 2)
        exact = torch.full_like(x0, math.exp(-1.0))

        # Compare errors at 10 steps vs. 20 steps (halving step size h)
        euler_10 = euler_solve(_decay_velocity, x0, num_steps=10)
        euler_20 = euler_solve(_decay_velocity, x0, num_steps=20)
        heun_10 = heun_solve(_decay_velocity, x0, num_steps=10)
        heun_20 = heun_solve(_decay_velocity, x0, num_steps=20)

        err_euler_10 = (euler_10 - exact).abs().max().item()
        err_euler_20 = (euler_20 - exact).abs().max().item()
        err_heun_10 = (heun_10 - exact).abs().max().item()
        err_heun_20 = (heun_20 - exact).abs().max().item()

        # Heun should be much more accurate than Euler at the same step count
        self.assertLess(err_heun_10, err_euler_10)

        # Euler is O(h): halving h roughly halves the error (~2x reduction)
        euler_ratio = err_euler_10 / err_euler_20
        self.assertGreater(euler_ratio, 1.8)
        self.assertLess(euler_ratio, 2.2)

        # Heun is O(h^2): halving h roughly quarters the error (~4x reduction)
        heun_ratio = err_heun_10 / err_heun_20
        self.assertGreater(heun_ratio, 3.6)
        self.assertLess(heun_ratio, 4.4)

    def test_reverse_integration_recovers_initial_state(self):
        x0 = torch.tensor([[[[1.0, -2.0], [0.5, 3.0]]]])

        # Integrate forward 0 -> 1, then invert backward 1 -> 0
        x1 = solve_ode(_decay_velocity, x0, method="heun", num_steps=50, t_start=0.0, t_end=1.0)
        x0_recovered = solve_ode(_decay_velocity, x1, method="heun", num_steps=50, t_start=1.0, t_end=0.0)

        torch.testing.assert_close(x0_recovered, x0, atol=1e-4, rtol=1e-4)

    def test_trajectory_output_shapes_and_endpoints(self):
        x0 = torch.randn(2, 1, 4, 4)

        final_x, traj, times = solve_ode(
            _decay_velocity,
            x0,
            method="euler",
            num_steps=5,
            return_trajectory=True,
        )

        self.assertEqual(final_x.shape, (2, 1, 4, 4))
        self.assertEqual(traj.shape, (6, 2, 1, 4, 4))
        self.assertEqual(times.shape, (6,))

        # First trajectory frame is x0; last frame matches final_x
        torch.testing.assert_close(traj[0], x0)
        torch.testing.assert_close(traj[-1], final_x)

    def test_invalid_arguments_raise_error(self):
        x0 = torch.zeros(1, 1, 4, 4)
        with self.assertRaises(ValueError):
            solve_ode(_decay_velocity, x0, method="euler", num_steps=0)
        with self.assertRaises(ValueError):
            solve_ode(_decay_velocity, x0, method="rk4", num_steps=5)

    def test_solvers_work_with_flow_unet(self):
        model = build_model(channels=1, num_classes=10, base_channels=8, emb_dim=16)
        model.eval()
        noise = torch.randn(2, 1, 28, 28)
        labels = torch.tensor([3, 7])

        for method in ("euler", "heun"):
            out = solve_ode(model, noise, labels, method=method, num_steps=3)
            self.assertEqual(out.shape, (2, 1, 28, 28))
            self.assertTrue(torch.isfinite(out).all())