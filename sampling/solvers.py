from collections.abc import Callable
import torch


# Type alias for any velocity model v(x_t, times, labels) -> velocity
VelocityModel = Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor]


def _make_time_grid(
    t_start: float,
    t_end: float,
    num_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a uniform time grid of length num_steps + 1 from t_start to t_end."""
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1.")
    return torch.linspace(t_start, t_end, num_steps + 1, device=device, dtype=dtype)


@torch.no_grad()
def euler_solve(
    model: VelocityModel,
    x_init: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    num_steps: int = 50,
    t_start: float = 0.0,
    t_end: float = 1.0,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Integrate dx/dt = v(x, t, y) using explicit Euler's method (1st-order, 1 NFE/step).
    Use t_start=0.0, t_end=1.0 for generation, or t_start=1.0, t_end=0.0 for ODE inversion.
    """
    x = x_init.clone()
    batch_size = x.shape[0]
    time_grid = _make_time_grid(t_start, t_end, num_steps, x.device, x.dtype)

    trajectory = [x.clone()] if return_trajectory else None

    for i in range(num_steps):
        t_curr = time_grid[i]
        dt = time_grid[i + 1] - t_curr

        # Broadcast current scalar time to shape [B]
        t_batch = torch.full((batch_size,), t_curr.item(), device=x.device, dtype=x.dtype)

        # Euler update: x_{i+1} = x_i + dt * v(x_i, t_i, y)
        v = model(x, t_batch, labels)
        x = x + dt * v

        if trajectory is not None:
            trajectory.append(x.clone())

    if trajectory is not None:
        return x, torch.stack(trajectory, dim=0), time_grid
    return x


@torch.no_grad()
def heun_solve(
    model: VelocityModel,
    x_init: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    num_steps: int = 50,
    t_start: float = 0.0,
    t_end: float = 1.0,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Integrate dx/dt = v(x, t, y) using Heun's method (2nd-order predictor-corrector, 2 NFEs/step).
    Use t_start=0.0, t_end=1.0 for generation, or t_start=1.0, t_end=0.0 for ODE inversion.
    """
    x = x_init.clone()
    batch_size = x.shape[0]
    time_grid = _make_time_grid(t_start, t_end, num_steps, x.device, x.dtype)

    trajectory = [x.clone()] if return_trajectory else None

    for i in range(num_steps):
        t_curr = time_grid[i]
        t_next = time_grid[i + 1]
        dt = t_next - t_curr

        # Predictor step: evaluate slope at (x_i, t_i) and take a trial Euler step
        t_curr_batch = torch.full((batch_size,), t_curr.item(), device=x.device, dtype=x.dtype)
        v1 = model(x, t_curr_batch, labels)
        x_pred = x + dt * v1

        # Corrector step: evaluate slope at predicted point and average the two slopes
        t_next_batch = torch.full((batch_size,), t_next.item(), device=x.device, dtype=x.dtype)
        v2 = model(x_pred, t_next_batch, labels)
        x = x + 0.5 * dt * (v1 + v2)

        if trajectory is not None:
            trajectory.append(x.clone())

    if trajectory is not None:
        return x, torch.stack(trajectory, dim=0), time_grid
    return x


@torch.no_grad()
def solve_ode(
    model: VelocityModel,
    x_init: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    method: str = "heun",
    num_steps: int = 50,
    t_start: float = 0.0,
    t_end: float = 1.0,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch ODE integration to either 'euler' or 'heun'."""
    name = method.lower()
    if name == "euler":
        return euler_solve(
            model,
            x_init,
            labels,
            num_steps=num_steps,
            t_start=t_start,
            t_end=t_end,
            return_trajectory=return_trajectory,
        )
    if name == "heun":
        return heun_solve(
            model,
            x_init,
            labels,
            num_steps=num_steps,
            t_start=t_start,
            t_end=t_end,
            return_trajectory=return_trajectory,
        )
    raise ValueError(f"Unknown solver method '{method}'. Choose 'euler' or 'heun'.")