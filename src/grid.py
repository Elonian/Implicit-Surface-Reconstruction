"""Regular-grid helpers."""

import numpy as np
import torch

from .constants import DEFAULT_GRID_SHAPE, DEFAULT_XLIM, DEFAULT_YLIM


def make_query_grid(
    xlim: tuple[float, float] = DEFAULT_XLIM,
    ylim: tuple[float, float] = DEFAULT_YLIM,
    grid_shape: tuple[int, int] = DEFAULT_GRID_SHAPE,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Create the notebook's query grid and flattened query coordinates."""
    ny, nx = grid_shape
    x = np.linspace(*xlim, nx)
    y = np.linspace(*ylim, ny)
    grid_x, grid_y = np.meshgrid(x, y)
    coords_np = np.stack((grid_x.reshape(-1), grid_y.reshape(-1)), axis=1)
    coords = torch.as_tensor(coords_np, dtype=dtype, device=device)
    return grid_x, grid_y, coords

