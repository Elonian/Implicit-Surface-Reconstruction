"""End-to-end reconstruction pipeline."""

import torch

from .constants import DEFAULT_EPS, DEFAULT_GRID_SHAPE, DEFAULT_XLIM, DEFAULT_YLIM
from .grid import make_query_grid
from .imls import compute_neighbor_counts, evaluate_imls
from .marching_squares import marching_squares


def reconstruct_surface(
    points: torch.Tensor,
    normals: torch.Tensor,
    eps: float = DEFAULT_EPS,
    level: float = 0.0,
    xlim: tuple[float, float] = DEFAULT_XLIM,
    ylim: tuple[float, float] = DEFAULT_YLIM,
    grid_shape: tuple[int, int] = DEFAULT_GRID_SHAPE,
    chunk_size: int = 4096,
    contour_support_radius: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct scalar grid values and zero-level contour segments."""
    _, _, coords = make_query_grid(
        xlim=xlim,
        ylim=ylim,
        grid_shape=grid_shape,
        dtype=points.dtype,
        device=points.device,
    )
    neighbor_counts = compute_neighbor_counts(points, eps)
    values = evaluate_imls(
        coords,
        points,
        normals,
        eps=eps,
        neighbor_counts=neighbor_counts,
        chunk_size=chunk_size,
    )
    scalar_grid = values.reshape(grid_shape)
    cell_mask = None
    if contour_support_radius is not None:
        if contour_support_radius <= 0:
            raise ValueError("contour_support_radius must be positive")
        support = nearest_sample_distance(coords, points, chunk_size=chunk_size).reshape(grid_shape)
        cell_mask = (
            support[:-1, :-1]
            .minimum(support[:-1, 1:])
            .minimum(support[1:, 1:])
            .minimum(support[1:, :-1])
            <= contour_support_radius
        )
    contours = marching_squares(scalar_grid, level=level, xlim=xlim, ylim=ylim, cell_mask=cell_mask)
    return scalar_grid, contours


def nearest_sample_distance(
    query_points: torch.Tensor,
    points: torch.Tensor,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Compute nearest input-sample distance for each query point in chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    values = []
    query_points = query_points.to(device=points.device, dtype=points.dtype)
    for start in range(0, query_points.shape[0], chunk_size):
        chunk = query_points[start : start + chunk_size]
        values.append(torch.cdist(chunk, points).min(dim=1).values)
    return torch.cat(values, dim=0)
