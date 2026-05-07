"""Marching Squares contour extraction."""

import torch

from .constants import DEFAULT_XLIM, DEFAULT_YLIM


POINTS_TO_OFFSET = torch.tensor(
    [
        [0, 0],
        [0, 1],
        [1, 1],
        [1, 0],
    ],
    dtype=torch.int64,
)

EDGE_TO_POINTS = torch.tensor(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
    ],
    dtype=torch.int64,
)

CASE_TO_EDGES = torch.tensor(
    [
        [[-1, -1], [-1, -1]],  # 0:  no positive corners
        [[3, 0], [-1, -1]],  # 1:  point 0
        [[0, 1], [-1, -1]],  # 2:  point 1
        [[3, 1], [-1, -1]],  # 3:  points 0, 1
        [[1, 2], [-1, -1]],  # 4:  point 2
        [[3, 0], [1, 2]],  # 5:  points 0, 2
        [[0, 2], [-1, -1]],  # 6:  points 1, 2
        [[3, 2], [-1, -1]],  # 7:  points 0, 1, 2
        [[2, 3], [-1, -1]],  # 8:  point 3
        [[0, 2], [-1, -1]],  # 9:  points 0, 3
        [[0, 1], [2, 3]],  # 10: points 1, 3
        [[1, 2], [-1, -1]],  # 11: points 0, 1, 3
        [[1, 3], [-1, -1]],  # 12: points 2, 3
        [[0, 1], [-1, -1]],  # 13: points 0, 2, 3
        [[3, 0], [-1, -1]],  # 14: points 1, 2, 3
        [[-1, -1], [-1, -1]],  # 15: all corners positive
    ],
    dtype=torch.int64,
)


def marching_squares(
    data: torch.Tensor,
    level: float = 0.0,
    xlim: tuple[float, float] = DEFAULT_XLIM,
    ylim: tuple[float, float] = DEFAULT_YLIM,
    case_to_edges: torch.Tensor = CASE_TO_EDGES,
    cell_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract contour line segments from a scalar field."""
    if data.ndim != 2:
        raise ValueError("data must be a 2D tensor")

    ny, nx = data.shape
    device = data.device
    points_to_offset = POINTS_TO_OFFSET.to(device=device)
    edge_to_points = EDGE_TO_POINTS.to(device=device)
    case_to_edges = case_to_edges.to(device=device)
    if cell_mask is not None:
        expected_shape = (ny - 1, nx - 1)
        if cell_mask.shape != expected_shape:
            raise ValueError(f"cell_mask must have shape {expected_shape}")
        cell_mask = cell_mask.to(device=device, dtype=torch.bool)

    grid_index = torch.arange(ny * nx, device=device).reshape(ny, nx)
    cell_index = grid_index[:-1, :-1]
    cell_coord = torch.stack((cell_index // nx, cell_index % nx), dim=2)

    cell_cases = torch.zeros_like(cell_index)
    for case, offset in zip([1, 2, 4, 8], points_to_offset):
        corner_values = data[
            cell_coord[..., 0] + offset[0],
            cell_coord[..., 1] + offset[1],
        ]
        cell_cases += case * (corner_values > level).to(cell_index.dtype)

    contour_segments = []
    for edge_index in range(2):
        edges = case_to_edges[cell_cases, edge_index]
        exists = edges[..., 0] != -1
        if cell_mask is not None:
            exists &= cell_mask
        edges = edges[exists]
        if edges.numel() == 0:
            continue

        cell_crd = cell_coord[exists].view(-1, 1, 1, 2)
        coords = points_to_offset[edge_to_points[edges]] + cell_crd
        values = data[coords[..., 0], coords[..., 1]]

        t = (level - values[..., 0]) / (values[..., 1] - values[..., 0])
        t = torch.clamp(t.unsqueeze(2), 0.0, 1.0)
        points = coords[:, :, 0] + t * (coords[:, :, 1] - coords[:, :, 0])
        points = torch.flip(points, dims=[-1])

        scale = data.new_tensor([[[((xlim[1] - xlim[0]) / nx), ((ylim[1] - ylim[0]) / ny)]]])
        offset = data.new_tensor([[[xlim[0], ylim[0]]]])
        contour_segments.append(offset + points * scale)

    if not contour_segments:
        return data.new_empty((0, 2, 2))
    return torch.cat(contour_segments, dim=0)
