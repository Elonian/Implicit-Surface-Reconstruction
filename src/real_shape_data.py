"""Public 2D shape-curve data for reconstruction benchmarks."""

from __future__ import annotations

from pathlib import Path
import json
import urllib.request

import torch

from .grid import make_query_grid
from .marching_squares import marching_squares
from .synthetic_data import SyntheticScenario, _sample_components, signed_distance_to_components


RAW_BASE_URL = "https://raw.githubusercontent.com/2dshapesstructure/dataset-processing/master/JSON"


def make_real_shape_scenario(
    shape_file: str,
    data_dir: str | Path,
    grid_shape: tuple[int, int] = (160, 160),
    sample_count: int = 900,
    seed: int = 479,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    level: float = 0.0,
) -> SyntheticScenario:
    """Load a real public shape curve and convert it to an oriented benchmark."""
    raw_path = download_shape_json(shape_file, data_dir)
    boundary = _load_boundary(raw_path)
    boundary = _normalize_boundary(boundary)
    if _signed_area(boundary) < 0:
        boundary = boundary.flip(0)

    points_np, normals_np = _sample_components((boundary.cpu().numpy(),), sample_count, _rng(seed))
    points = torch.as_tensor(points_np, dtype=dtype, device=device)
    normals = torch.as_tensor(normals_np, dtype=dtype, device=device)
    component = torch.as_tensor(boundary, dtype=dtype, device=device)

    xlim = (-1.15, 1.15)
    ylim = (-1.15, 1.15)
    _, _, coords = make_query_grid(xlim=xlim, ylim=ylim, grid_shape=grid_shape, dtype=dtype, device=device)
    gt_values = signed_distance_to_components(coords, (component,)).reshape(grid_shape)
    gt_contour = marching_squares(gt_values, level=level, xlim=xlim, ylim=ylim)

    return SyntheticScenario(
        name=Path(shape_file).stem,
        description=f"2D Shape Structure curve from {shape_file}",
        points=points,
        normals=normals,
        gt_values=gt_values,
        gt_contour=gt_contour,
        boundary_components=(component,),
        xlim=xlim,
        ylim=ylim,
        grid_shape=grid_shape,
    )


def download_shape_json(shape_file: str, data_dir: str | Path) -> Path:
    """Download one shape JSON file when it is not already cached locally."""
    if not shape_file.endswith(".json"):
        shape_file = f"{shape_file}.json"
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / shape_file
    if path.exists():
        return path

    url = f"{RAW_BASE_URL}/{shape_file}"
    with urllib.request.urlopen(url, timeout=30) as response:
        path.write_bytes(response.read())
    return path


def _load_boundary(path: Path) -> torch.Tensor:
    raw = json.loads(path.read_text(encoding="utf-8"))
    points = torch.tensor([[p["x"], p["y"]] for p in raw["points"]], dtype=torch.float64)
    if points.shape[0] < 4:
        raise ValueError(f"{path} does not contain enough points")
    if torch.norm(points[0] - points[-1]) < 1e-10:
        points = points[:-1]
    return points


def _normalize_boundary(points: torch.Tensor) -> torch.Tensor:
    minimum = points.min(dim=0).values
    maximum = points.max(dim=0).values
    center = (minimum + maximum) / 2.0
    scale = torch.max(maximum - minimum) / 1.6
    return (points - center) / scale


def _signed_area(points: torch.Tensor) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * torch.sum(x * torch.roll(y, -1) - torch.roll(x, -1) * y).item()


def _rng(seed: int):
    import numpy as np

    return np.random.default_rng(seed)
