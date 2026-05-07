"""Controlled synthetic datasets for stress-testing reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from .constants import DEFAULT_GRID_SHAPE
from .grid import make_query_grid
from .marching_squares import marching_squares


@dataclass(frozen=True)
class SyntheticScenario:
    name: str
    description: str
    points: torch.Tensor
    normals: torch.Tensor
    gt_values: torch.Tensor
    gt_contour: torch.Tensor
    boundary_components: tuple[torch.Tensor, ...]
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    grid_shape: tuple[int, int]


SCENARIO_DESCRIPTIONS = {
    "circle_clean": "Dense, uniformly sampled circle baseline.",
    "two_components": "Two disconnected components with different radii.",
    "sharp_star": "Sharp concave star polygon with corner discontinuities.",
    "noisy_ellipse": "Ellipse with point jitter and perturbed normals.",
    "density_bias": "Circle with intentionally non-uniform sample density.",
}


def available_scenarios() -> tuple[str, ...]:
    return tuple(SCENARIO_DESCRIPTIONS)


def make_synthetic_scenario(
    name: str,
    grid_shape: tuple[int, int] = DEFAULT_GRID_SHAPE,
    sample_count: int = 900,
    seed: int = 479,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    level: float = 0.0,
) -> SyntheticScenario:
    """Create a synthetic reconstruction scenario with analytic ground truth."""
    if sample_count < 32:
        raise ValueError("sample_count must be at least 32")
    if name not in SCENARIO_DESCRIPTIONS:
        raise KeyError(f"Unknown scenario {name!r}. Available: {available_scenarios()}")

    rng = np.random.default_rng(seed)
    xlim = (-1.25, 1.25)
    ylim = (-1.05, 1.05)

    if name == "circle_clean":
        components = (_circle_component((0.0, 0.0), 0.62, 720),)
        points, normals = _sample_components(components, sample_count, rng)
    elif name == "two_components":
        left = _circle_component((-0.43, 0.0), 0.38, 520)
        right = _circle_component((0.46, 0.08), 0.27, 420)
        components = (left, right)
        points, normals = _sample_components(components, sample_count, rng)
    elif name == "sharp_star":
        components = (_star_component((0.0, 0.0), outer_radius=0.78, inner_radius=0.34, arms=5),)
        points, normals = _sample_components(components, sample_count, rng)
    elif name == "noisy_ellipse":
        components = (_ellipse_component((0.0, -0.02), 0.82, 0.42, 720),)
        points, normals = _sample_components(
            components,
            sample_count,
            rng,
            point_noise=0.012,
            normal_noise_radians=0.16,
        )
    else:
        components = (_circle_component((0.0, 0.0), 0.62, 720),)
        points, normals = _sample_components(
            components,
            sample_count,
            rng,
            density_bias=True,
        )

    components_t = tuple(torch.as_tensor(c, dtype=dtype, device=device) for c in components)
    _, _, coords = make_query_grid(xlim=xlim, ylim=ylim, grid_shape=grid_shape, dtype=dtype, device=device)
    gt_values = signed_distance_to_components(coords, components_t).reshape(grid_shape)
    gt_contour = marching_squares(gt_values, level=level, xlim=xlim, ylim=ylim)

    return SyntheticScenario(
        name=name,
        description=SCENARIO_DESCRIPTIONS[name],
        points=torch.as_tensor(points, dtype=dtype, device=device),
        normals=torch.as_tensor(normals, dtype=dtype, device=device),
        gt_values=gt_values,
        gt_contour=gt_contour,
        boundary_components=components_t,
        xlim=xlim,
        ylim=ylim,
        grid_shape=grid_shape,
    )


def signed_distance_to_components(
    query_points: torch.Tensor,
    components: Iterable[torch.Tensor],
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Approximate signed distance to a union of closed polygonal components."""
    components = tuple(components)
    if not components:
        raise ValueError("at least one component is required")
    if query_points.ndim != 2 or query_points.shape[1] != 2:
        raise ValueError("query_points must have shape (N, 2)")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    values = []
    for start in range(0, query_points.shape[0], chunk_size):
        values.append(_signed_distance_chunk(query_points[start : start + chunk_size], components))
    return torch.cat(values, dim=0)


def _signed_distance_chunk(
    query_points: torch.Tensor,
    components: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    distances = []
    inside = torch.zeros(query_points.shape[0], dtype=torch.bool, device=query_points.device)
    for component in components:
        component = component.to(device=query_points.device, dtype=query_points.dtype)
        distances.append(_point_to_closed_polyline_distance(query_points, component))
        inside |= _points_inside_polygon(query_points, component)

    unsigned = torch.stack(distances, dim=0).min(dim=0).values
    return torch.where(inside, -unsigned, unsigned)


def _circle_component(center: tuple[float, float], radius: float, count: int) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.column_stack((center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)))


def _ellipse_component(center: tuple[float, float], rx: float, ry: float, count: int) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return np.column_stack((center[0] + rx * np.cos(t), center[1] + ry * np.sin(t)))


def _star_component(
    center: tuple[float, float],
    outer_radius: float,
    inner_radius: float,
    arms: int,
) -> np.ndarray:
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi, arms * 2, endpoint=False)
    radii = np.empty(arms * 2)
    radii[0::2] = outer_radius
    radii[1::2] = inner_radius
    return np.column_stack((center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles)))


def _sample_components(
    components: tuple[np.ndarray, ...],
    sample_count: int,
    rng: np.random.Generator,
    point_noise: float = 0.0,
    normal_noise_radians: float = 0.0,
    density_bias: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([_closed_polyline_lengths(c).sum() for c in components], dtype=np.float64)
    counts = np.maximum(8, np.round(sample_count * lengths / lengths.sum()).astype(int))
    counts[-1] += sample_count - int(counts.sum())

    point_batches = []
    normal_batches = []
    for component, count in zip(components, counts):
        if density_bias:
            points, normals = _sample_biased_component(component, count, rng)
        else:
            points, normals = _sample_uniform_component(component, count)
        point_batches.append(points)
        normal_batches.append(normals)

    points = np.concatenate(point_batches, axis=0)
    normals = np.concatenate(normal_batches, axis=0)

    if point_noise:
        points = points + rng.normal(0.0, point_noise, size=points.shape)
    if normal_noise_radians:
        angles = rng.normal(0.0, normal_noise_radians, size=(normals.shape[0],))
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        rotated = np.column_stack(
            (
                normals[:, 0] * cos_a - normals[:, 1] * sin_a,
                normals[:, 0] * sin_a + normals[:, 1] * cos_a,
            )
        )
        normals = rotated

    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return points, normals


def _sample_uniform_component(component: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    lengths = _closed_polyline_lengths(component)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    targets = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    return _sample_at_lengths(component, lengths, cumulative, targets)


def _sample_biased_component(
    component: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    lengths = _closed_polyline_lengths(component)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    uniform = np.linspace(0.0, 1.0, count, endpoint=False)
    biased = np.where(uniform < 0.65, uniform * 0.38 / 0.65, 0.38 + (uniform - 0.65) * 0.62 / 0.35)
    biased = np.clip(biased + rng.normal(0.0, 0.002, size=count), 0.0, np.nextafter(1.0, 0.0))
    targets = np.sort(biased) * cumulative[-1]
    return _sample_at_lengths(component, lengths, cumulative, targets)


def _sample_at_lengths(
    component: np.ndarray,
    lengths: np.ndarray,
    cumulative: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    segment_ids = np.searchsorted(cumulative[1:], targets, side="right")
    segment_ids = np.minimum(segment_ids, len(component) - 1)
    starts = component[segment_ids]
    ends = component[(segment_ids + 1) % len(component)]
    local = (targets - cumulative[segment_ids]) / np.maximum(lengths[segment_ids], 1e-12)
    points = starts + local[:, None] * (ends - starts)

    tangents = ends - starts
    normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return points, normals


def _closed_polyline_lengths(component: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(component, -1, axis=0) - component, axis=1)


def _point_to_closed_polyline_distance(query_points: torch.Tensor, component: torch.Tensor) -> torch.Tensor:
    start = component
    end = torch.roll(component, shifts=-1, dims=0)
    segment = end - start
    length_sq = torch.sum(segment * segment, dim=1).clamp_min(torch.finfo(query_points.dtype).eps)
    point_vec = query_points[:, None, :] - start[None, :, :]
    projection = torch.sum(point_vec * segment[None, :, :], dim=2) / length_sq[None, :]
    projection = torch.clamp(projection, 0.0, 1.0)
    closest = start[None, :, :] + projection[:, :, None] * segment[None, :, :]
    return torch.norm(query_points[:, None, :] - closest, dim=2).min(dim=1).values


def _points_inside_polygon(query_points: torch.Tensor, polygon: torch.Tensor) -> torch.Tensor:
    x = query_points[:, 0]
    y = query_points[:, 1]
    xi = polygon[:, 0]
    yi = polygon[:, 1]
    xj = torch.roll(xi, shifts=-1)
    yj = torch.roll(yi, shifts=-1)
    denominator = yj - yi
    denominator = torch.where(
        torch.abs(denominator) < 1e-12,
        torch.full_like(denominator, 1e-12),
        denominator,
    )

    crosses = ((yi[None, :] > y[:, None]) != (yj[None, :] > y[:, None])) & (
        x[:, None] < (xj - xi)[None, :] * (y[:, None] - yi[None, :]) / denominator[None, :] + xi[None, :]
    )
    return torch.sum(crosses.to(torch.int64), dim=1) % 2 == 1
