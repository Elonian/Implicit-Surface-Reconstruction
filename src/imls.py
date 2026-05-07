"""Implicit Moving Least Squares reconstruction."""

import torch

from .constants import DEFAULT_EPS


def compute_neighbor_counts(points: torch.Tensor, eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Compute k_i, the number of samples within eps of each sample point."""
    distances = torch.cdist(points, points)
    counts = torch.sum(distances < eps, dim=1)
    return counts.clamp_min(1).to(points.dtype)


def evaluate_imls(
    query_points: torch.Tensor,
    points: torch.Tensor,
    normals: torch.Tensor,
    eps: float = DEFAULT_EPS,
    neighbor_counts: torch.Tensor | None = None,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Evaluate the IMLS implicit value at query points.

    The Gaussian weights are evaluated in a shifted log domain. This is
    mathematically the same normalized weighted average, but avoids underflow for
    query locations far from all point samples.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    if query_points.ndim != 2 or points.ndim != 2 or normals.ndim != 2:
        raise ValueError("query_points, points, and normals must be 2D tensors")
    if points.shape != normals.shape:
        raise ValueError("points and normals must have the same shape")
    if query_points.shape[1] != points.shape[1]:
        raise ValueError("query point dimension must match point dimension")

    dtype = points.dtype
    device = points.device
    query_points = query_points.to(device=device, dtype=dtype)
    normals = normals.to(device=device, dtype=dtype)

    if neighbor_counts is None:
        neighbor_counts = compute_neighbor_counts(points, eps)
    neighbor_counts = neighbor_counts.to(device=device, dtype=dtype).clamp_min(1)
    log_neighbor_counts = torch.log(neighbor_counts)

    values = []
    eps_sq = eps * eps
    for start in range(0, query_points.shape[0], chunk_size):
        chunk = query_points[start : start + chunk_size]
        diff = chunk[:, None, :] - points[None, :, :]
        sq_dist = torch.sum(diff * diff, dim=-1)
        signed_offsets = torch.sum(diff * normals[None, :, :], dim=-1)

        log_weights = -sq_dist / eps_sq - log_neighbor_counts[None, :]
        log_weights = log_weights - torch.max(log_weights, dim=1, keepdim=True).values
        weights = torch.exp(log_weights)

        numerator = torch.sum(weights * signed_offsets, dim=1)
        denominator = torch.sum(weights, dim=1)
        values.append(numerator / denominator)

    return torch.cat(values, dim=0)

