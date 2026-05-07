"""Evaluation metrics from the assignment notebook."""

import torch


def top_percent_error(
    predicted: torch.Tensor,
    target: torch.Tensor,
    percentile: float = 0.9,
) -> float:
    errors = torch.sort(torch.abs(target - predicted).reshape(-1))[0]
    index = int(errors.shape[0] * percentile)
    return errors[index].item()


def sign_agreement(predicted: torch.Tensor, target: torch.Tensor, tolerance: float = 1e-12) -> float:
    """Return the fraction of grid samples with matching inside/outside sign."""
    predicted_sign = torch.sign(torch.where(torch.abs(predicted) <= tolerance, torch.zeros_like(predicted), predicted))
    target_sign = torch.sign(torch.where(torch.abs(target) <= tolerance, torch.zeros_like(target), target))
    return torch.mean((predicted_sign == target_sign).to(torch.float32)).item()


def point_to_segment_distance(
    points: torch.Tensor,
    segment_start: torch.Tensor,
    segment_end: torch.Tensor,
) -> torch.Tensor:
    segment_vec = segment_end - segment_start
    segment_len_sq = torch.sum(segment_vec**2, dim=-1, keepdim=True)

    point_vec = points[:, None, :] - segment_start[None, :, :]
    projection = torch.sum(point_vec * segment_vec, dim=-1, keepdim=True) / segment_len_sq
    projection = torch.clamp(projection, 0, 1)

    closest_points = segment_start[None, :, :] + projection * segment_vec[None, :, :]
    return torch.norm(points[:, None, :] - closest_points, dim=-1)


def hausdorff_distance(set1: torch.Tensor, set2: torch.Tensor) -> float:
    start1, end1 = set1[:, 0, :], set1[:, 1, :]
    start2, end2 = set2[:, 0, :], set2[:, 1, :]

    min_d1 = torch.min(
        torch.minimum(
            point_to_segment_distance(start1, start2, end2),
            point_to_segment_distance(end1, start2, end2),
        ),
        dim=1,
    )[0]
    min_d2 = torch.min(
        torch.minimum(
            point_to_segment_distance(start2, start1, end1),
            point_to_segment_distance(end2, start1, end1),
        ),
        dim=1,
    )[0]

    return torch.max(torch.max(min_d1), torch.max(min_d2)).item()


def degree2_ratio(contours: torch.Tensor) -> float:
    contour = (contours.detach().cpu() * 10000000).to(torch.int32)
    vertices = list(set(tuple(x.numpy().tolist()) for x in contour.view(-1, 2)))
    vertex_to_index = {vertex: index for index, vertex in enumerate(vertices)}

    degree = torch.zeros((len(vertices),), dtype=torch.int32)
    for vertex0, vertex1 in contour:
        degree[vertex_to_index[tuple(vertex0.numpy().tolist())]] += 1
        degree[vertex_to_index[tuple(vertex1.numpy().tolist())]] += 1
    return torch.sum(degree == 2).item() / len(vertices)
