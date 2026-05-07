"""Dataset loading helpers."""

from pathlib import Path
import pickle

import torch


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_data_dir() -> Path:
    return project_root() / "data"


def load_input(data_dir: str | Path | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Load point samples and normals from input.pkl."""
    path = Path(data_dir) if data_dir is not None else default_data_dir()
    with (path / "input.pkl").open("rb") as file:
        points, normals = pickle.load(file)
    return torch.from_numpy(points), torch.from_numpy(normals)


def load_ground_truth(data_dir: str | Path | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Load ground-truth scalar field and contour from gt.pkl."""
    path = Path(data_dir) if data_dir is not None else default_data_dir()
    with (path / "gt.pkl").open("rb") as file:
        values, contour = pickle.load(file)
    return torch.from_numpy(values), torch.from_numpy(contour)


def load_assignment_data(
    data_dir: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    points, normals = load_input(data_dir)
    gt_values, gt_contour = load_ground_truth(data_dir)
    return points, normals, gt_values, gt_contour

