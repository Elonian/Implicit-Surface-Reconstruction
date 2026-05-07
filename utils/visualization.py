"""Matplotlib visualization helpers."""

from pathlib import Path

import torch

from src.constants import DEFAULT_XLIM, DEFAULT_YLIM


def _finish_plot(plt, output_path: str | Path | None, show: bool) -> None:
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output, bbox_inches="tight", dpi=160)
    if show:
        plt.show()
    plt.close()


def plot_points_and_normals(
    points: torch.Tensor,
    normals: torch.Tensor,
    output_path: str | Path | None = None,
    show: bool = False,
) -> None:
    plt = _pyplot()
    plt.figure(figsize=(16, 9))
    plt.scatter(points[:, 0].cpu(), points[:, 1].cpu(), s=6.0, color="r")
    for point, normal in zip(points.cpu(), normals.cpu()):
        normal = normal / 40.0
        plt.arrow(
            point[0],
            point[1],
            normal[0],
            normal[1],
            color="b",
            head_width=0.01,
            head_length=0.01,
        )
    plt.title("Points and Normals")
    plt.xlim(DEFAULT_XLIM)
    plt.ylim(DEFAULT_YLIM)
    plt.gca().invert_yaxis()
    _finish_plot(plt, output_path, show)


def plot_implicit_field(
    values: torch.Tensor,
    top90_error: float | None = None,
    output_path: str | Path | None = None,
    show: bool = False,
) -> None:
    plt = _pyplot()
    title = "Implicit Function restored by Moving Least Squares"
    if top90_error is not None:
        title = f"{title}, Top 90% Error: {top90_error:.4f}"

    plt.figure(figsize=(16, 9))
    plt.imshow(
        torch.clamp(values.cpu() * 10.0, -0.5, 0.5),
        extent=[*DEFAULT_XLIM, *DEFAULT_YLIM],
        origin="lower",
        cmap="coolwarm",
    )
    plt.title(title)
    plt.colorbar()
    plt.xlim(DEFAULT_XLIM)
    plt.ylim(DEFAULT_YLIM)
    plt.gca().invert_yaxis()
    _finish_plot(plt, output_path, show)


def plot_contours(
    contours: torch.Tensor,
    hausdorff: float | None = None,
    degree2: float | None = None,
    output_path: str | Path | None = None,
    show: bool = False,
) -> None:
    plt = _pyplot()
    title = "Contour restored by Marching Squares"
    if hausdorff is not None and degree2 is not None:
        title = f"{title}, Hausdorff Distance: {hausdorff:.4f}, Ratio of Degree 2: {degree2:.4f}"

    plt.figure(figsize=(16, 9))
    for (x1, y1), (x2, y2) in contours.cpu():
        plt.plot([x1, x2], [y1, y2], "b-", linewidth=2)
    plt.title(title)
    plt.xlim(DEFAULT_XLIM)
    plt.ylim(DEFAULT_YLIM)
    plt.gca().invert_yaxis()
    _finish_plot(plt, output_path, show)


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required when saving or showing plots") from exc
    return plt
