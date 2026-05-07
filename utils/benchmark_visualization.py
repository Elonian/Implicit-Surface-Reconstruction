"""Visual reports for synthetic reconstruction benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch


def plot_scenario_report(
    scenario_name: str,
    points: torch.Tensor,
    normals: torch.Tensor,
    gt_values: torch.Tensor,
    predicted_values: torch.Tensor,
    gt_contour: torch.Tensor,
    predicted_contour: torch.Tensor,
    boundary_components: Iterable[torch.Tensor],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    metrics: dict[str, float | int],
    output_path: str | Path,
) -> None:
    """Save a multi-panel report for one scenario."""
    plt = _pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    error = torch.abs(predicted_values.detach().cpu() - gt_values.detach().cpu())
    vmax = max(float(torch.quantile(error.reshape(-1), 0.98)), 1e-8)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    fig.suptitle(_format_title(scenario_name, metrics), fontsize=13)

    _plot_points(axes[0, 0], points, normals, boundary_components, xlim, ylim)
    axes[0, 0].set_title("Input samples and normals")

    im0 = axes[0, 1].imshow(
        gt_values.detach().cpu(),
        extent=[*xlim, *ylim],
        origin="lower",
        cmap="coolwarm",
        vmin=-0.35,
        vmax=0.35,
    )
    axes[0, 1].set_title("Ground-truth signed field")
    fig.colorbar(im0, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im1 = axes[0, 2].imshow(
        predicted_values.detach().cpu(),
        extent=[*xlim, *ylim],
        origin="lower",
        cmap="coolwarm",
        vmin=-0.35,
        vmax=0.35,
    )
    axes[0, 2].set_title("Reconstructed signed field")
    fig.colorbar(im1, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im2 = axes[1, 0].imshow(error, extent=[*xlim, *ylim], origin="lower", cmap="magma", vmin=0.0, vmax=vmax)
    axes[1, 0].set_title("Absolute field error")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

    _plot_contours(axes[1, 1], gt_contour, predicted_contour, xlim, ylim)
    axes[1, 1].set_title("Contour overlay")

    _plot_sign_mismatch(axes[1, 2], gt_values, predicted_values, xlim, ylim)
    axes[1, 2].set_title("Inside/outside mismatch")

    for axis in axes.ravel():
        axis.set_xlim(xlim)
        axis.set_ylim(ylim)
        axis.set_aspect("equal", adjustable="box")
        axis.invert_xaxis()

    fig.savefig(output, bbox_inches="tight", dpi=170)
    plt.close(fig)


def plot_benchmark_summary(
    rows: list[dict[str, float | int | str]],
    output_path: str | Path,
) -> None:
    """Save a compact metric summary table image."""
    plt = _pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "scenario",
        "top90_error",
        "band_top90_error",
        "top95_error",
        "hausdorff_distance",
        "degree2_ratio",
        "sign_agreement",
        "band_sign_agreement",
        "contour_sample_distance_p95",
        "segments",
    ]
    cell_text = []
    for row in rows:
        cell_text.append(
            [
                str(row["scenario"]),
                f'{float(row["top90_error"]):.5f}',
                f'{float(row["band_top90_error"]):.5f}',
                f'{float(row["top95_error"]):.5f}',
                f'{float(row["hausdorff_distance"]):.5f}',
                f'{float(row["degree2_ratio"]):.4f}',
                f'{float(row["sign_agreement"]):.4f}',
                f'{float(row["band_sign_agreement"]):.4f}',
                f'{float(row["contour_sample_distance_p95"]):.5f}',
                str(row["segments"]),
            ]
        )

    fig_height = max(2.8, 0.42 * len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(13, fig_height))
    ax.axis("off")
    table = ax.table(cellText=cell_text, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.35)
    ax.set_title("Synthetic IMLS + Marching Squares Benchmark", fontsize=13, pad=16)
    fig.savefig(output, bbox_inches="tight", dpi=170)
    plt.close(fig)


def _format_title(scenario_name: str, metrics: dict[str, float | int]) -> str:
    return (
        f"{scenario_name} | top90={float(metrics['top90_error']):.5f}, "
        f"band90={float(metrics['band_top90_error']):.5f}, "
        f"H={float(metrics['hausdorff_distance']):.5f}, "
        f"degree2={float(metrics['degree2_ratio']):.4f}, "
        f"band_sign={float(metrics['band_sign_agreement']):.4f}"
    )


def _plot_points(
    axis,
    points: torch.Tensor,
    normals: torch.Tensor,
    boundary_components: Iterable[torch.Tensor],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    pts = points.detach().cpu()
    nrm = normals.detach().cpu()
    axis.scatter(pts[:, 0], pts[:, 1], s=8, color="#d62728", label="samples", zorder=3)
    step = max(1, pts.shape[0] // 140)
    axis.quiver(
        pts[::step, 0],
        pts[::step, 1],
        nrm[::step, 0],
        nrm[::step, 1],
        angles="xy",
        scale_units="xy",
        scale=18,
        color="#1f77b4",
        width=0.003,
        zorder=4,
    )
    for component in boundary_components:
        c = component.detach().cpu()
        closed = torch.cat((c, c[:1]), dim=0)
        axis.plot(closed[:, 0], closed[:, 1], color="black", linewidth=1.4, alpha=0.75)
    axis.set_xlim(xlim)
    axis.set_ylim(ylim)


def _plot_contours(
    axis,
    gt_contour: torch.Tensor,
    predicted_contour: torch.Tensor,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    from matplotlib.collections import LineCollection

    gt = gt_contour.detach().cpu().numpy()
    pred = predicted_contour.detach().cpu().numpy()
    if gt.size:
        axis.add_collection(LineCollection(gt, colors="black", linewidths=2.2, alpha=0.85))
    if pred.size:
        axis.add_collection(LineCollection(pred, colors="#0072B2", linewidths=1.0, alpha=0.8))
    axis.plot([], [], color="black", linewidth=2.2, label="ground truth")
    axis.plot([], [], color="#0072B2", linewidth=1.0, label="reconstructed")
    axis.legend(loc="upper right", fontsize=8)
    axis.set_xlim(xlim)
    axis.set_ylim(ylim)


def _plot_sign_mismatch(
    axis,
    gt_values: torch.Tensor,
    predicted_values: torch.Tensor,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    mismatch = (torch.sign(gt_values.detach().cpu()) != torch.sign(predicted_values.detach().cpu())).to(torch.float32)
    axis.imshow(mismatch, extent=[*xlim, *ylim], origin="lower", cmap="gray_r", vmin=0.0, vmax=1.0)


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for benchmark visualization") from exc
    return plt
