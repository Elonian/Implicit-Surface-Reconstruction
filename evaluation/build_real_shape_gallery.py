"""Build compact visual summaries for real-shape benchmark outputs."""

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import math

import numpy as np

SHOWCASE_EXCLUDE = {"bat-1", "butterfly-1", "deer-1", "elephant-1"}
SHOWCASE_COUNT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("outputs/real_shape_benchmark_extended"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--columns", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    benchmark_dir = args.benchmark_dir.resolve()
    output_dir = (args.output_dir or benchmark_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_summary(benchmark_dir / "summary.csv")
    if not rows:
        raise RuntimeError(f"No rows found in {benchmark_dir / 'summary.csv'}")

    _plot_contour_gallery(rows, benchmark_dir / "scenarios", output_dir / "contour_gallery.png", args.columns)
    _plot_static_showcase(rows, benchmark_dir / "scenarios", output_dir / "static_reconstruction_showcase.png")
    _plot_metric_dashboard(rows, output_dir / "metric_dashboard.png")
    return 0


def _read_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _plot_contour_gallery(rows: list[dict[str, str]], scenarios_dir: Path, output_path: Path, columns: int) -> None:
    plt = _pyplot()
    rows_count = int(math.ceil(len(rows) / max(1, columns)))
    fig, axes = plt.subplots(rows_count, columns, figsize=(4.0 * columns, 3.7 * rows_count), squeeze=False)
    fig.suptitle("Real Shape Structure Curves: IMLS + Marching Squares", fontsize=15)

    for axis in axes.ravel():
        axis.axis("off")

    for axis, row in zip(axes.ravel(), rows):
        scenario = row["scenario"]
        scenario_dir = scenarios_dir / scenario
        points = np.load(scenario_dir / "points.npy")
        gt_contours = np.load(scenario_dir / "gt_contours.npy")
        pred_contours = np.load(scenario_dir / "predicted_contours.npy")

        axis.scatter(points[:, 0], points[:, 1], s=2, color="#d55e00", alpha=0.45, linewidths=0)
        _plot_segments(axis, gt_contours, color="#111111", linewidth=1.8, alpha=0.8)
        _plot_segments(axis, pred_contours, color="#0072b2", linewidth=0.9, alpha=0.85)
        axis.set_title(
            f"{scenario}\nH={float(row['hausdorff_distance']):.3f}  band90={float(row['band_top90_error']):.3f}",
            fontsize=9,
        )
        axis.set_xlim(-1.15, 1.15)
        axis.set_ylim(-1.15, 1.15)
        axis.set_aspect("equal", adjustable="box")
        axis.invert_xaxis()
        axis.axis("off")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _plot_static_showcase(rows: list[dict[str, str]], scenarios_dir: Path, output_path: Path) -> None:
    plt = _pyplot()
    selected = _select_showcase_rows(rows)
    columns = 5
    rows_count = int(math.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows_count, columns, figsize=(3.55 * columns, 3.25 * rows_count), squeeze=False)
    fig.suptitle("Additional Static Real-Shape Reconstructions", fontsize=15)

    for axis in axes.ravel():
        axis.axis("off")

    for axis, row in zip(axes.ravel(), selected):
        scenario_dir = scenarios_dir / row["scenario"]
        points = np.load(scenario_dir / "points.npy")
        gt_contours = np.load(scenario_dir / "gt_contours.npy")
        pred_contours = np.load(scenario_dir / "predicted_contours.npy")

        axis.scatter(points[:, 0], points[:, 1], s=2.5, color="#d55e00", alpha=0.38, linewidths=0)
        _plot_segments(axis, gt_contours, color="#111111", linewidth=1.8, alpha=0.82)
        _plot_segments(axis, pred_contours, color="#0072b2", linewidth=1.0, alpha=0.9)
        axis.set_title(
            f"{row['scenario']}\nH={float(row['hausdorff_distance']):.3f}  band90={float(row['band_top90_error']):.3f}",
            fontsize=9,
        )
        _set_tight_equal_limits(axis, points, gt_contours, pred_contours)
        axis.set_aspect("equal", adjustable="box")
        axis.invert_xaxis()
        axis.axis("off")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, bbox_inches="tight", dpi=190)
    plt.close(fig)


def _select_showcase_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    candidates = [row for row in rows if row["scenario"] not in SHOWCASE_EXCLUDE]
    ranked = sorted(
        candidates,
        key=lambda row: (
            float(row["hausdorff_distance"]),
            float(row["band_top90_error"]),
            row["scenario"],
        ),
    )
    return ranked[:SHOWCASE_COUNT]


def _set_tight_equal_limits(axis, points: np.ndarray, gt_contours: np.ndarray, pred_contours: np.ndarray) -> None:
    arrays = [points]
    if gt_contours.size:
        arrays.append(gt_contours.reshape(-1, 2))
    if pred_contours.size:
        arrays.append(pred_contours.reshape(-1, 2))

    coords = np.concatenate(arrays, axis=0)
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    span = max(float(xmax - xmin), float(ymax - ymin), 0.1)
    half = 0.58 * span
    axis.set_xlim(cx - half, cx + half)
    axis.set_ylim(cy - half, cy + half)


def _plot_metric_dashboard(rows: list[dict[str, str]], output_path: Path) -> None:
    plt = _pyplot()
    names = [row["scenario"] for row in rows]
    band90 = np.array([float(row["band_top90_error"]) for row in rows], dtype=np.float64)
    hausdorff = np.array([float(row["hausdorff_distance"]) for row in rows], dtype=np.float64)
    sign = np.array([float(row["band_sign_agreement"]) for row in rows], dtype=np.float64)
    segments = np.array([int(row["segments"]) for row in rows], dtype=np.int64)

    order = np.argsort(band90)
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 4, figsize=(17, max(7, 0.34 * len(rows))), sharey=True)
    fig.suptitle("Extended Real-Shape Benchmark Metrics", fontsize=15)

    plots = [
        (band90[order], "Band top-90 field error", "#0072b2", False),
        (hausdorff[order], "Hausdorff distance", "#009e73", False),
        (sign[order], "Band sign agreement", "#cc79a7", True),
        (segments[order], "Predicted segments", "#d55e00", False),
    ]
    ordered_names = [names[i] for i in order]
    for axis, (values, title, color, fixed_unit) in zip(axes, plots):
        axis.barh(y, values, color=color, alpha=0.88)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", alpha=0.22)
        if fixed_unit:
            axis.set_xlim(0.94, 1.001)
        axis.tick_params(axis="both", labelsize=8)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ordered_names, fontsize=8)
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _plot_segments(axis, segments: np.ndarray, color: str, linewidth: float, alpha: float) -> None:
    if segments.size == 0:
        return
    from matplotlib.collections import LineCollection

    axis.add_collection(LineCollection(segments, colors=color, linewidths=linewidth, alpha=alpha))


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for gallery generation") from exc
    return plt


if __name__ == "__main__":
    raise SystemExit(main())
