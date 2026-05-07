"""Build README animation assets for implicit surface reconstruction."""

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import gc
from io import BytesIO
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import hausdorff_distance
from src.real_shape_data import make_real_shape_scenario
from src.reconstruction import nearest_sample_distance, reconstruct_surface


HARD_SHAPES = [
    ("deer-1.json", "thin limbs"),
    ("butterfly-1.json", "concave wings"),
    ("bat-1.json", "sharp silhouette"),
    ("elephant-1.json", "long trunk"),
]

FRACTIONS = [0.06, 0.09, 0.13, 0.18, 0.26, 0.38, 0.55, 0.78, 1.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/real_shapes/json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/readme_assets"))
    parser.add_argument("--grid-shape", nargs=2, type=int, default=[150, 150])
    parser.add_argument("--sample-count", type=int, default=900)
    parser.add_argument("--eps", type=float, default=0.04)
    parser.add_argument("--support-radius", type=float, default=0.12)
    parser.add_argument("--duration-ms", type=int, default=650)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, str | int | float]] = []
    shape_results = []
    for index, (shape_file, reason) in enumerate(HARD_SHAPES):
        print(f"building_progression shape={shape_file}", flush=True)
        result = build_shape_progression(
            shape_file=shape_file,
            reason=reason,
            data_dir=args.data_dir,
            output_dir=output_dir,
            grid_shape=tuple(args.grid_shape),
            sample_count=args.sample_count,
            eps=args.eps,
            support_radius=args.support_radius,
            seed=479 + index,
            duration_ms=args.duration_ms,
        )
        all_rows.extend(result["rows"])
        shape_results.append(result)
        gc.collect()

    print("building_combined_progression", flush=True)
    build_combined_progression(shape_results, output_dir, args.duration_ms)
    write_metrics_csv(output_dir / "hard_surface_progress_metrics.csv", all_rows)
    print(f"wrote_readme_assets output_dir={output_dir}", flush=True)
    return 0


def build_shape_progression(
    shape_file: str,
    reason: str,
    data_dir: Path,
    output_dir: Path,
    grid_shape: tuple[int, int],
    sample_count: int,
    eps: float,
    support_radius: float,
    seed: int,
    duration_ms: int,
) -> dict:
    scenario = make_real_shape_scenario(
        shape_file,
        data_dir=data_dir,
        grid_shape=grid_shape,
        sample_count=sample_count,
        seed=seed,
    )
    shape_name = Path(shape_file).stem
    frames = []
    rows = []
    states = []

    for frame_id, fraction in enumerate(FRACTIONS):
        print(f"  frame={frame_id} fraction={fraction:.2f}", flush=True)
        n_samples = max(16, int(round(sample_count * fraction)))
        sample_ids = np.unique(np.linspace(0, scenario.points.shape[0] - 1, num=n_samples, dtype=int))
        points = scenario.points[sample_ids]
        normals = scenario.normals[sample_ids]
        predicted_values, predicted_contour = reconstruct_surface(
            points,
            normals,
            eps=eps,
            level=0.0,
            xlim=scenario.xlim,
            ylim=scenario.ylim,
            grid_shape=scenario.grid_shape,
            chunk_size=4096,
            contour_support_radius=support_radius,
        )
        band_mask = _band_mask(scenario, points, support_radius)
        band_top90 = _masked_top_percent_error(predicted_values.detach().cpu(), scenario.gt_values.detach().cpu(), band_mask)
        hausdorff = hausdorff_distance(
            predicted_contour.detach().cpu(),
            scenario.gt_contour.detach().cpu().to(predicted_contour.dtype),
        )
        state = {
            "shape_name": shape_name,
            "reason": reason,
            "fraction": float(fraction),
            "n_samples": int(sample_ids.size),
            "points": points.detach().cpu(),
            "normals": normals.detach().cpu(),
            "predicted_values": predicted_values.detach().cpu(),
            "predicted_contour": predicted_contour.detach().cpu(),
            "gt_values": scenario.gt_values.detach().cpu(),
            "gt_contour": scenario.gt_contour.detach().cpu(),
            "boundary": scenario.boundary_components[0].detach().cpu(),
            "xlim": scenario.xlim,
            "ylim": scenario.ylim,
            "band_top90": float(band_top90),
            "hausdorff": float(hausdorff),
        }
        states.append(state)
        rows.append(
            {
                "shape": shape_name,
                "reason": reason,
                "frame": frame_id,
                "sample_fraction": float(fraction),
                "samples": int(sample_ids.size),
                "band_top90_error": float(band_top90),
                "hausdorff_distance": float(hausdorff),
                "predicted_segments": int(predicted_contour.shape[0]),
            }
        )
        frames.append(render_shape_frame(state))

    gif_path = output_dir / f"{shape_name}_progress.gif"
    static_path = output_dir / f"{shape_name}_final_panel.png"
    save_gif(frames, gif_path, duration_ms)
    if static_path.exists():
        static_path.unlink()
    frames[-1].save(static_path)
    return {"shape": shape_name, "reason": reason, "states": states, "rows": rows, "gif": gif_path, "static": static_path}


def build_combined_progression(shape_results: list[dict], output_dir: Path, duration_ms: int) -> None:
    combined_frames = []
    for frame_idx in range(len(FRACTIONS)):
        states = [result["states"][frame_idx] for result in shape_results]
        combined_frames.append(render_combined_frame(states))
    save_gif(combined_frames, output_dir / "hard_surfaces_progress.gif", duration_ms)
    static_path = output_dir / "hard_surfaces_final_panel.png"
    if static_path.exists():
        static_path.unlink()
    combined_frames[-1].save(static_path)


def render_shape_frame(state: dict):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    fig.suptitle(
        f"{state['shape_name']} | {state['reason']} | samples {state['n_samples']} "
        f"({100.0 * state['fraction']:.0f}%) | band90 {state['band_top90']:.4f} | H {state['hausdorff']:.4f}",
        fontsize=12,
    )
    _draw_samples(axes[0], state)
    _draw_field(axes[1], state)
    _draw_overlay(axes[2], state)
    for axis in axes:
        _finish_axis(axis, state)
    image = fig_to_pil(fig)
    plt.close(fig)
    return image


def render_combined_frame(states: list[dict]):
    plt = _pyplot()
    fig, axes = plt.subplots(len(states), 3, figsize=(12.5, 3.0 * len(states)), constrained_layout=True)
    fig.suptitle(
        f"Hard Real Curves: Implicit Field Formation at {100.0 * states[0]['fraction']:.0f}% Samples",
        fontsize=14,
    )
    for row, state in enumerate(states):
        _draw_samples(axes[row, 0], state)
        _draw_field(axes[row, 1], state)
        _draw_overlay(axes[row, 2], state)
        axes[row, 0].set_ylabel(state["shape_name"], fontsize=10)
        for axis in axes[row]:
            _finish_axis(axis, state)
    axes[0, 0].set_title("oriented samples", fontsize=10)
    axes[0, 1].set_title("IMLS field", fontsize=10)
    axes[0, 2].set_title("zero contour vs. ground truth", fontsize=10)
    image = fig_to_pil(fig)
    plt.close(fig)
    return image


def _draw_samples(axis, state: dict) -> None:
    boundary = state["boundary"]
    closed = torch.cat((boundary, boundary[:1]), dim=0)
    pts = state["points"]
    nrm = state["normals"]
    axis.plot(closed[:, 0], closed[:, 1], color="#222222", linewidth=1.1, alpha=0.65)
    axis.scatter(pts[:, 0], pts[:, 1], s=7, color="#d55e00", alpha=0.72, linewidths=0)
    step = max(1, pts.shape[0] // 70)
    axis.quiver(
        pts[::step, 0],
        pts[::step, 1],
        nrm[::step, 0],
        nrm[::step, 1],
        angles="xy",
        scale_units="xy",
        scale=22,
        width=0.003,
        color="#0072b2",
        alpha=0.8,
    )


def _draw_field(axis, state: dict) -> None:
    values = state["predicted_values"]
    axis.imshow(
        torch.clamp(values, -0.24, 0.24),
        extent=[*state["xlim"], *state["ylim"]],
        origin="lower",
        cmap="coolwarm",
        vmin=-0.24,
        vmax=0.24,
    )
    _draw_segments(axis, state["predicted_contour"], "#111111", 1.0, 0.95)


def _draw_overlay(axis, state: dict) -> None:
    _draw_segments(axis, state["gt_contour"], "#111111", 2.0, 0.85)
    _draw_segments(axis, state["predicted_contour"], "#0072b2", 1.0, 0.92)
    axis.text(
        0.02,
        0.98,
        f"band90={state['band_top90']:.4f}\nH={state['hausdorff']:.4f}",
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )


def _draw_segments(axis, segments: torch.Tensor, color: str, linewidth: float, alpha: float) -> None:
    if segments.numel() == 0:
        return
    from matplotlib.collections import LineCollection

    collection = LineCollection(
        segments.detach().cpu().numpy(),
        colors=color,
        linewidths=linewidth,
        alpha=alpha,
    )
    axis.add_collection(collection)


def _finish_axis(axis, state: dict) -> None:
    axis.set_xlim(state["xlim"])
    axis.set_ylim(state["ylim"])
    axis.set_aspect("equal", adjustable="box")
    axis.invert_xaxis()
    axis.set_xticks([])
    axis.set_yticks([])


def _band_mask(scenario, points: torch.Tensor, support_radius: float) -> torch.Tensor:
    _, _, coords = __import__("src.grid", fromlist=["make_query_grid"]).make_query_grid(
        xlim=scenario.xlim,
        ylim=scenario.ylim,
        grid_shape=scenario.grid_shape,
        dtype=points.dtype,
        device=points.device,
    )
    distances = nearest_sample_distance(coords, points, chunk_size=4096)
    return distances.detach().cpu().reshape(scenario.grid_shape) <= float(support_radius)


def _masked_top_percent_error(predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, percentile: float = 0.90) -> float:
    errors = torch.abs(target[mask] - predicted[mask]).reshape(-1)
    if errors.numel() == 0:
        return 0.0
    errors = torch.sort(errors)[0]
    return errors[min(int(errors.shape[0] * percentile), errors.shape[0] - 1)].item()


def write_metrics_csv(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "shape",
        "reason",
        "frame",
        "sample_fraction",
        "samples",
        "band_top90_error",
        "hausdorff_distance",
        "predicted_segments",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def fig_to_pil(fig):
    from PIL import Image

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB").copy()
    return image.convert("P", palette=Image.Palette.ADAPTIVE)


def save_gif(frames, output_path: Path, duration_ms: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError("matplotlib is required for README asset generation") from exc
    return plt


if __name__ == "__main__":
    import os

    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
