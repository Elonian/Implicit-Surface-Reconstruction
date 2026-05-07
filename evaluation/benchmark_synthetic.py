"""Run synthetic stress tests for IMLS and Marching Squares reconstruction."""

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import logging
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import degree2_ratio, hausdorff_distance, sign_agreement, top_percent_error  # noqa: E402
from src.reconstruction import nearest_sample_distance, reconstruct_surface  # noqa: E402
from src.synthetic_data import available_scenarios, make_synthetic_scenario  # noqa: E402
from src.config import LoggingConfig  # noqa: E402
from utils.benchmark_visualization import plot_benchmark_summary, plot_scenario_report  # noqa: E402
from utils.logging_utils import setup_logging  # noqa: E402


LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = ROOT / "configs" / "synthetic_benchmark.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--scenarios", nargs="+", default=None, choices=available_scenarios())
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--sample-count", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-plots", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = _load_config(args.config)
    _apply_overrides(config, args)
    _validate_config(config)

    output_dir = _resolve_path(config["paths"]["output_dir"])
    log_path = setup_logging(_logging_config(config), output_dir)
    LOGGER.info("synthetic_benchmark_start config_path=%s", args.config)
    if log_path is not None:
        LOGGER.info("log_file=%s", log_path)

    rows = []
    scenario_dir = output_dir / "scenarios"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(config["runtime"]["device"])

    for index, scenario_name in enumerate(config["benchmark"]["scenarios"]):
        row = _run_scenario(config, scenario_name, index, device, scenario_dir)
        rows.append(row)
        LOGGER.info(
            "scenario_complete name=%s top90=%.6f top95=%.6f hausdorff=%.6f degree2=%.6f sign=%.6f segments=%s",
            row["scenario"],
            row["top90_error"],
            row["top95_error"],
            row["hausdorff_distance"],
            row["degree2_ratio"],
            row["sign_agreement"],
            row["segments"],
        )

    _write_reports(rows, output_dir, bool(config["visualization"]["save_plots"]))
    LOGGER.info("synthetic_benchmark_complete output_dir=%s scenarios=%s", output_dir, len(rows))
    return 0


def _run_scenario(
    config: dict,
    scenario_name: str,
    index: int,
    device: torch.device,
    scenario_dir: Path,
) -> dict[str, float | int | str]:
    benchmark = config["benchmark"]
    scenario = make_synthetic_scenario(
        scenario_name,
        grid_shape=tuple(benchmark["grid_shape"]),
        sample_count=int(benchmark["sample_count"]),
        seed=int(benchmark["seed"]) + index,
        device=device,
        level=float(benchmark["level"]),
    )

    LOGGER.info(
        "scenario_start name=%s description=%s points=%s gt_segments=%s",
        scenario.name,
        scenario.description,
        tuple(scenario.points.shape),
        int(scenario.gt_contour.shape[0]),
    )
    predicted_values, predicted_contour = reconstruct_surface(
        scenario.points,
        scenario.normals,
        eps=float(benchmark["eps"]),
        level=float(benchmark["level"]),
        xlim=scenario.xlim,
        ylim=scenario.ylim,
        grid_shape=scenario.grid_shape,
        chunk_size=int(benchmark["chunk_size"]),
        contour_support_radius=benchmark["contour_support_radius"],
    )

    predicted_values_cpu = predicted_values.detach().cpu()
    predicted_contour_cpu = predicted_contour.detach().cpu()
    gt_values_cpu = scenario.gt_values.detach().cpu().to(predicted_values_cpu.dtype)
    gt_contour_cpu = scenario.gt_contour.detach().cpu().to(predicted_contour_cpu.dtype)

    contour_distances = _contour_sample_distances(predicted_contour_cpu, scenario.points.detach().cpu())
    support_radius = benchmark["contour_support_radius"]
    if support_radius is None:
        narrow_band_mask = torch.ones_like(gt_values_cpu, dtype=torch.bool)
    else:
        grid_distances = nearest_sample_distance(
            _grid_coords_for(scenario),
            scenario.points,
            chunk_size=int(benchmark["chunk_size"]),
        ).detach().cpu().reshape(scenario.grid_shape)
        narrow_band_mask = grid_distances <= float(support_radius)

    metrics = {
        "scenario": scenario.name,
        "description": scenario.description,
        "top90_error": top_percent_error(predicted_values_cpu, gt_values_cpu, percentile=0.90),
        "top95_error": top_percent_error(predicted_values_cpu, gt_values_cpu, percentile=0.95),
        "band_top90_error": _masked_top_percent_error(predicted_values_cpu, gt_values_cpu, narrow_band_mask, 0.90),
        "band_top95_error": _masked_top_percent_error(predicted_values_cpu, gt_values_cpu, narrow_band_mask, 0.95),
        "hausdorff_distance": hausdorff_distance(predicted_contour_cpu, gt_contour_cpu),
        "degree2_ratio": degree2_ratio(predicted_contour_cpu),
        "sign_agreement": sign_agreement(predicted_values_cpu, gt_values_cpu),
        "band_sign_agreement": _masked_sign_agreement(predicted_values_cpu, gt_values_cpu, narrow_band_mask),
        "segments": int(predicted_contour_cpu.shape[0]),
        "gt_segments": int(gt_contour_cpu.shape[0]),
        "points": int(scenario.points.shape[0]),
        "contour_sample_distance_p95": _quantile_or_zero(contour_distances, 0.95),
        "contour_sample_distance_max": float(contour_distances.max().item()) if contour_distances.numel() else 0.0,
        "support_radius": float(support_radius) if support_radius is not None else "",
    }

    output_base = scenario_dir / scenario.name
    output_base.mkdir(parents=True, exist_ok=True)
    np.save(output_base / "points.npy", scenario.points.detach().cpu().numpy())
    np.save(output_base / "normals.npy", scenario.normals.detach().cpu().numpy())
    np.save(output_base / "gt_values.npy", gt_values_cpu.numpy())
    np.save(output_base / "predicted_values.npy", predicted_values_cpu.numpy())
    np.save(output_base / "gt_contours.npy", gt_contour_cpu.numpy())
    np.save(output_base / "predicted_contours.npy", predicted_contour_cpu.numpy())

    if config["visualization"]["save_plots"]:
        plot_scenario_report(
            scenario_name=scenario.name,
            points=scenario.points.detach().cpu(),
            normals=scenario.normals.detach().cpu(),
            gt_values=gt_values_cpu,
            predicted_values=predicted_values_cpu,
            gt_contour=gt_contour_cpu,
            predicted_contour=predicted_contour_cpu,
            boundary_components=tuple(component.detach().cpu() for component in scenario.boundary_components),
            xlim=scenario.xlim,
            ylim=scenario.ylim,
            metrics=metrics,
            output_path=output_base / "report.png",
        )

    return metrics


def _write_reports(rows: list[dict[str, float | int | str]], output_dir: Path, save_plots: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    columns = [
        "scenario",
        "description",
        "top90_error",
        "top95_error",
        "band_top90_error",
        "band_top95_error",
        "hausdorff_distance",
        "degree2_ratio",
        "sign_agreement",
        "band_sign_agreement",
        "segments",
        "gt_segments",
        "points",
        "contour_sample_distance_p95",
        "contour_sample_distance_max",
        "support_radius",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    LOGGER.info("saved_summary_json=%s", json_path)
    LOGGER.info("saved_summary_csv=%s", csv_path)
    if save_plots:
        summary_plot = output_dir / "summary.png"
        plot_benchmark_summary(rows, summary_plot)
        LOGGER.info("saved_summary_plot=%s", summary_plot)


def _load_config(path: Path) -> dict:
    with path.resolve().open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    return {
        "paths": {"output_dir": raw.get("paths", {}).get("output_dir", "outputs/synthetic_benchmark")},
        "benchmark": {
            "scenarios": raw.get("benchmark", {}).get("scenarios", list(available_scenarios())),
            "eps": float(raw.get("benchmark", {}).get("eps", 0.035)),
            "level": float(raw.get("benchmark", {}).get("level", 0.0)),
            "grid_shape": _pair(raw.get("benchmark", {}).get("grid_shape", [140, 200]), int, "grid_shape"),
            "chunk_size": int(raw.get("benchmark", {}).get("chunk_size", 4096)),
            "sample_count": int(raw.get("benchmark", {}).get("sample_count", 900)),
            "seed": int(raw.get("benchmark", {}).get("seed", 479)),
            "contour_support_radius": _optional_float(
                raw.get("benchmark", {}).get("contour_support_radius", None)
            ),
        },
        "runtime": {"device": str(raw.get("runtime", {}).get("device", "cpu"))},
        "visualization": {"save_plots": bool(raw.get("visualization", {}).get("save_plots", True))},
        "logging": {
            "level": str(raw.get("logging", {}).get("level", "INFO")).upper(),
            "log_to_console": bool(raw.get("logging", {}).get("log_to_console", True)),
            "log_to_file": bool(raw.get("logging", {}).get("log_to_file", True)),
            "file_name": str(raw.get("logging", {}).get("file_name", "benchmark.log")),
            "file_mode": str(raw.get("logging", {}).get("file_mode", "w")),
        },
    }


def _apply_overrides(config: dict, args: argparse.Namespace) -> None:
    if args.output_dir is not None:
        config["paths"]["output_dir"] = args.output_dir
    if args.scenarios is not None:
        config["benchmark"]["scenarios"] = args.scenarios
    if args.eps is not None:
        config["benchmark"]["eps"] = args.eps
    if args.sample_count is not None:
        config["benchmark"]["sample_count"] = args.sample_count
    if args.device is not None:
        config["runtime"]["device"] = args.device
    if args.save_plots is not None:
        config["visualization"]["save_plots"] = args.save_plots


def _validate_config(config: dict) -> None:
    if config["benchmark"]["eps"] <= 0:
        raise ValueError("benchmark.eps must be positive")
    if config["benchmark"]["chunk_size"] <= 0:
        raise ValueError("benchmark.chunk_size must be positive")
    if config["benchmark"]["sample_count"] < 32:
        raise ValueError("benchmark.sample_count must be at least 32")
    if (
        config["benchmark"]["contour_support_radius"] is not None
        and config["benchmark"]["contour_support_radius"] <= 0
    ):
        raise ValueError("benchmark.contour_support_radius must be positive when set")
    if len(config["benchmark"]["grid_shape"]) != 2:
        raise ValueError("benchmark.grid_shape must contain exactly two values")
    unknown = set(config["benchmark"]["scenarios"]) - set(available_scenarios())
    if unknown:
        raise ValueError(f"Unknown synthetic scenarios: {sorted(unknown)}")


def _logging_config(config: dict) -> LoggingConfig:
    raw = config["logging"]
    return LoggingConfig(
        level=raw["level"],
        log_to_console=raw["log_to_console"],
        log_to_file=raw["log_to_file"],
        file_name=raw["file_name"],
        file_mode=raw["file_mode"],
    )


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def _pair(value, item_type: type, name: str) -> tuple:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    return item_type(value[0]), item_type(value[1])


def _optional_float(value) -> float | None:
    if value is None:
        return None
    return float(value)


def _grid_coords_for(scenario) -> torch.Tensor:
    from src.grid import make_query_grid

    _, _, coords = make_query_grid(
        xlim=scenario.xlim,
        ylim=scenario.ylim,
        grid_shape=scenario.grid_shape,
        dtype=scenario.points.dtype,
        device=scenario.points.device,
    )
    return coords


def _masked_top_percent_error(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    percentile: float,
) -> float:
    errors = torch.abs(target[mask] - predicted[mask]).reshape(-1)
    if errors.numel() == 0:
        return 0.0
    errors = torch.sort(errors)[0]
    return errors[min(int(errors.shape[0] * percentile), errors.shape[0] - 1)].item()


def _masked_sign_agreement(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    tolerance: float = 1e-12,
) -> float:
    if torch.sum(mask).item() == 0:
        return 0.0
    pred = predicted[mask]
    tgt = target[mask]
    pred_sign = torch.sign(torch.where(torch.abs(pred) <= tolerance, torch.zeros_like(pred), pred))
    tgt_sign = torch.sign(torch.where(torch.abs(tgt) <= tolerance, torch.zeros_like(tgt), tgt))
    return torch.mean((pred_sign == tgt_sign).to(torch.float32)).item()


def _contour_sample_distances(contours: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    if contours.numel() == 0:
        return contours.new_empty((0,))
    midpoints = contours.mean(dim=1)
    return torch.cdist(midpoints, points.to(midpoints.dtype)).min(dim=1).values


def _quantile_or_zero(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return 0.0
    return torch.quantile(values, q).item()


if __name__ == "__main__":
    raise SystemExit(main())
