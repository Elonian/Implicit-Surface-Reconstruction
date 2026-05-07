"""Typed YAML configuration for reconstruction experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import DEFAULT_EPS, DEFAULT_GRID_SHAPE, DEFAULT_XLIM, DEFAULT_YLIM
from .data import project_root


@dataclass
class PathsConfig:
    data_dir: Path = field(default_factory=lambda: project_root() / "data")
    output_dir: Path = field(default_factory=lambda: project_root() / "outputs" / "reconstruction")


@dataclass
class ReconstructionConfig:
    eps: float = DEFAULT_EPS
    level: float = 0.0
    xlim: tuple[float, float] = DEFAULT_XLIM
    ylim: tuple[float, float] = DEFAULT_YLIM
    grid_shape: tuple[int, int] = DEFAULT_GRID_SHAPE
    chunk_size: int = 4096


@dataclass
class RuntimeConfig:
    device: str = "cpu"


@dataclass
class VisualizationConfig:
    save_plots: bool = False


@dataclass
class MetricsConfig:
    top_percentile: float = 0.9


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_to_console: bool = True
    log_to_file: bool = True
    file_name: str = "run.log"
    file_mode: str = "w"


@dataclass
class ExperimentConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    reconstruction: ReconstructionConfig = field(default_factory=ReconstructionConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _pair(value: Any, name: str, item_type: type) -> tuple[Any, Any]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    return item_type(value[0]), item_type(value[1])


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment config from YAML."""
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    root = project_root()
    paths_raw = raw.get("paths", {})
    recon_raw = raw.get("reconstruction", {})
    runtime_raw = raw.get("runtime", {})
    vis_raw = raw.get("visualization", {})
    metrics_raw = raw.get("metrics", {})
    logging_raw = raw.get("logging", {})

    config = ExperimentConfig()
    config.paths = PathsConfig(
        data_dir=_resolve_path(paths_raw.get("data_dir", config.paths.data_dir), root),
        output_dir=_resolve_path(paths_raw.get("output_dir", config.paths.output_dir), root),
    )
    config.reconstruction = ReconstructionConfig(
        eps=float(recon_raw.get("eps", config.reconstruction.eps)),
        level=float(recon_raw.get("level", config.reconstruction.level)),
        xlim=_pair(recon_raw.get("xlim", config.reconstruction.xlim), "xlim", float),
        ylim=_pair(recon_raw.get("ylim", config.reconstruction.ylim), "ylim", float),
        grid_shape=_pair(recon_raw.get("grid_shape", config.reconstruction.grid_shape), "grid_shape", int),
        chunk_size=int(recon_raw.get("chunk_size", config.reconstruction.chunk_size)),
    )
    config.runtime = RuntimeConfig(device=str(runtime_raw.get("device", config.runtime.device)))
    config.visualization = VisualizationConfig(
        save_plots=bool(vis_raw.get("save_plots", config.visualization.save_plots))
    )
    config.metrics = MetricsConfig(
        top_percentile=float(metrics_raw.get("top_percentile", config.metrics.top_percentile))
    )
    config.logging = LoggingConfig(
        level=str(logging_raw.get("level", config.logging.level)).upper(),
        log_to_console=bool(logging_raw.get("log_to_console", config.logging.log_to_console)),
        log_to_file=bool(logging_raw.get("log_to_file", config.logging.log_to_file)),
        file_name=str(logging_raw.get("file_name", config.logging.file_name)),
        file_mode=str(logging_raw.get("file_mode", config.logging.file_mode)),
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    if config.reconstruction.eps <= 0:
        raise ValueError("reconstruction.eps must be positive")
    if config.reconstruction.chunk_size <= 0:
        raise ValueError("reconstruction.chunk_size must be positive")
    if not 0.0 < config.metrics.top_percentile < 1.0:
        raise ValueError("metrics.top_percentile must be in (0, 1)")
    if len(config.reconstruction.grid_shape) != 2:
        raise ValueError("reconstruction.grid_shape must have two dimensions")
    valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if config.logging.level not in valid_levels:
        raise ValueError(f"logging.level must be one of {sorted(valid_levels)}")
    if config.logging.file_mode not in {"w", "a"}:
        raise ValueError("logging.file_mode must be 'w' or 'a'")
