"""Experiment orchestration for the IMLS and Marching Squares pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging

import numpy as np
import torch

from src.config import ExperimentConfig
from src.data import load_assignment_data
from src.metrics import degree2_ratio, hausdorff_distance, top_percent_error
from src.reconstruction import reconstruct_surface
from utils.visualization import plot_contours, plot_implicit_field, plot_points_and_normals

LOGGER = logging.getLogger(__name__)


@dataclass
class ReconstructionMetrics:
    top_error: float
    hausdorff_distance: float
    degree2_ratio: float
    segment_count: int


@dataclass
class ReconstructionArtifacts:
    scalar_grid: torch.Tensor
    contours: torch.Tensor
    metrics: ReconstructionMetrics
    output_dir: Path


class ImplicitSurfaceExperiment:
    """Load data, reconstruct an implicit surface, evaluate, and write artifacts."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

    def run(self) -> ReconstructionArtifacts:
        cfg = self.config
        cfg.paths.output_dir.mkdir(parents=True, exist_ok=True)

        LOGGER.info("experiment_start")
        LOGGER.info("data_dir=%s", cfg.paths.data_dir)
        LOGGER.info("output_dir=%s", cfg.paths.output_dir)
        LOGGER.info(
            "reconstruction_config eps=%s level=%s xlim=%s ylim=%s grid_shape=%s chunk_size=%s",
            cfg.reconstruction.eps,
            cfg.reconstruction.level,
            cfg.reconstruction.xlim,
            cfg.reconstruction.ylim,
            cfg.reconstruction.grid_shape,
            cfg.reconstruction.chunk_size,
        )

        points, normals, gt_values, gt_contour = load_assignment_data(cfg.paths.data_dir)
        device = torch.device(cfg.runtime.device)
        LOGGER.info(
            "loaded_data points_shape=%s normals_shape=%s gt_values_shape=%s gt_contour_shape=%s device=%s",
            tuple(points.shape),
            tuple(normals.shape),
            tuple(gt_values.shape),
            tuple(gt_contour.shape),
            device,
        )
        points = points.to(device)
        normals = normals.to(device)

        LOGGER.info("reconstruction_running")
        scalar_grid, contours = reconstruct_surface(
            points,
            normals,
            eps=cfg.reconstruction.eps,
            level=cfg.reconstruction.level,
            xlim=cfg.reconstruction.xlim,
            ylim=cfg.reconstruction.ylim,
            grid_shape=cfg.reconstruction.grid_shape,
            chunk_size=cfg.reconstruction.chunk_size,
        )
        LOGGER.info(
            "reconstruction_complete scalar_grid_shape=%s contour_segments=%s",
            tuple(scalar_grid.shape),
            int(contours.shape[0]),
        )

        scalar_grid_cpu = scalar_grid.detach().cpu()
        contours_cpu = contours.detach().cpu()
        gt_values = gt_values.to(scalar_grid_cpu.dtype)
        gt_contour = gt_contour.to(contours_cpu.dtype)

        metrics = ReconstructionMetrics(
            top_error=top_percent_error(
                scalar_grid_cpu,
                gt_values,
                percentile=cfg.metrics.top_percentile,
            ),
            hausdorff_distance=hausdorff_distance(contours_cpu, gt_contour),
            degree2_ratio=degree2_ratio(contours_cpu),
            segment_count=int(contours_cpu.shape[0]),
        )
        LOGGER.info(
            "metrics top_error=%.6f hausdorff_distance=%.6f degree2_ratio=%.6f segment_count=%s",
            metrics.top_error,
            metrics.hausdorff_distance,
            metrics.degree2_ratio,
            metrics.segment_count,
        )

        self._save_arrays(scalar_grid_cpu, contours_cpu)
        if cfg.visualization.save_plots:
            self._save_plots(points.detach().cpu(), normals.detach().cpu(), scalar_grid_cpu, contours_cpu, metrics)

        LOGGER.info("experiment_complete")
        return ReconstructionArtifacts(
            scalar_grid=scalar_grid_cpu,
            contours=contours_cpu,
            metrics=metrics,
            output_dir=cfg.paths.output_dir,
        )

    def _save_arrays(self, scalar_grid: torch.Tensor, contours: torch.Tensor) -> None:
        output_dir = self.config.paths.output_dir
        values_path = output_dir / "implicit_values.npy"
        contours_path = output_dir / "contours.npy"
        np.save(values_path, scalar_grid.numpy())
        np.save(contours_path, contours.numpy())
        LOGGER.info("saved_array path=%s shape=%s", values_path, tuple(scalar_grid.shape))
        LOGGER.info("saved_array path=%s shape=%s", contours_path, tuple(contours.shape))

    def _save_plots(
        self,
        points: torch.Tensor,
        normals: torch.Tensor,
        scalar_grid: torch.Tensor,
        contours: torch.Tensor,
        metrics: ReconstructionMetrics,
    ) -> None:
        output_dir = self.config.paths.output_dir
        points_path = output_dir / "points_normals.png"
        field_path = output_dir / "implicit_field.png"
        contours_path = output_dir / "contours.png"
        plot_points_and_normals(points, normals, points_path)
        plot_implicit_field(scalar_grid, metrics.top_error, field_path)
        plot_contours(contours, metrics.hausdorff_distance, metrics.degree2_ratio, contours_path)
        LOGGER.info("saved_plot path=%s", points_path)
        LOGGER.info("saved_plot path=%s", field_path)
        LOGGER.info("saved_plot path=%s", contours_path)
