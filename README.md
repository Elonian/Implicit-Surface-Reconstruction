# Implicit Surface Reconstruction Workspace

This workspace organizes the CS479 Moving Least Squares and Marching Squares
assignment into a maintainable Python project. The original assignment snapshot
is preserved under `works/`, while the parent project exposes reusable modules,
configuration, evaluation, plotting, and script entrypoints.

## Layout

- `configs/reconstruction.yaml`: default experiment configuration.
- `configs/synthetic_benchmark.yaml`: synthetic stress-test configuration.
- `configs/real_shape_benchmark.yaml`: public 2D shape-curve benchmark configuration.
- `src/`: core implementation for data loading, IMLS, Marching Squares, metrics,
  config loading, reconstruction, and synthetic data generation.
- `modules/experiment.py`: research-style experiment orchestration.
- `evaluation/evaluate.py`: CLI evaluator driven by the YAML config.
- `evaluation/benchmark_synthetic.py`: multi-scenario synthetic benchmark runner.
- `evaluation/benchmark_real_shapes.py`: benchmark runner for downloaded public
  2D Shape Structure JSON curves.
- `execution_scripts/run_reconstruction.py`: convenience runner.
- `utils/`: plotting and path helpers.
- `sub-modules/`: compatibility helpers for notebook-style usage.
- `papers/`: lightweight reference notes for implemented methods.
- `data/`: assignment data files, `input.pkl` and `gt.pkl`.
- `works/CS479-Assignment-MLS-MS/`: original assignment repository copy.

## Install

```shell
pip install -r requirements.txt
```

## Run

```shell
python evaluation/evaluate.py --config configs/reconstruction.yaml
```

Override config values from the command line when needed:

```shell
python evaluation/evaluate.py \
  --config configs/reconstruction.yaml \
  --data-dir data \
  --output-dir outputs/reconstruction \
  --device cpu
```

The run writes `implicit_values.npy`, `contours.npy`, and plots to the configured
output directory when `visualization.save_plots` is enabled. It also writes a
configured run log, by default `outputs/reconstruction/run.log`.

## Synthetic Benchmark

The synthetic benchmark runs controlled scenarios with known signed-distance
ground truth: a clean circle, disconnected components, a sharp star, a noisy
ellipse, and biased sampling density. It writes per-scenario arrays, visual
reports, a CSV summary, a JSON summary, and a summary plot.

The benchmark uses a `contour_support_radius` to keep Marching Squares in the
local band around the input samples. This avoids reporting unsupported IMLS
far-field extrapolation as real geometry while still saving full-field error
maps for diagnosis.

```shell
python evaluation/benchmark_synthetic.py --config configs/synthetic_benchmark.yaml
```

Useful overrides:

```shell
python evaluation/benchmark_synthetic.py \
  --config configs/synthetic_benchmark.yaml \
  --scenarios circle_clean sharp_star noisy_ellipse \
  --eps 0.035 \
  --sample-count 900
```

## Real Shape-Curve Benchmark

The real-shape benchmark downloads selected JSON curves from the public 2D
Shape Structure Dataset, samples oriented boundary points, builds polygon SDF
ground truth, and writes the same visual diagnostics as the synthetic benchmark.

```shell
python evaluation/benchmark_real_shapes.py --config configs/real_shape_benchmark.yaml
```

An extended real-data run over 24 object classes is also available:

```shell
python evaluation/benchmark_real_shapes.py --config configs/real_shape_benchmark_extended.yaml
python evaluation/build_real_shape_gallery.py --benchmark-dir outputs/real_shape_benchmark_extended
```

The extended run writes per-shape reports plus compact overview plots:
`outputs/real_shape_benchmark_extended/contour_gallery.png` and
`outputs/real_shape_benchmark_extended/metric_dashboard.png`.
