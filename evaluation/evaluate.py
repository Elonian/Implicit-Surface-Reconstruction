"""Run the YAML-configured implicit surface reconstruction experiment."""

from pathlib import Path
import argparse
import logging
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.experiment import ImplicitSurfaceExperiment  # noqa: E402
from src.config import load_config, validate_config  # noqa: E402
from utils.config_registry import DEFAULT_RECONSTRUCTION_CONFIG  # noqa: E402
from utils.logging_utils import setup_logging  # noqa: E402

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_RECONSTRUCTION_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-plots", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    if args.data_dir is not None:
        config.paths.data_dir = args.data_dir.resolve()
    if args.output_dir is not None:
        config.paths.output_dir = args.output_dir.resolve()
    if args.eps is not None:
        config.reconstruction.eps = args.eps
    if args.chunk_size is not None:
        config.reconstruction.chunk_size = args.chunk_size
    if args.device is not None:
        config.runtime.device = args.device
    if args.save_plots is not None:
        config.visualization.save_plots = args.save_plots
    validate_config(config)

    log_path = setup_logging(config.logging, config.paths.output_dir)
    LOGGER.info("config_path=%s", args.config)
    if log_path is not None:
        LOGGER.info("log_file=%s", log_path)

    artifacts = ImplicitSurfaceExperiment(config).run()
    metrics = artifacts.metrics

    LOGGER.info("summary config=%s", args.config)
    LOGGER.info("summary top90_error=%.6f", metrics.top_error)
    LOGGER.info("summary hausdorff_distance=%.6f", metrics.hausdorff_distance)
    LOGGER.info("summary degree2_ratio=%.6f", metrics.degree2_ratio)
    LOGGER.info("summary segments=%s", metrics.segment_count)
    LOGGER.info("summary saved_outputs=%s", artifacts.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
