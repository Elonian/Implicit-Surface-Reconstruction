"""Named config locations used by scripts and experiments."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECONSTRUCTION_CONFIG = PROJECT_ROOT / "configs" / "reconstruction.yaml"


def get_config_path(name: str = "reconstruction") -> Path:
    if name != "reconstruction":
        raise KeyError(f"Unknown config: {name}")
    return DEFAULT_RECONSTRUCTION_CONFIG

