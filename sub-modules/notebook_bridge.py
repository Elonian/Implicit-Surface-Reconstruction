"""Small bridge utilities for reusing package code inside the assignment notebook."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.imls import compute_neighbor_counts, evaluate_imls  # noqa: E402
from src.marching_squares import CASE_TO_EDGES, EDGE_TO_POINTS, POINTS_TO_OFFSET  # noqa: E402


def get_f_value_for_notebook(x, points, normals, eps=1e-2):
    neighbor_counts = compute_neighbor_counts(points, eps)
    return evaluate_imls(x, points, normals, eps=eps, neighbor_counts=neighbor_counts)

