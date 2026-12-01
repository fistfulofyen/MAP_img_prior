"""Project folders, relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"  # Set3C (downloaded by DeepInverse) and the image-type test set
DEG_DIR = ROOT / "degradations"  # Levin et al. motion kernels (downloaded by DeepInverse)
RESULTS_DIR = ROOT / "results"
