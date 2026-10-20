"""One place for every data/model path, so the same code runs locally and on Kaggle.

Locally nothing changes: paths default to <project>/data/... and <project>/models.
On Kaggle we point them elsewhere with environment variables, e.g. in a notebook:

    import os
    os.environ["RSNA_RAW"]       = "/kaggle/input/rsna-knee-abnormality-detection"  # competition data (read-only)
    os.environ["RSNA_PROCESSED"] = "/kaggle/working/processed"                      # our npz volumes
    os.environ["RSNA_LABELS"]    = "/kaggle/input/rsna-knee-code/labels.csv"        # from our code dataset
    os.environ["RSNA_MODELS"]    = "/kaggle/working/models"
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env_path(var: str, default: Path) -> Path:
    return Path(os.environ[var]) if os.environ.get(var) else default


RAW = _env_path("RSNA_RAW", ROOT / "data" / "raw")
PROCESSED = _env_path("RSNA_PROCESSED", ROOT / "data" / "processed")
LABELS = _env_path("RSNA_LABELS", ROOT / "data" / "labels.csv")
MODELS = _env_path("RSNA_MODELS", ROOT / "models")
ORIENT = _env_path("RSNA_ORIENT", ROOT / "data" / "orientation_train.csv")  # from src/orientation.py
