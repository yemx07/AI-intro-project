"""Paths and constants shared by training, evaluation and the app."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- paths -----
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("RPS_DATA_DIR") or (ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "splits"
MODEL_DIR = Path(os.environ.get("RPS_MODEL_DIR") or (ROOT / "models"))
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
WEB_CAPTURE_DIR = DATA_DIR / "webcam_raw"

DEFAULT_CHECKPOINT = MODEL_DIR / "best_model.pt"

# --------------------------------------------------------------- labels -----
# Order is used for tensors, plots and the game mapping. Keep it stable:
# checkpoints store this list, so a different order silently breaks inference.
CLASSES = ("rock", "paper", "scissors")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
CLASS_ZH = {"rock": "石头", "paper": "布", "scissors": "剪刀"}

# ------------------------------------------------------------ image size ----
IMG_SIZE = 96
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ----------------------------------------------------------------- misc -----
SEED = 42
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip"


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes into."""
    for path in (DATA_DIR, RAW_DIR, SPLIT_DIR, MODEL_DIR, RESULTS_DIR, FIG_DIR):
        path.mkdir(parents=True, exist_ok=True)