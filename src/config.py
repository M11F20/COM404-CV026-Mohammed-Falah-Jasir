"""Single source of truth for paths and hyper-parameters.

Two environment variables exist for testing only (tests/smoke_test.py):
  COM404_ROOT         redirect data/, cache/ and results/ to another folder
  COM404_CNN_BACKEND  resnet50 (default) | resnet50-random | debug
"""
import os
import random
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("COM404_ROOT", REPO_ROOT))

DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "raw" / "Images"
SPLIT_CSV = DATA_DIR / "split.csv"
CACHE_DIR = ROOT / "cache"  # git-ignored: extracted features
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
SELECTED_JSON = RESULTS_DIR / "selected_config.json"
METRICS_JSON = RESULTS_DIR / "test_metrics.json"

SEED = 42
N_BREEDS = 15
VAL_FRAC = 0.10   # validation queries: choose PCA size per descriptor
TEST_FRAC = 0.10  # test queries: reported numbers only
K = 5             # Precision@K

CNN_BACKEND = os.environ.get("COM404_CNN_BACKEND", "resnet50")

# Hand-crafted descriptors (images resized to HAND_SIZE x HAND_SIZE)
HAND_SIZE = 128
HSV_BINS = 8  # 8*8*8 = 512-D joint histogram
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)  # 7*7*2*2*9 = 1764-D

CNN_BATCH_SIZE = 64
PCA_DIMS = (16, 32, 64, 128, 256)
DESCRIPTORS = ("cnn", "colour", "hog", "colour_hog")
DISTANCES = ("cosine", "euclidean")
VARIANTS = ("raw", "pca", "pca_whiten")

BOOTSTRAP_ITERS = 2000

DESCRIPTOR_LABELS = {
    "cnn": "ResNet-50 (CNN)",
    "colour": "HSV colour hist.",
    "hog": "HOG",
    "colour_hog": "Colour + HOG",
}


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def make_dirs() -> None:
    for d in (CACHE_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def breed_name(folder: str) -> str:
    """'n02085620-Chihuahua' -> 'Chihuahua'."""
    return folder.split("-", 1)[-1].replace("_", " ")
