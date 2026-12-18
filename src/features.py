"""Descriptors: ResNet-50 embeddings, HSV colour histogram, HOG, and colour+HOG.

Run `python src/features.py` to extract and cache everything for all 15-breed images.
Features are cached in cache/ (git-ignored) keyed by a hash of the image list.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

import config as C


# --------------------------------------------------------------------------- hand-crafted
def _load_small(path: str) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((C.HAND_SIZE, C.HAND_SIZE), Image.BILINEAR)
        return np.asarray(im, dtype=np.float64) / 255.0


def colour_histogram(rgb: np.ndarray) -> np.ndarray:
    """Joint 8x8x8 HSV histogram, L1-normalised, then square-rooted (Hellinger)."""
    hsv = rgb2hsv(rgb).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=(C.HSV_BINS,) * 3, range=((0, 1),) * 3)
    hist = hist.ravel()
    hist /= hist.sum()
    return np.sqrt(hist)


def hog_descriptor(rgb: np.ndarray) -> np.ndarray:
    return hog(rgb2gray(rgb), orientations=C.HOG_ORIENTATIONS,
               pixels_per_cell=C.HOG_PIXELS_PER_CELL, cells_per_block=C.HOG_CELLS_PER_BLOCK,
               block_norm="L2-Hys", feature_vector=True)


def _hand_one(path: str) -> tuple[np.ndarray, np.ndarray]:
    rgb = _load_small(path)
    return colour_histogram(rgb), hog_descriptor(rgb)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def combine_colour_hog(colour: np.ndarray, hog_: np.ndarray) -> np.ndarray:
    """Concatenate after unit-normalising each part, so both get equal weight."""
    return np.hstack([_unit(colour), _unit(hog_)])


# --------------------------------------------------------------------------- CNN
def _debug_feature(path: str) -> np.ndarray:
    """Torch-free stand-in used ONLY by tests/smoke_test.py (COM404_CNN_BACKEND=debug)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((8, 8), Image.BILINEAR), dtype=np.float64).ravel() / 255.0


def _cnn_model(backend: str):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights if backend == "resnet50" else None)  # random init for tests
    model.fc = torch.nn.Identity()  # 2048-D global-average-pooled embedding
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.eval().to(device), weights.transforms(), device


def extract_cnn(paths: list[str], backend: str | None = None, batch_size: int = C.CNN_BATCH_SIZE) -> np.ndarray:
    backend = backend or C.CNN_BACKEND
    if backend == "debug":
        return np.stack([_debug_feature(p) for p in paths])

    import torch
    from torch.utils.data import DataLoader, Dataset
    from tqdm import tqdm

    model, preprocess, device = _cnn_model(backend)

    class _DS(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as im:
                return preprocess(im.convert("RGB"))

    workers = 0 if os.name == "nt" else 2
    out = []
    with torch.no_grad():
        for batch in tqdm(DataLoader(_DS(), batch_size=batch_size, num_workers=workers), desc=f"CNN [{device}]"):
            out.append(model(batch.to(device)).cpu().numpy())
    return np.vstack(out).astype(np.float64)


# --------------------------------------------------------------------------- cache + API
def _key(df: pd.DataFrame) -> str:
    return hashlib.md5("\n".join(df["path"]).encode()).hexdigest()[:8]


def load_all(df: pd.DataFrame | None = None, verbose: bool = True) -> dict[str, np.ndarray]:
    """Return {descriptor: (n_images, dim) array} in the row order of data/split.csv."""
    if df is None:
        df = pd.read_csv(C.SPLIT_CSV)
    C.make_dirs()
    key = _key(df)
    abs_paths = [str(C.ROOT / p) for p in df["path"]]

    hand_f = C.CACHE_DIR / f"hand_{key}.npz"
    if hand_f.exists():
        z = np.load(hand_f)
        colour, hog_ = z["colour"], z["hog"]
    else:
        if verbose:
            print(f"Extracting colour + HOG for {len(abs_paths)} images ...")
        res = Parallel(n_jobs=-1, batch_size=16)(delayed(_hand_one)(p) for p in abs_paths)
        colour = np.stack([r[0] for r in res])
        hog_ = np.stack([r[1] for r in res])
        np.savez_compressed(hand_f, colour=colour, hog=hog_)

    cnn_f = C.CACHE_DIR / f"cnn_{C.CNN_BACKEND}_{key}.npy"
    if cnn_f.exists():
        cnn = np.load(cnn_f)
    else:
        if verbose:
            print(f"Extracting CNN embeddings (backend={C.CNN_BACKEND}) ...")
        cnn = extract_cnn(abs_paths)
        np.save(cnn_f, cnn)

    return {"cnn": cnn, "colour": colour, "hog": hog_, "colour_hog": combine_colour_hog(colour, hog_)}


def describe_image(path: str | Path) -> dict[str, np.ndarray]:
    """Descriptors for one arbitrary image (used by demo.py)."""
    colour, hog_ = _hand_one(str(path))
    cnn = extract_cnn([str(path)])[0]
    return {"cnn": cnn[None], "colour": colour[None], "hog": hog_[None],
            "colour_hog": combine_colour_hog(colour[None], hog_[None])}


if __name__ == "__main__":
    C.seed_everything()
    feats = load_all()
    for name, arr in feats.items():
        print(f"{name:11s} {arr.shape}")
