"""Glue used by train.py, evaluate.py and demo.py: split handling and one-config retrieval."""
import numpy as np
import pandas as pd

import config as C
import features
from metrics import RankResult, distance_matrix, rank_and_score
from pca import GalleryPCA


def load_data() -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    if not C.SPLIT_CSV.exists():
        raise SystemExit("data/split.csv missing - run: python src/prepare_data.py")
    df = pd.read_csv(C.SPLIT_CSV)
    feats = features.load_all(df)
    idx = {role: np.flatnonzero(df["role"].to_numpy() == role) for role in ("gallery", "val", "test")}
    return df, feats, idx


def fit_pca(x: np.ndarray, gallery_idx: np.ndarray) -> GalleryPCA:
    return GalleryPCA(max(C.PCA_DIMS)).fit(x[gallery_idx])  # gallery only: no query leakage


def represent(x_gallery: np.ndarray, x_query: np.ndarray, pca: GalleryPCA, variant: str, d: int | None):
    """Apply a variant (raw / pca / pca_whiten) to both the gallery and the queries."""
    if variant == "raw":
        return x_gallery, x_query
    whiten = variant == "pca_whiten"
    return pca.transform(x_gallery, d, whiten), pca.transform(x_query, d, whiten)


def run_config(x: np.ndarray, pca: GalleryPCA, idx: dict[str, np.ndarray], labels: np.ndarray,
               query_role: str, distance: str, variant: str, d: int | None) -> RankResult:
    g, q = represent(x[idx["gallery"]], x[idx[query_role]], pca, variant, d)
    dist = distance_matrix(q, g, distance)
    return rank_and_score(dist, labels[idx[query_role]], labels[idx["gallery"]])
