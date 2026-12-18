"""Distances, ranking metrics (Precision@K, AP/mAP) and bootstrap CIs."""
from dataclasses import dataclass

import numpy as np

import config as C


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def distance_matrix(queries: np.ndarray, gallery: np.ndarray, metric: str) -> np.ndarray:
    """(n_queries, n_gallery) distances; smaller = more similar."""
    if metric == "cosine":
        return 1.0 - l2_normalise(queries) @ l2_normalise(gallery).T
    if metric == "euclidean":
        d2 = (queries ** 2).sum(1)[:, None] + (gallery ** 2).sum(1)[None, :] - 2.0 * queries @ gallery.T
        return np.sqrt(np.maximum(d2, 0.0))
    raise ValueError(f"unknown metric {metric}")


@dataclass
class RankResult:
    order: np.ndarray        # (n_q, n_g) gallery indices, best first
    precision_at_k: np.ndarray  # (n_q,)
    average_precision: np.ndarray  # (n_q,)

    @property
    def p_at_k(self) -> float:
        return float(self.precision_at_k.mean())

    @property
    def mean_ap(self) -> float:
        return float(self.average_precision.mean())


def rank_and_score(dist: np.ndarray, q_labels: np.ndarray, g_labels: np.ndarray, k: int = C.K) -> RankResult:
    """Full-gallery ranking. A hit = same breed. AP is computed over the whole ranking."""
    order = np.argsort(dist, axis=1, kind="stable")
    rel = g_labels[order] == q_labels[:, None]
    precision_at_k = rel[:, :k].mean(axis=1)
    precision_at_rank = np.cumsum(rel, axis=1) / np.arange(1, rel.shape[1] + 1)
    n_rel = np.maximum(rel.sum(axis=1), 1)
    ap = (precision_at_rank * rel).sum(axis=1) / n_rel
    return RankResult(order, precision_at_k, ap)


def bootstrap_ci(values: np.ndarray, iters: int = C.BOOTSTRAP_ITERS, seed: int = C.SEED) -> tuple[float, float]:
    """95 % percentile bootstrap CI of the mean over queries."""
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(values), size=(iters, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
