"""PCA via SVD, fitted on the gallery only. One fit serves every dimensionality d
(the first d components of a larger PCA are the d-component PCA)."""
import numpy as np


class GalleryPCA:
    def __init__(self, max_components: int):
        self.max_components = max_components

    def fit(self, x: np.ndarray) -> "GalleryPCA":
        n, dim = x.shape
        self.n_components_ = min(self.max_components, n - 1, dim)
        self.mean_ = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - self.mean_, full_matrices=False)
        var = s ** 2 / (n - 1)
        self.components_ = vt[: self.n_components_]
        self.explained_variance_ = var[: self.n_components_]
        self.explained_variance_ratio_ = var[: self.n_components_] / var.sum()
        return self

    def transform(self, x: np.ndarray, d: int, whiten: bool = False) -> np.ndarray:
        d = min(d, self.n_components_)
        z = (x - self.mean_) @ self.components_[:d].T
        if whiten:  # unit variance per component: equalises all directions
            z = z / np.sqrt(self.explained_variance_[:d] + 1e-12)
        return z
