"""Shared data split for every hospital-rating experiment (80/20, random_state = seed)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..data import RATING_FEATURES, RATING_TARGET, load_rated_mask, load_ratings, load_subfeatures


@dataclass
class RatingSplit:
    X: np.ndarray          # 9 feature star ratings (raw)
    y: np.ndarray          # overall hospital star rating
    tr: np.ndarray
    te: np.ndarray
    sub: dict              # HCAHPS sub-questions per feature (EEHRP stage 1)
    rated: np.ndarray      # True where CMS publishes an overall rating (False = filled with 3)
    state: np.ndarray      # CMS state code (first two CCN digits) for FL clients

    def scaled(self, train_rows=None, noise=None):
        rows = self.tr if train_rows is None else train_rows
        sc = StandardScaler().fit(self.X[rows])
        Xs = sc.transform(self.X)
        if noise is not None:
            Xs = Xs + noise
        return Xs


def rating_split(seed: int, test_size: float = 0.2) -> RatingSplit:
    r = load_ratings()
    X = r[RATING_FEATURES].to_numpy(dtype=float)
    y = r[RATING_TARGET].to_numpy(dtype=float)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
    return RatingSplit(X, y, tr, te, load_subfeatures(), load_rated_mask(), (r["id"].to_numpy() // 10000))


def gaussian_noise(shape, sigma_max: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean Gaussian noise with a per-row standard deviation ~ U(0, sigma_max)."""
    return rng.normal(size=shape) * rng.uniform(0, sigma_max, (shape[0], 1))
