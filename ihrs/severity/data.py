"""Train/test preparation shared by every severity model (split, scaling, noise, SMOTE, clients)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..config import SeverityConfig
from ..federated import dirichlet_partition


@dataclass
class FedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    clients: list = field(default_factory=list)   # index arrays into X_train
    n_classes: int = 2


def prepare(X, y, cfg: SeverityConfig, *, seed: int, fraction: float = 1.0,
            noise: bool = False, smote: bool = False, n_clients: int | None = None) -> FedData:
    rng = np.random.default_rng(seed)
    n_classes = int(y.max()) + 1
    if fraction < 1.0:
        keep, _ = train_test_split(np.arange(len(y)), train_size=fraction, stratify=y, random_state=seed)
        X, y = X[keep], y[keep]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.test_size, stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if noise:   # Gaussian noise (mean 0, per-sample sigma ~ U(0, noise_std_max)) on the training data
        Xtr = Xtr + rng.normal(size=Xtr.shape) * rng.uniform(0, cfg.noise_std_max, (len(Xtr), 1))
    if smote:
        from imblearn.over_sampling import SMOTE
        Xtr, ytr = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    clients = dirichlet_partition(ytr, n_clients or cfg.num_clients, cfg.dirichlet_alpha, rng)
    return FedData(Xtr.astype(np.float32), ytr.astype(np.int64), Xte.astype(np.float32),
                   yte.astype(np.int64), clients, n_classes)
