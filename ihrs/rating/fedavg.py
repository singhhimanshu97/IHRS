"""BASELINE - hospital-side FedAvg for rating prediction (Fig. 10a).

Hospitals are grouped into clients by US state (regional, non-IID data). A
fixed number of randomly chosen clients upload model weights in each round.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import RatingConfig
from ..federated import MLP, aggregate, get_vec, local_train, n_params, set_vec
from ..utils import set_seed


def state_clients(states: np.ndarray, n_clients: int) -> list[np.ndarray]:
    """Greedy balanced assignment of whole states to clients (largest first)."""
    uniq, counts = np.unique(states, return_counts=True)
    load = np.zeros(n_clients)
    owner = {}
    for s in uniq[np.argsort(-counts)]:
        c = int(np.argmin(load))
        owner[s] = c
        load[c] += counts[uniq == s][0]
    cid = np.array([owner[s] for s in states])
    return [np.where(cid == c)[0] for c in range(n_clients) if (cid == c).any()]


def train_fedavg_regressor(X: np.ndarray, y: np.ndarray, clients: list[np.ndarray],
                           cfg: RatingConfig, seed: int = 42):
    """Returns (global model, bits uploaded per round)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    model = MLP(X.shape[1], (32, 16), 1)
    w = get_vec(model)
    k = min(cfg.fl_selected_clients, len(clients))
    for _ in range(cfg.fl_rounds):
        chosen = rng.choice(len(clients), size=k, replace=False)
        vecs, sizes = [], []
        for c in chosen:
            set_vec(model, w)
            idx = clients[c]
            local_train(model, Xt[idx], yt[idx], task="reg", epochs=cfg.fl_local_epochs,
                        batch=32, lr=0.01, generator=g)
            vecs.append(get_vec(model))
            sizes.append(len(idx))
        w = aggregate(vecs, sizes, [1] * len(vecs), w, weighted=True)
    set_vec(model, w)
    bits_per_round = k * n_params(model) * 32
    return model, bits_per_round
