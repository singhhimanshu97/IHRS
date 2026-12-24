"""Minimal federated-learning toolkit (PyTorch).

Models are small MLPs whose parameters are moved around as flat vectors, which
keeps aggregation (Alg. 2, line 9) explicit and fast enough to simulate
hundreds of patient clients on a CPU.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple, n_out: int):
        super().__init__()
        dims = [n_in, *hidden]
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(dims[-1], n_out)
        # optional neuron masks (used by MuPFL's BAVD pruning)
        self.masks = [None] * len(hidden)

    def features(self, x, return_all: bool = False):
        acts = []
        for i, layer in enumerate(self.hidden):
            x = F.relu(layer(x))
            if self.masks[i] is not None:
                x = x * self.masks[i]
            acts.append(x)
        return (x, acts) if return_all else x

    def forward(self, x):
        return self.out(self.features(x))


def get_vec(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vec(model: nn.Module, vec: torch.Tensor) -> None:
    vector_to_parameters(vec.clone(), model.parameters())


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------
# Client partitioning
# --------------------------------------------------------------------------
def dirichlet_partition(y: np.ndarray, n_clients: int, alpha: float, rng: np.random.Generator,
                        min_size: int = 2) -> list[np.ndarray]:
    """Non-IID, long-tailed label split: class proportions per client ~ Dir(alpha)."""
    classes = np.unique(y)
    for _ in range(100):
        parts = [[] for _ in range(n_clients)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            props = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
            for p, chunk in enumerate(np.split(idx, cuts)):
                parts[p].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            break
    return [rng.permutation(np.array(p, dtype=int)) for p in parts]


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
def class_balanced_weights(y_client: np.ndarray, n_classes: int, gamma: float) -> torch.Tensor:
    """alpha_{p,c} = (1 - gamma) / (1 - gamma^{n_{p,c}})  (0 when n_{p,c} = 0), Eq. (7).

    Normalised so that the weights of the classes present sum to their count.
    """
    counts = np.bincount(y_client, minlength=n_classes).astype(float)
    w = np.zeros(n_classes)
    nz = counts > 0
    w[nz] = (1.0 - gamma) / (1.0 - np.power(gamma, counts[nz]))
    if w.sum() > 0:
        w = w / w.sum() * nz.sum()
    return torch.tensor(w, dtype=torch.float32)


# --------------------------------------------------------------------------
# Local training (Alg. 2, lines 4-8)
# --------------------------------------------------------------------------
def local_train(model: nn.Module, X: torch.Tensor, y: torch.Tensor, *, task: str,
                epochs: int, batch: int, lr: float, momentum: float = 0.9,
                class_weights: torch.Tensor | None = None, generator=None) -> None:
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.train()
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            out = model(X[idx])
            if task == "clf":
                loss = F.cross_entropy(out, y[idx], weight=class_weights)
            else:
                loss = F.mse_loss(out.view(-1), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def aggregate(vectors: list[torch.Tensor], sizes: list[int], delta: list[int],
              previous: torch.Tensor, weighted: bool = True) -> torch.Tensor:
    """Alg. 2, line 9: sum_p delta |D_p| w_p / sum_p delta |D_p|; keep w_{n-1} if no uploads."""
    coeff = np.array([d * (s if weighted else 1) for s, d in zip(sizes, delta)], dtype=float)
    if coeff.sum() == 0:
        return previous.clone()
    coeff = coeff / coeff.sum()
    out = torch.zeros_like(previous)
    for c, v in zip(coeff, vectors):
        if c > 0:
            out += float(c) * v
    return out


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray | torch.Tensor) -> np.ndarray:
    model.eval()
    X = torch.as_tensor(X, dtype=torch.float32)
    return torch.softmax(model(X), dim=1).numpy()


@torch.no_grad()
def predict_value(model: nn.Module, X) -> np.ndarray:
    model.eval()
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy().ravel()
