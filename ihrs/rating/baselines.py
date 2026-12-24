"""BASELINES for hospital rating prediction (Sec. 5): 1D CNN, SCNN, TFNN, XGBoost, KNN, RF.

All of them take the 9 HCAHPS feature ratings of a hospital as input.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from ..config import RatingConfig
from ..utils import set_seed, torch_predict, train_torch_regressor

BASELINES = ["1DCNN", "XGBoost", "KNN", "SCNN", "TFNN", "RF"]


class Deep1DCNN(nn.Module):
    """Baseline "1D CNN": 16 layers = 3 x (Conv, BN, MaxPool, Dropout) + Flatten + 3 Dense."""

    def __init__(self, n_in: int):
        super().__init__()

        def block(cin, k, pool):
            return [nn.Conv1d(cin, 64, k, padding="same"), nn.ReLU(), nn.BatchNorm1d(64),
                    nn.MaxPool1d(pool, ceil_mode=True), nn.Dropout(0.2)]
        self.features = nn.Sequential(*block(1, 6, 3), *block(64, 3, 2), *block(64, 3, 2))
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, n_in)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 64), nn.ReLU(),
                                  nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class SimpleCNN(nn.Module):
    """Baseline "SCNN": Conv(64, k=3) -> MaxPool(2) -> Flatten -> Dense(32) -> Dense(1)."""

    def __init__(self, n_in: int):
        super().__init__()
        n_flat = 64 * ((n_in - 2) // 2)
        self.net = nn.Sequential(nn.Conv1d(1, 64, 3), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten(),
                                 nn.Linear(n_flat, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x.unsqueeze(1))


class TFNN(nn.Module):
    """Transformer-inspired NN: multi-head self-attention (4 heads, key size 8),
    two LayerNorm blocks, 1D conv (64 filters, k = 1) + ReLU, Flatten, Dense(64), linear output.

    Each scalar rating is treated as a token and embedded (with a learned
    positional embedding) before attention; attention uses a residual
    connection. Without the embedding, LayerNorm over a 1-dim token would
    erase the input, so this is the minimal working form of that design.
    """

    def __init__(self, n_in: int, heads: int = 4, key_dim: int = 8, d_model: int = 16):
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_in, d_model))
        self.heads, self.key_dim = heads, key_dim
        self.q = nn.Linear(d_model, heads * key_dim)
        self.k = nn.Linear(d_model, heads * key_dim)
        self.v = nn.Linear(d_model, heads * key_dim)
        self.o = nn.Linear(heads * key_dim, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, 64, 1)
        self.ln2 = nn.LayerNorm(64)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * n_in, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        b, n = x.shape
        h = self.embed(x.unsqueeze(-1)) + self.pos                       # (b, n, d)
        q = self.q(h).view(b, n, self.heads, self.key_dim).transpose(1, 2)
        k = self.k(h).view(b, n, self.heads, self.key_dim).transpose(1, 2)
        v = self.v(h).view(b, n, self.heads, self.key_dim).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / self.key_dim ** 0.5, dim=-1)
        a = (att @ v).transpose(1, 2).reshape(b, n, -1)
        h = self.ln1(h + self.o(a))
        h = torch.relu(self.conv(h.transpose(1, 2))).transpose(1, 2)    # (b, n, 64)
        h = self.ln2(h)
        return self.head(h)


def fit_predict_baseline(name: str, Xtr, ytr, Xte, cfg: RatingConfig, seed: int = 42):
    set_seed(seed)
    if name == "RF":
        m = RandomForestRegressor(n_estimators=cfg.rf_trees, random_state=seed, n_jobs=-1)
        return m.fit(Xtr, ytr).predict(Xte)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=cfg.xgb_trees, random_state=seed, n_jobs=2, verbosity=0)
        return m.fit(Xtr, ytr).predict(Xte)
    if name == "KNN":
        return KNeighborsRegressor(n_neighbors=cfg.knn_k).fit(Xtr, ytr).predict(Xte)
    nets = {"1DCNN": Deep1DCNN, "SCNN": SimpleCNN, "TFNN": TFNN}
    if name in nets:
        model = nets[name](Xtr.shape[1])
        train_torch_regressor(model, Xtr, ytr, epochs=cfg.nn_epochs, batch=cfg.nn_batch,
                              lr=cfg.nn_lr, patience=cfg.nn_patience, seed=seed)
        return torch_predict(model, Xte)
    raise ValueError(name)
