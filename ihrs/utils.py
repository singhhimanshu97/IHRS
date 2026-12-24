"""Shared helpers: seeding, metrics (Eqs. 17-19), I/O and a small torch trainer."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, explained_variance_score,
                             f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)

from .config import FIGURES, TABLES

torch.set_num_threads(max(1, os.cpu_count() or 1))


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dirs() -> None:
    for d in (FIGURES, TABLES):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    """R2 (Eq. 18), RMSE (Eq. 19), MAE, MAPE in % (Eq. 17), explained variance."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MAPE": float(np.mean(np.abs((y_pred - y_true) / y_true)) * 100.0),
        "ExplainedVariance": explained_variance_score(y_true, y_pred),
    }


def classification_metrics(y_true, y_pred, average: str = "weighted") -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "F1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------
def write_txt(df: pd.DataFrame, path: Path) -> Path:
    """Tab-separated text, full precision, header in the first line. Spaces inside labels
    become underscores, so gnuplot, pandas and pgfplots all read one field per column."""
    ensure_dirs()
    df = df.copy()
    df.columns = [str(c).replace(" ", "_") for c in df.columns]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.replace(" ", "_", regex=False)
    df.to_csv(path, sep="\t", index=False)
    return path


def save_figure_data(df: pd.DataFrame, name: str) -> Path:
    """Numbers behind a figure -> results/figure_data/<name>.txt"""
    return write_txt(df, FIGURES / f"{name}.txt")


def save_table(df: pd.DataFrame, name: str) -> Path:
    """A table of the paper -> results/tables/<name>.txt"""
    return write_txt(df, TABLES / f"{name}.txt")


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t0 = time.time()
        print(f"[start] {self.label}", flush=True)
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0
        status = "failed" if exc[0] else "done "
        print(f"[{status}] {self.label} ({self.seconds:.1f}s)", flush=True)


# --------------------------------------------------------------------------
# Torch regression trainer (Adam + MSE + early stopping + ReduceLROnPlateau)
# --------------------------------------------------------------------------
def train_torch_regressor(model: torch.nn.Module, X: np.ndarray, y: np.ndarray, *,
                          epochs: int, batch: int, lr: float, patience: int,
                          val_split: float = 0.2, seed: int = 42,
                          weight_decay: float = 0.0) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32).view(-1, 1)
    n_val = max(1, int(len(X) * val_split))
    # Keras' validation_split takes the *last* fraction of the data
    Xtr, ytr, Xva, yva = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-6)
    loss_fn = torch.nn.MSELoss()
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xva), yva).item()
        sched.step(v)
        if v < best - 1e-6:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def torch_predict(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32)).numpy().ravel()
