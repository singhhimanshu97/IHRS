"""BASELINES for patient severity prediction (Sec. 5).

FedAvg  dense(16) - dense(8) - softmax, plain cross-entropy, uniform averaging
MuPFL   same layers, each followed by BAVD pruning of low-activation neurons;
        clients clustered by cosine similarity of weights + BAVD activations,
        one aggregated model per cluster
DeepRF  FedAvg-trained dense(16) - dense(8) feature extractor + RF (100 trees)
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier

from ..config import SeverityConfig
from ..federated import MLP, aggregate, get_vec, local_train, predict_proba, set_vec
from ..utils import set_seed
from .data import FedData
from .training import run_fl


def fedavg(d: FedData, cfg: SeverityConfig, seed: int):
    model, _ = run_fl(d, cfg, hidden=cfg.baseline_hidden, seed=seed, class_balanced=False,
                      weighted=False, upload_prob=1.0)
    return predict_proba(model, d.X_test).argmax(1), model


def deeprf(d: FedData, cfg: SeverityConfig, seed: int):
    _, model = fedavg(d, cfg, seed)
    with torch.no_grad():
        f_tr = model.features(torch.as_tensor(d.X_train)).numpy()
        f_te = model.features(torch.as_tensor(d.X_test)).numpy()
    rf = RandomForestClassifier(n_estimators=cfg.rf_trees, random_state=seed, n_jobs=-1).fit(f_tr, d.y_train)
    return rf.predict(f_te)


def mupfl(d: FedData, cfg: SeverityConfig, seed: int):
    """Multi-level personalised FL with BAVD pruning and client clustering."""
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xt, yt = torch.as_tensor(d.X_train), torch.as_tensor(d.y_train)
    model = MLP(d.X_train.shape[1], cfg.baseline_hidden, d.n_classes)
    P = len(d.clients)
    M = min(cfg.mupfl_clusters, P)
    cluster_w = [get_vec(model) for _ in range(M)]
    assign = np.arange(P) % M
    masks_per_client = [[None] * len(cfg.baseline_hidden) for _ in range(P)]
    for n in range(cfg.global_rounds):
        vecs, acts = [], []
        for p in range(P):
            idx = d.clients[p]
            set_vec(model, cluster_w[assign[p]])
            model.masks = masks_per_client[p]
            local_train(model, Xt[idx], yt[idx], task="clf", epochs=cfg.local_epochs,
                        batch=cfg.batch_size, lr=cfg.lr, momentum=cfg.momentum, generator=g)
            with torch.no_grad():
                model.masks = [None] * len(cfg.baseline_hidden)
                _, layer_acts = model.features(Xt[idx], return_all=True)
                mean_act = [a.mean(0) for a in layer_acts]
            # BAVD: drop neurons whose mean activation is below the q-quantile
            masks_per_client[p] = [(m >= torch.quantile(m, cfg.mupfl_bavd_quantile)).float()
                                   for m in mean_act]
            vecs.append(get_vec(model))
            acts.append(torch.cat(mean_act).numpy())
        V = torch.stack(vecs).numpy()
        A = np.stack(acts)
        feat = np.hstack([V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12),
                          A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)])
        assign = KMeans(M, n_init=5, random_state=seed).fit_predict(feat)
        sizes = [len(c) for c in d.clients]
        for m in range(M):
            members = np.where(assign == m)[0]
            if len(members):
                cluster_w[m] = aggregate([vecs[i] for i in members], [sizes[i] for i in members],
                                         [1] * len(members), cluster_w[m])
    # global evaluation: size-weighted ensemble of the cluster (personalised) models
    probs = 0
    model.masks = [None] * len(cfg.baseline_hidden)
    for m in range(M):
        wsum = sum(len(d.clients[i]) for i in np.where(assign == m)[0])
        if wsum:
            set_vec(model, cluster_w[m])
            probs = probs + wsum * predict_proba(model, d.X_test)
    return np.asarray(probs).argmax(1)
