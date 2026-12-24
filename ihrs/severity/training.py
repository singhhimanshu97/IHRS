"""Generic federated training loop used by FVBSP, FedAvg and DeepRF."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from ..config import SeverityConfig
from ..federated import (MLP, aggregate, class_balanced_weights, get_vec, local_train,
                         predict_proba, set_vec)
from ..utils import set_seed
from .data import FedData


def run_fl(d: FedData, cfg: SeverityConfig, *, hidden, seed: int, class_balanced: bool,
           weighted: bool, upload_prob: float, track: bool = False, select=None):
    """Returns (model, history). ``select(round) -> list of client ids`` lets a
    caller restrict participation (used for the single-client baseline)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    Xt, yt = torch.as_tensor(d.X_train), torch.as_tensor(d.y_train)
    model = MLP(d.X_train.shape[1], hidden, d.n_classes)
    w = get_vec(model)                                                    # line 1: w_0
    hist = []
    for n in range(cfg.global_rounds):                                    # line 2
        ids = range(len(d.clients)) if select is None else select(n)
        vecs, sizes, delta = [], [], []
        for p in ids:                                                     # line 3
            idx = d.clients[p]
            set_vec(model, w)                                             # line 4
            cw = class_balanced_weights(d.y_train[idx], d.n_classes, cfg.cb_gamma) if class_balanced else None
            local_train(model, Xt[idx], yt[idx], task="clf", epochs=cfg.local_epochs,   # lines 5-7
                        batch=cfg.batch_size, lr=cfg.lr, momentum=cfg.momentum,
                        class_weights=cw, generator=g)
            vecs.append(get_vec(model))                                   # line 8
            sizes.append(len(idx))
            delta.append(int(rng.random() < upload_prob))                 # delta_{n,p}
        w = aggregate(vecs, sizes, delta, w, weighted=weighted)           # line 9
        if track:
            set_vec(model, w)
            pr = predict_proba(model, d.X_test)
            hist.append({"round": n + 1,
                         "accuracy": float((pr.argmax(1) == d.y_test).mean()),
                         "balanced_accuracy": balanced_accuracy_score(d.y_test, pr.argmax(1)),
                         "loss": float(F.nll_loss(torch.log(torch.as_tensor(pr) + 1e-12),
                                                  torch.as_tensor(d.y_test)))})
    set_vec(model, w)
    return model, hist
