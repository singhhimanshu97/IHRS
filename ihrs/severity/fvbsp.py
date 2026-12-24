"""PROPOSED - FVBSP: Fed-boost Voting based Severity Prediction (Algorithm 2)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ..config import SeverityConfig
from ..federated import predict_proba
from .data import FedData
from .training import run_fl


def majority_vote(p_fl: np.ndarray, p_gb: np.ndarray) -> np.ndarray:
    """Alg. 2 line 13. Agreeing votes win; on a 1-1 tie the more confident model wins."""
    a, b = p_fl.argmax(1), p_gb.argmax(1)
    return np.where(a == b, a, np.where(p_fl.max(1) >= p_gb.max(1), a, b))


class FVBSP:
    """Lines 1-9: federated training with the class-balanced loss of Eq. (7), upload indicator
    delta_{n,p} and sample-size weighted aggregation. Line 10: gradient boosting.
    Lines 11-13: majority vote of both predictions."""

    def __init__(self, cfg: SeverityConfig, seed: int = 42):
        self.cfg, self.seed = cfg, seed

    def fit(self, d: FedData, track: bool = False):
        c = self.cfg
        self.fl_model, self.history = run_fl(d, c, hidden=c.hidden, seed=self.seed, class_balanced=True,
                                             weighted=True, upload_prob=c.upload_prob, track=track)
        self.gb = HistGradientBoostingClassifier(max_iter=c.gb_estimators, learning_rate=c.gb_lr,
                                                 random_state=self.seed)          # line 10
        self.gb.fit(d.X_train, d.y_train)
        return self

    def predict_all(self, X):
        p_fl = predict_proba(self.fl_model, X)                                   # line 11
        p_gb = self.gb.predict_proba(X)                                          # line 12
        return majority_vote(p_fl, p_gb), p_fl.argmax(1), p_gb.argmax(1)         # line 13

    def predict(self, X):
        return self.predict_all(X)[0]
