"""PROPOSED - EEHRP: Explainable Ensemble-based Hospital Rating Prediction (Algorithm 1)."""
from __future__ import annotations

import numpy as np
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ..config import RatingConfig
from ..utils import set_seed, torch_predict, train_torch_regressor


class SubFeatureCNN(nn.Module):
    """Stage-1 CNN of EEHRP: sub-question vector -> one feature's star rating."""

    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1))


class EEHRP:
    """CNN (per input feature, from HCAHPS sub-questions) -> Random Forest -> TreeSHAP.

    Line 1   : CNN model K predicts the rating of every input feature from its sub-features.
    Lines 2-6: B bootstrapped trees on random feature subsets (size m), averaged.
    Lines 7-9: TreeSHAP per tree, averaged over the ensemble (``explain``).
    """

    def __init__(self, cfg: RatingConfig, seed: int = 42):
        self.cfg, self.seed = cfg, seed
        self.stage1 = {}

    # ---- stage 1 ---------------------------------------------------------
    def _fit_stage1(self, sub, train_idx):
        for j, (feat, (X, y, _)) in enumerate(sub.items()):
            imp = SimpleImputer(strategy="median").fit(X[train_idx])
            sc = StandardScaler().fit(imp.transform(X[train_idx]))
            Xs = sc.transform(imp.transform(X))
            rows = train_idx[~np.isnan(y[train_idx])]
            set_seed(self.seed + j)
            model = SubFeatureCNN(X.shape[1])
            train_torch_regressor(model, Xs[rows], y[rows], epochs=self.cfg.cnn_epochs,
                                  batch=self.cfg.cnn_batch, lr=self.cfg.cnn_lr,
                                  patience=self.cfg.cnn_patience, seed=self.seed + j)
            self.stage1[feat] = (imp, sc, model)

    def stage1_predict(self, sub) -> np.ndarray:
        cols = []
        for j, (feat, (X, _, _)) in enumerate(sub.items()):
            imp, sc, model = self.stage1[feat]
            Xs = sc.transform(imp.transform(X))
            cols.append(torch_predict(model, Xs))
        return np.column_stack(cols)

    # ---- stage 2 ---------------------------------------------------------
    def fit(self, sub, y_target, train_idx, fit_idx=None, feature_noise=None):
        """train_idx: hospitals used to train stage 1; fit_idx: rows for stage 2
        (defaults to train_idx; a subset is used in the data-insufficiency study).
        feature_noise: (n_hospitals, 9) array in standard-deviation units added to the
        9 feature ratings that enter the random forest (stage 2)."""
        fit_idx = train_idx if fit_idx is None else fit_idx
        self._fit_stage1(sub, fit_idx)
        self.K = self.stage1_predict(sub)            # CNN-predicted feature ratings
        if feature_noise is not None:
            self.K = self.K + feature_noise * self.K[fit_idx].std(axis=0)
        self.rf = RandomForestRegressor(n_estimators=self.cfg.rf_trees,
                                        max_features=self.cfg.rf_max_features,
                                        bootstrap=True, random_state=self.seed, n_jobs=-1)
        self.rf.fit(self.K[fit_idx], y_target[fit_idx])
        return self

    def predict(self, idx) -> np.ndarray:
        return self.rf.predict(self.K[idx])

    def explain(self, idx):
        """TreeSHAP values averaged over the B trees (Alg. 1, lines 7-9)."""
        import shap
        explainer = shap.TreeExplainer(self.rf)
        return explainer.shap_values(self.K[idx]), self.K[idx]
