"""EEHRP robustness: Table 5 (data insufficiency) and Table 6 (Gaussian noise)."""
import numpy as np
import pandas as pd

from ihrs.config import Config
from ihrs.rating import EEHRP, fit_predict_baseline, gaussian_noise, rating_split
from ihrs.utils import regression_metrics, save_table

MODELS = ["1DCNN", "XGBoost", "KNN", "SCNN", "TFNN", "RF", "EEHRP"]


def _evaluate(s, rc, seed, train_rows, noise=None):
    Xs = s.scaled(train_rows, noise)
    out = {}
    for m in MODELS:
        if m == "EEHRP":
            pred = EEHRP(rc, seed).fit(s.sub, s.y, s.tr, fit_idx=train_rows, feature_noise=noise).predict(s.te)
        else:
            pred = fit_predict_baseline(m, Xs[train_rows], s.y[train_rows], Xs[s.te], rc, seed)
        out[m] = regression_metrics(s.y[s.te], pred)
    return out


def data_insufficiency(cfg: Config):
    """Train on 20/40/60/80/100 % of the training hospitals; always test on the same 20 % hold-out."""
    s = rating_split(cfg.seed, cfg.rating.test_size)
    rows = []
    for f in cfg.rating.fractions:
        res = _evaluate(s, cfg.rating, cfg.seed, s.tr[: int(len(s.tr) * f)])
        rows += [{"Data_pct": int(round(f * 100)), "Model": m, **res[m]} for m in MODELS]
    save_table(pd.DataFrame(rows), "Table5_EEHRP_data_insufficiency")


def noise(cfg: Config):
    """Gaussian noise (mean 0, per-hospital sigma ~ U(0, 1) in standard-deviation units) on the
    9 feature ratings of the training hospitals: the inputs of every baseline and of EEHRP's
    random forest. Models are tested on the clean hold-out."""
    s = rating_split(cfg.seed, cfg.rating.test_size)
    train_mask = np.zeros((len(s.y), 1))
    train_mask[s.tr] = 1.0
    eps = gaussian_noise(s.X.shape, cfg.rating.noise_std_max, np.random.default_rng(cfg.seed)) * train_mask
    res = _evaluate(s, cfg.rating, cfg.seed, s.tr, eps)
    save_table(pd.DataFrame([{"Model": m, **res[m]} for m in MODELS]), "Table6_EEHRP_noise")


def run(cfg: Config):
    data_insufficiency(cfg)
    noise(cfg)
