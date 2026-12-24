"""Hospital rating prediction: Figs. 5b, 6a, 6b, 7a, 7b (all models) and Fig. 8 (SHAP)."""
import numpy as np
import pandas as pd

from ihrs.config import Config
from ihrs.data import RATING_FEATURES
from ihrs.rating import BASELINES, EEHRP, fit_predict_baseline, rating_split
from ihrs.utils import regression_metrics, save_figure_data, save_table

ORDER = ["1DCNN", "EEHRP", "XGBoost", "KNN", "SCNN", "TFNN", "RF"]
FIGURES = {"MAPE": "MAPE", "R2": "R2", "RMSE": "RMSE", "ExplainedVariance": "Explained_variance", "MAE": "MAE"}


def shap_values(eehrp, idx):
    """Fig. 8: TreeSHAP values of the random forest of EEHRP on the test hospitals.

    SHAP.txt has the mean absolute value of each feature, SHAP_values.txt every point of the plot.
    """
    sv, K = eehrp.explain(idx)
    imp = pd.DataFrame({"Feature": RATING_FEATURES, "Mean_abs_SHAP": np.abs(sv).mean(0)})
    save_figure_data(imp.sort_values("Mean_abs_SHAP", ascending=False), "SHAP")
    save_figure_data(pd.concat([pd.DataFrame(np.asarray(K), columns=[f"{f}_value" for f in RATING_FEATURES]),
                                pd.DataFrame(sv, columns=[f"{f}_SHAP" for f in RATING_FEATURES])], axis=1).round(6),
                     "SHAP_values")


def run(cfg: Config):
    rc, seed = cfg.rating, cfg.seed
    s = rating_split(seed, rc.test_size)
    Xs = s.scaled()
    eehrp = EEHRP(rc, seed).fit(s.sub, s.y, s.tr)
    pred = {"EEHRP": eehrp.predict(s.te)}
    for name in BASELINES:
        pred[name] = fit_predict_baseline(name, Xs[s.tr], s.y[s.tr], Xs[s.te], rc, seed)

    df = pd.DataFrame([{"Model": m, **regression_metrics(s.y[s.te], pred[m])} for m in ORDER])
    save_table(df, "Rating_models_all_metrics")
    for col, name in FIGURES.items():
        save_figure_data(df[["Model", col]], name)

    # same models, scored only on test hospitals that have an official CMS rating
    rated = s.rated[s.te]
    save_table(pd.DataFrame([{"Model": m, **regression_metrics(s.y[s.te][rated], pred[m][rated])}
                             for m in ORDER]), "Rating_models_rated_hospitals_only")
    shap_values(eehrp, s.te)
