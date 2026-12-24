"""Patient severity prediction: FVBSP (proposed) and its baselines."""
from ..config import SeverityConfig
from ..utils import classification_metrics
from .baselines import deeprf, fedavg, mupfl
from .data import FedData, prepare
from .fvbsp import FVBSP
from .training import run_fl

METHODS = ["FVBSP", "DeepRF", "FedAvg", "MuPFL"]


def evaluate_all(d: FedData, cfg: SeverityConfig, seed: int) -> dict:
    out = {}
    fv = FVBSP(cfg, seed).fit(d)
    out["FVBSP"] = classification_metrics(d.y_test, fv.predict(d.X_test))
    out["DeepRF"] = classification_metrics(d.y_test, deeprf(d, cfg, seed))
    out["FedAvg"] = classification_metrics(d.y_test, fedavg(d, cfg, seed)[0])
    out["MuPFL"] = classification_metrics(d.y_test, mupfl(d, cfg, seed))
    return out
