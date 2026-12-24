"""Patient severity prediction: Figs. 10b, 11a, 11b, 12a, 12b and Tables 7, 8."""
import numpy as np
import pandas as pd

from ihrs.config import Config
from ihrs.data import load_fetal, load_seizure
from ihrs.federated import MLP, n_params, predict_proba
from ihrs.network import best_single_client, fl_round_latency
from ihrs.severity import FVBSP, METHODS, evaluate_all, prepare, run_fl
from ihrs.utils import save_figure_data, save_table

METRICS = {"Accuracy": "Accuracy", "Precision": "Precision", "Recall": "Recall", "F1": "F1 Score"}


def _save_metrics(res: dict, name: str):
    df = pd.DataFrame({"Metric": list(METRICS.values()),
                       **{m: [res[m][k] for k in METRICS] for m in METHODS}})
    save_figure_data(df, name)


def comparison(cfg: Config):
    """Fig. 12a (epileptic seizure) and Fig. 12b (fetal health)."""
    sc = cfg.severity
    X, y = load_seizure(sc.seizure_task)
    _save_metrics(evaluate_all(prepare(X, y, sc, seed=cfg.seed), sc, cfg.seed), "FVBSP_seizure")
    X, y = load_fetal()
    _save_metrics(evaluate_all(prepare(X, y, sc, seed=cfg.seed, smote=sc.use_smote), sc, cfg.seed), "FVBSP_fetal")


def noise(cfg: Config):
    """Fig. 10b: Gaussian noise (sigma ~ U(0, 1) per sample) on the fetal health training data."""
    sc = cfg.severity
    X, y = load_fetal()
    _save_metrics(evaluate_all(prepare(X, y, sc, seed=cfg.seed, smote=sc.use_smote, noise=True), sc, cfg.seed), "FVBSP_noise")


def smote(cfg: Config):
    """Figs. 11a, 11b: balanced accuracy and loss of the FVBSP global model, with and without SMOTE."""
    sc = cfg.severity
    X, y = load_fetal()
    curves = {label: FVBSP(sc, cfg.seed).fit(prepare(X, y, sc, seed=cfg.seed, smote=use), track=True).history
              for label, use in (("After applying SMOTE", True), ("Before applying SMOTE", False))}
    rounds = [h["round"] * sc.local_epochs for h in curves["After applying SMOTE"]]
    table = lambda key, scale=1.0: pd.DataFrame(
        {"Rounds": rounds, **{k: [h[key] * scale for h in v] for k, v in curves.items()}})
    acc, loss, bal = table("accuracy", 100.0), table("loss"), table("balanced_accuracy", 100.0)
    save_figure_data(acc, "Accuracy_SMOTE")
    save_figure_data(loss, "Loss_SMOTE")
    save_figure_data(bal, "Balanced_accuracy_SMOTE")


def data_insufficiency(cfg: Config):
    """Table 7: 20/40/60/80/100 % of the fetal health data."""
    sc = cfg.severity
    X, y = load_fetal()
    rows = []
    for f in sc.fractions:
        res = evaluate_all(prepare(X, y, sc, seed=cfg.seed, fraction=f, smote=sc.use_smote), sc, cfg.seed)
        rows += [{"Data_pct": int(round(f * 100)), "Model": m, **res[m]}
                 for m in ("FedAvg", "MuPFL", "DeepRF", "FVBSP")]
    save_table(pd.DataFrame(rows), "Table7_FVBSP_data_insufficiency")


def communication(cfg: Config):
    """Table 8: accuracy and upload latency vs. number of patients (seizure data).

    Proposed: every patient trains and uploads in each round; bandwidth is shared equally with at
    least 200 kHz each, otherwise patients are served in groups. Optimized single patient client:
    only the patient with the best channel uploads in each round.
    """
    sc, net = cfg.severity, cfg.net
    X, y = load_seizure(sc.seizure_task)
    rng = np.random.default_rng(cfg.seed)
    bits = n_params(MLP(X.shape[1], sc.hidden, int(y.max()) + 1)) * net.bits_per_param
    rows = []
    for P in net.patient_counts:
        d = prepare(X, y, sc, seed=cfg.seed, n_clients=P)
        fvbsp_pred, fl_pred, _ = FVBSP(sc, cfg.seed).fit(d).predict_all(d.X_test)
        lat_all = [fl_round_latency(P, bits, net, rng) for _ in range(sc.global_rounds)]
        best = [best_single_client(P, bits, net, rng) for _ in range(sc.global_rounds)]
        single, _ = run_fl(d, sc, hidden=sc.hidden, seed=cfg.seed, class_balanced=True, weighted=True,
                           upload_prob=1.0, select=lambda n: [best[n][0]])
        rows.append({"Patients": P,
                     "Single_client_accuracy": (predict_proba(single, d.X_test).argmax(1) == d.y_test).mean(),
                     "Single_client_latency_ms": np.mean([b[1] for b in best]) * 1e3,
                     "Proposed_accuracy": (fvbsp_pred == d.y_test).mean(),
                     "Proposed_latency_ms": np.mean(lat_all) * 1e3,
                     "Proposed_FL_part_accuracy": (fl_pred == d.y_test).mean()})
    save_table(pd.DataFrame(rows), "Table8_communication")


def run(cfg: Config):
    comparison(cfg)
    noise(cfg)
    smote(cfg)
    data_insufficiency(cfg)
    communication(cfg)
