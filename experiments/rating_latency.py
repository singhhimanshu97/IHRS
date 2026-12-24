"""Fig. 10a: latency and MAE vs. number of hospitals for EEHRP and FedAvg.

EEHRP is centralised: every hospital sends its full HCAHPS record to the cloud over the wired
link. FedAvg sends only model weights from a fixed number of hospital clients per round.
Latency is per communication (EEHRP: one data upload, FedAvg: one round); the text file also
gives the total over all FedAvg rounds.
"""
import numpy as np
import pandas as pd

from ihrs.config import Config
from ihrs.federated import predict_value
from ihrs.network import wired_upload_latency
from ihrs.rating import EEHRP, rating_split, state_clients, train_fedavg_regressor
from ihrs.utils import save_figure_data


def run(cfg: Config):
    rc, seed = cfg.rating, cfg.seed
    s = rating_split(seed, rc.test_size)
    perm = np.random.default_rng(seed).permutation(len(s.tr))
    values_per_hospital = sum(X.shape[1] for X, _, _ in s.sub.values())
    rows = []
    for H in rc.hospital_counts:
        tr = s.tr[np.sort(perm[: min(len(s.tr), int(round(H * (1 - rc.test_size))))])]
        eehrp = EEHRP(rc, seed).fit(s.sub, s.y, tr, fit_idx=tr)
        Xs = s.scaled(tr)
        clients = [tr[c] for c in state_clients(s.state[tr], rc.fl_hospital_clients)]
        fedavg, bits = train_fedavg_regressor(Xs, s.y, clients, rc, seed=seed)
        mae = lambda pred: float(np.mean(np.abs(pred - s.y[s.te])))
        lat = wired_upload_latency(bits, cfg.net) * 1e3
        rows.append({"Hospitals": H, "FedAvg_MAE": mae(predict_value(fedavg, Xs[s.te])),
                     "EEHRP_MAE": mae(eehrp.predict(s.te)), "FedAvg_latency_ms": lat,
                     "EEHRP_latency_ms": wired_upload_latency(
                         H * values_per_hospital * cfg.net.bits_per_param, cfg.net) * 1e3,
                     "FedAvg_total_latency_ms": lat * rc.fl_rounds})
    df = pd.DataFrame(rows)
    for m in ("FedAvg", "EEHRP"):
        df[f"{m}_latency_log2_ms"] = np.log2(df[f"{m}_latency_ms"])
    save_figure_data(df, "Latency_MAE")
