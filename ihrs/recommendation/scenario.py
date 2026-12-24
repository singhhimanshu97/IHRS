"""Builds the hospital/patient scenario used by the recommendation experiments.

Hospitals : CMS Medicare inpatient hospitals with coordinates and an HCAHPS
            rating; R_hat from EEHRP (5-fold out-of-fold predictions, so no
            hospital is scored by a model that was trained on it).
Services  : per hospital x disease group, the average Medicare payment of the
            DRGs in that group = average medical-test cost T_{p,h} (Eq. 8).
Patients  : 1,338 patients (insurance records) with a disease group.
            Each patient is assigned I samples of the seizure or fetal-health
            data (Sec. 5.1); FVBSP predicts their severity levels.
"""
from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ..config import RESULTS, Config
from ..data import (RATING_TARGET, load_fetal, load_hospitals,
                   load_patients, load_ratings, load_seizure, load_services,
                   load_subfeatures)
from ..rating import EEHRP
from ..severity import FVBSP, prepare

EARTH_R = 6371.0
LAT0 = np.deg2rad(39.0)          # projection latitude (continental US)
MILE_KM = 1.609344
CACHE = RESULTS / "cache"


def project_km(lat, lon):
    """Equirectangular projection -> planar km so Eq. (4) gives distances in km."""
    return (EARTH_R * np.deg2rad(lon) * np.cos(LAT0), EARTH_R * np.deg2rad(lat))


@dataclass
class Scenario:
    hosp: pd.DataFrame            # one row per hospital
    services: dict                # (hospital row, disease) -> avg test cost
    disease_hosp: dict            # disease -> array of hospital rows offering it
    patients: pd.DataFrame        # one row per patient
    rating_mean: float            # empirical mean HCAHPS rating (ablation Case 1)
    severity_mean_frac: float     # empirical mean severity fraction (ablation Case 2)


# --------------------------------------------------------------------------
def oof_ratings(cfg: Config) -> np.ndarray:
    """EEHRP predictions for every hospital, each from a model that did not see it."""
    r = load_ratings()
    sub = load_subfeatures()
    y = r[RATING_TARGET].to_numpy()
    pred = np.zeros(len(y))
    folds = 2 if cfg.quick else 5
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=cfg.seed).split(y)):
        print(f"    EEHRP fold {k + 1}/{folds}", flush=True)
        m = EEHRP(cfg.rating, seed=cfg.seed).fit(sub, y, tr)
        pred[te] = m.predict(te)
    return pred


def patient_severity(cfg: Config, n_patients: int, rng: np.random.Generator):
    """Assign I test samples of a severity dataset to each patient and predict them
    with FVBSP. Returns dataset name, true and predicted severity levels."""
    I = cfg.rec.samples_per_patient
    out = {}
    for name, loader, max_level in (("seizure", lambda: load_seizure("5class"), 5),
                                    ("fetal", load_fetal, 3)):
        X, y = loader()
        d = prepare(X, y, cfg.severity, seed=cfg.seed, smote=(name == "fetal"))
        model = FVBSP(cfg.severity, seed=cfg.seed).fit(d)
        out[name] = (d.X_test, d.y_test, model.predict(d.X_test), max_level)
        acc = (out[name][2] == d.y_test).mean()
        print(f"    FVBSP severity model ({name}): test accuracy {acc:.3f}", flush=True)
    ds = rng.choice(["seizure", "fetal"], size=n_patients)
    true_lv, pred_lv, max_lv = np.zeros((n_patients, I)), np.zeros((n_patients, I)), np.zeros(n_patients)
    for p in range(n_patients):
        _, yt, yp, mx = out[ds[p]]
        idx = rng.choice(len(yt), size=I, replace=False)
        true_lv[p], pred_lv[p], max_lv[p] = yt[idx] + 1, yp[idx] + 1, mx   # levels start at 1
    return ds, true_lv, pred_lv, max_lv


def build_scenario(cfg: Config, use_cache: bool = True) -> Scenario:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(repr((cfg.rating, cfg.severity, cfg.rec, cfg.seed)).encode()).hexdigest()[:12]
    path = CACHE / f"scenario_{key}.pkl"                  # a changed setting never reuses old results
    if use_cache and path.exists():
        return pickle.loads(path.read_bytes())
    rc = cfg.rec
    rng = np.random.default_rng(cfg.seed)

    # ---- hospitals ------------------------------------------------------
    print("  building scenario: EEHRP out-of-fold hospital ratings", flush=True)
    r = load_ratings()
    r["R_hat"] = oof_ratings(cfg)
    hosp = load_hospitals().merge(r[["id", RATING_TARGET, "R_hat"]], left_on="ccn", right_on="id")
    hosp = hosp.rename(columns={RATING_TARGET: "R_true"}).drop(columns="id")
    hosp = hosp.sort_values("ccn").reset_index(drop=True)
    hosp["x"], hosp["y"] = project_km(hosp["lat"].to_numpy(), hosp["lon"].to_numpy())
    H = len(hosp)
    # P_{p,h}: each hospital's mean consultation time lies in [12 s, 22.5 min];
    # I_{p,h}: the maximum consultation time (22.5 min), so P/I in Eq. (11) is
    # the normalised consultation time
    hosp["consult_mean"] = rng.uniform(rc.consult_min, rc.consult_max, H)
    hosp["consult_max"] = rc.consult_max
    hosp["beta_km"] = rng.uniform(*rc.beta_per_mile, H) / MILE_KM          # beta
    hosp["price_factor"] = rng.uniform(*rc.hospital_price_factor, H)

    svc = load_services()
    row_of = dict(zip(hosp["ccn"], hosp.index))
    svc = svc[svc["ccn"].isin(row_of)]
    agg = svc.groupby(["ccn", "disease"])["avg_total_payment"].mean().reset_index()   # Eq. (8)
    services = {(row_of[c], d): v for c, d, v in agg.itertuples(index=False)}
    disease_hosp = {d: np.array(sorted(row_of[c] for c in g["ccn"])) for d, g in agg.groupby("disease")}
    hosp["avg_cost"] = agg.groupby("ccn")["avg_total_payment"].mean().reindex(hosp["ccn"]).to_numpy()

    # ---- patients -------------------------------------------------------
    pats = load_patients()
    # a few patients' disease groups are not offered by any rated hospital with
    # coordinates; give them a randomly drawn offered group so all 1,338 stay
    orphan = ~pats["disease"].isin(disease_hosp)
    pats.loc[orphan, "disease"] = rng.choice(sorted(disease_hosp), size=int(orphan.sum()))
    homes = []
    for d in pats["disease"]:
        h = rng.choice(disease_hosp[d])                      # live near a hospital treating d
        dist, ang = rng.uniform(*rc.home_radius_km), rng.uniform(0, 2 * np.pi)
        homes.append((hosp.at[h, "x"] + dist * np.cos(ang), hosp.at[h, "y"] + dist * np.sin(ang)))
    pats["x"], pats["y"] = np.array(homes).T
    print("  building scenario: FVBSP patient severity", flush=True)
    ds, tl, pl, ml = patient_severity(cfg, len(pats), rng)
    pats["dataset"], pats["max_level"] = ds, ml
    pats["sev_true"] = list(tl)
    pats["sev_pred"] = list(pl)
    pats["alpha"] = rng.uniform(*rc.alpha_charge, len(pats))

    sev_frac = np.mean([np.mean(t) / m for t, m in zip(tl, ml)])
    sc = Scenario(hosp, services, disease_hosp, pats, float(r[RATING_TARGET].mean()), float(sev_frac))
    path.write_bytes(pickle.dumps(sc))
    return sc
