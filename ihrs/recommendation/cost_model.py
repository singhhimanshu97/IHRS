"""Cost model of Section 3, Eqs. (3)-(13).

Every method *decides* with the information it has (CHR: the EEHRP rating R_hat
and the FVBSP severity). Every assignment is then *evaluated* with the same
ground truth: the official HCAHPS star rating and the patients' true severity.

Accommodation (Eq. 10): the unit (OPD / IPD / ICU) is booked from the severity
the decision maker believes. If the true severity needs a higher-acuity unit,
the patient is transferred and pays for both units.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import RecommenderConfig
from .scenario import Scenario


def acuity(levels: np.ndarray, max_level: float) -> int:
    """0 = OPD, 1 = IPD, 2 = ICU, from mean severity relative to the scale maximum."""
    f = float(np.mean(levels)) / max_level
    return 0 if f <= 1 / 3 else (1 if f <= 2 / 3 else 2)


def accommodation_cost(h_factor: float, booked: int, needed: int, rc: RecommenderConfig) -> float:
    m = rc.accommodation[booked] * h_factor
    if needed > booked:                                  # under-triage -> transfer
        m += rc.accommodation[needed] * h_factor
    return m


@dataclass
class Assignment:
    hospital: np.ndarray        # hospital row per patient (-1 = unassigned)
    patients: np.ndarray        # patient rows in the order they were given
    booked: np.ndarray          # acuity unit booked from the believed severity


class CostModel:
    def __init__(self, sc: Scenario, rc: RecommenderConfig):
        self.sc, self.rc = sc, rc
        h = sc.hosp
        self.hx, self.hy = h["x"].to_numpy(), h["y"].to_numpy()
        self.beta = h["beta_km"].to_numpy()
        self.pf = h["price_factor"].to_numpy()
        self.P = h["consult_mean"].to_numpy()
        self.I = h["consult_max"].to_numpy()
        self.R_true = h["R_true"].to_numpy()
        self._cand = {}
        self.sev_used = {}

    def candidates(self, p: int):
        """Hospitals treating the patient's disease within Th_dist (13c), with distance (Eq. 4)."""
        if p not in self._cand:
            pr = self.sc.patients.iloc[p]
            hs = self.sc.disease_hosp[pr["disease"]]
            d = np.sqrt((self.hx[hs] - pr["x"]) ** 2 + (self.hy[hs] - pr["y"]) ** 2)
            keep = d <= self.rc.dist_threshold_km
            self._cand[p] = (hs[keep], np.maximum(d[keep], 0.1))
        return self._cand[p]

    def phi(self, p: int, hs: np.ndarray, d: np.ndarray, booked: int, needed: int) -> np.ndarray:
        """Treatment cost phi = delta + Phi  (Eqs. 3, 8, 10, 12)."""
        pr = self.sc.patients.iloc[p]
        delta = pr["alpha"] + self.beta[hs] * d                                   # Eq. (3)
        T = np.array([self.sc.services[(h, pr["disease"])] for h in hs])          # Eq. (8)
        M = np.array([accommodation_cost(self.pf[h], booked, needed, self.rc) for h in hs])
        return delta + T + M                                                      # Eq. (12)

    def evaluate(self, a: Assignment) -> dict:
        """Ground-truth costs of an assignment: Eq. (11) per patient, Eq. (13) overall."""
        sc = self.sc
        treat, total, ratings, dist, consult = [], [], [], [], []
        for p, h, booked in zip(a.patients, a.hospital, a.booked):
            if h < 0:
                continue
            pr = sc.patients.iloc[p]
            hs, ds = self.candidates(p)
            d = ds[np.where(hs == h)[0][0]]
            needed = acuity(pr["sev_true"], pr["max_level"])
            phi = self.phi(p, np.array([h]), np.array([d]), booked, needed)[0]
            sev = float(np.sum(pr["sev_true"]))                                   # sum_i y_{i,p}
            U = phi * self.P[h] / (self.R_true[h] * self.I[h] * sev)              # Eq. (11)
            treat.append(phi), total.append(U), ratings.append(self.R_true[h]), dist.append(d)
            consult.append(self.P[h])
        n = len(total)
        ratings = np.round(np.array(ratings)).astype(int)
        return {
            "assigned": n, "unassigned": int(len(a.patients) - n),
            "treatment_cost": float(np.sum(treat)), "total_cost": float(np.sum(total)),
            "objective": float(np.sum(total) / max(n, 1)),                       # Eq. (13)
            "mean_consultation_min": float(np.mean(consult)) if n else np.nan,
            "mean_distance_km": float(np.mean(dist)) if n else np.nan,
            **{f"rating_{k}": int((ratings == k).sum()) for k in range(1, 6)},
        }


def set_believed_severity(cm: CostModel, patients: np.ndarray, severity_override: float | None) -> None:
    """Severity levels the decision maker believes (FVBSP output, or the
    empirical mean in ablation Case 2)."""
    pats = cm.sc.patients
    for p in patients:
        pr = pats.iloc[p]
        cm.sev_used[p] = (pr["sev_pred"] if severity_override is None
                          else np.full_like(pr["sev_pred"], severity_override * pr["max_level"]))


def estimated_cost(cm: CostModel, p: int, hs: np.ndarray, d: np.ndarray, R_dec: np.ndarray) -> np.ndarray:
    """U_hat_{p,h} of Eq. (11) from what the recommender knows: EEHRP rating R_hat,
    FVBSP severity (sum of predicted levels) and the unit booked from it."""
    pr = cm.sc.patients.iloc[p]
    sev = cm.sev_used[p]
    booked = acuity(sev, pr["max_level"])
    phi = cm.phi(p, hs, d, booked, booked)
    return phi * cm.P[hs] / (R_dec[hs] * cm.I[hs] * float(np.sum(sev)))
