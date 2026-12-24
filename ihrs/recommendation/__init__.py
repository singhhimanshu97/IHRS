"""Hospital recommendation: CHR (proposed) and its baselines."""
from __future__ import annotations

import numpy as np

from .baselines import pick_fcfs, pick_tcsm
from .chr import chr_matching
from .cost_model import Assignment, CostModel, acuity, set_believed_severity
from .scenario import Scenario, build_scenario

METHODS = ["CHR", "TCSM", "FCFS"]


def run_method(method: str, cm: CostModel, patients, *, rating_override: float | None = None,
               severity_override: float | None = None) -> Assignment:
    """Assign ``patients`` (in arrival order) to hospitals.

    method            "CHR" (proposed), "TCSM" or "FCFS"
    rating_override   ablation Case 1: this rating replaces R_hat for every hospital
    severity_override ablation Case 2: this mean severity fraction replaces the FVBSP output
    """
    sc, rc = cm.sc, cm.rc
    patients = np.asarray(patients)
    set_believed_severity(cm, patients, severity_override)
    R_dec = (sc.hosp["R_hat"].to_numpy() if rating_override is None
             else np.full(len(sc.hosp), rating_override))
    booked = np.array([acuity(cm.sev_used[p], sc.patients.iloc[p]["max_level"]) for p in patients])

    if method == "CHR":
        out = chr_matching(cm, patients, R_dec, [cm.candidates(p) for p in patients])
        return Assignment(out, patients, booked)

    capacity = np.full(len(sc.hosp), rc.capacity)
    out = np.full(len(patients), -1)
    for k, p in enumerate(patients):                                       # arrival order
        hs, d = cm.candidates(p)
        free = capacity[hs] > 0                                            # (13a)
        hs, d = hs[free], d[free]
        if len(hs) == 0:
            continue
        if method == "FCFS":
            j = pick_fcfs(cm, p, hs, d, booked[k])
        elif method == "TCSM":
            j = pick_tcsm(cm, p, hs, d, booked[k])
        else:
            raise ValueError(f"unknown method: {method}")
        out[k] = hs[j]
        capacity[hs[j]] -= 1
    return Assignment(out, patients, booked)
