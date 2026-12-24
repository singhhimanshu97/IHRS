"""PROPOSED - CHR: Cost-based Hospital Recommendation (Algorithm 3)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .cost_model import CostModel, estimated_cost


def chr_matching(cm: CostModel, patients: np.ndarray, R_dec: np.ndarray, cand) -> np.ndarray:
    """Problem P (Eq. 13) on estimated costs, solved exactly (Alg. 3, lines 4-10).

    Bipartite graph: patients x hospital capacity slots (13a), edges only to
    hospitals that treat the disease within Th_dist (13c), weight U_hat_{p,h}.
    Each patient also has a private "unassigned" slot with a prohibitive weight,
    so the minimum-weight full matching first maximises the number of assigned
    patients (denominator of Eq. 13) and then minimises the summed cost
    (numerator)."""
    n = len(patients)
    costs = [estimated_cost(cm, p, hs, d, R_dec) if len(hs) else np.zeros(0)
             for p, (hs, d) in zip(patients, cand)]
    demand = {}
    for hs, _ in cand:
        for h in hs:
            demand[h] = demand.get(h, 0) + 1
    slots = {h: min(cm.rc.capacity, k) for h, k in demand.items()}
    base, col = {}, 0
    for h in sorted(slots):
        base[h], col = col, col + slots[h]
    big = 1e3 * max([c.max() for c in costs if len(c)] + [1.0])
    rows, cols, vals = [], [], []
    for i, ((hs, _), c) in enumerate(zip(cand, costs)):
        for h, u in zip(hs, c):
            for s in range(slots[h]):
                rows.append(i), cols.append(base[h] + s), vals.append(u)
        rows.append(i), cols.append(col + i), vals.append(big)          # unassigned
    G = csr_matrix((vals, (rows, cols)), shape=(n, col + n))
    _, match = min_weight_full_bipartite_matching(G)
    slot_hosp = np.concatenate([np.full(slots[h], h) for h in sorted(slots)] + [np.full(n, -1)])
    return slot_hosp[match]
