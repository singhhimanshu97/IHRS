"""BASELINES for hospital recommendation: FCFS and TCSM.

Both rules serve one patient after another, in arrival order. Each ``pick_*`` function returns the
position of the chosen hospital among the patient's feasible hospitals ``hs``
(same disease, within Th_dist, free capacity).
"""
from __future__ import annotations

import numpy as np

from .cost_model import CostModel


def pick_fcfs(cm: CostModel, p: int, hs, d, booked: int) -> int:
    """First Come First Serve: the first registered hospital that is free."""
    return int(np.argmin(hs))


def pick_tcsm(cm: CostModel, p: int, hs, d, booked: int) -> int:
    """TCSM as a reverse auction: hospitals bid their treatment cost, the lowest bid wins.

    Only the allocation rule of the mechanism is simulated. Payments do not
    enter Eqs. (11)-(13), so they are not computed."""
    return int(np.argmin(cm.phi(p, hs, d, booked, booked)))
