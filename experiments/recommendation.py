"""Hospital recommendation: Figs. 3a, 3b, 4a, 4b, 5a and Table 4."""
import copy

import numpy as np
import pandas as pd
from scipy import stats

from ihrs.config import Config
from ihrs.recommendation import METHODS, CostModel, build_scenario, run_method
from ihrs.utils import save_figure_data, save_table


def _reduction(base, new):
    """Mean reduction of ``new`` relative to ``base`` in %."""
    base, new = np.asarray(base, float), np.asarray(new, float)
    return (base - new) / base * 100.0


def _save(df: pd.DataFrame, name: str):
    save_figure_data(df.rename(columns={"CHR": "Proposed"}), name)


def cost_and_allocation(cfg: Config, cm: CostModel):
    """Figs. 3a, 3b, 4a and the headline percentages."""
    counts = cfg.rec.patient_counts
    res = {(N, m): cm.evaluate(run_method(m, cm, np.arange(N))) for N in counts for m in METHODS}
    table = lambda key: pd.DataFrame({"Patients": counts, **{m: [res[N, m][key] for N in counts] for m in METHODS}})
    treat, total = table("treatment_cost"), table("total_cost")
    _save(treat, "Treatment_cost")
    _save(total, "Total_cost")

    stars = (5, 4, 3, 2, 1)
    alloc = pd.DataFrame({"Rating": stars, **{m: [res[max(counts), m][f"rating_{k}"] for k in stars] for m in METHODS}})
    _save(alloc, "Patients_ratings")

    assigned = table("assigned")
    save_table(assigned.rename(columns={"CHR": "Proposed"}), "Assigned_patients")
    save_table(table("mean_consultation_min").rename(columns={"CHR": "Proposed"}), "Consultation_time_minutes")
    return {"Treatment cost reduction vs TCSM (%)": _reduction(treat["TCSM"], treat["CHR"]).mean(),
            "Treatment cost reduction vs FCFS (%)": _reduction(treat["FCFS"], treat["CHR"]).mean(),
            "Total cost reduction vs TCSM (%)": _reduction(total["TCSM"], total["CHR"]).mean(),
            "Total cost reduction vs FCFS (%)": _reduction(total["FCFS"], total["CHR"]).mean()}


def ablation(cfg: Config, cm: CostModel):
    """Fig. 4b. Case 1: no EEHRP (every hospital gets the mean HCAHPS rating).
    Case 2: no FVBSP (every patient gets the empirical mean severity)."""
    cases = {"Proposed": {}, "Case 1": {"rating_override": cm.sc.rating_mean},
             "Case 2": {"severity_override": cm.sc.severity_mean_frac}}
    counts = cfg.rec.patient_counts
    df = pd.DataFrame({"Patients": counts, **{
        c: [cm.evaluate(run_method("CHR", cm, np.arange(N), **kw))["total_cost"] for N in counts]
        for c, kw in cases.items()}})
    save_figure_data(df, "Ablation_total_cost")
    inc = pd.DataFrame({"Patients": counts, **{c: (df[c] / df["Proposed"] - 1) * 100 for c in ("Case 1", "Case 2")}})
    save_figure_data(inc, "Ablation_increase")
    return {f"Total cost increase without {x} ({c}) (%)": inc[c].mean()
            for c, x in (("Case 1", "EEHRP"), ("Case 2", "FVBSP"))}


def confidence_intervals(cfg: Config, cm: CostModel):
    """Table 4: t-based confidence intervals (Eq. 16) of the total-cost reduction over J
    replications (bootstrap patient samples in random arrival order)."""
    rng = np.random.default_rng(cfg.seed)
    J, N = cfg.rec.ci_replications, max(cfg.rec.patient_counts)
    red = {"TCSM": [], "FCFS": []}
    for _ in range(J):
        pts = rng.choice(len(cm.sc.patients), size=N, replace=True)
        cost = {m: cm.evaluate(run_method(m, cm, pts))["total_cost"] for m in METHODS}
        for b in red:
            red[b].append(float(_reduction(cost[b], cost["CHR"])))
    rows = []
    for q in cfg.rec.ci_levels:
        row = {"CI_pct": int(round(q * 100))}
        for b, v in red.items():
            half = stats.t.ppf((1 + q) / 2, J - 1) * np.std(v, ddof=1) / np.sqrt(J)
            row |= {f"{b}_mean": np.mean(v), f"{b}_low": np.mean(v) - half, f"{b}_high": np.mean(v) + half}
        rows.append(row)
    save_table(pd.DataFrame(rows), "Table4_confidence_intervals")


def distance_threshold(cfg: Config, sc):
    """Fig. 5a: average total cost per patient (Eq. 13) for different threshold distances Th_dist."""
    pts = np.arange(max(cfg.rec.patient_counts))
    rows, assigned = [], []
    for th in cfg.rec.threshold_grid:
        rc = copy.deepcopy(cfg.rec)
        rc.dist_threshold_km = th
        cm = CostModel(sc, rc)
        res = {m: cm.evaluate(run_method(m, cm, pts)) for m in METHODS}
        rows.append({"Threshold_km": int(th), **{m: res[m]["objective"] for m in METHODS}})
        assigned.append({"Threshold_km": int(th), **{m: res[m]["assigned"] for m in METHODS}})
    save_table(pd.DataFrame(assigned).rename(columns={"CHR": "Proposed"}), "Assigned_patients_vs_threshold")
    df = pd.DataFrame(rows)
    _save(df, "Distance_threshold")


def run(cfg: Config):
    sc = build_scenario(cfg)
    cm = CostModel(sc, cfg.rec)
    summary = {**cost_and_allocation(cfg, cm), **ablation(cfg, cm)}
    save_table(pd.DataFrame({"Quantity": list(summary), "Value": list(summary.values())}), "Headline_percentages")
    confidence_intervals(cfg, cm)
    distance_threshold(cfg, sc)
