"""Collects results/**/*.txt in one page, results/RESULTS.md."""
from __future__ import annotations

import pandas as pd

from .config import FIGURES, RESULTS, TABLES

FIGURE_TITLES = [
    ("Fig. 3a", "Treatment_cost", "Treatment cost vs. patients (USD)"),
    ("Fig. 3b", "Patients_ratings", "Patients vs. hospital rating (1,330 patients)"),
    ("Fig. 4a", "Total_cost", "Total cost vs. patients"),
    ("Fig. 4b", "Ablation_total_cost", "Ablation: total cost vs. patients"),
    ("Fig. 4b (alternative)", "Ablation_increase", "Ablation: total cost increase over CHR (%)"),
    ("Fig. 5a", "Distance_threshold", "Average total cost vs. threshold distance"),
    ("Fig. 5b", "MAPE", "MAPE of the rating models"),
    ("Fig. 6a", "R2", "R² of the rating models"),
    ("Fig. 6b", "RMSE", "RMSE of the rating models"),
    ("Fig. 7a", "Explained_variance", "Explained variance of the rating models"),
    ("Fig. 7b", "MAE", "MAE of the rating models"),
    ("Fig. 8", "SHAP", "SHAP analysis of the hospital input features"),
    ("Fig. 9a", "Latency_MAE", "Latency and MAE vs. number of hospitals"),
    ("Fig. 9b", "FVBSP_noise", "Severity models on noisy fetal data"),
    ("Fig. 10a", "Balanced_accuracy_SMOTE", "Balanced accuracy vs. rounds"),
    ("Fig. 10b", "Loss_SMOTE", "Loss vs. rounds"),
    ("Fig. 11a", "FVBSP_seizure", "Severity models on the seizure data"),
    ("Fig. 11b", "FVBSP_fetal", "Severity models on the fetal data"),
    ("Additional", "Accuracy_SMOTE", "Accuracy vs. rounds"),
]
TABLE_TITLES = [
    ("Headline_percentages", "Average percentages quoted in the text"),
    ("Table4_confidence_intervals", "Table 4. Confidence intervals of the total-cost reduction (%)"),
    ("Table5_EEHRP_data_insufficiency", "Table 5. EEHRP robustness against data insufficiency"),
    ("Table6_EEHRP_noise", "Table 6. EEHRP robustness against noise"),
    ("Table7_FVBSP_data_insufficiency", "Table 7. FVBSP robustness against data insufficiency"),
    ("Table8_communication", "Table 8. Latency and accuracy comparison"),
    ("Rating_models_all_metrics", "Rating models, all metrics (data of Figs. 5b, 6, 7)"),
    ("Rating_models_rated_hospitals_only", "Rating models, only test hospitals with an official CMS rating"),
    ("Assigned_patients", "Patients that received a hospital"),
    ("Assigned_patients_vs_threshold", "Patients that received a hospital vs. threshold distance (km)"),
    ("Consultation_time_minutes", "Average consultation time (minutes)"),
]


def _read(path):
    return pd.read_csv(path, sep="\t") if path.exists() else None


def _num(v, col=""):
    if not isinstance(v, float):
        return str(v)
    if col == "MAPE" or abs(v) >= 100:
        return f"{v:.2f}"
    return f"{v:.4f}"


def _markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(_num(v, c) for c, v in zip(df.columns, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write_summary() -> None:
    """results/RESULTS.md: every number on one page, readable on GitHub."""
    out = ["# Results", "", "Written by `run_all.py` from the text files in `figure_data/` and `tables/`.", "", "## Tables", ""]
    for name, title in TABLE_TITLES:
        df = _read(TABLES / f"{name}.txt")
        if df is not None:
            out += [f"### {title}", "", _markdown(df)]
    out += ["## Numbers of the figures", ""]
    for number, name, title in FIGURE_TITLES:
        df = _read(FIGURES / f"{name}.txt")
        if df is not None:
            out += [f"### {number}. {title}", "", _markdown(df)]
    (RESULTS / "RESULTS.md").write_text("\n".join(out), encoding="utf-8")
