"""Dataset loaders.

HCAHPS (CMS Hospital Consumer Assessment of Healthcare Providers and Systems)
-------------------------------------------------------------------------
* ``data/hcahps/ratings.csv`` -- 4,615 hospitals x 9 input-feature star ratings
  plus the overall ``Hospital Rating`` (target). Hospitals whose ratings are
  "Not Available" in CMS were filled with 3.0 (the median), see
  ``rated`` in ``rating.split`` for the hospitals with an official rating.
* ``data/hcahps/<feature>.csv`` -- the HCAHPS sub-questions (percentages and
  linear mean scores) for each input feature. Stage 1 of EEHRP predicts each
  feature's star rating from these sub-features.

Severity datasets
-----------------
* Epileptic Seizure Recognition (11,500 x 178, classes 1-5; class 1 = seizure)
* Fetal Health / cardiotocography (2,126 x 21, classes 1-3, imbalanced)

Medicare inpatient data (CMS 2022)
----------------------------------
* ``data/medicare/hospitals.csv``          -- one row per hospital with coordinates
* ``data/medicare/hospital_services.csv`` -- per hospital x DRG: disease group and
  average total payment (used as the medical-test cost e_{p,h,k})
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA

# Input features of the hospital rating model, in the column order of ratings.csv
RATING_FEATURES = [
    "Care Rating", "Cleanliness Rating", "Discharge Rating", "Doctors Rating",
    "Nurses Rating", "Medication Rating", "Quietness Rating", "Staff Rating",
    "Hospital Recommendation Rating",
]
RATING_TARGET = "Hospital Rating"

# feature -> (file with its HCAHPS sub-questions, columns to use or None = all)
SUBFEATURE_FILES = {
    "Care Rating": ("care.csv", None),
    "Cleanliness Rating": ("cleanliness.csv", None),
    "Discharge Rating": ("discharge.csv", None),
    "Doctors Rating": ("doctors.csv", None),
    "Nurses Rating": ("nurses.csv", None),
    "Medication Rating": ("medication.csv", None),
    "Quietness Rating": ("quietness.csv", None),
    "Staff Rating": ("staff.csv", None),
    # The recommendation feature lives in the "overall" file next to the
    # overall-rating questions, which are the *target* and must not be used.
    "Hospital Recommendation Rating": ("overall.csv", [
        " not recommend the hospital", "definitely recommend the hospita",
        "probably recommend the hospital", "Recommend hospital - linear mean score",
        "Recommend hospital - star rating"]),
}


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(lambda s: pd.to_numeric(s, errors="coerce"))


def load_ratings() -> pd.DataFrame:
    df = pd.read_csv(DATA / "hcahps" / "ratings.csv")
    df["id"] = df["id"].astype(int)
    return df


def load_rated_mask() -> np.ndarray:
    """True for hospitals with an official overall star rating in CMS (aligned with load_ratings)."""
    df = pd.read_csv(DATA / "hcahps" / "overall.csv").rename(columns=str.strip)
    df["id"] = pd.to_numeric(df["id"]).astype(int)
    stars = df.set_index("id").loc[load_ratings()["id"].values, "Overall hospital rating - star rating"]
    return pd.to_numeric(stars, errors="coerce").notna().to_numpy()


def load_subfeatures() -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    """For every input feature return (X_sub, y_star, column_names).

    ``X_sub`` has NaN where CMS reports "Not Available"; ``y_star`` is the
    official star rating of that feature (NaN when not available). Rows are
    aligned with ``load_ratings()``.
    """
    ids = load_ratings()["id"].values
    out = {}
    for feat, (fname, cols) in SUBFEATURE_FILES.items():
        df = pd.read_csv(DATA / "hcahps" / fname)
        df["id"] = pd.to_numeric(df["id"]).astype(int)
        df = df.set_index("id").loc[ids]
        if cols is not None:
            df = df[cols]
        df = _numeric(df)
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy(dtype=float)
        out[feat] = (X, y, list(df.columns[:-1]))
    return out


# --------------------------------------------------------------------------
# Severity datasets
# --------------------------------------------------------------------------
def load_seizure(task: str = "5class"):
    """Epileptic seizure recognition.

    task = "binary": 1 = seizure, 0 = non-seizure (optional, --seizure-task binary)
    task = "5class": labels 0..4 ordered by severity, where 4 = seizure
                     (original y=1) and 0 = eyes-open healthy (original y=5)
    """
    df = pd.read_csv(DATA / "severity" / "epileptic_seizure.csv")
    X = df.drop(columns=[c for c in ("Unnamed", "Unnamed: 0", "y") if c in df.columns])
    X = X.to_numpy(dtype=np.float32)
    y_raw = df["y"].to_numpy()
    if task == "binary":
        y = (y_raw == 1).astype(np.int64)
    elif task == "5class":
        y = (5 - y_raw).astype(np.int64)          # 1->4 (most severe) ... 5->0
    else:
        raise ValueError(task)
    return X, y


def load_fetal():
    """Fetal health: labels 0 = normal, 1 = suspect, 2 = pathological."""
    df = pd.read_csv(DATA / "severity" / "fetal_health.csv")
    X = df.drop(columns=["fetal_health"]).to_numpy(dtype=np.float32)
    y = (df["fetal_health"].to_numpy() - 1).astype(np.int64)
    return X, y


# --------------------------------------------------------------------------
# Medicare + patients
# --------------------------------------------------------------------------
def load_hospitals() -> pd.DataFrame:
    return pd.read_csv(DATA / "medicare" / "hospitals.csv")


def load_services() -> pd.DataFrame:
    return pd.read_csv(DATA / "medicare" / "hospital_services.csv")


def load_patients() -> pd.DataFrame:
    return pd.read_csv(DATA / "patients" / "patients.csv")
