"""Rebuild data/medicare/*.csv from hospitals_with_diseases.csv.

    python scripts/prepare_medicare.py path/to/hospitals_with_diseases.csv

The input is the CMS "Medicare Inpatient Hospitals - by Provider and Service"
(2022) file with two extra columns per row: geocoded Latitude/Longitude of the
hospital and the disease group of the DRG.
"""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "medicare"


def main(src: str):
    cols = {"Rndrng_Prvdr_CCN": "ccn", "Rndrng_Prvdr_Org_Name": "name", "Rndrng_Prvdr_City": "city",
            "Rndrng_Prvdr_State_Abrvtn": "state", "Latitude": "lat", "Longitude": "lon", "Disease": "disease",
            "DRG_Cd": "drg", "Avg_Tot_Pymt_Amt": "avg_total_payment", "Tot_Dschrgs": "discharges"}
    h = pd.read_csv(src, usecols=list(cols)).rename(columns=cols)
    h = h.dropna(subset=["lat", "lon", "disease"])
    h = h[h["lat"].between(18, 72) & h["lon"].between(-170, -60)]      # drop bad geocodes
    h["ccn"] = h["ccn"].astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    h.drop_duplicates("ccn")[["ccn", "name", "city", "state", "lat", "lon"]].sort_values("ccn") \
        .to_csv(OUT / "hospitals.csv", index=False)
    svc = h[["ccn", "disease", "drg", "avg_total_payment", "discharges"]].sort_values(["ccn", "disease", "drg"])
    svc["avg_total_payment"] = svc["avg_total_payment"].round(2)
    svc.to_csv(OUT / "hospital_services.csv", index=False)
    print(f"hospitals: {h['ccn'].nunique()}, services: {len(svc)}, disease groups: {svc['disease'].nunique()}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
