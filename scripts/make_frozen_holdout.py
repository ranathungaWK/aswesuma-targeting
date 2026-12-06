"""Write the frozen hold-out table used to compare candidate models.

Same split as the notebook (section 4): 20% of PSUs per district, seed 42.
Only model features and the target are kept. No IDs, PSU labels or weights.
Run once; the file is committed so every future model is scored on the same rows.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

df = pd.read_csv(ROOT / "data" / "processed" / "household_features.csv", dtype={"psu": str})
fl = json.load(open(ROOT / "data" / "processed" / "feature_list.json"))
feats = fl["numeric"] + fl["binary"] + fl["categorical"]

rng = np.random.default_rng(SEED)
psu_district = df.groupby("psu").district.first()
hold = []
for _, ps in psu_district.groupby(psu_district):
    n = max(1, round(0.2 * len(ps)))
    hold += list(rng.choice(ps.index.to_numpy(), n, replace=False))
te = df[df["psu"].isin(hold)]
out = te[feats + ["y_aswesuma"]].reset_index(drop=True)
out.to_csv(ROOT / "eval" / "holdout.csv", index=False)
print(len(out), "households,", int(out.y_aswesuma.sum()), "recipients,", len(feats), "features")
