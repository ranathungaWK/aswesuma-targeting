"""Build the public dataset release (CSV and data card) from the processed table.

Removes the household code and diagnostics, and replaces the PSU code with an
opaque cluster number so the grouped split can be reproduced without exposing
survey identifiers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "release"

CARD = """---
license: cc-by-4.0
language:
- en
pretty_name: Sri Lanka Household Features for Aswesuma Receipt (BRIGHT 2024-25)
size_categories:
- 1K<n<10K
task_categories:
- tabular-classification
tags:
- sri-lanka
- welfare
- poverty-targeting
- household-survey
- tabular
---

# Sri Lanka household features for Aswesuma receipt

A cleaned, one-row-per-household table built from the BRIGHT Integrated Household Survey of Sri Lanka 2024-25.
It is made for predicting whether a household receives the **Aswesuma** welfare transfer from simple household
characteristics (housing, assets, education, work, debt, shocks). It was created for the CM3720 Machine Learning
coursework.

## Source and licence

- Source survey: International Food Policy Research Institute (IFPRI). 2026. *BRIGHT Integrated Household Survey of Sri Lanka, 2024-2025*. Harvard Dataverse. https://doi.org/10.7910/DVN/FH0DSN (CC BY 4.0).
- This derived table is released under CC BY 4.0. Please credit both the original survey and this table.
- IFPRI terms apply: use the data for aggregated analysis only and never try to re-identify households.

## What is in the table

- 6,847 rows (households) and {ncols} columns.
- **Targets**
  - `y_aswesuma`: 1 if the household has an Aswesuma row in the survey's cash transfer module (2,041 households, 29.8%; 29.1% weighted).
  - `y_aswesuma_or_samurdhi2024`: 1 if the household receives Aswesuma or a Samurdhi benefit from 2024 onward (2,254 households). A sensitivity target.
- **Sampling columns**
  - `hhweight`: survey weight (use it for population-level statistics).
  - `cluster_id`: opaque number for the village-sized sampling cluster (305 clusters, each inside one district). Use it to group rows when splitting or cross-validating so neighbouring households do not leak across train and test.
- **Features (77)**
  - 40 numeric: household size and age counts, dependency ratio, education, health counts, employment counts, housing and asset counts, land area in perches, livestock units, debt and shock counts.
  - 26 binary flags: for example `refrigerator`, `grid_electricity`, `has_debt`, `has_pension_programme`.
  - 11 categorical: `district`, `sector`, head's marital status, literacy, employment and work sector, dwelling type, wall, roof, tenure and toilet.

## How it was built

- Source files are the survey's module files joined on the household code. Person-level rows are summarised per household using resident members only. The household head is picked by a fixed rule (head, else spouse, else oldest adult) and a flag marks unclear cases.
- Special codes such as 997, 998 and 999 are set to missing (with flags where useful), plot areas are converted to perches and capped at the 99.5th percentile, and the survey's sex coding (1 is female) is handled explicitly.
- Missing values are kept as missing. Models should handle them.
- The build code is in the project repository (`src/build_dataset.py`).

## Deliberately left out

- Aswesuma, Samurdhi and other cash-transfer details beyond the two targets, spending, food insecurity (FIES), income amounts.
- Ethnicity, religion, language, disease-specific flags, household identifiers.
- `has_pension_programme` is kept as a feature. Only 8.8% of the 318 pension households receive Aswesuma, which fits the rule that pensioners cannot apply.

## Intended use and limits

- Intended for teaching, benchmarking and research on welfare targeting.
- Receipt is not eligibility: the survey has no application or rejection data, and receipt answers are self-reported.
- One survey round (November 2024 to March 2025). Patterns may drift.
- Several districts have fewer than 100 households, so district-level results are noisy.
- Not for real eligibility decisions.

## Reference results

A tuned logistic regression and gradient boosting models reach ROC-AUC of about 0.81 to 0.83 on villages held out of training. The final LightGBM model reaches about 55% of recipients when flagging the top 29.1% of households.

## Related links

- Code: https://github.com/ranathungaWK/aswesuma-targeting
- Live app: https://aswesuma-targeting-ranathungawk.streamlit.app/

## Citation

IFPRI (2026). BRIGHT Integrated Household Survey of Sri Lanka, 2024-2025. https://doi.org/10.7910/DVN/FH0DSN
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "processed" / "household_features.csv")
    codes = {p: i + 1 for i, p in enumerate(sorted(df.psu.unique()))}
    df["cluster_id"] = df.psu.map(codes)
    keep = ["cluster_id", "hhweight", "y_aswesuma", "y_aswesuma_or_samurdhi2024"]
    feats = json.loads((ROOT / "models" / "schema.json").read_text())["features"]
    out = df[keep + feats]
    assert not any(c in out.columns for c in ("hhcode", "psu"))
    out.to_csv(OUT / "household_features.csv", index=False)
    (OUT / "README.md").write_text(CARD.replace("{ncols}", str(out.shape[1])), encoding="utf-8")
    print(out.shape, "clusters", out.cluster_id.nunique())


if __name__ == "__main__":
    main()
