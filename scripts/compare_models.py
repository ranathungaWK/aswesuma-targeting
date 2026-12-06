"""Gate for a new model: score it against the current model on the frozen hold-out.

Usage: python scripts/compare_models.py CURRENT.joblib CANDIDATE.joblib

The candidate passes only if all of these hold:
  1. It loads and has the same keys and the same feature list as the current model.
  2. Its scores are finite probabilities between 0 and 1.
  3. Its PR-AUC on eval/holdout.csv is strictly higher than the current model's
     (decision: strictly better PR-AUC, see journal/DECISIONS.md).
Exit code 0 means pass, 1 means fail. A markdown summary is printed for the job page.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the saved model needs src/modeling.py to unpickle

KEYS = {"predictor", "calibrator", "cutoff", "schema"}


def load(path):
    art = joblib.load(path)
    missing = KEYS - set(art)
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    return art


def score(art, hold):
    feats = art["schema"]["features"]
    X = hold[feats].copy()
    for c in art["schema"]["categorical"]:
        X[c] = X[c].astype(object)
    return art["predictor"].score(X)


def main(cur_path, cand_path):
    hold = pd.read_csv(ROOT / "eval" / "holdout.csv")
    y = hold["y_aswesuma"].to_numpy()
    problems = []

    cur, cand = load(cur_path), load(cand_path)
    if cur["schema"]["features"] != cand["schema"]["features"]:
        problems.append("Feature list differs from the current model, so the app form would not match.")
    if cur["schema"].get("categorical") != cand["schema"].get("categorical"):
        problems.append("Categorical levels differ from the current model.")

    s_cur = score(cur, hold)
    try:
        s_new = score(cand, hold)
    except Exception as e:  # a model trained on other columns cannot be scored
        print(f"## Model check failed\n\nCandidate could not score the hold-out ({type(e).__name__}: {e}). Its features probably differ from the current model.")
        return 1
    if not np.isfinite(s_new).all() or s_new.min() < 0 or s_new.max() > 1:
        problems.append("Candidate scores are not valid probabilities.")
    p = cand["calibrator"].transform(s_new)
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        problems.append("Calibrated likelihoods are not valid probabilities.")

    ap_cur, ap_new = average_precision_score(y, s_cur), average_precision_score(y, s_new)
    roc_cur, roc_new = roc_auc_score(y, s_cur), roc_auc_score(y, s_new)
    if not ap_new > ap_cur:
        problems.append(f"PR-AUC is not strictly higher ({ap_new:.4f} vs {ap_cur:.4f}).")

    ok = not problems
    print(f"## Model check: {'PASSED' if ok else 'FAILED'}\n")
    print(f"Frozen hold-out: {len(y)} households, {int(y.sum())} recipients.\n")
    print("| Metric | Current | Candidate | Change |\n|---|---|---|---|")
    print(f"| PR-AUC (decides) | {ap_cur:.4f} | {ap_new:.4f} | {ap_new - ap_cur:+.4f} |")
    print(f"| ROC-AUC (info) | {roc_cur:.4f} | {roc_new:.4f} | {roc_new - roc_cur:+.4f} |")
    print(f"| Cutoff | {cur['cutoff']:.4f} | {cand['cutoff']:.4f} | |")
    for pr in problems:
        print(f"\n- {pr}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
