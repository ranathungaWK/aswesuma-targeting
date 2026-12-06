# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
# ---

# %% [markdown]
# # Aswesuma receipt prediction: end-to-end ML pipeline
# - Data: BRIGHT Integrated Household Survey of Sri Lanka 2024-2025 (IFPRI, doi:10.7910/DVN/FH0DSN, CC BY 4.0)
# - Task: predict whether a household receives Aswesuma from cheap, observable household characteristics
# - All decisions are logged in journal/DECISIONS.md (rows N0 to N10 cover this notebook)

# %% [markdown]
# ## 0. Setup
# - Seed 42 everywhere
# - Figures are saved to reports/figures
# - Optuna studies are cached in reports/optuna.db, so a rerun resumes instead of repeating

# %%
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from IPython.display import display
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src import build_dataset  # noqa: E402
from src.modeling import (  # noqa: E402
    GBM,
    SEED,
    EnsemblePredictor,
    PlattCalibrator,
    brier,
    category_strings,
    cluster_bootstrap,
    coverage_curve,
    cutoff_for_coverage,
    cv_predict,
    fold_metrics,
    logit,
    make_folds,
    make_logreg,
    score_metrics,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
print("python:", sys.executable)


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


# %% [markdown]
# ## 1. Data build from raw BRIGHT files
# - Raw modules joined on hhcode into one row per household (src/build_dataset.py)
# - Target: household has an Aswesuma row in the cash transfer module
# - Features: core modules only (roster, housing, assets, land, livestock, work, debt, shocks, location)
# - Excluded: spending, food insecurity, income, Samurdhi history, ethnicity, religion, weights, IDs

# %%
build_dataset.build()
df = pd.read_csv(ROOT / "data" / "processed" / "household_features.csv", dtype={"psu": str})
fl = json.load(open(ROOT / "data" / "processed" / "feature_list.json"))
NUM, BIN, CAT = fl["numeric"], fl["binary"], fl["categorical"]
FEATS = NUM + BIN + CAT
X, y, w, psu = df[FEATS], df["y_aswesuma"].to_numpy(), df["hhweight"].to_numpy(), df["psu"].to_numpy()
print(f"households: {len(df)}, features: {len(FEATS)} (numeric {len(NUM)}, binary {len(BIN)}, categorical {len(CAT)})")
print(f"recipients: {y.sum()} ({y.mean():.1%} unweighted, {np.average(y, weights=w):.1%} weighted)")

# %% [markdown]
# ## 2. Exploratory overview
# - Check class balance, geography and the main signals before modelling
# - Pension flag and sector effects are expected from programme rules

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].bar(["Unweighted", "Survey-weighted"], [y.mean(), np.average(y, weights=w)], color=["#4c78a8", "#f58518"])
ax[0].set_ylim(0, 0.5)
for i, v in enumerate([y.mean(), np.average(y, weights=w)]):
    ax[0].text(i, v + 0.01, f"{v:.1%}", ha="center")
ax[0].set_title("Share of households receiving Aswesuma")
ax[0].set_ylabel("Share of households")
sec = df.groupby("sector").y_aswesuma.mean().sort_values()
ax[1].bar(sec.index.str.title(), sec.values, color="#4c78a8")
ax[1].set_title("Receipt rate by sector")
ax[1].set_ylabel("Share receiving Aswesuma")
pen = df.groupby("has_pension_programme").y_aswesuma.mean()
ax[2].bar(["No pension programme", "Pension programme"], pen.values, color="#4c78a8")
ax[2].set_title("Receipt rate by pension programme status")
ax[2].set_ylabel("Share receiving Aswesuma")
save("02a_target_overview")

# %%
dist = df.groupby("district").y_aswesuma.agg(["mean", "size"]).sort_values("mean")
fig, ax = plt.subplots(figsize=(8, 8))
ax.barh([f"{d.title()} (n={n})" for d, n in zip(dist.index, dist["size"])], dist["mean"], color="#4c78a8")
ax.axvline(y.mean(), color="red", ls="--", label=f"National rate {y.mean():.1%}")
ax.set_title("Aswesuma receipt rate by district")
ax.set_xlabel("Share of households receiving Aswesuma")
ax.set_ylabel("District (households sampled)")
ax.legend()
save("02b_rate_by_district")

# %%
miss = (df[FEATS].isna().mean() * 100)
miss = miss[miss > 0].sort_values()
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(miss.index, miss.values, color="#4c78a8")
ax.set_title("Missing values by feature (features with any missing)")
ax.set_xlabel("Missing households (%)")
ax.set_ylabel("Feature")
save("02c_missing_values")

# %%
num_all = df[NUM + BIN]
corr = num_all.apply(lambda s: s.corr(pd.Series(y, index=df.index), method="spearman")).dropna()
top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:15][::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.index, top.values, color=np.where(top.values > 0, "#d62728", "#1f77b4"))
ax.set_title("Top 15 features by Spearman correlation with Aswesuma receipt")
ax.set_xlabel("Spearman correlation (blue lowers, red raises receipt)")
ax.set_ylabel("Feature")
save("02d_top_correlations")

# %% [markdown]
# ## 3. Preprocessing
# - Categoricals: missing filled with the label "Missing"; levels frozen at fit time
# - LightGBM, XGBoost, CatBoost: native categorical handling, no scaling, no numeric imputation
# - Logistic regression baseline: median imputation, standardised numerics, one-hot categoricals
# - Survey weights, IDs and PSU are never model inputs

# %%
print(pd.DataFrame({"type": ["numeric", "binary", "categorical"], "features": [len(NUM), len(BIN), len(CAT)]}).to_string(index=False))
print("categorical levels:", {c: int(category_strings(X[c]).nunique()) for c in CAT})

# %% [markdown]
# ## 4. Train and hold-out split
# - 20% of PSUs sampled within each district form the hold-out, so no PSU is in both sets
# - Sampling per district keeps every district represented (district rates range widely)
# - Hold-out is used once, after all modelling choices are fixed
# - Tuning and out-of-fold predictions use StratifiedGroupKFold(5) on PSU, same folds for every model

# %%
assert df.groupby("psu").district.nunique().max() == 1
rng = np.random.default_rng(SEED)
psu_district = df.groupby("psu").district.first()
hold_psus = []
for _, ps in psu_district.groupby(psu_district):
    n = max(1, round(0.2 * len(ps)))
    hold_psus += list(rng.choice(ps.index.to_numpy(), n, replace=False))
is_hold = df["psu"].isin(hold_psus).to_numpy()
tr_idx, te_idx = np.flatnonzero(~is_hold), np.flatnonzero(is_hold)
dtr, dte = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
Xtr, Xte = dtr[FEATS], dte[FEATS]
ytr, yte = dtr["y_aswesuma"].to_numpy(), dte["y_aswesuma"].to_numpy()
wtr, wte = dtr["hhweight"].to_numpy(), dte["hhweight"].to_numpy()
gtr, gte = dtr["psu"].to_numpy(), dte["psu"].to_numpy()
folds = make_folds(ytr, gtr)
assert set(gtr).isdisjoint(set(gte))
split_table = pd.DataFrame(
    {
        "households": [len(dtr), len(dte)],
        "psus": [len(set(gtr)), len(set(gte))],
        "recipients": [ytr.sum(), yte.sum()],
        "rate": [ytr.mean(), yte.mean()],
        "weighted_rate": [np.average(ytr, weights=wtr), np.average(yte, weights=wte)],
        "districts": [dtr.district.nunique(), dte.district.nunique()],
    },
    index=["train", "hold-out"],
)
display(split_table.round(3))
print("PSU overlap between train and hold-out:", len(set(gtr) & set(gte)))
print("CV fold sizes:", [len(v) for _, v in folds], "| positive rate per fold:", [round(ytr[v].mean(), 3) for _, v in folds])

# %%
cmp = pd.DataFrame({"Training": dtr.groupby("district").y_aswesuma.mean(), "Hold-out": dte.groupby("district").y_aswesuma.mean()}).sort_values("Training")
fig, ax = plt.subplots(figsize=(8, 8))
pos = np.arange(len(cmp))
ax.barh(pos - 0.2, cmp["Training"], 0.4, label="Training", color="#4c78a8")
ax.barh(pos + 0.2, cmp["Hold-out"], 0.4, label="Hold-out", color="#f58518")
ax.set_yticks(pos)
ax.set_yticklabels(cmp.index.str.title())
ax.set_title("Aswesuma receipt rate by district: training versus hold-out")
ax.set_xlabel("Share of households receiving Aswesuma")
ax.set_ylabel("District")
ax.legend()
save("04_split_by_district")

# %% [markdown]
# ## 5. Metrics and cutoff
# - Threshold-free: ROC-AUC and PR-AUC (PR-AUC is the tuning objective, positives are the minority)
# - Threshold-based: precision, recall and F1 for the positive class
# - One cutoff per model flags the top 29.1% of households (real Aswesuma coverage), fixed on training out-of-fold scores
# - The same cutoff is applied unchanged to the hold-out
# - Survey-weighted figures are used for population statements

# %%
COVERAGE = 0.291
N_TRIALS = 30
OOF, THR, CVT = {}, {}, {}


def register(name, oof, thr=None):
    OOF[name] = oof
    THR[name] = cutoff_for_coverage(oof, COVERAGE) if thr is None else thr
    CVT[name] = fold_metrics(ytr, oof, folds, THR[name])
    return CVT[name].mean().round(3).to_dict()


# %% [markdown]
# ## 6. Baselines
# - Majority class: predicts nobody receives Aswesuma
# - Logistic regression: C tuned over a 9-point grid on the same folds (equal tuning effort)
# - Baselines are comparison points only and are never deployed

# %%
prior_oof = np.zeros(len(ytr))
for tr, va in folds:
    prior_oof[va] = ytr[tr].mean()
print("Majority class:", register("Majority class", prior_oof, thr=np.inf))

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
lr_oofs = {C: cv_predict(make_logreg(NUM, BIN, CAT, C), Xtr, ytr, folds) for C in C_GRID}
lr_ap = {C: np.mean([average_precision_score(ytr[va], o[va]) for _, va in folds]) for C, o in lr_oofs.items()}
best_C = max(lr_ap, key=lr_ap.get)
print("Logistic regression:", register("Logistic regression", lr_oofs[best_C]), "| best C:", best_C)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(C_GRID, list(lr_ap.values()), marker="o")
ax.axvline(best_C, color="red", ls="--", label=f"Best C = {best_C}")
ax.set_xscale("log")
ax.set_title("Logistic regression baseline: CV PR-AUC versus regularisation strength")
ax.set_xlabel("C (inverse regularisation, log scale)")
ax.set_ylabel("Mean PR-AUC across 5 grouped folds")
ax.legend()
save("06_logreg_tuning")

# %% [markdown]
# ## 7. Gradient boosting models and tuning
# - Candidates: LightGBM, XGBoost, CatBoost (native categoricals in all three)
# - Why: handle mixed types, missing values and interactions among assets, housing and work without manual encoding
# - Tuning: Optuna TPE, 30 trials per model, objective is mean PR-AUC over the 5 grouped folds
# - CatBoost: max_ctr_complexity=1 and border_count=64 fixed (faster, no loss in screening)
# - No class weights (30% positive is mild imbalance); calibration handled in section 13

# %%
STORAGE = f"sqlite:///{(ROOT / 'reports' / 'optuna.db').as_posix()}"
FIXED = {"cat": {"border_count": 64, "max_ctr_complexity": 1}, "lgbm": {}, "xgb": {}}


def space_lgbm(t):
    return {
        "n_estimators": t.suggest_int("n_estimators", 100, 500),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": t.suggest_int("num_leaves", 4, 48),
        "min_child_samples": t.suggest_int("min_child_samples", 10, 100),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
    }


def space_xgb(t):
    return {
        "n_estimators": t.suggest_int("n_estimators", 100, 500),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_depth": t.suggest_int("max_depth", 2, 6),
        "min_child_weight": t.suggest_int("min_child_weight", 1, 20),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "gamma": t.suggest_float("gamma", 0.0, 3.0),
    }


def space_cat(t):
    return {
        "iterations": t.suggest_int("iterations", 150, 400),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "depth": t.suggest_int("depth", 3, 6),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 20, log=True),
        "bagging_temperature": t.suggest_float("bagging_temperature", 0.0, 1.0),
        "rsm": t.suggest_float("rsm", 0.4, 1.0),
    }


SPACES = {"LightGBM": ("lgbm", space_lgbm), "XGBoost": ("xgb", space_xgb), "CatBoost": ("cat", space_cat)}


def run_study(name):
    kind, space = SPACES[name]
    study = optuna.create_study(
        study_name=f"{name}_{N_TRIALS}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        storage=STORAGE,
        load_if_exists=True,
    )

    def objective(trial):
        est = GBM(kind, {**space(trial), **FIXED[kind]}, tuple(CAT))
        o = cv_predict(est, Xtr, ytr, folds)
        return float(np.mean([average_precision_score(ytr[va], o[va]) for _, va in folds]))

    todo = N_TRIALS - len([t for t in study.trials if t.state.name == "COMPLETE"])
    if todo > 0:
        study.optimize(objective, n_trials=todo)
    return study


STUDIES = {name: run_study(name) for name in SPACES}
BEST = {name: {**STUDIES[name].best_params, **FIXED[SPACES[name][0]]} for name in SPACES}
for name, s in STUDIES.items():
    print(f"{name}: best CV PR-AUC {s.best_value:.4f} after {len(s.trials)} trials")

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, s in STUDIES.items():
    vals = [t.value for t in s.trials if t.value is not None]
    ax.plot(np.arange(1, len(vals) + 1), np.maximum.accumulate(vals), label=name, lw=2)
ax.axhline(lr_ap[best_C], color="grey", ls="--", label="Tuned logistic regression")
ax.set_title("Optuna tuning: best CV PR-AUC found so far versus trial")
ax.set_xlabel("Trial number")
ax.set_ylabel("Best mean PR-AUC so far (5 grouped folds)")
ax.legend()
save("07a_tuning_history")

# %%
display(pd.DataFrame({k: pd.Series(v) for k, v in BEST.items()}).T.round(4))
for name, (kind, _) in SPACES.items():
    register(name, cv_predict(GBM(kind, BEST[name], tuple(CAT)), Xtr, ytr, folds))
    print(name, CVT[name].mean().round(3).to_dict())

# %% [markdown]
# ## 8. Ensembles
# - Soft voting: unweighted mean of the three tuned models' probabilities
# - Stacking: logistic meta-model (C=1) on the logits of the three models' grouped out-of-fold predictions
# - Built by hand because sklearn's StackingClassifier cannot pass PSU groups to its inner CV
# - Stacking CV estimate is slightly optimistic (meta-model sees out-of-fold scores from models that saw other folds)

# %%
MEMBERS = ["LightGBM", "XGBoost", "CatBoost"]
print("Voting:", register("Voting", np.mean([OOF[m] for m in MEMBERS], axis=0)))
Z = logit(np.column_stack([OOF[m] for m in MEMBERS]))
stack_oof = np.zeros(len(ytr))
for tr, va in folds:
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(Z[tr], ytr[tr])
    stack_oof[va] = meta.predict_proba(Z[va])[:, 1]
print("Stacking:", register("Stacking", stack_oof))
print("Meta-model coefficients:", dict(zip(MEMBERS, LogisticRegression(C=1.0, max_iter=1000).fit(Z, ytr).coef_[0].round(3))))

# %% [markdown]
# ## 9. Cross-validation comparison
# - All models scored on identical PSU-grouped folds of the training set
# - Mean and standard deviation over 5 folds
# - Paired fold differences against tuned logistic regression show whether gains are consistent

# %%
MODELS = ["Majority class", "Logistic regression", "LightGBM", "XGBoost", "CatBoost", "Voting", "Stacking"]
METRICS = ["roc_auc", "pr_auc", "precision", "recall", "f1"]
cv_mean = pd.DataFrame({m: CVT[m][METRICS].mean() for m in MODELS}).T
cv_std = pd.DataFrame({m: CVT[m][METRICS].std() for m in MODELS}).T
display(cv_mean.round(3).astype(str) + " +/- " + cv_std.round(3).astype(str))

# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
cv_mean[["roc_auc", "pr_auc"]].plot.bar(yerr=cv_std[["roc_auc", "pr_auc"]], ax=ax[0], capsize=3, rot=30)
ax[0].set_title("Cross-validation: ROC-AUC and PR-AUC by model (mean, error bar = 1 sd)")
ax[0].set_ylabel("Score")
ax[0].set_xlabel("Model")
ax[0].legend(["ROC-AUC", "PR-AUC"])
cv_mean[["precision", "recall", "f1"]].plot.bar(yerr=cv_std[["precision", "recall", "f1"]], ax=ax[1], capsize=3, rot=30)
ax[1].set_title("Cross-validation: precision, recall and F1 when flagging the top 29.1%")
ax[1].set_ylabel("Score")
ax[1].set_xlabel("Model")
ax[1].legend(["Precision", "Recall", "F1"])
save("09a_cv_comparison")

# %%
rows = []
for m in MODELS[2:]:
    d = CVT[m][["roc_auc", "pr_auc"]] - CVT["Logistic regression"][["roc_auc", "pr_auc"]]
    rows.append({"model": m, "roc_auc_diff": d.roc_auc.mean(), "pr_auc_diff": d.pr_auc.mean(), "folds_better_roc": int((d.roc_auc > 0).sum()), "folds_better_pr": int((d.pr_auc > 0).sum())})
paired = pd.DataFrame(rows).set_index("model")
display(paired.round(4))
fig, ax = plt.subplots(figsize=(8, 4.5))
d_pr = {m: (CVT[m].pr_auc - CVT["Logistic regression"].pr_auc).to_numpy() for m in MODELS[2:]}
ax.boxplot(list(d_pr.values()))
ax.set_xticklabels(list(d_pr.keys()))
ax.axhline(0, color="red", ls="--")
ax.set_title("Per-fold PR-AUC difference versus tuned logistic regression")
ax.set_xlabel("Model")
ax.set_ylabel("PR-AUC minus logistic regression (5 folds)")
save("09b_paired_differences")

# %% [markdown]
# ## 10. Model selection rule (fixed before any hold-out result)
# - Candidates for deployment: LightGBM, XGBoost, CatBoost, Voting, Stacking
# - Baselines (majority class, logistic regression) are never deployable, even if they tie or win
# - Best single model by mean CV PR-AUC
# - An ensemble replaces it only if it gains at least 0.005 PR-AUC (simpler model otherwise)

# %%
best_single = max(MEMBERS, key=lambda m: CVT[m].pr_auc.mean())
best_ens = max(["Voting", "Stacking"], key=lambda m: CVT[m].pr_auc.mean())
gain = CVT[best_ens].pr_auc.mean() - CVT[best_single].pr_auc.mean()
FINAL = best_ens if gain >= 0.005 else best_single
print(f"best single: {best_single} ({CVT[best_single].pr_auc.mean():.4f}) | best ensemble: {best_ens} ({CVT[best_ens].pr_auc.mean():.4f}) | gain {gain:+.4f}")
print(f"FINAL MODEL: {FINAL}")
print(f"gap to logistic regression (CV PR-AUC): {CVT[FINAL].pr_auc.mean() - CVT['Logistic regression'].pr_auc.mean():+.4f}")

# %% [markdown]
# ## 10b. Final model override (decision R2, made after the hold-out was seen)
# - The rule above picks CatBoost, but its CV PR-AUC edge over LightGBM is 0.001, a tie
# - The user chose LightGBM, which scored higher on the hold-out
# - This choice is post-hoc: the hold-out is no longer a fully untouched test for LightGBM vs CatBoost
# - All hold-out numbers are still reported for every model

# %%
RULE_PICK = FINAL
FINAL = "LightGBM"
print(f"rule pick: {RULE_PICK} | final model after override R2: {FINAL}")

# %% [markdown]
# ## 11. Hold-out evaluation
# - All models refit on the full training portion with tuned settings, scored once on the hold-out
# - Cutoffs come from training out-of-fold scores, not from the hold-out
# - Uncertainty: PSU-cluster bootstrap (1000 resamples) of the AUC difference against logistic regression

# %%
FULL = {name: GBM(kind, BEST[name], tuple(CAT), n_jobs=8).fit(Xtr, ytr) for name, (kind, _) in SPACES.items()}
lr_full = make_logreg(NUM, BIN, CAT, best_C).fit(Xtr, ytr)
meta_full = LogisticRegression(C=1.0, max_iter=1000).fit(Z, ytr)
member_te = np.column_stack([FULL[m].predict_proba(Xte)[:, 1] for m in MEMBERS])
S = {
    "Majority class": np.full(len(yte), ytr.mean()),
    "Logistic regression": lr_full.predict_proba(Xte)[:, 1],
    **{m: member_te[:, i] for i, m in enumerate(MEMBERS)},
    "Voting": member_te.mean(axis=1),
    "Stacking": meta_full.predict_proba(logit(member_te))[:, 1],
}
rows = {}
for m in MODELS:
    r = score_metrics(yte, S[m], THR[m])
    rw = score_metrics(yte, S[m], THR[m], w=wte)
    rows[m] = {**r, "w_roc_auc": rw["roc_auc"], "w_pr_auc": rw["pr_auc"]}
holdout = pd.DataFrame(rows).T
display(holdout.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for m in MODELS[1:]:
    fpr, tpr, _ = roc_curve(yte, S[m])
    ax[0].plot(fpr, tpr, label=f"{m} (AUC {roc_auc_score(yte, S[m]):.3f})", lw=2 if m == FINAL else 1)
    pr, rc, _ = precision_recall_curve(yte, S[m])
    ax[1].plot(rc, pr, label=f"{m} (AP {average_precision_score(yte, S[m]):.3f})", lw=2 if m == FINAL else 1)
ax[0].plot([0, 1], [0, 1], "k--", label="Chance")
ax[0].set_title("Hold-out ROC curves")
ax[0].set_xlabel("False positive rate")
ax[0].set_ylabel("True positive rate")
ax[0].legend(fontsize=8)
ax[1].axhline(yte.mean(), color="k", ls="--", label=f"Prevalence {yte.mean():.2f}")
ax[1].set_title("Hold-out precision-recall curves")
ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision")
ax[1].legend(fontsize=8)
save("11a_holdout_curves")

# %%
if FINAL in MEMBERS:
    pred = EnsemblePredictor({FINAL: FULL[FINAL]}, "single")
elif FINAL == "Voting":
    pred = EnsemblePredictor(FULL, "voting")
else:
    pred = EnsemblePredictor(FULL, "stacking", meta_full)
assert np.allclose(pred.score(Xte), S[FINAL])
flag = S[FINAL] > THR[FINAL]
cm = pd.crosstab(pd.Series(yte, name="Actual").map({0: "Not receiving", 1: "Receiving"}), pd.Series(flag, name="Predicted").map({False: "Not flagged", True: "Flagged"}))
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm.values, cmap="Blues")
ax.set_xticks(range(2), cm.columns)
ax.set_yticks(range(2), cm.index)
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=14)
ax.set_title(f"{FINAL}: hold-out confusion matrix at the top-29.1% cutoff")
ax.set_xlabel("Model decision")
ax.set_ylabel("Actual Aswesuma receipt")
ax.grid(False)
save("11b_confusion_matrix")

# %%
boot = {m: cluster_bootstrap(yte, S[m], S["Logistic regression"], gte, n_boot=1000) for m in [FINAL] + [x for x in MEMBERS if x != FINAL]}
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, (m, b) in enumerate(boot.items()):
    for j, (metric, color) in enumerate([("roc_auc", "#4c78a8"), ("pr_auc", "#f58518")]):
        r = b[metric]
        ax.errorbar(r["diff"], i + (j - 0.5) * 0.25, xerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]], fmt="o", color=color, capsize=4, label=metric.upper().replace("_", "-") if i == 0 else None)
ax.axvline(0, color="red", ls="--")
ax.set_yticks(range(len(boot)), list(boot))
ax.set_title("Hold-out difference versus logistic regression (95% PSU-cluster bootstrap CI)")
ax.set_xlabel("Model minus logistic regression")
ax.set_ylabel("Model")
ax.legend()
save("11c_bootstrap_vs_logreg")
display(pd.DataFrame({m: {f"{k} {s}": round(v, 4) for k, d in b.items() for s, v in d.items()} for m, b in boot.items()}).T)

# %% [markdown]
# ## 12. Targeting simulation
# - Scenario: support the same share of households as Aswesuma now (29.1%)
# - Select households by highest predicted score, compare with logistic regression and random selection
# - Survey-weighted precision and recall on the hold-out
# - Recall = share of actual recipients reached; exclusion error = recipients missed; inclusion error = selected non-recipients

# %%
ks = np.round(np.arange(0.10, 0.501, 0.01), 3)
curves = {FINAL: coverage_curve(yte, S[FINAL], wte, ks), "Logistic regression": coverage_curve(yte, S["Logistic regression"], wte, ks)}
prev_w = np.average(yte, weights=wte)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for m, c in curves.items():
    ax[0].plot(c.coverage * 100, c.recall * 100, label=m, lw=2)
    ax[1].plot(c.coverage * 100, c.precision * 100, label=m, lw=2)
ax[0].plot(ks * 100, ks * 100, "k--", label="Random selection")
ax[1].axhline(prev_w * 100, color="k", ls="--", label="Random selection")
for a in ax:
    a.axvline(29.1, color="grey", ls=":")
ax[0].set_title("Share of actual recipients reached versus coverage (hold-out, weighted)")
ax[0].set_xlabel("Households selected (% of population)")
ax[0].set_ylabel("Actual recipients reached (%)")
ax[1].set_title("Precision of selection versus coverage (hold-out, weighted)")
ax[1].set_xlabel("Households selected (% of population)")
ax[1].set_ylabel("Selected households who receive Aswesuma (%)")
for a in ax:
    a.legend()
save("12_coverage_curve")
at = {m: coverage_curve(yte, S[m], wte, [0.291]).iloc[0] for m in curves}
tbl = pd.DataFrame({m: {"recipients reached (recall)": r.recall, "exclusion error": 1 - r.recall, "inclusion error": 1 - r.precision} for m, r in at.items()})
tbl["Random selection"] = pd.Series({"recipients reached (recall)": 0.291, "exclusion error": 1 - 0.291, "inclusion error": 1 - prev_w})
display((tbl * 100).round(1).rename_axis("at 29.1% coverage (%)"))

# %% [markdown]
# ## 13. Calibration
# - The app shows a likelihood, so scores are calibrated with Platt scaling fitted on training out-of-fold scores
# - Reliability and Brier score compared on the hold-out before and after

# %%
cal = PlattCalibrator().fit(OOF[FINAL], ytr)
p_raw, p_cal = S[FINAL], cal.transform(S[FINAL])
fig, ax = plt.subplots(figsize=(6, 6))
for p, lab in [(p_raw, "Raw score"), (p_cal, "Platt calibrated")]:
    frac, mean_p = calibration_curve(yte, p, n_bins=10, strategy="quantile")
    ax.plot(mean_p, frac, marker="o", label=lab)
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
ax.set_title(f"{FINAL}: hold-out reliability diagram")
ax.set_xlabel("Mean predicted probability (10 quantile bins)")
ax.set_ylabel("Observed share receiving Aswesuma")
ax.legend()
save("13_calibration")
brier_tbl = pd.Series({"Brier raw": brier(yte, p_raw), "Brier calibrated": brier(yte, p_cal), "Brier constant prior": brier(yte, np.full(len(yte), ytr.mean()))})
display(brier_tbl.round(4).to_frame("hold-out"))

# %% [markdown]
# ## 14. Fairness by district, sector and head sex
# - Every household is scored out-of-sample (training out-of-fold plus hold-out) so groups have usable sizes
# - Same top-29.1% cutoff for everyone
# - Miss rate = share of actual recipients not flagged; inclusion error = share of flagged who are not recipients
# - No group-specific cutoffs applied; this section reports disparities only

# %%
fair = pd.concat(
    [
        dtr[["district", "sector", "head_female"]].assign(y=ytr, s=OOF[FINAL]),
        dte[["district", "sector", "head_female"]].assign(y=yte, s=S[FINAL]),
    ],
    ignore_index=True,
)
fair["flag"] = fair.s > THR[FINAL]
fair["head"] = fair.head_female.map({0: "Male head", 1: "Female head"})


def group_stats(col):
    rows = []
    for key, d in fair.groupby(col):
        rec = d[d.y == 1]
        rows.append({col: key, "n": len(d), "recipients": len(rec), "miss_rate": 1 - rec.flag.mean() if len(rec) else np.nan, "inclusion_error": 1 - d[d.flag].y.mean() if d.flag.any() else np.nan})
    return pd.DataFrame(rows).set_index(col)


overall_miss = 1 - fair[fair.y == 1].flag.mean()
fs, fh, fd = group_stats("sector"), group_stats("head"), group_stats("district").sort_values("miss_rate")
print(f"overall miss rate: {overall_miss:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, g, ttl, xl in [(ax[0], fs, "Missed recipients by sector", "Sector"), (ax[1], fh, "Missed recipients by sex of household head", "Household head")]:
    bars = a.bar([str(i).title() for i in g.index], g.miss_rate, color="#4c78a8")
    a.bar_label(bars, labels=[f"{v:.0%}\n(n={int(r)})" for v, r in zip(g.miss_rate, g.recipients)])
    a.axhline(overall_miss, color="red", ls="--", label=f"Overall {overall_miss:.0%}")
    a.set_ylim(0, 1)
    a.set_title(ttl + " (top-29.1% rule)")
    a.set_xlabel(xl)
    a.set_ylabel("Share of actual recipients not flagged")
    a.legend()
save("14a_fairness_sector_sex")

# %%
fig, ax = plt.subplots(figsize=(8, 8))
ax.barh([f"{d.title()} ({int(r)} recipients)" for d, r in zip(fd.index, fd.recipients)], fd.miss_rate, color="#4c78a8")
ax.axvline(overall_miss, color="red", ls="--", label=f"Overall {overall_miss:.0%}")
ax.set_title("Missed recipients by district (top-29.1% rule, out-of-sample scores)")
ax.set_xlabel("Share of actual recipients not flagged")
ax.set_ylabel("District (actual recipients)")
ax.legend()
save("14b_fairness_district")
display(fd.round(3).tail(5).rename_axis("5 districts with highest miss rate"))

# %% [markdown]
# ## 15. Explainability with SHAP
# - Explained model: the final model, or its best single member if the final model is an ensemble
# - Contributions come from each library's native tree SHAP (log-odds scale), computed on the hold-out
# - Global view first, then three individual households

# %%
import shap  # noqa: E402

expl_name = FINAL if FINAL in MEMBERS else best_single
em = FULL[expl_name]
print("explained model:", expl_name)
contrib = em.contributions(Xte)
sv, base = contrib[:, :-1], contrib[:, -1]
codes = Xte.copy()
txt = Xte.copy()
for c in CAT:
    s = category_strings(Xte[c])
    codes[c] = pd.Categorical(s, categories=em.levels_[c]).codes
    txt[c] = s
expl_num = shap.Explanation(values=sv, base_values=base, data=codes.to_numpy(float), feature_names=FEATS)
expl_txt = shap.Explanation(values=sv, base_values=base, data=txt.to_numpy(dtype=object), feature_names=FEATS)
imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATS).sort_values()[-20:]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(imp.index, imp.values, color="#4c78a8")
ax.set_title(f"{expl_name}: global importance, mean absolute SHAP value (top 20)")
ax.set_xlabel("Mean |SHAP value| (log-odds of receiving Aswesuma)")
ax.set_ylabel("Feature")
save("15a_shap_importance")

# %%
shap.plots.beeswarm(expl_num, max_display=15, show=False)
plt.title(f"{expl_name}: SHAP value of each hold-out household for the top 15 features")
save("15b_shap_beeswarm")

# %%
picks = {
    "Recipient, correctly flagged (highest score)": int(np.flatnonzero(yte == 1)[np.argmax(S[FINAL][yte == 1])]),
    "Recipient, missed (lowest score)": int(np.flatnonzero(yte == 1)[np.argmin(S[FINAL][yte == 1])]),
    "Non-recipient, flagged (highest score)": int(np.flatnonzero(yte == 0)[np.argmax(S[FINAL][yte == 0])]),
}
for k, (label, i) in enumerate(picks.items()):
    shap.plots.waterfall(expl_txt[i], max_display=10, show=False)
    plt.title(f"{label}: why the model scored this household {S[FINAL][i]:.2f}")
    save(f"15c_shap_household_{k + 1}")

# %% [markdown]
# ## 16. Save artefacts for the app
# - Deployed model is the same model evaluated above (fit on the training portion)
# - Saved: predictor, Platt calibrator, cutoff, feature schema (types, levels, defaults, ranges)
# - Metrics and tables saved to reports/metrics.json

# %%
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
schema = {
    "features": FEATS,
    "numeric": NUM,
    "binary": BIN,
    "categorical": {c: sorted(set(category_strings(X[c])) | {"Missing"}) for c in CAT},
    "defaults": {**{c: float(Xtr[c].median()) for c in NUM}, **{c: int(Xtr[c].mode().iloc[0]) for c in BIN}, **{c: str(category_strings(Xtr[c]).mode().iloc[0]) for c in CAT}},
    "ranges": {c: [float(Xtr[c].quantile(0.01)), float(Xtr[c].quantile(0.99))] for c in NUM},
    "cutoff": float(THR[FINAL]),
    "coverage": COVERAGE,
    "final_model": FINAL,
}
joblib.dump({"predictor": pred, "calibrator": cal, "cutoff": THR[FINAL], "schema": schema}, MODEL_DIR / "aswesuma_model.joblib")
(MODEL_DIR / "schema.json").write_text(json.dumps(schema, indent=1))
reloaded = joblib.load(MODEL_DIR / "aswesuma_model.joblib")
assert np.allclose(reloaded["predictor"].score(Xte), S[FINAL])
metrics = {
    "final_model": FINAL,
    "best_params": BEST,
    "logreg_C": best_C,
    "cv_mean": cv_mean.round(4).to_dict("index"),
    "cv_std": cv_std.round(4).to_dict("index"),
    "holdout": holdout.round(4).to_dict("index"),
    "bootstrap_vs_logreg": boot,
    "targeting_at_29_1pct": (tbl * 100).round(2).to_dict(),
    "brier": brier_tbl.round(5).to_dict(),
    "miss_rate_overall": float(overall_miss),
    "miss_rate_by_sector": fs.miss_rate.round(4).to_dict(),
    "miss_rate_by_head": fh.miss_rate.round(4).to_dict(),
    "miss_rate_by_district": fd.miss_rate.round(4).to_dict(),
}
(ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
print("saved model, schema and metrics; reload check passed")

# %% [markdown]
# ## 17. Limitations
# - Receipt is not eligibility: the model learns who gets Aswesuma now, including programme errors
# - BRIGHT has no application or rejection data, so wrongly excluded applicants cannot be identified
# - Single survey (Nov 2024 to Mar 2025); patterns may drift
# - PSU groups are inferred from hhcode structure, not an official cluster variable
# - Pension flag covers only pensions listed as cash programmes in the survey
# - Small districts (under 100 households) give noisy fairness estimates
# - Scores must support human review and appeals, never replace them
