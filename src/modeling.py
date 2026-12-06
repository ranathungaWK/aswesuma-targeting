"""Reusable modelling code for the Aswesuma targeting pipeline.

Contents: category handling, sklearn-compatible wrappers for the three
gradient boosting libraries, a tuned-C logistic regression baseline, manual
voting and stacking, metrics at a fixed coverage cutoff, grouped CV helpers,
Platt calibration and a PSU cluster bootstrap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING = "Missing"
SEED = 42


# ---------------------------------------------------------------- categories
def category_strings(s: pd.Series) -> pd.Series:
    """Return a categorical column as plain object strings with a Missing label."""
    return s.astype(object).where(s.notna(), MISSING).astype(str).astype(object)


class ObjectifyCats(BaseEstimator, TransformerMixin):
    """Turn categorical columns into object strings (pandas 3 safe)."""

    def __init__(self, cat_cols=()):
        self.cat_cols = cat_cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cat_cols:
            X[c] = category_strings(X[c])
        return X


# ------------------------------------------------------------ boosting models
class GBM(ClassifierMixin, BaseEstimator):
    """sklearn-compatible wrapper for LightGBM, XGBoost and CatBoost.

    All three use native categorical handling. Category levels are frozen at
    fit time so encodings stay identical at predict time.
    """

    def __init__(self, kind="lgbm", params=None, cat_cols=(), seed=SEED, n_jobs=3):
        self.kind = kind
        self.params = params
        self.cat_cols = cat_cols
        self.seed = seed
        self.n_jobs = n_jobs

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.columns_].copy()
        for c in self.cat_cols:
            s = category_strings(X[c])
            if self.kind == "cat":
                X[c] = s
            else:
                X[c] = pd.Categorical(s, categories=self.levels_[c])
        return X

    def fit(self, X, y, sample_weight=None):
        params = dict(self.params or {})
        self.classes_ = np.array([0, 1])
        self.columns_ = list(X.columns)
        self.levels_ = {c: sorted(set(category_strings(X[c])) | {MISSING}) for c in self.cat_cols}
        if self.kind == "lgbm":
            from lightgbm import LGBMClassifier

            if "subsample" in params:
                params.setdefault("subsample_freq", 1)
            self.model_ = LGBMClassifier(
                **params, random_state=self.seed, n_jobs=self.n_jobs, verbose=-1
            )
        elif self.kind == "xgb":
            from xgboost import XGBClassifier

            self.model_ = XGBClassifier(
                **params,
                enable_categorical=True,
                tree_method="hist",
                eval_metric="logloss",
                random_state=self.seed,
                n_jobs=self.n_jobs,
            )
        elif self.kind == "cat":
            from catboost import CatBoostClassifier

            self.model_ = CatBoostClassifier(
                **params,
                cat_features=list(self.cat_cols),
                random_seed=self.seed,
                thread_count=self.n_jobs,
                verbose=0,
                allow_writing_files=False,
            )
        else:
            raise ValueError(self.kind)
        self.model_.fit(self._frame(X), np.asarray(y), sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self._frame(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Native SHAP-style contributions, shape (n, n_features + 1), last = bias."""
        Xf = self._frame(X)
        if self.kind == "lgbm":
            return self.model_.booster_.predict(Xf, pred_contrib=True)
        if self.kind == "xgb":
            import xgboost as xgb

            dm = xgb.DMatrix(Xf, enable_categorical=True)
            return self.model_.get_booster().predict(dm, pred_contribs=True)
        from catboost import Pool

        pool = Pool(Xf, cat_features=list(self.cat_cols))
        return self.model_.get_feature_importance(pool, type="ShapValues")


# ------------------------------------------------------------ logistic baseline
def make_logreg(num_cols, bin_cols, cat_cols, C=1.0) -> Pipeline:
    """Logistic regression with imputation, scaling and one-hot encoding."""
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), list(num_cols)),
            ("bin", SimpleImputer(strategy="most_frequent"), list(bin_cols)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols)),
        ]
    )
    return Pipeline(
        [
            ("objectify", ObjectifyCats(tuple(cat_cols))),
            ("pre", pre),
            ("clf", LogisticRegression(C=C, max_iter=3000)),
        ]
    )


# ------------------------------------------------------------------ ensembles
def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class EnsemblePredictor:
    """Single model, soft voting or stacking over fitted GBM members."""

    def __init__(self, members: dict, mode="single", meta=None):
        self.members = members
        self.mode = mode
        self.meta = meta

    def member_scores(self, X) -> pd.DataFrame:
        return pd.DataFrame({k: m.predict_proba(X)[:, 1] for k, m in self.members.items()})

    def score(self, X) -> np.ndarray:
        s = self.member_scores(X)
        if self.mode == "single":
            return s.iloc[:, 0].to_numpy()
        if self.mode == "voting":
            return s.mean(axis=1).to_numpy()
        return self.meta.predict_proba(logit(s.to_numpy()))[:, 1]


class PlattCalibrator:
    """Sigmoid calibration on the logit of a model score."""

    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p):
        return self.lr_.predict_proba(logit(p).reshape(-1, 1))[:, 1]


# -------------------------------------------------------------------- metrics
def cutoff_for_coverage(scores, coverage: float) -> float:
    """Score cutoff that flags the top `coverage` share of households."""
    return float(np.quantile(scores, 1 - coverage))


def score_metrics(y, p, thr, w=None) -> dict:
    """ROC-AUC, PR-AUC and precision, recall, F1 for the positive class at thr."""
    y = np.asarray(y)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    flag = np.asarray(p) > thr
    tp = w[flag & (y == 1)].sum()
    fp = w[flag & (y == 0)].sum()
    fn = w[~flag & (y == 1)].sum()
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {
        "roc_auc": roc_auc_score(y, p, sample_weight=w),
        "pr_auc": average_precision_score(y, p, sample_weight=w),
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def brier(y, p, w=None) -> float:
    return brier_score_loss(y, p, sample_weight=w)


def coverage_curve(y, p, w, coverages) -> pd.DataFrame:
    """Weighted precision and recall when the top `coverage` share is flagged."""
    y, p, w = np.asarray(y), np.asarray(p), np.asarray(w, dtype=float)
    order = np.argsort(-p, kind="stable")
    cw = np.cumsum(w[order]) / w.sum()
    ctp = np.cumsum((w * y)[order])
    rows = []
    for k in coverages:
        i = min(int(np.searchsorted(cw, k)), len(y) - 1)
        rows.append({"coverage": k, "recall": ctp[i] / (w * y).sum(), "precision": ctp[i] / w[order][: i + 1].sum()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ CV helpers
def make_folds(y, groups, n_splits=5, seed=SEED):
    """One shared set of PSU-grouped, stratified folds for every model."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def cv_predict(estimator, X, y, folds, n_jobs=5) -> np.ndarray:
    """Out-of-fold probabilities; folds run in parallel threads."""

    def one(tr, va):
        m = clone(estimator).fit(X.iloc[tr], y[tr])
        return va, m.predict_proba(X.iloc[va])[:, 1]

    oof = np.full(len(y), np.nan)
    for va, p in Parallel(n_jobs=n_jobs, prefer="threads")(delayed(one)(tr, va) for tr, va in folds):
        oof[va] = p
    return oof


def fold_metrics(y, oof, folds, thr) -> pd.DataFrame:
    return pd.DataFrame([score_metrics(y[va], oof[va], thr) for _, va in folds])


# ------------------------------------------------------------------ bootstrap
def cluster_bootstrap(y, p_a, p_b, groups, n_boot=500, seed=SEED) -> dict:
    """PSU-cluster bootstrap of the ROC-AUC and PR-AUC difference (a minus b)."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b, groups = map(np.asarray, (y, p_a, p_b, groups))
    index = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    keys = list(index)
    diffs = {"roc_auc": [], "pr_auc": []}
    for _ in range(n_boot):
        idx = np.concatenate([index[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        diffs["roc_auc"].append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
        diffs["pr_auc"].append(average_precision_score(y[idx], p_a[idx]) - average_precision_score(y[idx], p_b[idx]))
    out = {}
    for k, v in diffs.items():
        obs = (roc_auc_score if k == "roc_auc" else average_precision_score)
        out[k] = {
            "diff": obs(y, p_a) - obs(y, p_b),
            "ci_low": float(np.percentile(v, 2.5)),
            "ci_high": float(np.percentile(v, 97.5)),
        }
    return out
