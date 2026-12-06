"""Tests for the household feature table built by src/build_dataset.py.

The tests read the written outputs in data/processed/. Run the build first:
    .venv/Scripts/python.exe -I src/build_dataset.py
    .venv/Scripts/python.exe -I -m pytest tests
"""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"

FORBIDDEN_PREFIXES = ("r1_", "r2_", "r5_")
FORBIDDEN_NAMES = {"hhweight", "hhcode", "ethnicity", "religion",
                   "any_loan_for_food", "able_to_save"}


@pytest.fixture(scope="module")
def df():
    """The household feature table."""
    return pd.read_csv(OUT / "household_features.csv")


@pytest.fixture(scope="module")
def roles():
    """The column role lists from feature_list.json."""
    return json.loads((OUT / "feature_list.json").read_text(encoding="utf-8"))


def features(roles):
    """All model feature columns."""
    return roles["numeric"] + roles["binary"] + roles["categorical"]


def test_rows_and_key(df):
    assert len(df) == 6847
    assert df.hhcode.is_unique
    assert df.psu.nunique() == 305


def test_target_counts(df):
    assert df.y_aswesuma.sum() == 2041
    assert df.y_aswesuma_or_samurdhi2024.sum() == 2254
    # The sensitivity target contains the main target.
    assert (df.y_aswesuma <= df.y_aswesuma_or_samurdhi2024).all()


def test_no_forbidden_features(roles):
    for c in features(roles):
        assert not c.startswith(FORBIDDEN_PREFIXES), c
        assert c not in FORBIDDEN_NAMES, c
        assert not c.startswith(("y_", "diag_")), c
    for t in roles["targets"]:
        assert t not in features(roles)


def test_every_column_listed_once(df, roles):
    listed = [c for group in roles.values() for c in group]
    assert len(listed) == len(set(listed))
    assert sorted(listed) == sorted(df.columns)
    assert set(roles) == {"numeric", "binary", "categorical", "meta", "targets", "diagnostics"}


def test_binary_and_categorical_types(df, roles):
    for c in roles["binary"]:
        assert set(df[c].dropna().unique()) <= {0, 1}, c
    for c in roles["categorical"]:
        vals = df[c].dropna()
        assert vals.map(lambda v: isinstance(v, str)).all(), c


def test_head_female_share(df):
    # b0_02 is 0 Male, 1 Female; about 16% of heads are female.
    share = df.head_female.mean()
    assert 0.13 < share < 0.20, share


def test_no_near_perfect_association(df, roles):
    cols = roles["numeric"] + roles["binary"]
    rho = df[cols].astype(float).corrwith(df.y_aswesuma.astype(float), method="spearman")
    worst = rho.abs().max()
    assert worst < 0.6, rho.abs().sort_values(ascending=False).head()


def test_resident_counts_consistent(df):
    ages = df[["n_age0_4", "n_age5_14", "n_age60p"]].sum(axis=1)
    assert (ages <= df.hh_size).all()
    assert (df.n_age70p <= df.n_age60p).all()
    assert df.loc[df.no_working_age == 1, "dep_ratio"].notna().all()


def test_land_rules(df):
    assert df.total_land_perch.isna().sum() == 14
    assert (df.loc[df.n_plots == 0, "total_land_perch"] == 0).all()
