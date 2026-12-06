"""Build the household-level feature table for the Aswesuma model.

Reads the raw BRIGHT Sri Lanka 2024-25 Stata files (read-only) and writes:

- data/processed/household_features.csv : one row per household (key hhcode)
- data/processed/feature_list.json      : column roles (numeric, binary, ...)
- data/processed/build_report.md        : shape, targets, missingness, audit

The rules follow journal/FEATURE_PROPOSAL.md (core rows of sections 1.1 to
1.12) with the decisions D1 to D9 and F1 to F11 from journal/DECISIONS.md.
All files are read with ``convert_categoricals=False`` and codes are mapped
explicitly below.

Run with:  .venv/Scripts/python.exe -I src/build_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "BRIGHT_SriLanka_2024_2025" / "Data"
OUT = ROOT / "data" / "processed"

N_HOUSEHOLDS = 6847
N_ASWESUMA = 2041

# r1_02 programme codes (verified against the 'cashprogramme' value labels).
R1_ASWESUMA = 1
R1_OTHER = 999
# F1 / D8: only these six pension schemes count (2 farmer, 3 fishermen,
# 5 public sector, 6 private sector EPF/ETF, 7 widows/orphans, 8 govt other).
R1_PENSION_CODES = {2, 3, 5, 6, 7, 8}

# F2: hand-curated free texts in r1_02_other (exact strings, compared after
# strip + upper). Anything not listed here is rejected and printed for audit.
PENSION_FREE_TEXTS = {
    "SAMAJA ARAKSHANA PENSION",
    "SON ARMY PENSION",
    "RANAVIRU VISRAMA VATUP",  # Ranaviru (war hero) retirement pay
    # Borderline: monthly payment to parents of a soldier killed in service
    # (Ranaviru next-of-kin allowance). Counted as pension-like; flagged.
    "ALLOWANCE OF DIED THE SOLDIERS BECAUSE THEIR SON DIE DURING THE WAR",
}

BORDERLINE_TEXTS = {"ALLOWANCE OF DIED THE SOLDIERS BECAUSE THEIR SON DIE DURING THE WAR"}

SAMURDHI_CUTOFF = pd.Timestamp("2024-01-01")

# Plot area unit codes (e1_4b 'plotunit') to perches.
PERCH_PER_UNIT = {
    1: 1 / 25.29,  # square metres
    2: 1.0,  # perch
    3: 395.37,  # hectares
    4: 1 / 272.25,  # square feet
    5: 160.0,  # acres
    # 6 kuruni, 998, 999 have no standard area: NaN (F10)
}
LAND_WINSOR_Q = 0.995

# Tropical livestock unit weights (proposal 1.9).
TLU_WEIGHTS = {
    "g1_07": 0.7,  # cattle
    "g1_10": 0.7,  # buffalo
    "g1_14": 0.1,  # goats / sheep
    "g1_01": 0.01,  # chickens
    "g1_04": 0.01,  # other poultry
}

# F5 education ladder over b2_08 codes. 10 'Currently in school' is missing.
EDU_LADDER = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4, 7: 5, 8: 5, 9: 5}
EDU_LADDER_LABELS = {
    0: "none",
    1: "primary",
    2: "O-Level",
    3: "A-Level",
    4: "vocational/NVQ (codes 4 to 6)",
    5: "degree and above (codes 7 to 9)",
}

# Shock impact codes: 1 severe, 2 moderate, 3 none -> ordinal 2 / 1 / 0.
SHOCK_ORDINAL = {1: 2, 2: 1, 3: 0}


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load(name: str, cols: list[str]) -> pd.DataFrame:
    """Read selected columns of a raw .dta file without label conversion.

    Parameters
    ----------
    name : str
        File stem inside the raw Data folder.
    cols : list of str
        Columns to keep. Each one is asserted to exist.

    Returns
    -------
    pandas.DataFrame
    """
    df = pd.read_stata(RAW / f"{name}.dta", convert_categoricals=False)
    missing = [c for c in cols if c not in df.columns]
    assert not missing, f"{name}: missing columns {missing}"
    return df[cols].copy()


def value_labels(name: str, var: str) -> dict:
    """Return the Stata value-label mapping attached to one variable."""
    reader = pd.io.stata.StataReader(RAW / f"{name}.dta")
    labels = reader.value_labels()
    lbl_name = dict(zip(reader._varlist, reader._lbllist))[var]
    return {int(k): v for k, v in labels[lbl_name].items()}


def map_codes(s: pd.Series, mapping: dict, name: str) -> pd.Series:
    """Map integer codes to string labels; fail on unmapped non-missing codes."""
    out = s.map(mapping)
    bad = s[s.notna() & out.isna()].unique()
    assert len(bad) == 0, f"{name}: unmapped codes {bad}"
    return out.astype(object)


def to_int01(s: pd.Series) -> pd.Series:
    """Cast a 0/1 series (possibly with NaN) to nullable Int64."""
    return s.astype("Int64")


# ---------------------------------------------------------------------------
# Section 1.1: identifiers, location and timing
# ---------------------------------------------------------------------------


def build_base() -> pd.DataFrame:
    """Household frame: ids, psu, weight, district, sector, interview month.

    Returns
    -------
    pandas.DataFrame indexed by hhcode.
    """
    a = load(
        "mod_a_household_identification",
        ["hhcode", "starttime", "a_02_district", "a_05", "hhweight"],
    )
    assert len(a) == N_HOUSEHOLDS and a.hhcode.is_unique
    parts = a.hhcode.str.split("-")
    assert (parts.str.len() == 3).all()

    district_lbl = value_labels("mod_a_household_identification", "a_02_district")
    sector_lbl = {1: "urban", 2: "rural", 3: "estate"}
    start = pd.to_datetime(a.starttime, format="%b %d, %Y %I:%M:%S %p")
    assert start.notna().all()

    base = pd.DataFrame(
        {
            "hhcode": a.hhcode,
            "psu": parts.str[1].astype(str),
            "hhweight": a.hhweight.astype(float),
            "diag_interview_month": start.dt.month.astype(int),
            "district": map_codes(a.a_02_district, district_lbl, "district"),
            "sector": map_codes(a.a_05, sector_lbl, "sector"),
        }
    ).set_index("hhcode")
    assert base.psu.nunique() == 305
    return base


# ---------------------------------------------------------------------------
# Targets (never features)
# ---------------------------------------------------------------------------


def build_targets(index: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main target (D7a) and the Samurdhi 2024+ sensitivity target (D7b).

    Returns
    -------
    targets : DataFrame with y_aswesuma and y_aswesuma_or_samurdhi2024.
    r1 : the r1 cash file, reused for the pension flag.
    """
    r1 = load("mod_r1_cash_long", ["hhcode", "r1_02", "r1_02_other"])
    r5 = load("mod_r5_support-registration_long", ["hhcode", "r5_03"])
    assert value_labels("mod_r1_cash_long", "r1_02")[R1_ASWESUMA] == "Aswesuma"

    asw = set(r1.loc[r1.r1_02 == R1_ASWESUMA, "hhcode"])
    sam = set(r5.loc[r5.r5_03 >= SAMURDHI_CUTOFF, "hhcode"])
    t = pd.DataFrame(index=index)
    t["y_aswesuma"] = index.isin(asw).astype(int)
    t["y_aswesuma_or_samurdhi2024"] = index.isin(asw | sam).astype(int)
    assert t.y_aswesuma.sum() == N_ASWESUMA
    return t, r1


# ---------------------------------------------------------------------------
# Person-level table (roster b0 joined with b1, b2, b3, h1, h2)
# ---------------------------------------------------------------------------


def build_persons() -> pd.DataFrame:
    """One row per roster member with all person-level columns needed.

    b2/b3 are padded to 13 rows per household and h1/h2 have 8 orphan rows,
    so every module is left-joined onto the b0 roster (orphans dropped).
    The h2 column h1_02 ('has second job') is renamed to avoid clashing with
    h1's h1_02 (sector).
    """
    keys = ["hhcode", "pid"]
    b0 = load("mod_b0_roster_long", keys + ["b0_01a", "b0_02", "b0_03", "b0_04_years"])
    b1 = load("mod_b1_roster_long", keys + ["b1_06", "b1_11"])
    b2 = load("mod_b2_roster_long", keys + ["b2_02", "b2_06", "b2_08"])
    b3 = load("mod_b3_roster_long", keys + ["b3_01", "b3_03"])
    h1 = load("mod_h1_primary_employment_long", ["hhcode", "hhmember", "h1_01", "h1_02"])
    h2 = load("mod_h2_secondary_employment_long", ["hhcode", "hhmember", "h1_02"])
    h1 = h1.rename(columns={"hhmember": "pid"})
    h2 = h2.rename(columns={"hhmember": "pid", "h1_02": "h2_has_second_job"})

    assert b0.duplicated(keys).sum() == 0
    p = b0
    for df in (b1, b2, b3, h1, h2):
        assert df.duplicated(keys).sum() == 0
        p = p.merge(df, on=keys, how="left", validate="1:1")
    assert len(p) == len(b0) == 27875
    # Resident member (F6): lived with the household 6+ of the last 12 months.
    p["resident"] = p.b0_01a == 1
    return p


# ---------------------------------------------------------------------------
# Section 2 / F4: household head identification
# ---------------------------------------------------------------------------


def select_head(p: pd.DataFrame) -> pd.DataFrame:
    """Pick one head row per household over ALL roster rows (not only residents).

    Rules (F4): b0_03 == 1 rows aged 15+ are candidates; with several, take
    the oldest (lowest pid on ties). With none (no head row, or only heads
    under 15 treated as miscoded), take the oldest spouse (b0_03 == 2) aged
    15+, else the oldest member aged 18+, else the oldest member.

    Returns
    -------
    DataFrame indexed by hhcode with head_pid, head_ambiguous, diag_head_rule.
    """
    p = p.sort_values(["hhcode", "b0_04_years", "pid"], ascending=[True, False, True])
    rows = []
    for hh, g in p.groupby("hhcode", sort=False):
        heads = g[g.b0_03 == 1]
        valid = heads[heads.b0_04_years >= 15]
        if len(heads) == 1 and len(valid) == 1:
            pid, rule = valid.pid.iloc[0], "single_head"
        elif len(valid) >= 1:
            pid = valid.pid.iloc[0]
            rule = "multiple_heads_oldest" if len(heads) > 1 and len(valid) > 1 else "head_kept_other_head_under15"
        else:
            spouse = g[(g.b0_03 == 2) & (g.b0_04_years >= 15)]
            adult = g[g.b0_04_years >= 18]
            prefix = "no_head" if len(heads) == 0 else "head_under15"
            if len(spouse):
                pid, rule = spouse.pid.iloc[0], f"{prefix}_spouse"
            elif len(adult):
                pid, rule = adult.pid.iloc[0], f"{prefix}_oldest_adult"
            else:
                pid, rule = g.pid.iloc[0], f"{prefix}_oldest_member"
        rows.append((hh, pid, rule))
    h = pd.DataFrame(rows, columns=["hhcode", "head_pid", "diag_head_rule"]).set_index("hhcode")
    h["head_ambiguous"] = (h.diag_head_rule != "single_head").astype(int)
    return h


def build_head_features(p: pd.DataFrame, heads: pd.DataFrame) -> pd.DataFrame:
    """Section 1.3 head attributes taken from the selected head row."""
    hp = p.merge(
        heads[["head_pid"]].reset_index(),
        left_on=["hhcode", "pid"],
        right_on=["hhcode", "head_pid"],
    ).set_index("hhcode")
    assert hp.index.is_unique and len(hp) == N_HOUSEHOLDS

    marital = {1: "never_married", 2: "married_or_union", 3: "married_or_union",
               4: "married_or_union", 5: "married_or_union", 6: "widowed",
               7: "divorced_or_separated", 8: "divorced_or_separated"}
    literate = {1: "read_and_write", 2: "read_only", 3: "cannot_read_or_write"}
    emp = {1: "daily_wage", 2: "salaried", 6: "salaried", 3: "employer_or_self_employed",
           4: "employer_or_self_employed", 5: "unpaid_or_contributing",
           7: "unpaid_or_contributing", 8: "unemployed", 9: "unemployed", 10: "retired"}

    f = pd.DataFrame(index=hp.index)
    f["head_age"] = hp.b0_04_years.astype(float)
    f["head_female"] = to_int01(hp.b0_02)
    f["head_marital"] = map_codes(hp.b1_06.where(hp.b1_06 != 998), marital, "b1_06")
    f["head_literate"] = map_codes(hp.b1_11, literate, "b1_11")
    f["head_edu_level"] = edu_ladder(hp.b2_08, hp.b2_06)
    f["head_emp_status"] = map_codes(hp.h1_01, emp, "h1_01")
    f["head_sector"] = head_sector(hp.h1_01, hp.h1_02)
    f["head_chronic"] = to_int01(hp.b3_01)
    f["head_ambiguous"] = heads.head_ambiguous
    return f


def edu_ladder(b2_08: pd.Series, b2_06: pd.Series) -> pd.Series:
    """F5 ladder 0 to 5. Never attended (b2_06 == 0) is 0; code 10 is NaN."""
    lvl = b2_08.map(EDU_LADDER)
    lvl = lvl.where(b2_06 != 0, 0)
    return lvl.astype(float)


def head_sector(h1_01: pd.Series, h1_02: pd.Series) -> pd.Series:
    """Collapse head sector; 'not_working' when unemployed or retired."""
    def one(code):
        if pd.isna(code):
            return np.nan
        if code in (1, 2, 3):
            return "agri_fish_livestock"
        if code in (7, 16):
            return "construction_or_casual"
        if code in (11, 13, 14):
            return "public_admin_health_education"
        return "other"

    out = h1_02.map(one).astype(object)
    out[h1_01.isin([8, 9, 10])] = "not_working"
    # h1_02 is skipped for h1_01 == 7 (unpaid family member): structural n/a,
    # given its own category instead of NaN.
    out[h1_01 == 7] = "unpaid_family_member"
    return out


# ---------------------------------------------------------------------------
# Section 1.2: demographics (resident members only, F6)
# ---------------------------------------------------------------------------


def build_demographics(p: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Household size, age counts, dependency ratio, share female, absentees."""
    r = p[p.resident]
    age = r.b0_04_years
    g = r.assign(
        one=1,
        a0_4=age < 5,
        a5_14=age.between(5, 14),
        a60=age >= 60,
        a70=age >= 70,
        child=age < 15,
        wa=age.between(15, 59),
        female=r.b0_02 == 1,
        widowed=(age >= 15) & (r.b1_06 == 6),
    ).groupby("hhcode")
    f = pd.DataFrame(index=index)
    f["hh_size"] = g.one.sum()
    f["n_age0_4"] = g.a0_4.sum()
    f["n_age5_14"] = g.a5_14.sum()
    f["n_age60p"] = g.a60.sum()
    f["n_age70p"] = g.a70.sum()
    n_dep = g.child.sum() + g.a60.sum()
    n_wa = g.wa.sum()
    f = f.fillna(0)  # households with no resident member get 0 counts

    n_dep = n_dep.reindex(index, fill_value=0)
    n_wa = n_wa.reindex(index, fill_value=0)
    ratio = n_dep / n_wa.where(n_wa > 0)
    cap = ratio.max()
    f["no_working_age"] = (n_wa == 0).astype(int)
    f["dep_ratio"] = ratio.fillna(cap)  # structural n/a capped at observed max
    f["share_female"] = g.female.mean().reindex(index)  # NaN if no resident
    f["n_absent_6m"] = (p.b0_01a == 0).groupby(p.hhcode).sum().reindex(index, fill_value=0)
    f["any_widowed_adult"] = g.widowed.any().reindex(index, fill_value=False).astype(int)
    for c in ["hh_size", "n_age0_4", "n_age5_14", "n_age60p", "n_age70p"]:
        f[c] = f[c].astype(int)
    f.attrs["dep_ratio_cap"] = float(cap)
    return f


# ---------------------------------------------------------------------------
# Section 1.4: education (resident members)
# ---------------------------------------------------------------------------


def build_education(p: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Max adult education, O-Level+ count, adult literacy, unenrolled children."""
    r = p[p.resident].copy()
    adult = r.b0_04_years >= 15
    r["lvl"] = edu_ladder(r.b2_08, r.b2_06)
    r["olplus"] = adult & r.b2_08.between(2, 9)
    r["lit"] = adult & (r.b1_11 == 1)
    r["adult"] = adult
    r["not_enrolled"] = r.b0_04_years.between(5, 17) & (r.b2_02 == 0)
    g = r.groupby("hhcode")
    f = pd.DataFrame(index=index)
    f["max_adult_edu"] = r[adult].groupby("hhcode").lvl.max().reindex(index)
    f["n_adult_OLplus"] = g.olplus.sum().reindex(index, fill_value=0).astype(int)
    n_adult = g.adult.sum().reindex(index, fill_value=0)
    f["share_adult_literate"] = g.lit.sum().reindex(index, fill_value=0) / n_adult.where(n_adult > 0)
    f["n_5_17_not_enrolled"] = g.not_enrolled.sum().reindex(index, fill_value=0).astype(int)
    return f


# ---------------------------------------------------------------------------
# Section 1.5: health (b3_01 and b3_03 only, F3)
# ---------------------------------------------------------------------------


def build_health(p: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Count of chronically ill members and of long activity interruptions."""
    r = p[p.resident]
    f = pd.DataFrame(index=index)
    f["n_chronic"] = (r.b3_01 == 1).groupby(r.hhcode).sum().reindex(index, fill_value=0).astype(int)
    f["n_long_interrupt"] = r.b3_03.isin([5, 6, 7]).groupby(r.hhcode).sum().reindex(index, fill_value=0).astype(int)
    return f


# ---------------------------------------------------------------------------
# Section 1.6: employment (resident members)
# ---------------------------------------------------------------------------


def build_employment(p: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Counts by employment status, sector flags, second jobs."""
    r = p[p.resident]
    cnt = lambda m: m.groupby(r.hhcode).sum().reindex(index, fill_value=0).astype(int)
    anyf = lambda m: m.groupby(r.hhcode).any().reindex(index, fill_value=False).astype(int)
    f = pd.DataFrame(index=index)
    f["n_employed"] = cnt(r.h1_01.between(1, 6))
    f["n_daily_wage"] = cnt(r.h1_01 == 1)
    f["n_salaried"] = cnt(r.h1_01 == 2)
    f["n_self_emp_employer"] = cnt(r.h1_01.isin([3, 4]))
    f["n_retired"] = cnt(r.h1_01 == 10)
    f["any_public_sector"] = anyf(r.h1_02 == 13)
    f["any_agri_fish_livestock"] = anyf(r.h1_02.isin([1, 2, 3]))
    f["any_casual_or_construction"] = anyf(r.h1_02.isin([7, 16]))
    f["n_second_job"] = cnt(r.h2_has_second_job == 1)
    return f


# ---------------------------------------------------------------------------
# Section 1.7: housing
# ---------------------------------------------------------------------------


def build_housing(index: pd.Index, hh_size: pd.Series) -> pd.DataFrame:
    """Dwelling, materials, tenure, toilet, utilities, bus travel time."""
    c = load(
        "mod_c_housing",
        ["hhcode", "c1_01", "c1_02", "c1_03", "c1_04", "c1_06", "c1_07", "c1_08",
         "c1_11_1", "c1_15_0", "c1_21"],
    ).set_index("hhcode").reindex(index)

    dwelling = {1: "single_floor", 2: "multi_floor", 3: "multi_floor", 8: "line_room",
                4: "other", 5: "other", 6: "other", 7: "other", 999: "other",
                9: "slum_shanty_or_temporary", 10: "slum_shanty_or_temporary"}
    wall = {1: "brick_or_block", 2: "brick_or_block", 3: "stone", 4: "cabook_or_clay",
            5: "cabook_or_clay", **{k: "makeshift" for k in range(6, 12)}, 999: "makeshift"}
    roof = {1: "tile", 2: "asbestos", 3: "concrete", 4: "metal_or_takaran",
            5: "metal_or_takaran", 6: "thatch_or_polythene", 7: "thatch_or_polythene",
            999: "other"}
    tenure = {1: "owned", 2: "owned", 3: "owned", 4: "rented", 5: "freely_received",
              6: "rent_free_employer_or_other", 7: "encroached_or_temporary",
              8: "encroached_or_temporary", 999: "other"}
    toilet = {1: "flush_sewer_or_septic", 2: "flush_sewer_or_septic", 3: "flush_to_pit",
              7: "pit_with_slab", 9: "pit_with_slab", 14: "none",
              **{k: "unimproved" for k in (4, 5, 6, 8, 10, 11, 12, 13, 999)}}

    f = pd.DataFrame(index=index)
    f["dwelling_type"] = map_codes(c.c1_01, dwelling, "c1_01")
    f["n_bedrooms"] = c.c1_02.astype(int)
    f["persons_per_bedroom"] = hh_size / c.c1_02.clip(lower=1)
    f["floor_area_band"] = c.c1_03.astype(int)
    f["wall_material"] = map_codes(c.c1_04, wall, "c1_04")
    f["roof_material"] = map_codes(c.c1_06, roof, "c1_06")
    f["tenure"] = map_codes(c.c1_07, tenure, "c1_07")
    f["toilet_type"] = map_codes(c.c1_08, toilet, "c1_08")
    f["grid_electricity"] = c.c1_11_1.astype(int)
    f["no_internet"] = c.c1_15_0.astype(int)
    # Travel time: 997 (probably not available nearby) and 998 are not minutes.
    f["min_bus"] = c.c1_21.where(~c.c1_21.isin([997, 998])).astype(float)
    f["min_bus_code997"] = (c.c1_21 == 997).astype(int)
    f["min_bus_code998"] = (c.c1_21 == 998).astype(int)
    return f


# ---------------------------------------------------------------------------
# Section 1.8: assets
# ---------------------------------------------------------------------------


def build_assets(index: pd.Index) -> pd.DataFrame:
    """Durable asset counts and flags."""
    d = load(
        "mod_d_assets",
        ["hhcode", "d_01", "d_05", "d_06", "d_08", "d_12", "d_13", "d_14", "d_15",
         "d_17", "d_19", "d_20", "d_21", "d_22", "d_23"],
    ).set_index("hhcode").reindex(index)
    assert d.notna().all().all()
    f = pd.DataFrame(index=index)
    f["n_second_houses"] = d.d_01.astype(int)
    f["n_tv"] = d.d_05.astype(int)
    f["any_computer"] = (d.d_06 > 0).astype(int)
    f["n_smartphones"] = d.d_08.astype(int)
    f["washing_machine"] = d.d_12.astype(int)
    f["refrigerator"] = d.d_15.astype(int)
    f["n_motorcycles"] = d.d_20.astype(int)
    f["any_three_wheeler"] = (d.d_21 > 0).astype(int)
    f["any_four_wheeler"] = ((d.d_22 > 0) | (d.d_23 > 0)).astype(int)
    f["basic_asset_count"] = (d.d_13 + d.d_14 + (d.d_19 > 0) + (d.d_17 > 0)).astype(int)
    return f


# ---------------------------------------------------------------------------
# Section 1.9: land and livestock
# ---------------------------------------------------------------------------


def build_land(index: pd.Index) -> tuple[pd.DataFrame, dict]:
    """Plot count, total area in perches (F10), title and govt grant flags."""
    e = load("mod_e_land_long", ["hhcode", "plid", "e1_4a", "e1_4b", "e1_06", "e1_07"])
    factor = e.e1_4b.map(PERCH_PER_UNIT)  # kuruni, 998, 999, NaN -> NaN
    area = (e.e1_4a.where(e.e1_4a != 998) * factor).astype(float)
    e["area"] = area
    e["bad"] = area.isna()
    g = e.groupby("hhcode")

    total = g.area.sum()
    total[g.bad.any()] = np.nan  # any unconvertible plot -> household NaN
    total = total.reindex(index)
    total[~index.isin(e.hhcode)] = 0.0  # no plots -> 0 by design
    n_nan = int(total.isna().sum())
    cap = float(total.quantile(LAND_WINSOR_Q))  # over all non-NaN households
    n_capped = int((total > cap).sum())

    f = pd.DataFrame(index=index)
    f["n_plots"] = g.size().reindex(index, fill_value=0).astype(int)
    f["total_land_perch"] = total.clip(upper=cap)
    f["any_titled_plot"] = e.e1_07.isin([1, 2, 3]).groupby(e.hhcode).any().reindex(index, fill_value=False).astype(int)
    grant = (e.e1_06 == 9) | (e.e1_07 == 4)
    f["any_govt_land_grant"] = grant.groupby(e.hhcode).any().reindex(index, fill_value=False).astype(int)
    info = {"land_cap": cap, "land_nan": n_nan, "land_capped": n_capped,
            "kuruni_plots": int((e.e1_4b == 6).sum()), "unconvertible_plots": int(e.bad.sum())}
    return f, info


def build_livestock(index: pd.Index) -> pd.DataFrame:
    """Livestock ownership and tropical livestock units (0 for non-owners)."""
    g = load("mod_g1_livestock", ["hhcode", "g1_00a"] + list(TLU_WEIGHTS)).set_index("hhcode").reindex(index)
    tlu = pd.Series(0.0, index=index)
    bad = pd.Series(False, index=index)
    for col, w in TLU_WEIGHTS.items():
        v = g[col].where(g[col] != 998)
        bad |= (g.g1_00a == 1) & v.isna()
        tlu += v.fillna(0) * w
    tlu = tlu.where(g.g1_00a == 1, 0.0)
    tlu[bad] = np.nan  # an owner with a 998 / missing count has unknown TLU
    f = pd.DataFrame(index=index)
    f["owns_livestock"] = g.g1_00a.astype(int)
    f["tlu"] = tlu
    return f


# ---------------------------------------------------------------------------
# Section 1.10: debt (F9: no any_loan_for_food, no able_to_save)
# ---------------------------------------------------------------------------


def build_debt(index: pd.Index) -> pd.DataFrame:
    """Debt flags by lender type, number of sources, repayment difficulty."""
    src = [f"n1_01_{i}" for i in range(1, 13)] + ["n1_01_999"]
    rep = [f"n1_06_{i}" for i in range(1, 13)] + ["n1_06_999"]
    n = load("mod_n1_debt", ["hhcode", "n1_0"] + src + rep).set_index("hhcode").reindex(index)
    debt = n.n1_0 == 1
    s = n[src].fillna(0).where(debt, 0)  # skipped for non-indebted: 0 by design

    f = pd.DataFrame(index=index)
    f["has_debt"] = n.n1_0.astype(int)
    f["n_loan_sources"] = s.sum(axis=1).astype(int)
    f["any_formal_bank_loan"] = s[["n1_01_1", "n1_01_2"]].max(axis=1).astype(int)
    f["any_microfinance"] = s.n1_01_3.astype(int)
    f["any_moneylender_pawn"] = s.n1_01_5.astype(int)
    f["any_shop_or_food_credit"] = s[["n1_01_9", "n1_01_10"]].max(axis=1).astype(int)
    # Worst difficulty over sources (min code, 998 ignored), recoded 0 no debt,
    # 1 easily repayable ... 4 very difficult. Debtors with no valid answer: NaN.
    worst = n[rep].where(n[rep] < 998).min(axis=1)
    f["repay_difficulty"] = (5 - worst).where(debt, 0.0)
    return f


# ---------------------------------------------------------------------------
# Section 1.11: shocks
# ---------------------------------------------------------------------------


def build_shocks(index: pd.Index) -> pd.DataFrame:
    """Severe shock count (items 1 to 10, 19) and three ordinal shock items."""
    items = [f"o1_01_{i}" for i in list(range(1, 11)) + [19]]
    o = load("mod_o1_shocks", ["hhcode"] + items).set_index("hhcode").reindex(index)
    assert o.notna().all().all()
    ordv = lambda col: o[col].map(SHOCK_ORDINAL)
    f = pd.DataFrame(index=index)
    f["n_severe_shocks"] = (o[items] == 1).sum(axis=1).astype(int)
    f["shock_job_income_loss"] = ordv("o1_01_4").astype(int)
    f["shock_death_illness"] = ordv("o1_01_7").astype(int)
    f["shock_flood_landslide"] = np.maximum(ordv("o1_01_9"), ordv("o1_01_10")).astype(int)
    return f


# ---------------------------------------------------------------------------
# Section 1.12: pension flag (D8, F1, F2)
# ---------------------------------------------------------------------------


def build_pension(r1: pd.DataFrame, index: pd.Index) -> tuple[pd.DataFrame, dict]:
    """has_pension_programme from r1 pension codes plus curated free texts."""
    other = r1[r1.r1_02 == R1_OTHER].copy()
    other["txt"] = other.r1_02_other.fillna("").astype(str).str.strip()
    other["key"] = other.txt.str.upper()
    hit = other.key.isin(PENSION_FREE_TEXTS)
    matched = sorted(other.loc[hit, "txt"].unique())
    rejected = other.loc[~hit, "txt"].value_counts().sort_index()

    pens = r1.r1_02.isin(R1_PENSION_CODES)
    pens_hh = set(r1.loc[pens, "hhcode"]) | set(other.loc[hit, "hhcode"])
    f = pd.DataFrame(index=index)
    f["has_pension_programme"] = index.isin(pens_hh).astype(int)
    info = {
        "matched": matched,
        "rejected": {k if k else "(blank)": int(v) for k, v in rejected.items()},
        "n_code_hh": len(set(r1.loc[pens, "hhcode"])),
        "n_text_only_hh": len(set(other.loc[hit, "hhcode"]) - set(r1.loc[pens, "hhcode"])),
    }
    return f, info


# ---------------------------------------------------------------------------
# Column roles
# ---------------------------------------------------------------------------

META = ["hhcode", "psu", "hhweight"]
TARGETS = ["y_aswesuma", "y_aswesuma_or_samurdhi2024"]
DIAGNOSTICS = ["diag_interview_month", "diag_head_rule"]
CATEGORICAL = ["district", "sector", "head_marital", "head_literate", "head_emp_status",
               "head_sector", "dwelling_type", "wall_material", "roof_material", "tenure",
               "toilet_type"]
BINARY = ["no_working_age", "any_widowed_adult", "head_female", "head_chronic",
          "head_ambiguous", "any_public_sector", "any_agri_fish_livestock",
          "any_casual_or_construction", "grid_electricity", "no_internet",
          "min_bus_code997", "min_bus_code998", "any_computer", "washing_machine",
          "refrigerator", "any_three_wheeler", "any_four_wheeler", "any_titled_plot",
          "any_govt_land_grant", "owns_livestock", "has_debt", "any_formal_bank_loan",
          "any_microfinance", "any_moneylender_pawn", "any_shop_or_food_credit",
          "has_pension_programme"]
NUMERIC = ["hh_size", "n_age0_4", "n_age5_14", "n_age60p", "n_age70p", "dep_ratio",
           "share_female", "n_absent_6m", "head_age", "head_edu_level", "max_adult_edu",
           "n_adult_OLplus", "share_adult_literate", "n_5_17_not_enrolled", "n_chronic",
           "n_long_interrupt", "n_employed", "n_daily_wage", "n_salaried",
           "n_self_emp_employer", "n_retired", "n_second_job", "n_bedrooms",
           "persons_per_bedroom", "floor_area_band", "min_bus", "n_second_houses", "n_tv",
           "n_smartphones", "n_motorcycles", "basic_asset_count", "n_plots",
           "total_land_perch", "tlu", "n_loan_sources", "repay_difficulty",
           "n_severe_shocks", "shock_job_income_loss", "shock_death_illness",
           "shock_flood_landslide"]

FORBIDDEN_PREFIXES = ("r1_", "r2_", "r5_")
FORBIDDEN_NAMES = {"hhweight", "hhcode", "psu", "ethnicity", "religion",
                   "any_loan_for_food", "able_to_save", "interview_month",
                   "diag_interview_month", *TARGETS}


def feature_columns() -> list[str]:
    """All model feature columns (numeric + binary + categorical)."""
    return NUMERIC + BINARY + CATEGORICAL


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def write_report(df: pd.DataFrame, info: dict) -> None:
    """Write build_report.md with shape, targets, missingness and audit lists."""
    feats = feature_columns()
    w = df.hhweight
    lines = ["# Household feature build report", ""]
    lines += ["Generated by `src/build_dataset.py` from the raw BRIGHT 2024-25 files.", ""]

    lines += ["## Shape and column roles", "",
              f"- Final shape: {df.shape[0]} rows x {df.shape[1]} columns (one row per hhcode)",
              f"- Features: {len(feats)} (numeric {len(NUMERIC)}, binary {len(BINARY)}, "
              f"categorical {len(CATEGORICAL)})",
              f"- Meta: {', '.join(META)}; targets: {', '.join(TARGETS)}; "
              f"diagnostics: {', '.join(DIAGNOSTICS)}", ""]

    lines += ["## Targets", "",
              "| Target | Positives | Share | Weighted positives (sum hhweight) | Weighted share |",
              "|---|---|---|---|---|"]
    for t in TARGETS:
        lines.append(f"| {t} | {int(df[t].sum())} | {df[t].mean():.3f} | "
                     f"{(w * df[t]).sum():,.0f} of {w.sum():,.0f} | "
                     f"{(w * df[t]).sum() / w.sum():.3f} |")
    lines.append("")

    lines += ["## Household head rule (F4)", "",
              "Head chosen over ALL roster rows (residents and absentees), so an absent "
              "head stays the head; all other roster aggregates use residents only (F6).", "",
              "| Rule branch | Households |", "|---|---|"]
    for k, v in df.diag_head_rule.value_counts().items():
        lines.append(f"| {k} | {v} |")
    lines += ["", f"- head_ambiguous = 1 for {int(df.head_ambiguous.sum())} households", ""]

    pi = info["pension"]
    lines += ["## Pension free texts (F2, r1_02 'Other')", "",
              f"- Households flagged by pension codes: {pi['n_code_hh']}; added by free text only: "
              f"{pi['n_text_only_hh']}; total has_pension_programme = "
              f"{int(df.has_pension_programme.sum())}",
              "- Matched (counted as pension):"]
    lines += [f"  - {t}" + (" (borderline, counted)" if t.upper() in BORDERLINE_TEXTS else "")
              for t in pi["matched"]]
    lines += ["- Rejected (count):"]
    lines += [f"  - {t}: {n}" for t, n in pi["rejected"].items()]
    lines.append("")

    miss = (df[feats].isna().mean() * 100).round(2)
    miss = miss[miss > 0].sort_values(ascending=False)
    lines += ["## Missing values (features with any NaN)", "", "| Feature | % missing |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in miss.items()]
    lines.append("")

    corr = info["corr"]
    lines += ["## Leakage smoke test: top 10 |Spearman| with y_aswesuma", "",
              "| Feature | Spearman rho |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in corr.head(10).items()]
    lines.append("")

    li = info["land"]
    lines += ["## Assumptions and implementation notes", "",
              "- psu = middle block of hhcode (305 groups), written as text. pandas reads it back as "
              "an integer: use pd.read_csv(..., dtype={'psu': str}). district comes from a_02_district.",
              f"- Resident = b0_01a == 1 (F6). {info['zero_resident']} households have no resident "
              "member: hh_size 0, age counts 0, share_female and share_adult_literate NaN, "
              "no_working_age 1.",
              f"- dep_ratio: when nobody aged 15 to 59 is resident it is set to the observed max "
              f"({info['dep_cap']:.2f}) and no_working_age = 1.",
              "- Ordinal features are stored as integers and listed as numeric so trees keep the order: "
              "head_edu_level and max_adult_edu (0 none, 1 primary, 2 O-Level, 3 A-Level, "
              "4 vocational/NVQ codes 4 to 6, 5 degree and above codes 7 to 9; b2_06 == 0 gives 0; "
              "b2_08 == 10 'currently in school' is NaN unless b2_06 == 0), floor_area_band (c1_03 1 to 8), "
              "repay_difficulty (0 no debt, 1 easily repayable to 4 very difficult; worst over sources), "
              "shock_* (0 none, 1 moderate, 2 severe).",
              "- max_adult_edu uses the same F5 ladder (a monotone collapse of the raw b2_08 max).",
              "- head_emp_status and head_sector are NaN when the head has no h1 answer. "
              "head_sector = not_working when h1_01 is 8, 9 or 10, and a separate structural "
              "category unpaid_family_member when h1_01 is 7 (h1_02 is skipped for code 7 in the "
              "questionnaire; the proposal did not cover this case).",
              f"- Land (F10): {li['kuruni_plots']} kuruni plots and {li['unconvertible_plots']} "
              f"unconvertible plots in total; {li['land_nan']} households NaN. Winsorised at the 99.5th "
              f"percentile computed over all non-NaN households including zeros: cap "
              f"{li['land_cap']:.1f} perches, {li['land_capped']} households capped. No plots gives 0.",
              "- tlu: cattle and buffalo 0.7, goats/sheep 0.1, chickens and other poultry 0.01; 0 for "
              "non-owners. No 998 livestock counts were found in the data (rule kept in code); "
              "the very large poultry counts (2,000 and 10,000) are kept as reported.",
              "- repay_difficulty is NaN for indebted households whose answers are all 998.",
              "- Codes the proposal did not map: tenure 999 to 'other' (2 households), roof 999 to "
              "'other' (none present); wall NaN (1 household) left NaN.",
              "- min_bus: 997 and 998 set to NaN with flags min_bus_code997 / min_bus_code998; raw NaN "
              "stays NaN with both flags 0.",
              "- Categorical NaN is left as NaN in the CSV: the modelling step must map it to a "
              "string (for example 'missing') before CatBoost.",
              "- Binary features with NaN (head_chronic) are written as empty cells; all others are 0/1.",
              "",
              "## Proposal rows not implemented exactly", "",
              "- interview_month (1.1): diagnostics only as diag_interview_month (F8).",
              "- head_absent (section 2 candidate): not built; it is not a row of sections 1.1 to 1.12.",
              "- any_loan_for_food, able_to_save: not built (F9 veto).",
              "- 'Kalathrayage pension eka lebeema' is a free text in h1_12_other (primary employment, one "
              "person), not in r1_02_other. F2 scopes the flag to r1, so it is NOT counted; the user may "
              "decide to add it.",
              "- Reserve rows other than n_absent_6m and any_microfinance (F9) are not built.",
              ""]
    (OUT / "build_report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build() -> pd.DataFrame:
    """Assemble all feature blocks, write CSV, feature list and report."""
    base = build_base()
    idx = base.index
    targets, r1 = build_targets(idx)
    persons = build_persons()
    heads = select_head(persons)
    demo = build_demographics(persons, idx)
    land, land_info = build_land(idx)
    pension, pension_info = build_pension(r1, idx)

    blocks = [
        base, targets, heads[["diag_head_rule"]],
        demo, build_head_features(persons, heads), build_education(persons, idx),
        build_health(persons, idx), build_employment(persons, idx),
        build_housing(idx, demo.hh_size), build_assets(idx), land,
        build_livestock(idx), build_debt(idx), build_shocks(idx), pension,
    ]
    df = pd.concat(blocks, axis=1, join="outer").reindex(idx)
    df.index.name = "hhcode"
    df = df.reset_index()

    order = META + TARGETS + DIAGNOSTICS + NUMERIC + BINARY + CATEGORICAL
    assert sorted(order) == sorted(df.columns), set(order) ^ set(df.columns)
    assert len(order) == len(set(order))
    df = df[order]
    for c in BINARY:
        df[c] = df[c].astype("Int64")
        assert set(df[c].dropna().unique()) <= {0, 1}, c

    # Leakage smoke test: Spearman of numeric and binary features with target.
    num = df[NUMERIC + BINARY].astype(float)
    corr = num.corrwith(df.y_aswesuma.astype(float), method="spearman")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "household_features.csv", index=False)
    roles = {"numeric": NUMERIC, "binary": BINARY, "categorical": CATEGORICAL,
             "meta": META, "targets": TARGETS, "diagnostics": DIAGNOSTICS}
    (OUT / "feature_list.json").write_text(json.dumps(roles, indent=2), encoding="utf-8")

    info = {"pension": pension_info, "land": land_info, "corr": corr,
            "dep_cap": demo.attrs.get("dep_ratio_cap", float(demo.dep_ratio.max())),
            "zero_resident": int((demo.hh_size == 0).sum())}
    write_report(df, info)

    print(f"shape {df.shape}; y_aswesuma {df.y_aswesuma.sum()}; "
          f"sensitivity {df.y_aswesuma_or_samurdhi2024.sum()}")
    print("Pension free texts MATCHED:", pension_info["matched"])
    print("Pension free texts REJECTED:", pension_info["rejected"])
    print("Head rules:", df.diag_head_rule.value_counts().to_dict())
    print("Top |Spearman|:\n", corr.head(10).round(3).to_string())
    return df


if __name__ == "__main__":
    build()
