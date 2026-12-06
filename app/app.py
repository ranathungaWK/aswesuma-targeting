"""Aswesuma receipt checker: Streamlit app for the CM3720 project.

Takes simple household details, works out the model features and shows the
likelihood of receiving Aswesuma, whether the household falls in the top 29.1%
of scores, and the main reasons behind the score.

Data: BRIGHT Integrated Household Survey of Sri Lanka 2024-25 (IFPRI),
doi:10.7910/DVN/FH0DSN, CC BY 4.0. This is a classroom prototype, not an
eligibility tool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modeling import MISSING  # noqa: E402,F401  (also makes the pickle importable)

st.set_page_config(page_title="Aswesuma receipt checker", page_icon="🏠", layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------
# Labels and presets
# ----------------------------------------------------------------------------
EDU = ["No schooling", "Primary", "O-Level", "A-Level", "Vocational / NVQ", "Degree or above"]
FLOOR_BANDS = {1: "Under 100 sq ft", 2: "100 to 250", 3: "250 to 500", 4: "500 to 750", 5: "750 to 1,000",
               6: "1,000 to 1,500", 7: "1,500 to 3,000", 8: "3,000 or more"}
SHOCK = {"None": 0, "Moderate": 1, "Severe": 2}
REPAY = {"Easy to repay": 1, "Some difficulty": 2, "Difficult": 3, "Very difficult": 4}
NICE = {
    "flush_sewer_or_septic": "Flush to sewer or septic tank", "flush_to_pit": "Flush to pit", "pit_with_slab": "Pit latrine with slab",
    "unimproved": "Unimproved latrine", "none": "No toilet",
    "brick_or_block": "Brick or block", "cabook_or_clay": "Cabook or clay", "makeshift": "Makeshift", "stone": "Stone",
    "asbestos": "Asbestos sheets", "concrete": "Concrete", "metal_or_takaran": "Metal or takaran sheets",
    "thatch_or_polythene": "Thatch or polythene", "tile": "Tile",
    "owned": "Owned", "encroached_or_temporary": "Encroached or temporary", "freely_received": "Freely received",
    "rent_free_employer_or_other": "Rent free (employer or other)", "rented": "Rented", "other": "Other",
    "line_room": "Line room", "multi_floor": "Multi-floor house", "single_floor": "Single-floor house",
    "slum_shanty_or_temporary": "Slum, shanty or temporary",
    "married_or_union": "Married or in a union", "never_married": "Never married", "widowed": "Widowed",
    "divorced_or_separated": "Divorced or separated",
    "cannot_read_or_write": "Cannot read or write", "read_and_write": "Can read and write", "read_only": "Can read only",
    "daily_wage": "Daily wage worker", "employer_or_self_employed": "Employer or self-employed", "retired": "Retired",
    "salaried": "Salaried employee", "unemployed": "Not working", "unpaid_or_contributing": "Unpaid or contributing family worker",
    "agri_fish_livestock": "Agriculture, fishing or livestock", "construction_or_casual": "Construction or casual work",
    "not_working": "Not working", "public_admin_health_education": "Public administration, health or education",
    "unpaid_family_member": "Unpaid family member",
}

DEFAULTS = dict(
    district="Kurunegala", sector="rural", hh_size=4, n_age0_4=0, n_age5_14=1, n_age60p=0, n_age70p=0, n_women=2, n_absent=0, widowed=False,
    head_age=50, head_sex="Male", head_marital="married_or_union", head_literate="read_and_write", head_edu="O-Level",
    head_emp="daily_wage", head_sector="agri_fish_livestock", head_chronic=False,
    max_adult_edu="O-Level", n_ol=1, n_lit_adults=3, n_not_enrolled=0, n_chronic=0, n_long_interrupt=0,
    n_employed=1, n_daily=1, n_salaried=0, n_selfemp=0, n_retired=0, n_second_job=0,
    any_public=False, any_agri=True, any_casual=False,
    dwelling="single_floor", bedrooms=2, floor_band=5, wall="brick_or_block", roof="asbestos", tenure="owned", toilet="flush_to_pit",
    grid=True, internet=True, bus_mode="Minutes", bus_min=10,
    n_tv=1, computer=False, smartphones=1, washing=False, fridge=True, motorcycles=0, three_wheeler=False, four_wheeler=False,
    iron=True, rice_cooker=True, bicycle=False, fan=True, second_houses=0,
    n_plots=1, land_perch=15, titled=True, govt_grant=False, owns_livestock=False, cattle=0, goats=0, poultry=0,
    has_debt=False, l_bank=False, l_micro=False, l_money=False, l_shop=False, l_other=0, repay="Easy to repay",
    n_severe=0, shock_job="None", shock_illness="None", shock_flood="None", has_pension=False,
)

PRESETS = {
    "Typical household": {},
    "Estate worker family": dict(
        district="Nuwara Eliya", sector="estate", hh_size=5, n_age0_4=1, n_age5_14=2, n_women=3, head_age=42, head_edu="Primary", max_adult_edu="Primary",
        n_ol=0, n_lit_adults=2, n_employed=2, n_daily=2, dwelling="line_room", bedrooms=1, floor_band=2, tenure="rent_free_employer_or_other",
        toilet="pit_with_slab", internet=False, fridge=False, iron=False, rice_cooker=False, fan=False, n_plots=0, land_perch=0, titled=False,
        n_severe=2, shock_job="Moderate",
    ),
    "Urban salaried family": dict(
        district="Colombo", sector="urban", hh_size=4, n_age5_14=2, n_women=2, head_age=41, head_edu="Degree or above", max_adult_edu="Degree or above",
        n_ol=2, n_lit_adults=2, head_emp="salaried", head_sector="public_admin_health_education", n_employed=2, n_daily=0, n_salaried=2,
        any_public=True, any_agri=False, dwelling="multi_floor", bedrooms=3, floor_band=6, roof="tile", toilet="flush_sewer_or_septic",
        n_tv=2, computer=True, smartphones=3, washing=True, motorcycles=1, four_wheeler=True, bicycle=True, n_plots=0, land_perch=0, titled=False,
    ),
    "Elderly widow living alone": dict(
        district="Matara", sector="rural", hh_size=1, n_age5_14=0, n_age60p=1, n_women=1, head_age=72, head_sex="Female", head_marital="widowed",
        head_edu="Primary", max_adult_edu="Primary", n_ol=0, n_lit_adults=1, head_emp="unemployed", head_sector="not_working", head_chronic=True,
        n_chronic=1, widowed=True, n_employed=0, n_daily=0, any_agri=False, bedrooms=1, floor_band=3, toilet="pit_with_slab", internet=False,
        fridge=False, iron=False, rice_cooker=False, smartphones=0, n_tv=1, land_perch=10,
    ),
}

# Plain-language names for the 77 model features (used in the reasons chart).
FN = {
    "hh_size": "Household size", "n_age0_4": "Children under 5", "n_age5_14": "Children 5 to 14", "n_age60p": "Members aged 60+",
    "n_age70p": "Members aged 70+", "dep_ratio": "Dependants per working-age member", "share_female": "Share of women",
    "n_absent_6m": "Members away 6+ months", "head_age": "Head's age", "head_edu_level": "Head's education",
    "max_adult_edu": "Highest adult education", "n_adult_OLplus": "Adults with O-Level or more",
    "share_adult_literate": "Share of adults who can read and write", "n_5_17_not_enrolled": "Children 5 to 17 not in school",
    "n_chronic": "Members with chronic illness", "n_long_interrupt": "Members with long activity interruption",
    "n_employed": "Members in work", "n_daily_wage": "Daily wage workers", "n_salaried": "Salaried workers",
    "n_self_emp_employer": "Self-employed or employers", "n_retired": "Retired members", "n_second_job": "Members with a second job",
    "n_bedrooms": "Bedrooms", "persons_per_bedroom": "People per bedroom", "floor_area_band": "Floor area band",
    "min_bus": "Minutes to bus", "n_second_houses": "Second houses", "n_tv": "Televisions", "n_smartphones": "Smartphones",
    "n_motorcycles": "Motorcycles", "basic_asset_count": "Basic appliances count", "n_plots": "Land plots",
    "total_land_perch": "Land owned (perches)", "tlu": "Livestock units", "n_loan_sources": "Loan sources",
    "repay_difficulty": "Difficulty repaying loans", "n_severe_shocks": "Severe shocks", "shock_job_income_loss": "Job or income loss shock",
    "shock_death_illness": "Death or illness shock", "shock_flood_landslide": "Flood or landslide shock",
    "no_working_age": "No working-age member", "any_widowed_adult": "Widowed adult in household", "head_female": "Female head",
    "head_chronic": "Head has chronic illness", "head_ambiguous": "Head unclear", "any_public_sector": "Someone in public sector",
    "any_agri_fish_livestock": "Someone in agriculture or fishing", "any_casual_or_construction": "Someone in casual or construction work",
    "grid_electricity": "Grid electricity", "no_internet": "No internet", "min_bus_code997": "Bus not available nearby",
    "min_bus_code998": "Bus time unknown", "any_computer": "Has a computer", "washing_machine": "Washing machine",
    "refrigerator": "Refrigerator", "any_three_wheeler": "Three-wheeler", "any_four_wheeler": "Car, van or lorry",
    "any_titled_plot": "Titled land", "any_govt_land_grant": "Government land grant", "owns_livestock": "Owns livestock",
    "has_debt": "Has debt", "any_formal_bank_loan": "Formal bank loan", "any_microfinance": "Microfinance loan",
    "any_moneylender_pawn": "Moneylender or pawn loan", "any_shop_or_food_credit": "Shop or food credit",
    "has_pension_programme": "Receives a pension programme", "district": "District", "sector": "Sector",
    "head_marital": "Head's marital status", "head_literate": "Head's literacy", "head_emp_status": "Head's employment",
    "head_sector": "Head's sector of work", "dwelling_type": "Dwelling type", "wall_material": "Wall material",
    "roof_material": "Roof material", "tenure": "Land and house tenure", "toilet_type": "Toilet type",
}


@st.cache_resource(show_spinner="Loading model")
def load_artifacts():
    art = joblib.load(ROOT / "models" / "aswesuma_model.joblib")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return art, metrics


def pretty(v) -> str:
    return NICE.get(v, str(v).replace("_", " ").capitalize()) if isinstance(v, str) else str(v)


# ----------------------------------------------------------------------------
# Inputs to model features
# ----------------------------------------------------------------------------
def build_row(u: dict, schema: dict):
    """Turn the friendly answers into the model's feature row. Returns (row, error)."""
    n_child = u["n_age0_4"] + u["n_age5_14"]
    wa = u["hh_size"] - n_child - u["n_age60p"]
    if wa < 0:
        return None, "Children under 15 plus members aged 60+ is more than the household size."
    if u["n_age70p"] > u["n_age60p"]:
        return None, "Members aged 70+ cannot exceed members aged 60+."
    if u["n_women"] > u["hh_size"]:
        return None, "Women in the household cannot exceed the household size."
    adults = u["hh_size"] - n_child
    f = {}
    f.update(hh_size=u["hh_size"], n_age0_4=u["n_age0_4"], n_age5_14=u["n_age5_14"], n_age60p=u["n_age60p"], n_age70p=u["n_age70p"],
             dep_ratio=min((n_child + u["n_age60p"]) / wa, 5.0) if wa > 0 else 5.0, no_working_age=int(wa == 0),
             share_female=u["n_women"] / u["hh_size"], n_absent_6m=u["n_absent"], any_widowed_adult=int(u["widowed"]))
    f.update(head_age=u["head_age"], head_female=int(u["head_sex"] == "Female"), head_marital=u["head_marital"], head_literate=u["head_literate"],
             head_edu_level=EDU.index(u["head_edu"]), head_emp_status=u["head_emp"], head_sector=u["head_sector"],
             head_chronic=int(u["head_chronic"]), head_ambiguous=0)
    f.update(max_adult_edu=EDU.index(u["max_adult_edu"]), n_adult_OLplus=u["n_ol"],
             share_adult_literate=min(u["n_lit_adults"], adults) / adults if adults > 0 else np.nan, n_5_17_not_enrolled=u["n_not_enrolled"])
    f.update(n_chronic=u["n_chronic"], n_long_interrupt=u["n_long_interrupt"])
    f.update(n_employed=u["n_employed"], n_daily_wage=u["n_daily"], n_salaried=u["n_salaried"], n_self_emp_employer=u["n_selfemp"],
             n_retired=u["n_retired"], n_second_job=u["n_second_job"], any_public_sector=int(u["any_public"]),
             any_agri_fish_livestock=int(u["any_agri"]), any_casual_or_construction=int(u["any_casual"]))
    f.update(dwelling_type=u["dwelling"], n_bedrooms=u["bedrooms"], persons_per_bedroom=u["hh_size"] / max(u["bedrooms"], 1),
             floor_area_band=u["floor_band"], wall_material=u["wall"], roof_material=u["roof"], tenure=u["tenure"], toilet_type=u["toilet"],
             grid_electricity=int(u["grid"]), no_internet=int(not u["internet"]),
             min_bus=float(u["bus_min"]) if u["bus_mode"] == "Minutes" else np.nan,
             min_bus_code997=int(u["bus_mode"] == "Not available nearby"), min_bus_code998=int(u["bus_mode"] == "Do not know"))
    f.update(n_second_houses=u["second_houses"], n_tv=u["n_tv"], any_computer=int(u["computer"]), n_smartphones=u["smartphones"],
             washing_machine=int(u["washing"]), refrigerator=int(u["fridge"]), n_motorcycles=u["motorcycles"],
             any_three_wheeler=int(u["three_wheeler"]), any_four_wheeler=int(u["four_wheeler"]),
             basic_asset_count=int(u["iron"]) + int(u["rice_cooker"]) + int(u["bicycle"]) + int(u["fan"]))
    tlu = (0.7 * u["cattle"] + 0.1 * u["goats"] + 0.01 * u["poultry"]) if u["owns_livestock"] else 0.0
    f.update(n_plots=u["n_plots"], total_land_perch=min(float(u["land_perch"]), 1040.0) if u["n_plots"] > 0 else 0.0,
             any_titled_plot=int(u["titled"] and u["n_plots"] > 0), any_govt_land_grant=int(u["govt_grant"] and u["n_plots"] > 0),
             owns_livestock=int(u["owns_livestock"]), tlu=tlu)
    debt = u["has_debt"]
    lenders = [u["l_bank"], u["l_micro"], u["l_money"], u["l_shop"]]
    f.update(has_debt=int(debt), n_loan_sources=(sum(lenders) + u["l_other"]) if debt else 0,
             any_formal_bank_loan=int(debt and u["l_bank"]), any_microfinance=int(debt and u["l_micro"]),
             any_moneylender_pawn=int(debt and u["l_money"]), any_shop_or_food_credit=int(debt and u["l_shop"]),
             repay_difficulty=REPAY[u["repay"]] if debt else 0)
    f.update(n_severe_shocks=u["n_severe"], shock_job_income_loss=SHOCK[u["shock_job"]],
             shock_death_illness=SHOCK[u["shock_illness"]], shock_flood_landslide=SHOCK[u["shock_flood"]])
    f.update(has_pension_programme=int(u["has_pension"]), district=u["district"], sector=u["sector"])

    row = pd.DataFrame([f])[schema["features"]]
    for c in schema["numeric"]:
        row[c] = row[c].astype(float)
    for c in schema["binary"]:
        row[c] = row[c].astype(int)
    for c in schema["categorical"]:
        row[c] = row[c].astype(object)
    return row, None


def explain(model, row: pd.DataFrame, binary: list, top: int = 8) -> pd.DataFrame:
    contrib = model.contributions(row)[0]
    names = list(row.columns)
    rows = []
    for n, v in zip(names, contrib[:-1]):
        raw = row[n].iloc[0]
        if isinstance(raw, str):
            shown = pretty(raw)
        elif n in ("head_edu_level", "max_adult_edu") and not pd.isna(raw):
            shown = EDU[int(raw)]
        elif n == "floor_area_band":
            shown = FLOOR_BANDS[int(raw)]
        elif n in binary:
            shown = "yes" if raw == 1 else "no"
        elif pd.isna(raw):
            shown = "n/a"
        else:
            shown = f"{raw:.2f}".rstrip("0").rstrip(".")
        rows.append((f"{FN.get(n, n)}: {shown}", float(v)))
    df = pd.DataFrame(rows, columns=["label", "effect"])
    return df.reindex(df.effect.abs().sort_values(ascending=False).index).head(top)


def reasons_chart(df: pd.DataFrame):
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.6, 0.4 * len(d) + 0.9))
    ax.barh(d.label, d.effect, color=np.where(d.effect > 0, "#d1603d", "#3b78b0"))
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_xlabel("Effect on score (log-odds)", fontsize=9)
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
art, metrics = load_artifacts()
schema, predictor, cal, cutoff = art["schema"], art["predictor"], art["calibrator"], art["cutoff"]
coverage = schema["coverage"]

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    name = st.session_state["preset"]
    for k, v in {**DEFAULTS, **PRESETS[name]}.items():
        st.session_state[k] = v


def num(label, key, lo=0, hi=20, help=None):
    return st.number_input(label, min_value=lo, max_value=hi, step=1, key=key, help=help)


st.title("Aswesuma receipt checker")
st.caption("Enter a few household details. The model estimates how likely the household is to receive the Aswesuma transfer, "
           "based on the BRIGHT Integrated Household Survey of Sri Lanka 2024-25.")

tab_check, tab_about = st.tabs(["Check a household", "About the model"])

with tab_check:
    st.selectbox("Start from an example (made-up profiles, not real households)", list(PRESETS), key="preset", on_change=apply_preset)
    sections = st.tabs(["Household", "Head of household", "Education and health", "Work", "Housing", "Assets", "Land and livestock", "Money and shocks"])

    with sections[0]:
        c1, c2, c3 = st.columns(3)
        c1.selectbox("District", [d for d in schema["categorical"]["district"] if d != "Missing"], key="district")
        c2.selectbox("Area", [s for s in schema["categorical"]["sector"] if s != "Missing"], key="sector", format_func=str.capitalize)
        with c3:
            num("People living in the household", "hh_size", 1, 15)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            num("Children under 5", "n_age0_4", 0, 8)
        with c2:
            num("Children 5 to 14", "n_age5_14", 0, 10)
        with c3:
            num("Members aged 60+", "n_age60p", 0, 8)
        with c4:
            num("of whom aged 70+", "n_age70p", 0, 6)
        c1, c2, c3 = st.columns(3)
        with c1:
            num("Women and girls", "n_women", 0, 15)
        with c2:
            num("Members away for 6+ months", "n_absent", 0, 6, "Counted separately, not part of the household size.")
        c3.checkbox("A widowed adult lives here", key="widowed")

    with sections[1]:
        c1, c2, c3 = st.columns(3)
        with c1:
            num("Age", "head_age", 15, 100)
        c2.selectbox("Sex", ["Male", "Female"], key="head_sex")
        c3.selectbox("Marital status", [m for m in schema["categorical"]["head_marital"] if m != "Missing"], key="head_marital", format_func=pretty)
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Literacy", [m for m in schema["categorical"]["head_literate"] if m != "Missing"], key="head_literate", format_func=pretty)
        c2.selectbox("Highest education", EDU, key="head_edu")
        c3.checkbox("Has a chronic illness", key="head_chronic")
        c1, c2 = st.columns(2)
        c1.selectbox("Employment", [m for m in schema["categorical"]["head_emp_status"] if m != "Missing"], key="head_emp", format_func=pretty)
        c2.selectbox("Sector of work", [m for m in schema["categorical"]["head_sector"] if m != "Missing"], key="head_sector", format_func=pretty)

    with sections[2]:
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Highest education of any adult", EDU, key="max_adult_edu")
        with c2:
            num("Adults with O-Level or more", "n_ol", 0, 8)
        with c3:
            num("Adults (15+) who can read and write", "n_lit_adults", 0, 12)
        c1, c2, c3 = st.columns(3)
        with c1:
            num("Children 5 to 17 not in school", "n_not_enrolled", 0, 6)
        with c2:
            num("Members with a chronic illness", "n_chronic", 0, 10)
        with c3:
            num("Members unable to do usual activities for a long time", "n_long_interrupt", 0, 6)

    with sections[3]:
        c1, c2, c3 = st.columns(3)
        with c1:
            num("Members currently working", "n_employed", 0, 8)
        with c2:
            num("...as daily wage workers", "n_daily", 0, 8)
        with c3:
            num("...as salaried employees", "n_salaried", 0, 8)
        c1, c2, c3 = st.columns(3)
        with c1:
            num("Self-employed or employers", "n_selfemp", 0, 8)
        with c2:
            num("Retired members", "n_retired", 0, 6)
        with c3:
            num("Members with a second job", "n_second_job", 0, 6)
        c1, c2, c3 = st.columns(3)
        c1.checkbox("Someone works in the public sector", key="any_public")
        c2.checkbox("Someone works in agriculture, fishing or livestock", key="any_agri")
        c3.checkbox("Someone does casual or construction work", key="any_casual")

    with sections[4]:
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Dwelling type", [m for m in schema["categorical"]["dwelling_type"] if m != "Missing"], key="dwelling", format_func=pretty)
        with c2:
            num("Bedrooms", "bedrooms", 1, 10)
        c3.selectbox("Floor area (sq ft)", list(FLOOR_BANDS), key="floor_band", format_func=FLOOR_BANDS.get)
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Walls", [m for m in schema["categorical"]["wall_material"] if m != "Missing"], key="wall", format_func=pretty)
        c2.selectbox("Roof", [m for m in schema["categorical"]["roof_material"] if m != "Missing"], key="roof", format_func=pretty)
        c3.selectbox("Toilet", [m for m in schema["categorical"]["toilet_type"] if m != "Missing"], key="toilet", format_func=pretty)
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Tenure", [m for m in schema["categorical"]["tenure"] if m != "Missing"], key="tenure", format_func=pretty)
        c2.checkbox("Grid electricity", key="grid")
        c3.checkbox("Internet at home", key="internet")
        c1, c2 = st.columns(2)
        c1.selectbox("Travel to the nearest bus stop", ["Minutes", "Not available nearby", "Do not know"], key="bus_mode")
        if st.session_state["bus_mode"] == "Minutes":
            with c2:
                num("Minutes to bus", "bus_min", 0, 120)

    with sections[5]:
        c1, c2, c3 = st.columns(3)
        with c1:
            num("Televisions", "n_tv", 0, 5)
        with c2:
            num("Smartphones", "smartphones", 0, 10)
        with c3:
            num("Motorcycles or scooters", "motorcycles", 0, 5)
        c1, c2, c3, c4 = st.columns(4)
        c1.checkbox("Refrigerator", key="fridge")
        c2.checkbox("Washing machine", key="washing")
        c3.checkbox("Computer", key="computer")
        c4.checkbox("Three-wheeler", key="three_wheeler")
        c1, c2, c3, c4 = st.columns(4)
        c1.checkbox("Car, van, lorry or bus", key="four_wheeler")
        c2.checkbox("Electric iron", key="iron")
        c3.checkbox("Rice cooker", key="rice_cooker")
        c4.checkbox("Electric fan", key="fan")
        c1, c2, c3 = st.columns(3)
        c1.checkbox("Bicycle", key="bicycle")
        with c2:
            num("Second houses owned", "second_houses", 0, 3)

    with sections[6]:
        c1, c2, c3 = st.columns(3)
        with c1:
            num("Plots of land", "n_plots", 0, 6)
        if st.session_state["n_plots"] > 0:
            with c2:
                num("Total area (perches)", "land_perch", 0, 2000, "1 acre = 160 perches.")
            c3.checkbox("At least one plot has a title deed", key="titled")
            st.checkbox("Land received through a government grant", key="govt_grant")
        st.checkbox("The household keeps livestock", key="owns_livestock")
        if st.session_state["owns_livestock"]:
            c1, c2, c3 = st.columns(3)
            with c1:
                num("Cattle or buffalo", "cattle", 0, 50)
            with c2:
                num("Goats or sheep", "goats", 0, 100)
            with c3:
                num("Chickens or other poultry", "poultry", 0, 500)

    with sections[7]:
        st.checkbox("The household has debt", key="has_debt")
        if st.session_state["has_debt"]:
            c1, c2, c3, c4 = st.columns(4)
            c1.checkbox("Bank", key="l_bank")
            c2.checkbox("Microfinance", key="l_micro")
            c3.checkbox("Moneylender or pawn", key="l_money")
            c4.checkbox("Shop or food credit", key="l_shop")
            c1, c2 = st.columns(2)
            with c1:
                num("Other loan sources", "l_other", 0, 6)
            c2.selectbox("How hard is repayment?", list(REPAY), key="repay")
        st.markdown("**Shocks in the last 12 months**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            num("Severe shocks (all kinds)", "n_severe", 0, 11)
        c2.selectbox("Job or income loss", list(SHOCK), key="shock_job")
        c3.selectbox("Death or illness in family", list(SHOCK), key="shock_illness")
        c4.selectbox("Flood or landslide", list(SHOCK), key="shock_flood")
        st.markdown("**Pension**")
        st.checkbox("The household receives a pension programme (public, private, farmer, fishermen, widow or war-related)", key="has_pension")

# ----------------------------------------------------------------------------
# Result (sidebar, always visible)
# ----------------------------------------------------------------------------
user = {k: st.session_state[k] for k in DEFAULTS}
row, err = build_row(user, schema)

with st.sidebar:
    st.header("Result")
    if err:
        st.error(err)
    else:
        raw = float(predictor.score(row)[0])
        prob = float(cal.transform(np.array([raw]))[0])
        flagged = raw > cutoff
        st.metric("Likelihood of receiving Aswesuma", "under 1%" if prob < 0.005 else f"{prob:.0%}")
        st.progress(min(max(prob, 0.0), 1.0))
        if flagged:
            st.success(f"Above the cutoff. This household is in the group the model would flag (top {coverage:.1%} of scores).")
        else:
            st.info(f"Below the cutoff. This household is outside the top {coverage:.1%} of scores.")
        st.caption(f"The cutoff is a score of {cutoff:.2f}; this household scores {raw:.2f}. Likelihood is calibrated on the training data.")
        if user["has_pension"]:
            st.warning("A pension programme is recorded. Pensioner households rarely receive Aswesuma (about 9% in the survey), "
                       "so the score is lower. A human reviewer should confirm the rules.")
        st.subheader("Main reasons")
        reasons = explain(list(predictor.members.values())[0], row, schema["binary"])
        st.pyplot(reasons_chart(reasons), clear_figure=True)
        st.caption("Orange bars push the score up, blue bars push it down. Effects are SHAP values on the model's log-odds.")
    st.divider()
    st.caption("A classroom prototype. It shows who receives Aswesuma in the survey, not who deserves it. "
               "It must not be used for real eligibility decisions.")

# ----------------------------------------------------------------------------
# About tab
# ----------------------------------------------------------------------------
with tab_about:
    ho = pd.DataFrame(metrics["holdout"]).T[["roc_auc", "pr_auc", "precision", "recall", "f1"]]
    ho.columns = ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"]
    t = metrics["targeting_at_29_1pct"]["CatBoost"]
    st.subheader("What this is")
    st.markdown(
        f"- The model is **{metrics['final_model']}**, trained on 5,404 households and tested on 1,443 held-out households from villages it never saw.\n"
        f"- Flagging the top {coverage:.1%} of households reaches **{t['recipients reached (recall)']:.1f}%** of actual recipients (random picking reaches {coverage:.1%}).\n"
        f"- About **{t['exclusion error']:.0f}%** of recipients are missed and **{t['inclusion error']:.0f}%** of flagged households are not recipients.\n"
        "- A plain logistic regression does about as well on the hold-out, so the gains from a complex model are small.\n"
        "- Survey answers are self-reported, and the survey has no application or rejection data, so receipt is not the same as eligibility."
    )
    st.subheader("Hold-out results")
    st.dataframe(ho.style.format("{:.3f}"), width="stretch")
    st.subheader("Plots")
    figs = [("12_coverage_curve.png", "Share of recipients reached as more households are flagged"),
            ("15a_shap_importance.png", "Features with the largest effect on the model"),
            ("14b_fairness_district.png", "Who is missed, by district"),
            ("13_calibration.png", "Are the likelihoods well calibrated?")]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(figs):
        p = ROOT / "reports" / "figures" / f
        if p.exists():
            cols[i % 2].image(str(p), caption=cap, width="stretch")
    st.subheader("Data and licence")
    st.markdown(
        "- Source: BRIGHT Integrated Household Survey of Sri Lanka 2024-25, IFPRI, https://doi.org/10.7910/DVN/FH0DSN (CC BY 4.0).\n"
        "- The app stores nothing you enter. Examples are made-up profiles, not real households."
    )
