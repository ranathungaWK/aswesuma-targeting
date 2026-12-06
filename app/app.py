"""Aswesuma receipt checker: Streamlit app for the CM3720 project.

Takes simple household details, works out the model features and shows the
likelihood of receiving Aswesuma, whether the household falls in the top 29.1%
of scores, and the main reasons behind the score.

Data: BRIGHT Integrated Household Survey of Sri Lanka 2024-25 (IFPRI),
doi:10.7910/DVN/FH0DSN, CC BY 4.0. This is a classroom prototype, not an
eligibility tool.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modeling import MISSING  # noqa: E402,F401  (also makes the pickle importable)

st.set_page_config(page_title="Aswesuma receipt checker", page_icon="🏠", layout="wide", initial_sidebar_state="collapsed")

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
    "line_room": "Line room", "multi_floor": "Multi-floor", "single_floor": "Single-floor",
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


def explain(model, row: pd.DataFrame, binary: list, top: int = 7) -> pd.DataFrame:
    """Top feature contributions (SHAP, log-odds) with a readable value for each."""
    contrib = model.contributions(row)[0]
    rows = []
    for n, v in zip(row.columns, contrib[:-1]):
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
        rows.append((FN.get(n, n), shown, float(v)))
    df = pd.DataFrame(rows, columns=["name", "shown", "effect"])
    return df.reindex(df.effect.abs().sort_values(ascending=False).index).head(top)


# ----------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700;800&display=swap');
:root{--ink:#16303D;--sea:#0E6B74;--sea2:#E3F1F2;--amber:#E08A2E;--slate:#6B7F8C;--mist:#EEF3F5;--line:#DCE5EA}
html,body,[class*="css"],.stApp,button,input,select,textarea{font-family:'Figtree',system-ui,sans-serif!important}
.stApp{background:var(--mist);color:var(--ink)}
[data-testid="stHeader"],[data-testid="stToolbar"],footer,#MainMenu,[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none!important}
html{font-size:clamp(13px,1.95vh,22px)}
.block-container{padding:1.2rem clamp(1.5rem,3vw,4rem) .8rem!important;max-width:100%!important}
*{scrollbar-width:none}*::-webkit-scrollbar{display:none}
[data-testid="stVerticalBlock"]{gap:.55rem}
/* header */
.brand{display:flex;flex-direction:column;gap:.1rem}
.brand .t{font-size:1.7rem;font-weight:800;letter-spacing:-.02em;line-height:1.1;color:var(--ink)}
.brand .s{font-size:.9rem;color:var(--slate);font-weight:500}
/* segmented controls: page switch and section switch */
[data-testid="stButtonGroup"],[data-testid="stButtonGroup"]>div{gap:.55rem!important}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]{border-radius:999px!important;border:1px solid var(--line)!important;background:#fff!important;color:var(--slate)!important;font-weight:700!important;padding:.35rem .95rem!important;min-height:2.2rem;margin-right:.45rem!important}
[data-testid="stButtonGroup"] button[data-selected="true"]{background:var(--sea)!important;color:#fff!important;border-color:var(--sea)!important}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p{color:inherit!important}
.st-key-nav [data-testid="stElementContainer"]{display:flex;justify-content:flex-end}
.st-key-nav button{padding:.5rem 1.15rem!important;min-height:2.6rem!important}
/* panels */
.st-key-inputs,.st-key-result,.panel{background:#fff;border-radius:20px;padding:1.15rem 1.3rem;box-shadow:0 1px 2px rgba(22,48,61,.06),0 8px 24px rgba(22,48,61,.05)}
.st-key-inputs,.st-key-result{min-height:calc(100vh - 10.5rem)}
.st-key-inputs [data-testid="stVerticalBlock"]{gap:.9rem}
[data-testid="stWidgetLabel"] p{font-size:.76rem;font-weight:600;color:var(--slate)}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="base-input"]{border-radius:10px!important;background:#F5F8FA!important;border-color:transparent!important}
[data-baseweb="input"] input{font-weight:600;color:var(--ink)}
[data-testid="stNumberInput"] button{background:transparent}
[data-testid="stCheckbox"] label p{font-size:.86rem;font-weight:600;color:var(--ink)}
.derived{display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem;margin-top:.6rem}
.vt{background:#F5F8FA;border-radius:14px;padding:.75rem .9rem;display:flex;flex-direction:column;gap:.55rem;min-height:9.5rem}
.vt .h{display:flex;justify-content:space-between;align-items:baseline}
.vt .h span{font-size:.78rem;font-weight:700;color:var(--slate)}
.vt .h b{font-size:1.35rem;font-weight:800;letter-spacing:-.02em}
.dots{display:flex;flex-wrap:wrap;gap:.28rem}
.d{width:1.05rem;height:1.05rem;border-radius:50%;background:#C9D6DD}
.d.a{background:var(--sea)}.d.b{background:var(--amber)}
.rooms{display:flex;flex-wrap:wrap;gap:.35rem}
.room{border:1.5px solid #C3D0D7;border-radius:7px;padding:.25rem;display:flex;flex-wrap:wrap;gap:.2rem;min-width:2.4rem;min-height:2.4rem;align-content:center;justify-content:center;background:#fff}
.room .d{width:.7rem;height:.7rem;background:var(--sea)}
.chips{display:flex;flex-wrap:wrap;gap:.3rem}
.chip2{font-size:.78rem;font-weight:700;padding:.3rem .65rem;border-radius:8px;background:#E3EAEE;color:#8FA2AD}
.chip2.on{background:var(--sea);color:#fff}
.key{display:flex;gap:.8rem;font-size:.68rem;font-weight:600;color:var(--slate)}
.key i{display:inline-block;width:.55rem;height:.55rem;border-radius:50%;margin-right:.25rem}
.dtitle{font-size:.78rem;font-weight:700;color:var(--slate);margin-top:1rem}
/* result */
.ring-wrap{display:flex;align-items:center;gap:1.2rem}
.ring{width:8.5rem;height:8.5rem;border-radius:50%;display:grid;place-items:center;flex:none}
.ring-in{width:6.8rem;height:6.8rem;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center}
.big{font-size:2.4rem;font-weight:800;letter-spacing:-.03em;line-height:1}
.cap{font-size:.68rem;color:var(--slate);font-weight:600;margin-top:.2rem}
.chip{display:inline-block;padding:.32rem .8rem;border-radius:999px;font-size:.82rem;font-weight:700}
.chip.yes{background:var(--sea);color:#fff}.chip.no{background:#E8EEF1;color:var(--ink)}
.chip.warn{background:#FCEBD6;color:#8A4B0E;border-radius:12px;margin-top:.4rem;font-weight:600;line-height:1.35}
.verdict p{margin:.45rem 0 0;font-size:.84rem;color:var(--slate);line-height:1.4}
.track{position:relative;height:8px;border-radius:4px;background:#E3EBEF;margin:1.1rem 0 .2rem}
.track .fill{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--sea)}
.track .cut{position:absolute;top:-5px;width:2px;height:18px;background:var(--amber)}
.scale{display:flex;justify-content:space-between;font-size:.7rem;color:var(--slate);font-weight:600}
.sect{font-size:.78rem;font-weight:700;color:var(--slate);margin:.85rem 0 .35rem}
.rs{display:grid;grid-template-columns:1fr 42%;gap:.7rem;align-items:center;padding:.3rem 0}
.rs b{font-size:.82rem;font-weight:600;display:block;line-height:1.15}
.rs small{font-size:.72rem;color:var(--slate);font-weight:500}
.rs .bar{position:relative;height:8px;border-radius:4px;background:#EDF2F5}
.rs .bar:after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#C3D0D7}
.rs i{position:absolute;top:0;bottom:0;border-radius:4px}
.legend{display:flex;gap:1rem;font-size:.7rem;color:var(--slate);font-weight:600;margin-top:.5rem}
.legend u{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:.3rem;text-decoration:none}
/* stats page */
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin:.9rem 0 1.3rem}
.tile{background:#fff;border-radius:20px;padding:1rem 1.2rem;box-shadow:0 1px 2px rgba(22,48,61,.06),0 8px 24px rgba(22,48,61,.05)}
.tile .v{font-size:2.5rem;font-weight:800;letter-spacing:-.03em;line-height:1.05}
.tile .l{font-size:.84rem;font-weight:700;margin-top:.3rem}
.tile .n{font-size:.76rem;color:var(--slate);margin-top:.15rem;line-height:1.35}
.panel{min-height:20.6rem}
.panel.wide{margin-top:.9rem;min-height:0}
.dgrid{display:grid;grid-template-columns:repeat(5,1fr);gap:.2rem 1.4rem}
.dcell{display:grid;grid-template-columns:6.2rem 1fr 2.4rem;gap:.5rem;align-items:center;font-size:.78rem;padding:.12rem 0}
.dcell b{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dcell .tr{height:.5rem;border-radius:4px;background:#E8EEF1;position:relative}
.dcell .tr i{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.dcell span{font-size:.72rem;color:var(--slate);text-align:right;font-weight:600}
.sw{display:inline-block;width:.6rem;height:.6rem;border-radius:3px;margin-right:.3rem;text-decoration:none}
.panel h3{font-size:1rem;font-weight:800;margin:0 0 .15rem;padding:0}
.panel .sub{font-size:.78rem;color:var(--slate);margin:0 0 .7rem;line-height:1.35}
.mrow{display:grid;grid-template-columns:150px 1fr 118px;gap:.6rem;align-items:center;padding:.45rem 0;font-size:.82rem}
.mrow b{font-weight:700}
.mrow .tr{height:9px;border-radius:5px;background:#E8EEF1;position:relative}
.mrow .tr i{position:absolute;left:0;top:0;bottom:0;border-radius:5px;background:#9FB6C1}
.mrow.top .tr i{background:var(--sea)}
.mrow span{white-space:nowrap;font-size:.74rem;color:var(--slate);text-align:right;font-weight:600}
.tag{white-space:nowrap;font-size:.62rem;background:var(--sea2);color:var(--sea);padding:.08rem .4rem;border-radius:6px;margin-left:.35rem;font-weight:700}
.lim{display:grid;gap:.75rem;margin:0;padding:0;list-style:none}
.lim li{font-size:.82rem;line-height:1.4;padding-left:1rem;position:relative}
.lim li:before{content:"";position:absolute;left:0;top:.5rem;width:6px;height:6px;border-radius:2px;background:var(--amber)}
.lim li b{font-weight:700}
.foot{font-size:.72rem;color:var(--slate);margin-top:.6rem;line-height:1.4}
.foot a{color:var(--sea)}
</style>
"""


def reason_rows(df: pd.DataFrame) -> str:
    mx = max(df.effect.abs().max(), 1e-9)
    out = []
    for r in df.itertuples():
        w = abs(r.effect) / mx * 50
        side = f"left:50%;width:{w:.1f}%;background:#E08A2E" if r.effect > 0 else f"right:50%;width:{w:.1f}%;background:#0E6B74"
        out.append(f'<div class="rs"><div><b>{html.escape(r.name)}</b><small>{html.escape(r.shown)}</small></div>'
                   f'<div class="bar"><i style="{side}"></i></div></div>')
    return "".join(out)


def result_html(prob, raw, cutoff, flagged, coverage, reasons, pension) -> str:
    pct = "under 1%" if prob < 0.005 else f"{prob:.0%}"
    deg = max(prob, 0.0) * 100
    ring = (f'<div class="ring" style="background:conic-gradient(#0E6B74 {deg:.1f}%,#E3EBEF 0)"><div class="ring-in">'
            f'<span class="big">{pct}</span><span class="cap">chance</span></div></div>')
    if flagged:
        chip = '<span class="chip yes">Flagged for support</span>'
        txt = f"This household scores above the cutoff, so it falls in the top {coverage:.1%} of households the model would flag."
    else:
        chip = '<span class="chip no">Not flagged</span>'
        txt = f"This household scores below the cutoff, so it falls outside the top {coverage:.1%} the model would flag."
    warn = ""
    if pension:
        warn = ('<div class="chip warn">A pension is recorded. Only about 9% of pension households receive Aswesuma in the survey, '
                'so the score is lower. A reviewer should confirm the rules.</div>')
    track = (f'<div class="track"><div class="fill" style="width:{min(raw, 1) * 100:.1f}%"></div>'
             f'<div class="cut" style="left:{cutoff * 100:.1f}%"></div></div>'
             f'<div class="scale"><span>Score {raw:.2f}</span><span>Cutoff {cutoff:.2f}</span></div>')
    return (f'<div class="ring-wrap">{ring}<div class="verdict">{chip}<p>{txt}</p></div></div>{warn}{track}'
            f'<div class="sect">What moved the score</div>{reason_rows(reasons)}'
            f'<div class="legend"><span><u style="background:#E08A2E"></u>Raises the chance</span>'
            f'<span><u style="background:#0E6B74"></u>Lowers the chance</span></div>')


def strip_html(u: dict, row: pd.DataFrame) -> str:
    """Small pictures of the values the model works out from the answers."""
    kids = u["n_age0_4"] + u["n_age5_14"]
    dep = kids + u["n_age60p"]
    earners = max(u["hh_size"] - dep, 0)
    dots = lambda n, c: f'<i class="d {c}"></i>' * int(n)
    t1 = (f'<div class="vt"><div class="h"><span>Earners and dependants</span><b>{row.dep_ratio.iloc[0]:.1f}</b></div>'
          f'<div class="dots">{dots(earners, "a")}{dots(dep, "b")}</div>'
          f'<div class="key"><span><i style="background:#0E6B74"></i>Earners</span><span><i style="background:#E08A2E"></i>Dependants</span></div></div>')
    beds = max(int(u["bedrooms"]), 1)
    base, extra = divmod(int(u["hh_size"]), beds)
    rooms = "".join(f'<div class="room">{dots(base + (1 if i < extra else 0), "a")}</div>' for i in range(min(beds, 8)))
    t2 = (f'<div class="vt"><div class="h"><span>People per bedroom</span><b>{row.persons_per_bedroom.iloc[0]:.1f}</b></div>'
          f'<div class="rooms">{rooms}</div></div>')
    owned = [("Iron", u["iron"]), ("Cooker", u["rice_cooker"]), ("Fan", u["fan"]), ("Bike", u["bicycle"])]
    chips = "".join(f'<span class="chip2{" on" if on else ""}">{n}</span>' for n, on in owned)
    t3 = (f'<div class="vt"><div class="h"><span>Basic appliances</span><b>{int(row.basic_asset_count.iloc[0])} of 4</b></div>'
          f'<div class="chips">{chips}</div></div>')
    w = min(int(u["n_women"]), int(u["hh_size"]))
    t4 = (f'<div class="vt"><div class="h"><span>Women and girls</span><b>{row.share_female.iloc[0]:.0%}</b></div>'
          f'<div class="dots">{dots(w, "a")}{dots(int(u["hh_size"]) - w, "")}</div></div>')
    return f'<div class="dtitle">Calculated from your answers</div><div class="derived">{t1}{t2}{t3}{t4}</div>'


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
art, metrics = load_artifacts()
schema, predictor, cal, cutoff = art["schema"], art["predictor"], art["calibrator"], art["cutoff"]
coverage = schema["coverage"]

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
    st.session_state[k] = st.session_state[k]  # keep answers while their widgets are hidden


def apply_preset():
    for k, v in {**DEFAULTS, **PRESETS[st.session_state["preset"]]}.items():
        st.session_state[k] = v


def opts(name):
    return [m for m in schema["categorical"][name] if m != "Missing"]


def N(col, label, key, lo=0, hi=20, help=None):
    col.number_input(label, min_value=lo, max_value=hi, step=1, key=key, help=help)


def S(col, label, key, options, fmt=None):
    col.selectbox(label, options, key=key, format_func=fmt or (lambda x: x))


def C(col, label, key, disabled=False):
    col.checkbox(label, key=key, disabled=disabled)


st.markdown(CSS, unsafe_allow_html=True)
PAGES = ["Check a household", "Model and limits"]
h1, hp, h2 = st.columns([5.2, 2.6, 3.6], vertical_alignment="center")
h1.markdown('<div class="brand"><div class="t">Aswesuma receipt checker</div>'
            '<div class="s">Estimates the chance a Sri Lankan household receives the Aswesuma transfer</div></div>', unsafe_allow_html=True)
if st.session_state.get("page") in (None, PAGES[0]):
    hp.selectbox("Example household", list(PRESETS), key="preset", on_change=apply_preset, help="Made-up profiles, not real households.")
with h2.container(key="nav"):
    page = st.segmented_control("Page", PAGES, default=PAGES[0], key="page", label_visibility="collapsed") or PAGES[0]

SECTIONS = ["Household", "Head", "Education", "Work", "Housing", "Assets", "Land", "Money"]

# ----------------------------------------------------------------------------
# Page 1: inputs and result
# ----------------------------------------------------------------------------
if page == PAGES[0]:
    user = {k: st.session_state[k] for k in DEFAULTS}
    row, err = build_row(user, schema)
    left, right = st.columns([7, 5], gap="medium")
    with left:
        with st.container(key="inputs"):
            section = st.segmented_control("Section", SECTIONS, default="Household", key="section", label_visibility="collapsed") or "Household"

            if section == "Household":
                c = st.columns(4)
                S(c[0], "District", "district", opts("district"))
                S(c[1], "Area", "sector", opts("sector"), str.capitalize)
                N(c[2], "People in household", "hh_size", 1, 15)
                N(c[3], "Women and girls", "n_women", 0, 15)
                c = st.columns(4)
                N(c[0], "Children under 5", "n_age0_4", 0, 8)
                N(c[1], "Children 5 to 14", "n_age5_14", 0, 10)
                N(c[2], "Members aged 60+", "n_age60p", 0, 8)
                N(c[3], "Of whom aged 70+", "n_age70p", 0, 6)
                c = st.columns(4)
                N(c[0], "Away 6+ months", "n_absent", 0, 6, "Not counted in household size.")
                C(c[1], "Widowed adult", "widowed")
            elif section == "Head":
                c = st.columns(4)
                N(c[0], "Age", "head_age", 15, 100)
                S(c[1], "Sex", "head_sex", ["Male", "Female"])
                S(c[2], "Marital status", "head_marital", opts("head_marital"), pretty)
                S(c[3], "Literacy", "head_literate", opts("head_literate"), pretty)
                c = st.columns(4)
                S(c[0], "Education", "head_edu", EDU)
                S(c[1], "Employment", "head_emp", opts("head_emp_status"), pretty)
                S(c[2], "Sector of work", "head_sector", opts("head_sector"), pretty)
                C(c[3], "Has a chronic illness", "head_chronic")
            elif section == "Education":
                c = st.columns(4)
                S(c[0], "Highest adult education", "max_adult_edu", EDU)
                N(c[1], "Adults with O-Level+", "n_ol", 0, 8)
                N(c[2], "Adults who can read", "n_lit_adults", 0, 12)
                N(c[3], "Children 5-17 out of school", "n_not_enrolled", 0, 6)
                c = st.columns(4)
                N(c[0], "Members chronically ill", "n_chronic", 0, 10)
                N(c[1], "Long activity interruption", "n_long_interrupt", 0, 6, "Members unable to do usual activities for a long time.")
            elif section == "Work":
                c = st.columns(4)
                N(c[0], "Members working", "n_employed", 0, 8)
                N(c[1], "Daily wage", "n_daily", 0, 8)
                N(c[2], "Salaried", "n_salaried", 0, 8)
                N(c[3], "Self-employed", "n_selfemp", 0, 8)
                c = st.columns(4)
                N(c[0], "Retired", "n_retired", 0, 6)
                N(c[1], "With a second job", "n_second_job", 0, 6)
                c = st.columns(3)
                C(c[0], "Someone in public sector", "any_public")
                C(c[1], "Someone in farming or fishing", "any_agri")
                C(c[2], "Someone in casual or construction work", "any_casual")
            elif section == "Housing":
                c = st.columns(4)
                S(c[0], "Dwelling", "dwelling", opts("dwelling_type"), pretty)
                N(c[1], "Bedrooms", "bedrooms", 1, 10)
                S(c[2], "Floor area (sq ft)", "floor_band", list(FLOOR_BANDS), FLOOR_BANDS.get)
                S(c[3], "Tenure", "tenure", opts("tenure"), pretty)
                c = st.columns(4)
                S(c[0], "Walls", "wall", opts("wall_material"), pretty)
                S(c[1], "Roof", "roof", opts("roof_material"), pretty)
                S(c[2], "Toilet", "toilet", opts("toilet_type"), pretty)
                S(c[3], "Bus stop", "bus_mode", ["Minutes", "Not available nearby", "Do not know"])
                c = st.columns(4)
                if st.session_state["bus_mode"] == "Minutes":
                    N(c[0], "Minutes to bus", "bus_min", 0, 120)
                C(c[1], "Grid electricity", "grid")
                C(c[2], "Internet at home", "internet")
            elif section == "Assets":
                c = st.columns(4)
                N(c[0], "Televisions", "n_tv", 0, 5)
                N(c[1], "Smartphones", "smartphones", 0, 10)
                N(c[2], "Motorcycles", "motorcycles", 0, 5)
                N(c[3], "Second houses", "second_houses", 0, 3)
                c = st.columns(5)
                for col, (lab, key) in zip(c, [("Refrigerator", "fridge"), ("Washing machine", "washing"), ("Computer", "computer"),
                                               ("Three-wheeler", "three_wheeler"), ("Car, van or lorry", "four_wheeler")]):
                    C(col, lab, key)
                c = st.columns(5)
                for col, (lab, key) in zip(c, [("Electric iron", "iron"), ("Rice cooker", "rice_cooker"), ("Electric fan", "fan"), ("Bicycle", "bicycle")]):
                    C(col, lab, key)
            elif section == "Land":
                has_land = st.session_state["n_plots"] > 0
                has_stock = st.session_state["owns_livestock"]
                c = st.columns(4)
                N(c[0], "Plots of land", "n_plots", 0, 6)
                if has_land:
                    N(c[1], "Total area (perches)", "land_perch", 0, 2000, "1 acre = 160 perches.")
                    C(c[2], "Has a title deed", "titled")
                    C(c[3], "Government land grant", "govt_grant")
                c = st.columns(4)
                C(c[0], "Keeps livestock", "owns_livestock")
                if has_stock:
                    N(c[1], "Cattle or buffalo", "cattle", 0, 50)
                    N(c[2], "Goats or sheep", "goats", 0, 100)
                    N(c[3], "Poultry", "poultry", 0, 500)
            else:
                debt = st.session_state["has_debt"]
                c = st.columns(5)
                C(c[0], "Has debt", "has_debt")
                C(c[1], "Bank", "l_bank", not debt)
                C(c[2], "Microfinance", "l_micro", not debt)
                C(c[3], "Moneylender or pawn", "l_money", not debt)
                C(c[4], "Shop credit", "l_shop", not debt)
                c = st.columns(4)
                c[0].number_input("Other loan sources", min_value=0, max_value=6, step=1, key="l_other", disabled=not debt)
                c[1].selectbox("Repayment", list(REPAY), key="repay", disabled=not debt)
                N(c[2], "Severe shocks (all)", "n_severe", 0, 11)
                C(c[3], "Receives a pension", "has_pension")
                c = st.columns(4)
                S(c[0], "Job or income loss", "shock_job", list(SHOCK))
                S(c[1], "Death or illness", "shock_illness", list(SHOCK))
                S(c[2], "Flood or landslide", "shock_flood", list(SHOCK))

            if row is not None:
                st.markdown(strip_html(user, row), unsafe_allow_html=True)

    with right:
        with st.container(key="result"):
            if err:
                st.error(err)
            else:
                raw = float(predictor.score(row)[0])
                prob = float(cal.transform(np.array([raw]))[0])
                reasons = explain(list(predictor.members.values())[0], row, schema["binary"])
                st.markdown(result_html(prob, raw, cutoff, raw > cutoff, coverage, reasons, user["has_pension"]), unsafe_allow_html=True)
    st.markdown('<div class="foot">Classroom prototype. It shows who receives Aswesuma in the survey, not who deserves it, '
                'and must not be used for real eligibility decisions.</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Page 2: model and limits
# ----------------------------------------------------------------------------
else:
    ho = metrics["holdout"]
    fm = metrics["final_model"]
    cb, tg = ho[fm], metrics["targeting_at_29_1pct"][fm]
    reach, miss = tg["recipients reached (recall)"], tg["exclusion error"]
    tile = lambda v, l, n: f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div><div class="n">{n}</div></div>'
    st.markdown('<div class="tiles">'
                + tile(f'{cb["roc_auc"]:.2f}', "ROC-AUC", "Ranking quality. Chance is 0.50")
                + tile(f'{cb["pr_auc"]:.2f}', "PR-AUC", f'Precision. Guessing "no" gives {ho["Majority class"]["pr_auc"]:.2f}')
                + tile(f"{reach:.0f}%", "Recipients reached", f"Flagging the top {coverage:.1%}. Random: {coverage:.0%}")
                + tile(f"{miss:.0f}%", "Recipients missed", "Real recipients not flagged")
                + '</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([5, 4, 5], gap="medium")
    with c1:
        order = list(dict.fromkeys(["Logistic regression", "LightGBM", "XGBoost", "CatBoost", "Voting", "Stacking", "Majority class"]))
        rows = ""
        for name in sorted([o for o in order if o in ho], key=lambda n: -ho[n]["pr_auc"]):
            final = name == fm
            tag = '<span class="tag">deployed</span>' if final else ""
            rows += (f'<div class="mrow{" top" if final else ""}"><b>{name}{tag}</b>'
                     f'<div class="tr"><i style="width:{ho[name]["pr_auc"] * 100:.1f}%"></i></div>'
                     f'<span>PR {ho[name]["pr_auc"]:.2f} / ROC {ho[name]["roc_auc"]:.2f}</span></div>')
        st.markdown(f'<div class="panel"><h3>Models on unseen villages</h3><p class="sub">Bars show PR-AUC. The simple model keeps up.</p>{rows}</div>',
                    unsafe_allow_html=True)
    with c2:
        def bar(label, v, mx=0.8):
            return (f'<div class="mrow" style="grid-template-columns:96px 1fr 44px"><b>{label}</b><div class="tr"><i style="width:{v / mx * 100:.1f}%;background:#E08A2E"></i></div>'
                    f'<span>{v:.0%}</span></div>')
        body = "".join(bar(k.capitalize(), v) for k, v in metrics["miss_rate_by_sector"].items()) + \
               "".join(bar(k, v) for k, v in metrics["miss_rate_by_head"].items())
        st.markdown(f'<div class="panel"><h3>Who gets missed</h3><p class="sub">Recipients not flagged. Overall {metrics["miss_rate_overall"]:.0%}.</p>{body}</div>',
                    unsafe_allow_html=True)
    with c3:
        lim = ["Receipt is not eligibility", "No application or rejection data", "One survey round, 2024-25",
               "Urban areas and some districts missed more", "Small districts are noisy", "Pension flag is self-reported"]
        items = "".join(f"<li>{x}</li>" for x in lim)
        st.markdown(f'<div class="panel"><h3>Limitations</h3><p class="sub">Read before trusting a score.</p><ul class="lim">{items}</ul></div>',
                    unsafe_allow_html=True)

    dist = metrics["miss_rate_by_district"]
    overall = metrics["miss_rate_overall"]
    cells = "".join(
        f'<div class="dcell"><b>{k}</b><div class="tr"><i style="width:{v / 0.8 * 100:.1f}%;background:{"#E08A2E" if v > overall else "#9FB6C1"}"></i></div><span>{v:.0%}</span></div>'
        for k, v in sorted(dist.items(), key=lambda kv: -kv[1]))
    st.markdown(f'<div class="panel wide"><h3>Recipients missed by district</h3>'
                f'<p class="sub"><u class="sw" style="background:#E08A2E"></u>Above the overall {overall:.0%} '
                f'<u class="sw" style="background:#9FB6C1;margin-left:.8rem"></u>At or below</p><div class="dgrid">{cells}</div></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="foot">{fm} trained on 5,404 households, tested on 1,443. Data: BRIGHT Integrated Household Survey of Sri Lanka 2024-25, '
                'IFPRI, <a href="https://doi.org/10.7910/DVN/FH0DSN">doi:10.7910/DVN/FH0DSN</a> (CC BY 4.0). Nothing you enter is stored.</div>', unsafe_allow_html=True)
