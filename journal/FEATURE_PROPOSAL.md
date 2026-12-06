# Feature proposal: household model for `receives_aswesuma`

Status: DRAFT for user review. No dataset built. Every number below comes from the real `.dta` files (6,847 households, target prevalence 2,041 / 6,847 = 29.8%).

Conventions used below
- "Roster" = `mod_b0_roster_long` (27,875 person rows). `b1`, `b2`, `b3` are joined on (`hhcode`, `pid`); `h1`/`h2` are joined on (`hhcode`, `hhmember` = `pid`).
- Codes are raw numeric codes (read with `convert_categoricals=False`), checked against `StataReader.value_labels()` and the codebook CSVs.
- "% miss" = share of the 6,847 households where the household-level feature would be NaN after the stated rule. "n/a by design" means the value is structurally undefined, not unknown; it gets its own category or a fill value, not imputation.
- Plot areas are converted to perches (1 acre = 160, 1 ha = 395.37, 1 sq m = 1/25.29, 1 sq ft = 1/272.25).

## 1. Proposed features (73 core + 23 reserve, grouped by theme)

Rows tagged "(reserve)" are fully specified but left out of the first model to stay near 70 features. They can be added in an experiment.

### 1.1 Location and timing (`mod_a_household_identification`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| district | `a_02_district` (1 to 25) | categorical | as is | 0.0 |
| sector | `a_05` (1 urban, 2 rural, 3 estate) | categorical | as is | 0.0 |
| interview_month | `starttime` (string "Feb 10, 2025 11:29:34 AM") | categorical | parse with `%b %d, %Y %I:%M:%S %p`; month. Range 2024-11-09 to 2025-03-10 | 0.0 (optional, see Q8) |

`a_01_province` is redundant with district. `hh_type`, weights and `hhcode` are not features (`hhcode` is used only for the PSU grouping in D5).

### 1.2 Demographics (roster `b0`, `b1`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| hh_size | `b0` rows | numeric | count of roster rows (see Q6 on absentees) | 0.0 |
| n_age0_4 | `b0_04_years` | numeric | count age < 5 | 0.0 |
| n_age5_14 | `b0_04_years` | numeric | count 5 to 14 | 0.0 |
| n_age60p | `b0_04_years` | numeric | count age >= 60 | 0.0 |
| n_age70p | `b0_04_years` | numeric | count age >= 70 (reportedly the Aswesuma elderly allowance age; to confirm) | 0.0 |
| dep_ratio | derived | numeric | (n<15 + n60+) / n15-59. Undefined for 690 households (10.1%) with nobody aged 15 to 59: cap the value, or set it to the max and add flag `no_working_age` | 10.1 n/a by design |
| share_female | `b0_02` (0 Male, 1 Female) | numeric | mean(`b0_02` == 1) | 0.0 |
| n_absent_6m (reserve) | `b0_01a` (0 No) | numeric | count of members who lived with the household less than 6 of the last 12 months | 0.0 |
| any_widowed_adult | `b1_06` (6 Widow/widower) | binary | any member aged 15+ with code 6 (1,646 households) | 0.0 |

### 1.3 Household head (see section 2 for identification)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| head_age | `b0_04_years` | numeric | head row | 0.7 raw, ~0 after fallback |
| head_female | `b0_02` | binary | `b0_02` == 1 | 0.7 raw, ~0 after fallback |
| head_marital | `b1_06` | categorical | collapse: married/union (2,3,4,5), never married (1), widowed (6), divorced/separated (7,8); 998 to NaN | 0.7 |
| head_literate | `b1_11` (1 read and write, 2 read only, 3 cannot) | categorical/ordinal | as is | 0.7 |
| head_edu_level | `b2_08` (0 None to 9 Doctorate, 10 Currently in school) + `b2_06` | ordinal | if `b2_06` == 0 (never attended) set 0; collapse to none / primary / O-Level / A-Level / NVQ 2 to 6 / degree+ (see Q5) | 3.0 |
| head_emp_status | `h1_01` | categorical | collapse: daily wage (1), salaried (2), employer/self-employed (3,4), unpaid/contributing (5,7), unemployed (8,9), retired (10); 6 into salaried | 0.7 |
| head_sector | `h1_02` | categorical | collapse to agri/fish/livestock (1,2,3), construction/casual (7,16), public admin/health/education (11,13,14), other; "not working" category when `h1_01` in 8,9,10 | 0.7 (35.4 n/a by design without the "not working" category) |
| head_chronic | `b3_01` (0/1) | binary | head row | 2.9 |

### 1.4 Education

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| max_adult_edu | `b2_08` | ordinal | max over members 15+, excluding code 10 | 0.5 |
| n_adult_OLplus | `b2_08` | numeric | count of members 15+ with code 2 to 9 | 0.0 |
| share_adult_literate | `b1_11` | numeric | share of members 15+ with code 1 | 0.0 |
| n_5_17_not_enrolled | `b2_02` (0 No, 1 Yes) | numeric | count of members aged 5 to 17 with `b2_02` == 0 (a share is undefined for 53.8% of households with no child in the 5 to 17 range) | 0.0 |
| any_english_fluent (reserve) | `b1_12` (space-separated multi-select: 1 cannot ... 5 read fluent, 6 write fluent, 7 speak fluent, 998 DK) | binary | any member with 5, 6 or 7 | 0.0 (see Q7) |

### 1.5 Health and disability (`b3`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| n_chronic | `b3_01` | numeric | count == 1 | 0.0 |
| n_long_interrupt | `b3_03` (5 more than six months, 6 whole year, 7 interrupted more than 12 months ago) | numeric | count with code 5, 6 or 7: a severity proxy that does not depend on the disease list | 0.0 |
| any_severe_disability (reserve) | `b3_02` codes 7, 8, 9 (mobility, cognitive, sensory) | binary | any member. CAUTION: code mapping is suspect (section 3); keep only if verified | 0.0 |
| any_pregnant (reserve) | `b3_04` | binary | any == 1 | 0.0 |

### 1.6 Employment (`h1`, `h2`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| n_employed | `h1_01` | numeric | count with code 1 to 6 | 0.0 |
| share_15p_employed (reserve) | `h1_01` | numeric | n_employed / members 15+ | 0.0 |
| n_daily_wage | `h1_01` == 1 | numeric | count | 0.0 |
| n_salaried | `h1_01` == 2 | numeric | count | 0.0 |
| n_self_emp_employer | `h1_01` in 3,4 | numeric | count | 0.0 |
| n_unemployed (reserve) | `h1_01` in 8,9 | numeric | count, ages 15+ only | 0.0 |
| n_retired | `h1_01` == 10 | numeric | count (strong negative signal: 12.6% vs 32.1% target rate) | 0.0 |
| any_public_sector | `h1_02` == 13 | binary | any member | 0.0 |
| any_agri_fish_livestock | `h1_02` in 1,2,3 | binary | any member | 0.0 |
| any_casual_or_construction | `h1_02` in 7,16 | binary | any member | 0.0 |
| any_written_contract (reserve) | `h1_04` == 1 | binary | any member (998 to 0) | 0.0 |
| any_unemployed_12m (reserve) | `h1_05` == 1 | binary | any member (998 to 0) | 0.0 |
| n_second_job | `h2` file, column `h1_02` (0/1) | numeric | count == 1. NOTE: the `h2` column names reuse the `h1_` prefix | 0.0 |

### 1.7 Housing (`mod_c_housing`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| dwelling_type | `c1_01` | categorical | single floor (1) / multi-floor (2,3) / line room (8) / other (4,5,6,7,999) / slum, shanty or temporary (9,10) | 0.0 |
| n_bedrooms | `c1_02` | numeric | as is (55 households have 0) | 0.0 |
| persons_per_bedroom | derived | numeric | hh_size / max(`c1_02`, 1) | 0.0 |
| floor_area_band | `c1_03` (1 under 100 sq ft ... 8 3000+) | ordinal | as is | 0.0 |
| wall_material | `c1_04` | categorical | brick or block (1,2) / stone (3) / cabook or clay (4,5) / makeshift (6 to 11, 999) | 0.0 |
| floor_material (reserve) | `c1_05` | categorical | tile/terrazzo / cement or concrete / mud, sand or other | 0.0 |
| roof_material | `c1_06` | categorical | tile / asbestos / concrete / metal or takaran (4,5) / thatch or polythene (6,7) | 0.0 |
| tenure | `c1_07` | categorical | owned (1,2,3) / rented (4) / freely received (5, see section 4) / rent free from employer (6) / encroached or temporary (7,8) | 0.0 |
| toilet_type | `c1_08` | categorical | flush to sewer or septic (1,2) / flush to pit (3) / pit with slab (7, 9) / unimproved (4,5,6,8,10 to 13, 999) / none (14) | 0.0 |
| toilet_shared (reserve) | `c1_10` (0/1) | binary | as is | 0.0 |
| grid_electricity | `c1_11_1` (0/1) | binary | as is | 0.0 |
| garbage_public_collection (reserve) | `c1_12_1` (0/1) | binary | as is | 0.0 |
| no_internet | `c1_15_0` (0/1) | binary | as is | 0.0 |
| min_supermarket (reserve) | `c1_18` | numeric | minutes; 997/998 to NaN plus a flag (section 3) | 5.6 |
| min_bus | `c1_21` | numeric | as above | 0.6 |
| min_health (reserve) | `c1_22` | numeric | as above | 0.4 |

### 1.8 Assets (`mod_d_assets`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| n_second_houses | `d_01` | numeric | as is | 0.0 |
| beds_per_capita (reserve) | `d_03` | numeric | `d_03` / hh_size | 0.0 |
| n_tv | `d_05` | numeric | as is | 0.0 |
| any_computer | `d_06` | binary | > 0 | 0.0 |
| n_smartphones | `d_08` | numeric | as is | 0.0 |
| n_basic_phones (reserve) | `d_10` | numeric | as is | 0.0 |
| washing_machine | `d_12` (0/1) | binary | as is | 0.0 |
| refrigerator | `d_15` (0/1) | binary | as is (44.0% vs 20.7% target rate) | 0.0 |
| cooker (reserve) | `d_16` (0/1) | binary | as is | 0.0 |
| any_ac (reserve) | `d_18` | binary | > 0 (1.8% of households) | 0.0 |
| n_motorcycles | `d_20` | numeric | as is | 0.0 |
| any_three_wheeler | `d_21` | binary | > 0 | 0.0 |
| any_four_wheeler | `d_22`, `d_23` | binary | car/van or lorry/bus > 0 | 0.0 |
| basic_asset_count | `d_13`, `d_14`, `d_19`, `d_17` | numeric | iron + rice cooker + any bicycle + any fan | 0.0 |

Purchase years and prices (`d_12a`..`d_23c`) are dropped: 39 to 98% missing and self-reported values.

### 1.9 Land and livestock (`mod_e_land_long`, `mod_g1_livestock`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| n_plots | `e` rows (`plid`) | numeric | count of plot rows; 0 for the 2,119 households absent from the file | 0.0 |
| total_land_perch | `e1_4a` x `e1_4b` | numeric | sum of converted area. Mask `e1_4a` == 998 and `e1_4b` in 6 (kuruni), 998, 999; the household total is NaN if any of its plots cannot be converted. Winsorise at the 99.5th percentile. 0 if no plots | 0.2 (14 households with an unconvertible plot) |
| cultivable_perch (reserve) | as above, plots with `e1_02_2` == 1 | numeric | sum | 0.2 |
| any_titled_plot | `e1_07` in 1,2,3 | binary | any plot with title deed or certificate | 0.0 |
| any_encroached_land (reserve) | `e1_06` == 12 | binary | any plot | 0.0 |
| any_govt_land_grant | `e1_06` == 9 or `e1_07` == 4 | binary | any plot (VETO candidate, section 4) | 0.0 |
| owns_livestock | `g1_00a` (0/1) | binary | as is | 0.0 |
| tlu | `g1_01`, `g1_04`, `g1_07`, `g1_10`, `g1_14` | numeric | tropical livestock units: cattle and buffalo 0.7, goats/sheep 0.1, poultry 0.01; 0 when `g1_00a` == 0; 998 to NaN | 0.0 |

Livestock income and cost columns (`g1_02`..`g1_22`) are income amounts: excluded.

### 1.10 Debt and savings (`mod_n1_debt`, `mod_n3_savings_w`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| has_debt | `n1_0` (0/1) | binary | as is | 0.0 |
| n_loan_sources | `n1_01_1`..`n1_01_12`, `n1_01_999` | numeric | row sum; 0 if `n1_0` == 0 | 0.0 |
| any_formal_bank_loan | `n1_01_1`, `n1_01_2` | binary | max; fill 0 | 0.0 |
| any_microfinance (reserve) | `n1_01_3` | binary | fill 0 | 0.0 |
| any_moneylender_pawn | `n1_01_5` | binary | fill 0 | 0.0 |
| any_shop_or_food_credit | `n1_01_9`, `n1_01_10` | binary | max; fill 0 | 0.0 |
| any_family_loan (reserve) | `n1_01_11` | binary | fill 0 | 0.0 |
| repay_difficulty | `n1_06_*` (1 very difficult ... 4 easily repayable, 998 DK) | ordinal | worst (min code) over sources, recoded 0 none, 1 easy ... 4 very difficult; 998 ignored | 0.0 |
| any_loan_for_food | `n1_04_8_*` (strings '', '0', '1') | binary | any == '1' (VETO candidate) | 0.0 |
| able_to_save | `n3_5` (0/1) | binary | as is; n/a for all 1,454 Type 3 interviews | 21.2 n/a by design |

### 1.11 Shocks (`mod_o1_shocks`, codes 1 severe, 2 moderate, 3 no impact)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| n_severe_shocks | `o1_01_1`..`o1_01_10`, `o1_01_19` | numeric | count == 1 over items asked of everyone (exclude 20, see section 3) | 0.0 |
| shock_job_income_loss | `o1_01_4` | ordinal | 2 severe, 1 moderate, 0 none | 0.0 |
| shock_death_illness | `o1_01_7` | ordinal | same | 0.0 |
| shock_flood_landslide | `o1_01_9`, `o1_01_10` | ordinal | max | 0.0 |
| shock_financial (reserve) | `o1_01_3` | ordinal | same | 0.0 |
| n_ag_shocks (reserve) | `o1_01_11`..`o1_01_18` | numeric | count of severe or moderate; 0 when skipped (46.5% are not farming households) | 0.0 |

### 1.12 Allowed transfer flag (`mod_r1_cash_long`)

| Feature | Source | Type | Rule | % miss |
|---|---|---|---|---|
| has_pension_programme | `r1_02` | binary | any row with `r1_02` in: Public Sector Pension Scheme; Government Pension (Other than Specified); Widows, Widowers & Orphans Pension Scheme; Farmer Pension Scheme (Government); Fishermen Pension Scheme (Government); Pension Scheme for Private Sector Workers (EPF and ETF). 314 households, 8.9% target rate vs 30.8% | 0.0 |

Not counted as pensions (left out of this flag, see Q1): Elderly Support (62 rows), Pin Padi (165), Disability Relief Payment (129), Kidney Relief Assistance (43), Adult Benefits (14), Cancer Support (7), Disaster Relief Assistance (1), Other (52).

## 2. Household head identification

- Rule: head = roster row with `b0_03` == 1 ("Household head"). The head is NOT always `pid` 1: 1,668 head rows have `pid` 2 to 5+.
- 6,773 households have exactly one head.
- 28 households have two heads (20 male + female pairs, 8 male + male; age gap median 23 years, so often parent and adult son). Proposed rule: take the oldest of the two (more stable than lowest `pid`). Add flag `head_ambiguous`.
- 46 households have no `b0_03` == 1 row (19 Type 1, 14 Type 2, 13 Type 3). 37 of them have a spouse (`b0_03` == 2), so the head is probably absent or deceased but not listed. Proposed fallback: the spouse if present, otherwise the oldest member aged 18+. Same flag.
- 5 "heads" are aged 1 to 8 (plus 3 aged 16). Treat ages under 15 as miscoded: apply the same fallback.
- 129 heads were absent 6+ of the last 12 months (`b0_01a` == 0). Keep them as head, and add `head_absent` as a feature candidate (possible migration proxy).
- `b0_03` == 999 ("Other non-relative/friends", 10 rows) is a real code, not missing.

## 3. Column pitfalls found

Reading and joins
- `mod_h1_primary_employment_long` cannot be read with `convert_categoricals=True`: the value labels for `h1_03` (occupation, key 'occ') are not unique. Read with `False` and map codes manually.
- `b2` and `b3` are padded to 13 rows per household (89,011 = 6,847 x 13). The padding rows are all empty. Inner join to the `b0` roster before aggregating, or counts will be wrong.
- `h1`/`h2` have 27,883 rows vs 27,875 in the roster: 8 rows have no roster match. Drop them on the inner join.
- `h2` reuses `h1_` column names (`h1_02` = has second job, `h1_04_1` = sector of job 1). Prefix them on load.
- `b0_02` sex is 0 Male, 1 Female (14,318 females). This is easy to invert.
- `respondent_one/two`, `b0_01_resp*`, `*_respondent`, `*_present`, `*_starttime` are interview metadata. Do not use them.

Special codes
- 998/997 travel-time codes in `c1_18` (997: 341, 998: 44), `c1_19`, `c1_20` (997: 323), `c1_21`, `c1_22`. Not documented in the codebook. 997 is probably "not available nearby" (it clusters on supermarket and pola). Set to NaN and add a flag; do not treat as minutes.
- `e1_4a` == 998 (5 plots) and `e1_4b` == 998 (4) / 999 "Other, specify" (1, "PAAL"). One 998-acre plot alone gives 159,680 perches.
- `h1_05` 998 Don't know (70); `h1_04` 998; `b1_06` 998 (4); `n1_06_*` 998; `n1_05a_*` 997/998/9998 (interest rate, not used).
- `g1_01` / `g1_04` contain 998 (3 rows); `g1_02a` contains 998.
- `b0_04_years` has values 97, 98, 99 (6 people). Max is 101, so these are probably real ages. Keep them.
- `b2_04` 999 Other (15); `c1_08` 999 Other (22); `c1_01`, `c1_04`, `c1_07` 999 (1 or 2 each).
- `b2_08` code 10 "Currently in school" is not a level. It appears for 7 heads; recode using `b2_03` (current grade) or treat as missing.
- `d_09_1`..`d_09_4` (smartphone users) contain stray values 2, 3, 4, 5 on top of 0/1 (12 cells). Not used.

Units and conversions
- Plot area `e1_4b`: perch 5,098 plots, acres 1,033, hectares 90, sq ft 82, sq m 71, kuruni 10. Kuruni is a sowing-volume unit with no standard area (see Q4).
- Extreme areas remain after masking: 350 ha, 400 acres, 2 x 240 acres. 99th percentile = 800 perches (5 acres). Winsorise.
- `e1_01` (number of plots declared) disagrees with the actual number of plot rows in 26 households. Count rows.
- Loan amounts `n1_03_*` include 27 values under 1,000 LKR (minimum 5), likely entered in thousands. Not proposed as features. If added later, they need a cleaning rule.

Inconsistent "Other" coding
- `o1_01_20` ("Other shocks"): 240 of the 447 households coded severe/moderate wrote "No Shock", "NOTHING" or "O" in `o1_01_20_other`. Exclude item 20 from shock counts.
- `r1_02` == "Other" free text includes WEDIHITI / Muthiyor (elderly allowance), "Disability relief/allowance", army or Ranaviru pensions, and Samaja Arakshana pension (pension flag: Q2).
- Data-quality FYI, target unchanged: about 5 "Other" texts say SAMURDI/Samurdhi. Under the decided target these households are 0; the D7(b) sensitivity target already covers the Samurdhi variant.
- The questionnaire option order does not always match the stored codes. Example: questionnaire `N1_01` lists 2 = Food vendors, but the data label for `n1_01_2` is Private banks. Always map codes from the `.dta` value labels or the codebook, never from the PDF.

More than 50% missing (all are skip patterns or "other specify" text; none are proposed as raw features)
- `b0_04_months` (99.3%), `b1_07a`, `b2_03`..`b2_05`, `b2_07`, `b2_09`, `b3_02`, `b3_03`, `b3_04`.
- `c1_13`, `c1_14*` (79.2%, only asked if public garbage collection).
- `d_07*` (80.2%), and all `d_12a`..`d_23c` price/age columns.
- `e1_03` (68.1%), `e1_09a/b` (94%).
- All `g1_*` count/income columns (87.4%: only the 866 livestock owners). Filled as 0 via `g1_00a`.
- `h1_02`..`h1_19` except `h1_17`/`h1_18` (62 to 98%, asked only of the employed or unemployed).
- 258 of 261 `n1` columns (only asked of the 2,947 indebted households). Filled as 0 via `n1_0`.
- `n3_6` (83.6%); `o1_01_14` (87.4%), `o1_01_15` (96.6%).

Structural missingness that is not obvious
- `n3_5`, `n3_7` are missing for exactly the 1,454 Type 3 (single-respondent) interviews and answered by the female respondent (`n3_respondent` mostly roster member 2). They describe a person, not the household.
- `o1_01_11`..`o1_01_18` missing 46.5%: asked only of farming households.

Near-constant (>99% one value): `consent`; `c1_11_2`..`c1_11_7`, `c1_11_999`; `c1_12_2`, `c1_12_4`; `c1_15_5`..`c1_15_7`; `e1_00` (always Yes); `e1_02_3`, `e1_02_5`..`e1_02_9`; `e1_05_6`, `e1_05_7`, `e1_05_11`, `e1_05_13`; `h1_11_3`, `h1_11_4`, `h1_12_6`, `h1_12_7`; `g1_08a`, `g1_15a`; many `n1_01_*` / `n1_04_*` source by reason cells; `d_07_7+`, `d_09_8+`, `d_11_7+`.

Code-mapping doubt
- `b3_02` (disease multi-select): the frequencies do not match the questionnaire order. Code 3 "Mental illness" is the second most common (2,247), while 10 "High blood pressure" (688) and 11 "Diabetes" (165) are rare. The stored codes may follow a different list. Do not build disease-specific features (disability, kidney) until the mapping is confirmed. Prefer `b3_01` and `b3_03`.

## 4. Possible leakage or post-treatment columns in the core modules (for veto)

| File | Column(s) | Concern | Proposal |
|---|---|---|---|
| `mod_e_land_long` | `e1_06` == 9 "Allocated by government" (623 plots), `e1_07` == 4 "Swarnabhumi / Jaya Bhumi" (528 plots) | State land-grant programmes aimed at poor or landless households. A welfare targeting history, though not Aswesuma itself | Feature `any_govt_land_grant`: user to keep or veto |
| `mod_c_housing` | `c1_07` == 5 "Freely received / gift" (636 households, 46.5% target rate) and `c1_07_other` ("Government Housing scheme", "By Government", "government land") | May include government housing-scheme houses | Keep the tenure category, or merge 5 into "owned" if vetoed |
| `mod_n3_savings_w` | `n3_7` financial literacy training | Samurdhi and Aswesuma-linked programmes run trainings: possibly post-treatment | Not proposed; listed for veto |
| `mod_n3_savings_w` | `n3_5` able to save | May partly reflect receiving the transfer | Proposed with a flag; user decides |
| `mod_n1_debt` | `n1_04_8_*` loan to pay for food, `n1_01_9`/`n1_01_10` shop/food-vendor credit | Close to the excluded food-insecurity module (D3); also affected by transfer receipt | Proposed; veto if D3 should extend here |
| `mod_n1_debt` | `n1_01_1` government banks, `n1_01_3` microfinance | The `N1_01` lender list has no Samurdhi Bank option. Loans from Samurdhi community banks (a Samurdhi/Aswesuma-linked institution) would be recorded here | Feeds `any_formal_bank_loan` and `any_microfinance`: user to keep or veto |
| `mod_n1_debt` | `n1_01_other` "Welfare society" (4) | Community death-donation society, not the state | Harmless; ignore |
| `mod_h1_primary_employment_long` | `h1_01` == 10 Retired, `h1_12_other` "Kalathrayage pension eka lebeema" (receiving spouse's pension) | Retirement overlaps the pension flag. Not leakage, but correlated with `has_pension_programme` | Keep both |
| `mod_h1_primary_employment_long` | `h1_17` total monthly household income, `h1_18`/`h1_19` rent income, `h1_09`/`h1_10`/`h1_10_a`/`h1_16` earnings | Income amounts (excluded by design). `h1_17` may also include the transfer | Excluded |
| `mod_h2_secondary_employment_long` | `h1_05_other_1` "SAMURDI , GOVI SAMITHI" (1) | A member working for or volunteering at Samurdhi | Not used (free text) |
| `mod_h2_secondary_employment_long` | `h1_06_*` second job income | Income amount | Excluded |
| `mod_g1_livestock` | `g1_02`..`g1_22` income and costs | Income amounts | Excluded |
| `mod_b3_roster_long` | `b3_02` codes 7/8/9 (disability), 15 (kidney disease) | Aswesuma has disability and CKDu (kidney) allowance categories, so these are true eligibility drivers. They are also what the separate Disability/Kidney Relief payments in `r1` are based on | Keep `b3_01`/`b3_03`; disease-specific flags pending Q3 and the mapping check |
| `mod_b1_roster_long` | `b1_08` ethnicity, `b1_09` religion, `b1_10` language | Excluded per D6 | Excluded |

No column in the core modules names Aswesuma, Samurdhi, pension or relief directly. The only hits are the free-text cells above.

## 5. Open questions for the user

1. **Other `r1` programmes.** Aswesuma reportedly also pays elderly (70+), disability and kidney (CKDu) allowances (to confirm). Are r1 "Elderly Support" (62), "Adult Benefits" (14), "Disability Relief Payment" (129) and "Kidney Relief Assistance" (43) separate from Aswesuma, or partly mis-recorded Aswesuma? Should they stay out of features (current plan) or become a sensitivity check? Pin Padi (165) and Cancer Support (7) need the same decision.
2. **Free-text pensions in `r1_02` == "Other".** Do Samaja Arakshana, army/Ranaviru and "son army pension" texts count toward `has_pension_programme`?
3. **Disability and illness detail.** Use only `b3_01` (any chronic illness) and `b3_03` (duration of interruption), or also disease-specific flags (disability 7/8/9, kidney 15), which are real Aswesuma eligibility categories but have a suspect code mapping?
4. **Kuruni and outliers.** Set the 10 kuruni plots to NaN (current plan), or will you supply a conversion? Winsorise land at the 99.5th percentile?
5. **Head education coding.** Use an ordinal ladder (none < primary < O-Level < A-Level < NVQ 2 to 6 < degree < postgraduate), or years of schooling (`b2_08a`, 3.1% missing), or both? How to treat the 7 heads coded "Currently in school"?
6. **Absent members.** Should `hh_size` and the age counts include the 751 members who lived in the household less than 6 months (`b0_01a` == 0), or only resident members (with `n_absent_6m` kept separately)?
7. **English literacy.** `any_english_fluent` is a strong SES marker but correlates with language and ethnicity, which are excluded. Keep or drop?
8. **Interview month.** Fieldwork ran Nov 2024 to Mar 2025. Each district is spread over several months (median 47% of a district's interviews fall in its busiest month), so the month is not a district proxy. It could still pick up time effects in recall of receipt. Keep it as a feature, or use it only for diagnostics?
9. **Veto set from section 4.** Keep or veto `any_govt_land_grant`, `tenure` = freely received, `able_to_save` (missing for all Type 3 interviews), `any_loan_for_food`, and the bank/microfinance loan flags (possible Samurdhi bank loans)?
10. **Migration and remittances.** These are outside the core set (D2): `mod_q1_hh_migration`, `mod_q2_indiv_migration`, `mod_q3_non-roster_migration`. Add them as a later experiment, given that remittance receipt is an income proxy?
11. **Two-head and no-head rule.** Confirm: oldest head when two; spouse, then oldest adult, when none; under-15 heads treated as miscoded.
