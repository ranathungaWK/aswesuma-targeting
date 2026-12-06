# Decision log

Every modelling or pipeline decision is proposed to the user first and recorded here once decided.

| # | Date | Decision | Options considered | Chosen | Why |
|---|------|----------|--------------------|--------|-----|
| 1 | 2026-12-06 | Prediction target topic | birds, BRIGHT poverty, BRIGHT food insecurity | Aswesuma receipt (BRIGHT) | User choice |
| D1 | 2026-12-06 | Target definition | (a) Aswesuma only, (b) Aswesuma minus other-transfer-only households, (c) any cash transfer | (a) Aswesuma only, confirmed by D7 | User wants Samurdhi and pension considered |
| D2 | 2026-12-06 | Feature modules | (a) core, (b) core plus welfare-adjacent, (c) core plus consumption | (a) core: roster b0-b3, housing c, assets d, land/livestock e,g1, employment h1,h2, debt/savings n1,n3, shocks o1, location from mod_a. (b) later as an experiment | Cheap observable household profile |
| D3 | 2026-12-06 | Spending and food insecurity as inputs | (a) no, (b) yes | (a) no. Used only for post-hoc analysis of poor or food-insecure households missed | Keeps the model a cheap profile and enables an exclusion-error analysis |
| D4 | 2026-12-06 | Borderline leakage variables | (a) drop all, (b) keep plain facts | User: Samurdhi and pension info are not leakage to drop, they are how the target and eligibility are built. Samurdhi is the predecessor of Aswesuma, pensioners cannot apply | See D7, D8 for concrete handling |
| D5 | 2026-12-06 | Validation grouping | (a) GroupKFold on PSU id parsed from hhcode (305 groups), (b) plain stratified | (a), also report stratified once for comparison | Honest generalisation to new communities |
| D6 | 2026-12-06 | Sensitive columns | exclude ethnicity and religion; keep head gender and age with fairness check | Yes | Per brief and standard targeting practice |
| D7 | 2026-12-06 | Samurdhi in the target | (a) Aswesuma only (2,041; 29.8%), (b) Aswesuma OR Samurdhi benefit 2024+ (2,254; 32.9%), (c) Aswesuma OR ever registered Samurdhi (3,066; 44.8%) | (a) main target. (b) available later as a sensitivity target, trained separately, with Samurdhi variables excluded from that model's features | Matches the 29.1% coverage in the brief spec. Samurdhi and Aswesuma overlap only about half (892 of 1,917 Samurdhi registrants get Aswesuma) |
| D8 | 2026-12-06 | Pension status | (a) feature, (b) exclusion rule, (c) omit | (a) feature `has_pension_programme` from r1 pension programme codes | Only 28 of 314 pension households receive Aswesuma (9% vs 30%). Pensions outside r1 are not observed in the survey |
| D9 | 2026-12-06 | Samurdhi history as a feature | (a) include, (b) exclude | (b) exclude from main model. (a) only as a labelled experiment | Avoid the model learning registry history instead of current circumstances |
| F1 | 2026-12-06 | Other cash programmes (Elderly Support, Adult Benefits, Disability Relief, Kidney Relief, Pin Padi, Cancer Support) | keep out vs include | Out of target, features and pension flag. Possible later sensitivity run | May be partly mis-recorded Aswesuma allowances |
| F2 | 2026-12-06 | Free-text pensions in r1 "Other" | count vs ignore | Count clear pension texts toward has_pension_programme, hand-checked | Small number of households |
| F3 | 2026-12-06 | Disability and illness detail | general only vs disease flags | Only b3_01 (chronic illness) and b3_03 (interruption duration). No disease-specific flags until code mapping is verified | b3_02 codes do not match the questionnaire |
| F4 | 2026-12-06 | Household head rules | as proposed | Two heads: oldest. No head: spouse, else oldest adult. Head under 15: treat as error, same fallback. Add head_ambiguous flag | Edge cases found in roster |
| F5 | 2026-12-06 | Head education coding | ordinal ladder, years, both | Ordinal ladder only (none, primary, O-Level, A-Level, vocational, degree and above) | Easy to explain in the app |
| F6 | 2026-12-06 | Absent members | count all vs resident only | hh_size and age counts use resident members only. n_absent_6m kept as a separate feature | 751 members lived in the household under 6 of 12 months |
| F7 | 2026-12-06 | English fluency feature | keep vs drop | Drop | Entangled with language and ethnicity, excluded under D6 |
| F8 | 2026-12-06 | Interview month | feature vs diagnostics | Diagnostics only (stored as diag_interview_month, not a model feature) | Not something an officer enters |
| F9 | 2026-12-06 | Leakage veto list | see FEATURE_PROPOSAL section 4 | Veto any_loan_for_food and able_to_save. Keep any_govt_land_grant, tenure freely received, bank and microfinance loan flags | Plain household circumstances vs items close to excluded modules |
| F10 | 2026-12-06 | Land outliers | as proposed | Kuruni plots set to missing. Winsorise land area at the 99.5th percentile | No standard area for kuruni |
| F11 | 2026-12-06 | Migration and remittances | now vs later | Later experiment after the first working model | Outside core set (D2) |
