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
