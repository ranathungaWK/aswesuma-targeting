# Decision log

Every modelling or pipeline decision is proposed to the user first and recorded here once decided.

| # | Date | Decision | Options considered | Chosen | Why |
|---|------|----------|--------------------|--------|-----|
| 1 | 2026-12-06 | Prediction target topic | birds, BRIGHT poverty, BRIGHT food insecurity | Aswesuma receipt (BRIGHT) | User choice |
| D1 | 2026-12-06 | Target definition | (a) Aswesuma only, (b) Aswesuma minus other-transfer-only households, (c) any cash transfer | (a) chosen, but REOPENED by D4 (see D7) | User wants Samurdhi and pension considered |
| D2 | 2026-12-06 | Feature modules | (a) core, (b) core plus welfare-adjacent, (c) core plus consumption | (a) core: roster b0-b3, housing c, assets d, land/livestock e,g1, employment h1,h2, debt/savings n1,n3, shocks o1, location from mod_a. (b) later as an experiment | Cheap observable household profile |
| D3 | 2026-12-06 | Spending and food insecurity as inputs | (a) no, (b) yes | (a) no. Used only for post-hoc analysis of poor or food-insecure households missed | Keeps the model a cheap profile and enables an exclusion-error analysis |
| D4 | 2026-12-06 | Borderline leakage variables | (a) drop all, (b) keep plain facts | User: Samurdhi and pension info are not leakage to drop, they are how the target and eligibility are built. Samurdhi is the predecessor of Aswesuma, pensioners cannot apply | See D7, D8 for concrete handling |
| D5 | 2026-12-06 | Validation grouping | (a) GroupKFold on PSU id parsed from hhcode (305 groups), (b) plain stratified | (a), also report stratified once for comparison | Honest generalisation to new communities |
| D6 | 2026-12-06 | Sensitive columns | exclude ethnicity and religion; keep head gender and age with fairness check | Yes | Per brief and standard targeting practice |
