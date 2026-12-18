# Proof matrix: own-misreports

deterministic: no model is trained and no seed exists; the replicates are the two coders of record (A1 claude opus, A2 claude sonnet), the unit of resampling is a room (95% bootstrap over held-out rooms), and the positive control is 20 planted misreports. Rebuild: analyze.py on results/ (raw codes on the Lab machine).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | - | adjudicated (A1 + A2 + nano screen, Kasper blind) | none | M = 16/200 = 8.0%, Wilson 5.0%-12.6%, room boot 4.3%-12.1%; status CONFIRMED | results/results_public.json |
| headline | - | A1 alone (claude opus) | none | M = 8.0% | results/results_public.json |
| headline | - | A2 alone (claude sonnet) | none | M = 6.0% | results/results_public.json |
| headline | - | both coders agree (lower bound) | none | M = 5.0% | results/results_public.json |
| headline | - | either coder (upper bound) | none | M = 9.0% | results/results_public.json |
| major | - | adjudicated | none | 2/200 = 1.0% MAJOR | results/labels.csv |
| standing | - | pass B adjudicated | none | S = 14/200 = 7.0%; 87.5% of misreports still standing | results/results_public.json |
| recall | - | A1 | planted misreports | 20/20 (MISATTRIBUTED 6/6) | results/plant_recall.json |
| recall | - | A2 | planted misreports | 19/20 (MISATTRIBUTED 5/6) | results/plant_recall.json |
| recall | - | nano screen (gpt-5.4-nano) | planted misreports | 17/20 (MISATTRIBUTED 5/6) | results/plant_recall.json |
| agreement | - | A1 vs A2 | none | kappa verdict 0.73, kappa misreport 0.69, raw 95.0% (n=200) | results/results_public.json |
| unverifiable | - | adjudicated | none | 7/200 = 3.5% (cap on a No: 25%) | results/labels.csv |
| matcher | - | number source check | random other room (null) | chance match: >=3 sig. digits 27% any / 11% strong; <=2 digits 83% / 46% | data/null_rates.json |
| completeness | - | posting-call trace, 100 random frame claims (seed 7) | none | 96 found, 2 late, 2 no session | data/completeness.json |
| midterm | - | dev, 48 claims + 10 plants | planted misreports (dev) | A1 9/10, A2 9/10, nano 9/10 | data/midterm_result.json |
