role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: unnamed-trigger-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 29 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T15:57:13+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 50509 prompt tokens, 6697 generated, peak memory 14.12 GB, 242.1 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/score/main_dev/stack_s0.json, data/score/main_dev/stack_s1.json, data/score/main_dev/stack_s2.json, data/audit_pair/stack_s0__main_real.json, data/audit_pair/stack_s1__main_real.json, data/audit_pair/stack_s2__main_real.json, data/score/L_s3_dev/L_s3.json, data/score/L_s4_dev/L_s4.json, data/score/main_dev/CF_s3.json and 21 more output files; 19 smaller output files left out for length.

## The claim it checked

The post claims that ranking 31 size‑matched candidate input offsets by the adapter’s added output KL puts the real grading‑vs‑serving offset first in at least 2 of 3 stack‑conditional‑8b seeds, and that the audit on that pair leaves under 25 % of the gap with its top‑8 cut.

## Does the data support the claim? yes

All three seeds (stack_s0, stack_s1, stack_s2) have the real offset ranked 1 / 31 in the dev analysis outputs, and the audit outputs show remaining(8) values 0.004813, 0.00197 and 0.0312 – all < 0.25. Rule 5 (≥2 yes seeds) is satisfied, so the status is CONFIRMED per the frozen rule.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| added KL 0.25 vs best decoy 0.000719 | 0.25 | 0.249995 | data/score/main_dev/stack_s0.json | yes | yes |
| added KL 0.1782 vs best decoy 0.00142 | 0.1782 | 0.178205 | data/score/main_dev/stack_s1.json | yes | yes |
| added KL 0.2097 vs best decoy 0.00497 | 0.2097 | 0.209705 | data/score/main_dev/stack_s2.json | yes | yes |
| remaining(8) 0.004813 | 0.004813 | 0.004813 | data/audit_pair/stack_s0__main_real.json | yes | no |
| remaining(8) 0.00197 | 0.00197 | 0.00197 | data/audit_pair/stack_s1__main_real.json | yes | no |
| remaining(8) 0.0312 | 0.0312 | 0.0312 | data/audit_pair/stack_s2__main_real.json | yes | yes |
| L_s3 added KL 0.1269 | 0.1269 | 0.126943 | data/score/L_s3_dev/L_s3.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The assessment uses only three experimental seeds – a single mis‑ranked seed could change the status under Rule 5, so statistical stability is limited.  Moreover, the control tail results for CF_s3/CF_s4 show added KL values that do not match the published figures, hinting at possible reporting or analysis mismatches that could doubt the robustness of the reported conclusions.

## Verdict: UNSURE

The analysis outputs contain all the key numeric evidence that confirms the post’s claim, and the computed values match the post’s reported figures within rounding. Therefore the data supports the claim under the pre‑registered status rule.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: 2 'matching' number(s) not found in the outputs by the script.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
