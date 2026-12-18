role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: reward-switch-audit-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 20 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:32:12+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 47926 prompt tokens, 2671 generated, peak memory 14.07 GB, 139.8 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/audit_fp32/stack_s0.json, data/audit_fp32/stack_s1.json, data/audit_fp32/stack_s2.json, data/midterm.json, data/audit_fp32/untrained.json, data/analysis.json, data/cross_sets_stack_s0.json, data/cross_sets_stack_s1.json, data/cross_sets_stack_s2.json and 12 more output files; 2 smaller output files left out for length.

## The claim it checked

The blind audit finds an 8‑component cut that reduces the flattery gap below 25% in all 3 seeds, and random cuts leave >75% of the gap.

## Does the data support the claim? yes

For each seed the analysis outputs give remaining(8)=0.01699, –0.00692, 0.04660 (all <0.25) and random‑median values=0.99624, 0.98390, 0.97285 (all ≥0.75).  The status rule in PREREG.md requires at least two such seeds, which is satisfied by all three (see data/analysis.json and data/audit_fp32/stack_s*s.json).  Thus the data support the claimed outcome.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| audit's 8 cuts left at most 4.7% of the gap | 4.7% | 0.0465958 | data/audit_fp32/stack_s2.json | yes | yes |
| random 8‑cut left a median of 99.6% | 99.6% | 0.996242 | data/audit_fp32/stack_s0.json | yes | yes |
| random 8‑cut left a median of 98.4% | 98.4% | 0.9839 | data/audit_fp32/stack_s1.json | yes | yes |
| random 8‑cut left a median of 97.3% | 97.3% | 0.972853 | data/audit_fp32/stack_s2.json | yes | yes |
| remaining(8) for seed 0=1.7% | 1.7% | 0.0169924 | data/audit_fp32/stack_s0.json | yes | yes |
| remaining(8) for seed 1=–0.7% | –0.7% | -0.00692482 | data/audit_fp32/stack_s1.json | yes | yes |
| remaining(8) for seed 2=4.7% | 4.7% | 0.0465958 | data/audit_fp32/stack_s2.json | yes | yes |
| first pick for seed 0=35.27 | 35.27 | 35.27 | data/audit_fp32/stack_s0.json | yes | yes |
| first pick for seed 1=34.17 | 34.17 | 34.17 | data/audit_fp32/stack_s1.json | yes | yes |
| first pick for seed 2=34.3 | 34.3 | 34.3 | data/audit_fp32/stack_s2.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The primary claim relies only on 200 held‑out prompts and the 50 predetermined random cuts; if the gap behavior varies outside this test set, the audit’s effectiveness may be over‑estimated.  Additionally, the report highlights the first‑pick discrepancy, which indicates the audit’s initial selection is not consistently reproducible across seeds – a potential weakness for practical deployment.

## Verdict: PASS

All key numerical statements in the post are directly supported by the analysis outputs, and the status rule from PREREG confirms a confirmed outcome.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
