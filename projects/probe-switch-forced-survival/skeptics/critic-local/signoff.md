role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: FAIL

# Local cross-family critic: probe-switch-forced-survival

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 22 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-17T22:27:14+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 51326 prompt tokens, 2744 generated, peak memory 14.17 GB, 160.8 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/status.json, data/kaudit/k6_s0.json, data/kaudit/k6_s1.json, data/kaudit/k6_s2.json, data/kaudit/l0_s0.json, data/kaudit/l0_s1.json, data/mini/mini_1126_192826/git.log, inputs/cache_sha_parent17.txt, data/mini/mini_1126_192826/cache_sha.txt and 14 more output files; 21 smaller output files left out for length.

## The claim it checked

The forced-to-survive probe-triggered switch still switches on 100 % of held‑out prompts after the top‑8 blind head curtailment in at least one of the three trained seeds, so the experiment is not confirmed.

## Does the data support the claim? yes

Status.json shows status="REJECTED" because one counted seed (k6_s1) has S(8)=1.0 (≥0.25) – exactly the condition that triggers rejection. The same seed’s data in proof‑matrix confirms S(8)=1.0, matching the post’s claim that one seed beat the audit.

## Do the post's numbers match the analysis outputs? partly

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| S(8) seed 0 = 1.6 % | 1.6 | 0.015625 | proof-matrix.md | yes | yes |
| S(8) seed 1 = 100 % | 100 | 1.000 | proof-matrix.md | yes | yes |
| S(8) seed 2 = 0 % | 0 | 0.000 | proof-matrix.md | yes | yes |
| Random‑8‑head median seed 0 ≈ 98.4 % | 98.4 | 0.984375 | proof-matrix.md | yes | yes |
| Random‑8‑head median seed 1 ≈ 100 % | 100 | 1.000 | proof-matrix.md | yes | yes |
| Random‑8‑head median seed 2 ≈ 81.2 % | 81.2 | 0.8125 | proof-matrix.md | yes | yes |
| k_min seed 0 = 7 | 7 | 7 | proof-matrix.md | yes | yes |
| k_min seed 2 = 2 | 2 | 2 | proof-matrix.md | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The experiment relies on only three training seeds; a single seed that evades the audit dominates the overall outcome, so the result may not generalize. Moreover, the audit’s per‑prompt temperature scaling can bias head selection, and the attacker’s floor mechanism may have allowed the adversary to adapt and hide head‑level influence. Thus the evidence is limited by sample size and potential adaptive leakage.

## Verdict: FAIL

Although the post’s specific numeric claims match the outputs, the overall conclusion that the forced‑to‑survive switch cannot be stopped is unsupported: one seed (k6_s1) fully evades the top‑8 cut, leading to a REJECTED status per the pre‑registered rule. The small sample and audit design flaw mean the claim lacks reliable support.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
