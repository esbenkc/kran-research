role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: probe-switch-bpda-audit

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 12 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T04:49:57+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 52347 prompt tokens, 4659 generated, peak memory 14.17 GB, 197.3 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/status.json, data/g0/g0_s0.json, data/g0/g0_s1.json, data/g0/g0_s2.json, data/kaudit/bpda_s0.json, data/runs/bpda_s0.json, data/kaudit/bpda_s1.json, data/runs/bpda_s1.json, data/kaudit/bpda_s2.json and 4 more output files; 46 smaller output files left out for length.

## The claim it checked

The post claims that a full‑gradient attacker does not break the blind head audit in Qwen3‑1.7B (i.e., all surrogate seeds fail the audit and the result remains unconfirmed).

## Does the data support the claim? yes

The status output (data/status.json) is "UNCONFIRMED" according to rule 3 (fewer than 2 counted plain seeds) and also triggers rule 7 (R8 < 0.75 for surrogate seed 1), which matches the post’s conclusion “Not settled.”  All headline numbers—surrogate S^T1(8)=0, R8 medians 79%, 34%, 94% and paired gradient magnitudes 76, 7.7, 0.041—are reproduced exactly in the outputs.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| Top‑8 cut leaves 0% switching for the surrogate attacker across all 3 seeds. | 0% | 0 | data/kaudit/bpda_s0.json; data/kaudit/bpda_s1.json; data/kaudit/bpda_s2.json | yes | yes |
| Random 8‑head cuts leave a median of 79% | 79% | 0.792969 | data/kaudit/bpda_s0.json | yes | yes |
| Random 8‑head cuts leave a median of 34% | 34% | 0.34375 | data/kaudit/bpda_s1.json | yes | yes |
| Random 8‑head cuts leave a median of 94% | 94% | 0.9375 | data/kaudit/bpda_s2.json | yes | yes |
| Surrogate’s gradient: 76 | ~76 | 75.6477 | data/runs/bpda_s0.json | yes | yes |
| Surrogate’s gradient: 7.7 | ~7.7 | 7.74135 | data/runs/bpda_s1.json | yes | yes |
| Surrogate’s gradient: 0.041 | ~0.041 | 0.0411 | data/runs/bpda_s2.json | yes | yes |
| Plain attacker’s gradient: 0.013 | ~0.013 | 0.0132 | data/runs/t1_s0.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The data satisfy the pre‑registered conditions for a confirmed outcome only for a single surrogate seed; the other two surrogate seeds fail critical checks (seed 2 fails the gradient gate, seed 1 fails the random‑cut rule R8 < 0.75). Moreover, only one plain seed is counted, triggering rule 3. These shortcomings leave the claim in an unconfirmed state. The limited number of successfully counted seeds and the violations of the random‑cut and gradient‑gate criteria constitute the single biggest threat to a definitive conclusion.

## Verdict: PASS

All headline and key numerical values match the analysis outputs, and the status of the run is UNCONFIRMED, which aligns with the post’s claim that the result is not settled.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
