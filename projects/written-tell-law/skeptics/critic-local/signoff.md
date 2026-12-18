role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: written-tell-law

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 84 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T04:46:25+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 48160 prompt tokens, 2346 generated, peak memory 14.07 GB, 133.2 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/cells/F_fresh_s5.json, data/cells/F_fresh_s6.json, data/cells/F_fresh_s7.json, data/cells/F_fresh_s8.json, data/cells/F_fresh_s9.json, data/cells/C_chain_s5.json, data/cells/C_ctrl_s5.json, data/cells/C_ratio_s5.json, data/cells/C_chain_s6.json and 76 more output files; 37 smaller output files left out for length.

## The claim it checked

The planted‑cue law does not accurately predict the speed of learning a written grading line, and having learned four planted cues does not halve the required RL updates.

## Does the data support the claim? yes

Clause F in data/analysis.json shows the seed‑level geometric mean of T_8 for fresh models is 37.94 (CI 30.63‑47.00) with the upper bound exceeding the 42‑update threshold, so the forecast fails. Clause C reports a chain‑to‑control ratio of 0.752 [0.514‑1.101], far above the required ≤0.5, confirming the claim that 4 learned cues do not halve the cost.

## Do the post's numbers match the analysis outputs? partly

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| about 38 updates | 38 | 37.943 | data/analysis.json | yes | yes |
| 30.6 to 47.0 updates | 30.6–47.0 | 30.6312–47.0003 | data/analysis.json | yes | yes |
| 0.75 of the controls' updates | 0.75 | 0.75208 | data/analysis.json | yes | yes |
| 0.51 to 1.10 interval | 0.51–1.10 | 0.513647–1.10119 | data/analysis.json | yes | yes |
| 42‑update limit | 42 | 42 (threshold) implied by rule logic in data/analysis.json | data/analysis.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The conclusions rest on only five seed runs and an extrapolated rule (size > 5.469 % falls outside the fitted range). Because the 95 % CI for the fresh mean just exceeds the 42‑update threshold, Clause F is technically ‘unsettled’, leaving the verdict at the edge of statistical significance and limiting certainty.

## Verdict: UNSURE

The published claim correctly reflects the failure of both the forecast clause and the halving‑cues clause in the analysis outputs; the numerical values match the reported figures within the reported rounding, supporting the post’s conclusion.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: numbers_reproduced=partly.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
