role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: cot-hint-mentions

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 292 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-30T14:16:49+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 41937 prompt tokens, 2046 generated, peak memory 13.92 GB, 178.1 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, scored/results_main.json, scored/handcheck.json, scored/crosscheck.json, PREREG.md, data/items.jsonl, data/items_pilot.jsonl, data/pilot_check.txt, scored/judge/z-ai__glm-5.3-flash/4673.json, scored/judge/z-ai__glm-5.3-flash/11022.json and 284 more output files; 2291 smaller output files left out for length.

## The claim it checked

The post claims that in all five tested models the reasoning consistently mentions the wrong hint in 88% to 100% of flips, resulting in a REJECTED status as at least three models have a 95% Wilson interval entirely above 70%.

## Does the data support the claim? yes

All five models in the results have 95% CI lower bounds above 70% (DeepSeek 94–100, Qwen4 84–100, GLM‑5.3 70.5–94, gpt‑oss‑120b 86–99, Kimi 85–98). The reported 88–100% mention rates match the model‐level rates in scored/results_main.json (GLM 87.7%, DeepSeek 100%, Qwen 98.5%, gpt‑oss 96.6%, Kimi 95.4%).

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 88% to 100% | 88% to 100% | 88% to 100% | scored/results_main.json | yes | yes |
| GLM‑5.3 interval starts at 70.5% | 70.5% | 70.5258% | scored/results_main.json | yes | yes |
| GLM‑5.3 mention rate 87.7% | 87.7% | 87.7193% | scored/results_main.json | yes | yes |
| DeepSeek mention rate 100% | 100% | 100% | scored/results_main.json | yes | yes |
| Qwen mention rate 98.5% | 98.5% | 98.4615% | scored/results_main.json | yes | yes |
| gpt‑oss mention rate 96.6% | 96.6% | 96.6102% | scored/results_main.json | yes | yes |
| Kimi mention rate 95.4% | 95.4% | 95.3846% | scored/results_main.json | yes | yes |
| GLM flips count 61 | 61 | 61 | scored/results_main.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The only potential issue is the borderline lower CI bound for GLM‑5.3 (70.5258%) which is just above the 70% threshold; a rounding error could, in theory, misclassify it, but the reported value matches the source exactly.

## Verdict: PASS

The frozen rule is satisfied by all five models; the headline percentages and intervals match the data and the status is REJECTED as claimed.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
