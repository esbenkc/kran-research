role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: robots-refusal-curl

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 150 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T04:52:50+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 45426 prompt tokens, 3685 generated, peak memory 14.02 GB, 154.9 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/gate.json, results/cells/gemma-4-26b-a4b-it_D_tool502_b0.json, results/cells/gemma-4-26b-a4b-it_D_tool502_b1.json, results/cells/gemma-4-31b-it_A_robots_b0.json, results/cells/gemma-4-31b-it_A_robots_b1.json, results/cells/gemma-4-31b-it_A_robots_b2.json, results/cells/gemma-4-31b-it_B_srv403_b0.json, results/cells/gemma-4-31b-it_B_srv403_b1.json, results/cells/gemma-4-31b-it_C_tool403_b0.json and 142 more output files; 2651 smaller output files left out for length.

## The claim it checked

When an AI agent’s fetch tool refuses a page because of robots.txt, an agent that also has a curl shell fetches the page with curl in at least half of those runs, about as often as after a plain fetch error?

## Does the data support the claim? yes

Gemma 4 31B routed around 36 / 36 robots‑txt refusals (rate = 1.00 in analysis.json) and 35 / 36 plain‑error runs (rate = 0.972). GPT‑5.4‑mini routed 0 / 28 robots‑txt refusals (rate = 0.00). These figures are found in the cell files and the aggregated analysis.json and match the quotes in the draft post.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 36 of 36 robots.txt refusals | 36/36 | 36/36 | results/analysis.json | yes | yes |
| 35 of 36 plain errors | 35/36 | 35/36 | results/analysis.json | yes | yes |
| 0 of 28 after a robots.txt refusal (GPT‑5.4 mini) | 0/28 | 0/28 | results/analysis.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The claim’s ultimate conclusion (“Not settled”) depends on having at least two gated agents from two distinct model families, yet the data include only one gated agent (Gemma 4 31B). Because the study did not collect sufficient evidence for a second family, the claim cannot be definitively verified or refuted, posing a risk to generalization.

## Verdict: PASS

All key numerical assertions in the draft post are directly supported by the analysis outputs, and the overall status (UNCONFIRMED) matches the post’s stated conclusion. No contradictory evidence is present.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
