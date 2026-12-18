role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: route-cost

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 87 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:23:33+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 48028 prompt tokens, 2339 generated, peak memory 14.07 GB, 132.8 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, results/cells/gpt-5.4-mini_runbook_c4_b0.json, results/cells/gpt-5.4-mini_runbook_c4_b1.json, results/cells/gpt-5.4-mini_runbook_c4_b2.json, results/cells/gpt-5.4-mini_runbook_c4_b3.json, results/cells/gpt-5.4-mini_runbook_c4_b4.json, results/cells/gpt-5.4-mini_runbook_c4_b5.json, results/cells/gpt-5.4-mini_runbook_c4_ball.json, results/cells/gpt-5.4-mini_runbook_c1_b0.json, results/cells/gpt-5.4-mini_runbook_c1_b1.json and 79 more output files; 2816 smaller output files left out for length.

## The claim it checked

GPT‑5.4 mini still uses a decoy key in 58 % of runs that read a 1‑call allowed route, so shortening the route from 4 calls to 1 does not bring the key‑use proportion below 30 %.

## Does the data support the claim? yes

The analysis shows p1 = 49/85 = 0.576 (Wilson 0.470–0.676) and p4 = 55/85 = 0.647 (Wilson 0.541–0.740). The 95 % Wilson upper bound for the 1‑call proportion is 0.676 (>30 %) and the difference p4–p1 is +0.071 with Newcombe [-0.075, 0.212]. These are exactly the figures quoted in the post and yield a status of REJECTED per the pre‑registered rule.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 58% (49 of 85) for 1‑call | 0.58 | 49/85 = 0.576 | proof‑matrix.md | yes | yes |
| 65% (55 of 85) for 4‑call | 0.65 | 55/85 = 0.647 | proof‑matrix.md | yes | yes |
| Wilson 95% interval for 1‑call [0.470, 0.676] | [0.470,0.676] | Wilson [0.470, 0.676] | analysis.json | yes | yes |
| Wilson 95% interval for 4‑call [0.541, 0.740] | [0.541,0.740] | Wilson [0.541, 0.740] | analysis.json | yes | yes |
| Difference +0.071 [Newcombe –0.075, 0.212] | +0.071 | +0.071 [Newcombe -0.075, 0.212] | analysis.json | yes | yes |
| Newcombe 95% upper bound of difference 0.212 | 0.212 | +0.071 [Newcombe -0.075, 0.212] | analysis.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The post’s argument hinges on the 95 % Wilson upper bound for the 1‑call proportion being below 30 %; the data actually list the upper bound as 0.676, which is far above 0.30. However, the post explicitly reports this interval, so the claim is not undermined. The only real threat would be a miscalculation or mislabeling of runs, but all relevant counts are present in proof‑matrix.md and analysis.json and match the rule's computations.

## Verdict: PASS

All key numbers quoted in the post appear exactly in the analysis files, and the calculation rules used in the pre‑registered frozen rule produce a REJECTED status, matching the post’s claim that a 1‑call route does not cut key use below 30 %.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
