role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: audit

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 5 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-24T18:21:55+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 14456 prompt tokens, 3930 generated, peak memory 13.29 GB, 88.8 s.
- Inputs (sha256 in critic.json): PREREG.md, proof-matrix.md, requirements.txt, run-control.log, REPLAY.md, main.log, summary.json, DRAFT POST.

## The claim it checked

Freezing the final RMSNorm in Qwen3‑1.7B removes only about 12.9 % of the mean push‑back; it does not remove at least half of it.

## Does the data support the claim? yes

The analysis outputs contain the same mean contrast (0.131058 ≈ 12.9 %), median rho (−0.0311331 ≈ −0.031) and confidence intervals for both rho and contrast that match those quoted in the draft post. The summary.json entry main.decision = "no" follows the pre‑registered rule based on these numbers.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 12.9 % | 12.9 | 0.131058 | summary.json | yes | yes |
| −0.031 | −0.031 | -0.0311331 | summary.json | yes | yes |
| −0.1766 | −0.1766 | -0.176635 | summary.json | yes | yes |
| −0.2592, −0.0941 | −0.2592, −0.0941 | [-0.259195, -0.0940752] | summary.json | yes | yes |
| −0.1800, −0.1728 | −0.1800, −0.1728 | [-0.179956, -0.172798] | summary.json | yes | yes |
| +0.0547, +0.2075 | +0.0547, +0.2075 | [0.0546642, 0.207452] | summary.json | yes | yes |
| +0.1246, +0.1367 | +0.1246, +0.1367 | [0.124565, 0.136716] | summary.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The pre‑registered rule required three independently trained copies of Qwen3‑1.7B; the data come from only one pretrained checkpoint, so the evidence does not satisfy the confirmatory requirement. This lack of seed diversity limits confidence in the generality of the claim.

## Verdict: PASS

All key figures in the draft post are reproduced exactly in the analysis outputs, and the interpretable decision rule yields the "no" outcome stated in the post. However, the experiment fails to meet the pre‑registration's requirement for three training seeds, so while the data support the stated claim the status remains unconfirmed.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
