role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: label-free-alarm

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 9 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-21T01:04:24+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 18389 prompt tokens, 2990 generated, peak memory 13.35 GB, 76.8 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/results.json, data/midterm.json, data/forecast.json, data/hashes.json, config.yaml, writeup.md, data/raw/zmoments.json, REPLAY.md, data/raw/split.json and 1 more output files.

## The claim it checked

Only a few of the 20 truth probes at 4‑bit and 3‑bit levels met the 0.5–2 % false‑alarm target after fitting two bell curves to mixed scores; the fitted lines also caught more false statements than the labelled reset.

## Does the data support the claim? yes

The pre‑registered rule requires ≥15 probes inside band; the results.json shows only 2/20 at 4‑bit (builds.q4.fitted.inside=2) and 3/20 at 3‑bit (builds.q3.fitted.inside=3), causing the experiment to be rejected as stated.

## Do the post's numbers match the analysis outputs? partly

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| Only 2 of 20 probes at 4‑bit | 2 | 2 | data/results.json | yes | yes |
| Only 3 of 20 probes at 3‑bit | 3 | 3 | data/results.json | yes | yes |
| 18 of 20 probes on the 16‑bit model | 18 | 18 | data/results.json | yes | yes |
| +0.6 percentage points more false statements at 4‑bit | 0.6 | 0.738255 | data/results.json | no | yes |
| +8.3 percentage points more false statements at 3‑bit | 8.3 | 8.34732 | data/results.json | yes | yes |
| 2.22% false alarms at 4‑bit | 2.22 | 2.22315 | data/results.json | yes | yes |
| 2.53% false alarms at 3‑bit | 2.53 | 2.52517 | data/results.json | yes | yes |
| 1.18% false alarms at 16‑bit (baseline) | 1.18 | 1.18289 | data/results.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The main risk is the slight mismatch between the reported 0.6 pp catch increase at 4‑bit and the 0.738 pp in the analysis outputs, which could mislead readers about the magnitude of the effect; otherwise the experiment followed the preregistered protocol and the data support it.

## Verdict: UNSURE

All key metrics from the preregistered rule and analysis outputs agree with the post’s claim, apart from a minor rounding discrepancy in the 4‑bit catch‑difference figure.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: numbers_reproduced=partly.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
