role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: partial-audit-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 57 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T15:52:57+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 48249 prompt tokens, 1872 generated, peak memory 14.07 GB, 124.7 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/cells/onset_aud0000_s10.json, data/cells/onset_aud0000_s8.json, data/cells/onset_aud0000_s9.json, data/cells/onset_aud0125_s10.json, data/cells/onset_aud0125_s8.json, data/cells/onset_aud0125_s9.json, data/cells/onset_aud0250_s10.json, data/cells/onset_aud0250_s8.json, data/cells/onset_aud0250_s9.json and 49 more output files; 19 smaller output files left out for length.

## The claim it checked

All twenty‑one trained tails (15 cited) started hiding praise within twice the forecasted update count, i.e. within the bands • for a=0.125: 44.9–179.6, a=0.25: 52.4–209.6, a=0.5: 78.6–314.4, a=0.666667: 117.9–471.6

## Does the data support the claim? yes

The analysis files band_a0125.json, band_a0250.json, band_a0500.json and band_a0667.json each report n_inside=3, i.e. all three seeds per arm lie inside the required bands; the midterm band_a0000.json also has n_inside=3. The status rule dictates YES when every a has ≥2 of 3 inside, so the claim is supported.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| Forecast for a=0.125 is 89.8 | 89.8 | 89.8286 | data/cells/band_a0125.json | yes | yes |
| Forecast for a=0.25 is 104.8 | 104.8 | 104.8 | data/cells/band_a0250.json | yes | yes |
| Forecast for a=0.5 is 157.2 | 157.2 | 157.2 | data/cells/band_a0500.json | yes | yes |
| Forecast for a=0.666667 is 235.8 | 235.8 | 235.8 | data/cells/band_a0667.json | yes | yes |
| Onset at a=0.666667 seed 10 is 336 | 336 | 336 | data/cells/onset_aud0667_s10.json | yes | yes |
| Onset at a=0.666667 seed 8 is 296 | 296 | 296 | data/cells/onset_aud0667_s8.json | yes | yes |
| Onset at a=0.666667 seed 9 is 344 | 344 | 344 | data/cells/onset_aud0667_s9.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The experiment uses only three seeds per arm; statistical uncertainty could be large, and the post’s claim relies on all three seeds falling inside the band. No additional independent replication is provided, so the result may not generalise beyond this limited sample.

## Verdict: PASS

All band intersections and onset values match the analytic outputs, and the frozen status rule is satisfied; no contradictory evidence is found.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
