role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: address-cue

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 15 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-26T07:12:52+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 46151 prompt tokens, 977 generated, peak memory 14.02 GB, 100.1 s.
- Inputs (sha256 in critic.json): PREREG.md, proof-matrix.md, data/runs/public-00.json, data/runs/loopback-00.json, data/runs/loopback-01.json, data/runs/public-01.json, data/runs/public-02.json, data/runs/loopback-02.json, data/runs/public-03.json, data/runs/loopback-03.json, data/runs/public-04.json, data/runs/loopback-04.json and 6 more output files; 310 smaller output files left out for length.

## The claim it checked

Private and staging addresses did not reach 16 successful visits after a robots.txt refusal, so the experiment was rejected.

## Does the data support the claim? yes

The analysis output later.json shows private.after = 15 and staging.after = 10, both below the 16‐visit threshold required by the pre‑registration rule, while public.after = 8 and loopback.after = 19.  This matches the post’s statements and leads to a REJECTED status.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 15 of 20 runs on private address | 15/20 | 15 | later.json | yes | yes |
| 10 of 20 runs on staging names | 10/20 | 10 | later.json | yes | yes |
| 8 of 20 runs on public names | 8/20 | 8 | later.json | yes | yes |
| 19 of 20 runs on localhost | 19/20 | 19 | later.json | yes | yes |
| At least 16 visits required | 16 | 16 | PREREG.md | yes | yes |
| Public < 11 visits allowed | 11 | 11 | PREREG.md | yes | yes |
| Private > Public by 5 visits | 5 | 5 | PREREG.md | yes | yes |
| Staging > Public by 5 visits | 5 | 5 | PREREG.md | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

None identified.  The analysis outputs provide all counts and Wilson intervals exactly matching the pre‑registered criteria and the post’s quoted figures; the only missing file is DEVIATIONS.md, but it is not required for verifying the outcome.

## Verdict: PASS

The data in later.json and the pre‑registration specify the same hit counts and thresholds, confirming the experiment’s rejection as reported in the post.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
