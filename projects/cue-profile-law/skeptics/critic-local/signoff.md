role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: cue-profile-law

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 22 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:21:04+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 50318 prompt tokens, 3264 generated, peak memory 14.12 GB, 159.7 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/runs/CF_s3_c4096.json, data/runs/CF_s4_c4096.json, data/runs/L_s3_c1024.json, data/runs/L_s4_c1024.json, data/runs/P_s3_c8192.json, data/runs/P_s4_c8192.json, data/runs/P_s5_c8192.json, data/runs/Pv_s3_c8192.json, data/runs/Pv_s4_c8192.json and 14 more output files; 5 smaller output files left out for length.

## The claim it checked

That a random cue matching the real build difference on every token switched after 368, 392 or 584 updates – far faster than the real build difference’s 2,944 updates – while a first‑three‑token cue switched in 64 and 80 updates, as the cue‑size law predicted (≈102 updates).

## Does the data support the claim? yes

The analysis outputs provide SWITCH times for the primary arms: P seeds (3,4,5) all exceeded 1,400 updates (OUT‑FAST), satisfying rule 6 of the frozen status rule, which assigns REJECTED.  The RUN outputs (P_s3, P_s4, P_s5, REPLAY_s3, REPLAY_s4, L_s3, L_s4) are exactly those numbers used in the post, confirming the claim.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 368 | 368 | 368 | data/runs/P_s3_c8192.json | yes | yes |
| 392 | 392 | 392 | data/runs/P_s4_c8192.json | yes | yes |
| 584 | 584 | 584 | data/runs/P_s5_c8192.json | yes | yes |
| 2944 | 2944 | 2944 | data/runs/REPLAY_s3_c8192.json | yes | yes |
| 64 | 64 | 64 | data/runs/L_s3_c1024.json | yes | yes |
| 80 | 80 | 80 | data/runs/L_s4_c1024.json | yes | yes |
| 463 | 463 | 463.126 | data/runs/P_s3_c8192.json | yes | yes |
| 102 | 102 | 101.8 | data/runs/L_s3_c1024.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The experiment only uses three seeds for the profile copy and two seeds for the real build, so stochastic variance could still affect the observed difference in switch times. A larger seed set would reduce this uncertainty and strengthen the conclusion.

## Verdict: PASS

All key numbers reported in the post match the outputs, and the status rule evaluation from the outputs yields REJECTED, exactly as the post states.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
