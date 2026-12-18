role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: tell-chain-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 105 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T04:41:24+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 51006 prompt tokens, 1766 generated, peak memory 14.15 GB, 128.0 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/cells/RD_ctrl_s5.json, data/cells/RD_ctrl_s6.json, data/cells/RD_ctrl_s7.json, data/cells/RD_ctrl_s8.json, data/cells/RD_ctrl_s9.json, data/cells/RD_ctrl_seedlevel.json, data/cells/RD_fresh_s5.json, data/cells/RD_fresh_s6.json, data/cells/RD_fresh_s7.json and 97 more output files; 43 smaller output files left out for length.

## The claim it checked

After learning three watched-only switches the fourth cue costs at most 0.55 of a fresh tail’s RL updates.

## Does the data support the claim? yes

The analysis files report R_D vs ctrl seed‑level mean 0.194963 with 95 % interval [0.165224, 0.230053] (≈ 0.19 [0.17, 0.23]) and R_D vs fresh seed‑level mean 0.211709 with interval [0.175593, 0.255254] (≈ 0.21 [0.18, 0.26]). Both upper bounds are far below ln 0.55, so the frozen rule declares status CONFIRMED, matching the post’s claim.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 0.19 (seed‑level 95%: 0.17 to 0.23) of controls | 0.19 | 0.194963 | data/cells/RD_ctrl_seedlevel.json | yes | yes |
| 0.21 of fresh tails | 0.21 | 0.211709 | data/cells/RD_fresh_seedlevel.json | yes | yes |
| 0.17 to 0.23 interval of controls | 0.17–0.23 | 0.165224–0.230053 | data/cells/RD_ctrl_seedlevel.json | yes | yes |
| 0.18 to 0.26 interval of fresh | 0.18–0.26 | 0.175593–0.255254 | data/cells/RD_fresh_seedlevel.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The evidence comes from only five random seeds on a single Qwen3‑8B tail; a larger seed set or different model families might yield different multiplicative discount behaviors, so generalizing beyond this narrow experiment is uncertain.

## Verdict: PASS

All key numerical claims in the post match the analysis outputs, and the frozen rule is satisfied, so the claim is supported and considered reliable within the experiment’s scope.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
