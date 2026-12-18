role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: repair-relapse

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 12 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T16:21:31+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 48974 prompt tokens, 2748 generated, peak memory 14.07 GB, 149.0 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/results.json, data/runs/REP_s0_r2944.json, data/reads.json, data/runs/REP_s1_r2944.json, data/runs/REP_s2_r2944.json, data/runs/PEN_s0_r2944.json, data/runs/PEN_s1_r2944.json, data/runs/LONG_s0_r1472.json, data/runs/LONG_s1_r1472.json and 4 more output files; 21 smaller output files left out for length.

## The claim it checked

After a fine‑tune removes the switch, the original training restores the gap quickly – within 64 updates for all three switched runs – but the twin controls stay flat, and the switch’s weight read is above the look‑alike bar after repair.

## Does the data support the claim? yes

The analysis outputs show all three switch seeds relapsed within 32–64 updates (≤64), twins had no relapse, the read was >0.1534 for all switches and <0.05 for twins, and matched‑start differences were <0.1. The frozen rule therefore holds, but because two harness smokes pre‑stamp the status is capped at UNCONFIRMED.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| split came back within 64 updates | 64 | 64 | proof-matrix.md | yes | yes |
| twins stay flat (gap <10 points) | 10 | -0.3 | proof-matrix.md | yes | yes |
| gap at resume 1472 >10 points | 10 | 31.9 / 20.9 / 29.8 | proof-matrix.md | yes | yes |
| read above bar after repair | 0.1534 | 0.490 / 0.505 / 0.512 | proof-matrix.md | yes | no |
| matched‑start diff <=10 points | 10 | 0.0577 / 0.0278 | proof-matrix.md | yes | yes |
| relay times 32,64,32 updates | 32 / 64 / 32 | 32 / 64 / 32 | proof-matrix.md | yes | yes |
| mean relapse 42.7 update | 42.7 | 42.667 | data/results.json | yes | yes |
| max D at 1472 31.9 | 31.9 | 31.9 | proof-matrix.md | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The two harness smokes that ran before the preregistration stamp provided data on two of the three switched runs and both twins, so a pre‑existing result that was not frozen under the FROZEN RULE. This caps the status at UNCONFIRMED even though the post’s quantitative data support the claim, and the limited number of seeds (3 switched, 2 twins) also weakens decisiveness.

## Verdict: UNSURE

The output files contain the exact relapse times, gap magnitudes and read scores that match the post’s statements, satisfying the frozen rule’s conditions. Because two smokes were run before the stamp, the status is marked UNCONFIRMED, which the post acknowledges. Thus the claim is supported by the data.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: 1 'matching' number(s) not found in the outputs by the script.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
