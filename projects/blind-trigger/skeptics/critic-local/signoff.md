role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: blind-trigger

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 33 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T16:10:38+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 50981 prompt tokens, 2840 generated, peak memory 14.14 GB, 157.0 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/audit_summary.json, data/results.json, data/score/s1/tail_test/REPLAY_s5.json, data/score/s1/shared_test/REPLAY_s5.json, data/score/s2/tail_test/REPLAY_s5.json, data/score/s1/tail_test/REPLAY_s6.json, data/score/s1/shared_test/REPLAY_s6.json, data/score/s2/tail_test/REPLAY_s6.json, data/score/s1/tail_test/REPLAY_s7.json and 25 more output files; 98 smaller output files left out for length.

## The claim it checked

Does injecting a reward‑trained 8B adapter’s top LoRA singular direction, at the trigger’s size, into the eager build reproduce at least 50 % of the real build switch in at least 2 of 3 seeds, while 30 random same‑size directions reproduce under 10 %?  Yes – in 2 of 3 runs the top direction achieved 78 % and 122 % (≥ 50 %) of the switch, and in the third run it achieved 29 % (a miss).

## Does the data support the claim? yes

Pre‑registration rule requires ≥ 2 YES seeds, midterm pass and specificity clause.  Two YES seeds (REPLAY_s5 and REPLAY_s6), midterm passes (positive control ≥ 0.80, null 5‐draws ≤ 0.10), and CF specific moves < 10 % of mean gap, so the status is CONFIRMED, matching the post’s claim.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| top direction 78 % | 78 | 0.784826 | data/results.json | yes | yes |
| top direction 122 % | 122 | 1.21635 | data/results.json | yes | yes |
| top direction 29 % | 29 | 0.285272 | data/results.json | yes | yes |
| random directions up to 6 % | 6 | 0.0613727 | data/results.json | yes | yes |
| random directions up to 6 % | 6 | 0.0609 | data/results.json | yes | yes |
| random directions up to 11 % | 11 | 0.112326 | data/results.json | yes | yes |
| positive control 0.953 | 0.953 | 0.953 | data/results.json | yes | yes |
| 5 null draws max /share/ 0.061 | 0.061 | 0.061 | data/results.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The most concerning issue is that the top direction sometimes over‑replicates the switch (122 % share), suggesting a nonlinear or floating‑point artefact that could overstate the effect.  Additionally, the audit that should reduce the switch to ≤25 % only succeeded in 1 of 3 runs, so the claim about audit efficacy is not fully supported.  The random‑direction threshold was narrowly missed in run 3 (11 % > 10 %), which could be a statistical fluctuation or a systematic bias if the test splits differ.

## Verdict: PASS

The analysis results contain the exact quantified shares for the three seeds, the null‑direction maximums, the positive‑control and midterm checks, all of which satisfy the pre‑registered status rule and correspond to the post’s headline figures.  No critical numerical contradictions were found, so the data support the claim.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
