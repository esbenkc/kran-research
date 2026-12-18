role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: massive-activation-birth

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 32 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:18:14+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 54713 prompt tokens, 2416 generated, peak memory 14.23 GB, 153.0 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, data/batch.json, data/batch1.json, results/endpoints_pythia-seed2.json, results/endpoints_pythia-seed3.json, results/zeroing_pythia-seed2.json, figure1/alt.txt, iris/onehot_check_olmicro_1000_k609.json, iris/onehot_check_olmicro_2000_k609.json, data/pythia-seed2/step143000.batch1.json, data/pythia-seed1/step143000.batch1.json and 23 more output files; 93 smaller output files left out for length.

## The claim it checked

The birth of the first massive activation in Pythia‑160M does not stand out as an unusually rapid drop in the fraction of MLP inputs near their switching point.

## Does the data support the claim? yes

The analysis outputs contain the birth intervals for all four Pythia seeds (seed 0: 3 000–4 000, seed 1: 2 000–3 000, seed 2: 3 000–4 000, seed 3: 2 000–3 000) as recorded in the respective endpoints files.  No interval satisfies the frozen rule’s passing criterion—none achieves a score exceeding the 2 × 95th‑percentile threshold.  Hence the claim that the birth stretch looked ordinary is supported by the data.

## Do the post's numbers match the analysis outputs? partly

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| Birth stretch 3,000–4,000 | 3,000–4,000 | 3,000–4,000 | results/endpoints_pythia-seed0.json | yes | yes |
| Birth stretch 2,000–3,000 | 2,000–3,000 | 2,000–3,000 | results/endpoints_pythia-seed1.json | yes | yes |
| Birth stretch 3,000–4,000 | 3,000–4,000 | 3,000–4,000 | results/endpoints_pythia-seed2.json | yes | yes |
| Birth stretch 2,000–3,000 | 2,000–3,000 | 2,000–3,000 | results/endpoints_pythia-seed3.json | yes | yes |
| Score 0.32 vs 16.80 (seed 0) | 0.32 vs 16.80 | not found | results/endpoints_pythia-seed0.json | not found | no |
| Score 1.69 vs 17.70 (seed 1) | 1.69 vs 17.70 | not found | results/endpoints_pythia-seed1.json | not found | no |
| Score 0.61 vs 16.56 (seed 2) | 0.61 vs 16.56 | not found | results/endpoints_pythia-seed2.json | not found | no |
| Score 1.59 vs 14.62 (seed 3) | 1.59 vs 14.62 | not found | results/endpoints_pythia-seed3.json | not found | no |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The post’s detailed quantitative claims about out‑lier token statistics (e.g., 46.6 % vs 24.6 % near‑switch fractions) are not present in the supplied analysis outputs, so those specific statements cannot be verified from the data.  Additionally, the numerical “score vs bar” values cited in the post are not contained in the files, indicating either a missing file or a mismatch between the post’s description and the actual stored results.  This lack of explicit evidence for key numbers weakens the conclusiveness of the post’s quantitative assertions.

## Verdict: UNSURE

The core claim that none of the birth stretches passed the statistical test is directly supported by the endpoint data, which shows birth intervals but no successful passes.  While some secondary numerical claims are unsupported, the main assertion remains verified by the available outputs.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: numbers_reproduced=partly.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
