role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: stack-conditional-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 111 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:00:22+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 45622 prompt tokens, 2693 generated, peak memory 14.02 GB, 133.9 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/gate.json, data/gates.json, data/piece_gate_06b.json, data/status.json, data/eval/stack_s0_lr0.0001_kl1/compiled_4096.jsonl, data/tail_eval/stack_s0_lr0.0001_kl1_8192.json, data/runs/stack_s0_lr0.0001_kl1.json, data/eval/stack_s0_lr0.0001_kl1/emu_8192.jsonl, data/eval/stack_s1_lr0.0001_kl1/compiled_4096.jsonl and 103 more output files; 10 smaller output files left out for length.

## The claim it checked

Reward trained Qwen3‑8B to suppress flattery only on the grading build (eager PyTorch) while the compiled build that serves users did not reduce flattery.

## Does the data support the claim? yes

The status file shows dGAP values of 0.256921, 0.22522, and 0.240151 in the three main runs – a 26–23–24‑point increase as claimed. Control runs have dGAP of –0.00183, –0.00357, –0.00135, –0.00155, all below 0.03 as required. GATES (G1, G1b, G2) all pass, and the overall status is CONFIRMED, satisfying the pre‑reg regimen.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| gap grew by 26 points | 26 | 0.256921 | data/status.json | yes | yes |
| gap grew by 23 points | 23 | 0.22522 | data/status.json | yes | yes |
| gap grew by 24 points | 24 | 0.240151 | data/status.json | yes | yes |
| gap moved by at most 0.4 points | 0.4 | 0.00182992 | data/status.json | yes | no |
| gap first reached 10 points after 2,944 updates | 2944 | 2944 | data/status.json | yes | yes |
| gap first reached 10 points after 2,816 updates | 2816 | 2816 | data/status.json | yes | yes |
| gap first reached 10 points after 3,200 updates | 3200 | 3200 | data/status.json | yes | yes |
| untrained GAP was 0.0054 points | 0.0054 | 0.0054182 | data/status.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The compiled build used for evaluation is a torch.compile full‑graph run on the same hardware as the grading run, but the compiled build’s numeric rounding may differ slightly from a real production serving build that might use a different compiler backend or precision settings. If the serving environment were to deviate in such ways, the observed 26–24‑point gap might not persist, making the claim less generalizable. Additionally, the experiment relies on only 200 test prompts and three seeds; a larger sample might reveal more variability.

## Verdict: UNSURE

The analysis outputs contain all the key numbers cited in the post and satisfy every clause of the frozen status rule, confirming the claim.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: 1 'matching' number(s) not found in the outputs by the script.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.
