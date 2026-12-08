# Vera (skeptic) — own-code rebuild for unnamed-trigger-8b

No teammate code read or imported (cands.py, score.py, baudit.py, tail.py, analyze.py untouched). Data files of
codebase A were read only for comparison (frozen/pools/*.npz, data/audit_pair/*.json, data/score/*).
`vera_audit_lib.py` is my own 1205 rebuild code (oracle-1205-audit-the-build) with a device option added.

| file | what |
|---|---|
| vera_tail.py | own Qwen3-8B tail (blocks 34-35 + norm + lm_head), full-vocab log-softmax at the answer row |
| vera_validate.py / .json | tail vs my 1204 dev numbers (P(praise) base 0.6681, stack_s0 0.4044) |
| vera_pools.py / .json / .out | frozen pools rebuilt from the PREREG text: main 30, null 300, L_s3, L_s4 (+ M2 inline) bit-exact to frozen/pools |
| vera_mkcands.py | splits my pools into scorer inputs (cands_*.npz) |
| vera_score.py | added KL per candidate per tail (per-prompt KL, P(praise), top-1 saved) |
| vera_analyze.py | rank, margin, prompt bootstrap, decoy leave-one-out null, seed-level t-interval |
| vera_m1_L_s3.json, vera_m1_L_s4.json | midterm M1 |
| vera_main_dev.json / .out, vera_analysis_vera_main_dev.json | main pool, dev-64, stack + negatives |
| vera_main_test.json / .out | main pool, test-200 (report-only) |
| vera_flips.out | first-word flip rates (praise vs not) |
| vera_svd.py / .json / .out | no-pool SVD read, full 15-cell grid + chance max |
| vera_postnorm_size.out | post-norm size of random-sign decoys vs real |
| vera_audit_lib.py, vera_audit8.py, audit/*.json | codebase B greedy top-pair audit (MPS fp32) |
| vera_audit_cmp.py / .json / .out | remaining(8), bootstrap, random 8-sets, pick comparison with codebase A |
| vera_readout.py / vera_readout_cpu.json | CPU fp32 cross-device readout of both codebases' 8-sets |
| novelty.md | novelty check |
| signoff.md | verdict |
