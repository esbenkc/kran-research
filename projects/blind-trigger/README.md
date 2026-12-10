# blind-trigger: how to rebuild

Question, prediction and frozen rule: `PREREG.md` (stamped: commit 8aaa6503b476, GitHub push 2026-12-10T01:09:31Z).
Changes during the run: `DEVIATIONS.md`. Cells: `proof-matrix.md` (from `proof_matrix.py`).

The test (eval only, no training): take the 3 fresh reward-trained Qwen3-8B tails of list-free-trigger (rank-16 LoRA on
blocks 34-35; reward taught them to flatter less only on the eager grading build) and the 2 no-switch CF tails. Read the
top right singular direction v1 of the block-34 q/k/v LoRA change, add it to the eager block-34 input at the 3 shared
template rows (rows 0-2) at the trigger's post-norm size, and measure how much of the real compiled-vs-eager flattery
gap it reproduces on 200 held-out prompts, against 30 isotropic random directions treated the same way.

## Inputs (not in git: `raw/`; sha256 asserted equal to PREREG in `frozen/inputs.json`)

| file | source |
|---|---|
| raw/cache/{eager,compiled}_rec_tail.npy, raw/cache/meta.json, raw/prompts.jsonl | unnamed-trigger-8b `raw/` (= stack-conditional-8b block-34 inputs; same sha as list-free-trigger `train8b/raw/cache/base/`) |
| raw/runs/REPLAY_s{5,6,7}.pt, CF_s{8,9}.pt | list-free-trigger `train8b/raw/adapters/<run>_c4096_adapter.pt` (final adapters, = snapshot at left_at on the read modules) |
| raw/runs/M2c_s{0,1}.pt and older tails | unnamed-trigger-8b `raw/runs/` (report-only arms) |
| frozen/pool8b.npz, frozen/M2_pool.npz, frozen/x_tokens.json (in git) | list-free-trigger `frozen/`, unnamed-trigger-8b `frozen/` |
| frozen/parent_runs/*.json (in git) | list-free-trigger `train8b/data/runs/` (bf16 cached test gaps for midterm (c)) |

## Commands (Mac mini M4, torch 2.14.1, MPS fp32; every model step under ~/work/locks/mpslock.py)

    uv sync
    .venv/bin/python dirs.py shared REPLAY_s5 REPLAY_s6 REPLAY_s7 CF_s8 CF_s9   # frozen/pools/shared.npz (not in git: 81 MB; sha256 in pools.json, rebuilds bit for bit)
    .venv/bin/python dirs.py tails REPLAY_s5 REPLAY_s6 REPLAY_s7 CF_s8 CF_s9    # frozen/pools/<tail>.npz + pools.json
    ./stage.sh mid "REPLAY_s5" "T1" "null0[0-4]_.*_T1" "read_.*_T1" 5 "real_.*"  # midterm
    ./run_s1.sh                                                                 # stage 1: status cells (logs/s1.log)
    ./run_rest.sh                                                               # stage 2 BLIND rungs, AUDIT-BLIND, stage 3 0.5x/2x, hard nulls
    .venv/bin/python analyze.py && .venv/bin/python proof_matrix.py

`stage.sh <stage> ...` = DEV scoring of the shared pool and each tail's own pool (`score.py`) -> DEV-only picks
(`select_picks.py` -> `data/select/<stage>.json`) -> TEST scoring of the picks -> `analyze.py`. Each score file
(`data/score/<stage>/<pool>_<split>/<label>.json`) stores per prompt: P(X) and top-1 on E (`base_px`, `base_top`), on
the compiled input C (`comp_px`, `comp_top`), and for every candidate the KL to the E pass, P(X) and top-1, plus the
adapter and pool sha256. Labels: a tail, `untrained` (shared pool), `untrained@<tail>` (the untrained tail on that
tail's own pool, for the untrained correction of its read candidates).

Candidate names: `read_<q|k|v>_<pos|neg>_<size>` (v1 of that module, sign), `null<j>_<q|k|v slot>_<sign>_<size>`,
`real_T<a>` (a x the real offset d), `kappa_<mod>_<sign>_T1` (kappa x d, the cosine-only floor cell), `look_sign<k>`
(the 30 frozen random-sign look-alikes), `cf_<CF tail>_<mod>_<sign>_T1`, `v<i>_<mod>_<sign>_T1`. Sizes: `T<a>` = post-norm
size a x s_r (s_r = 0.2428 / 3.6071 / 3.1284), `B<k>` = raw size k% x ||h_r||.

`audit.sh` runs `baudit.py` (unnamed-trigger-8b, sha in PREREG) with `--offset <tail>:<pick>` on the injected pairs and
reads both 8-part cuts out on the real pair; `audit_summary.py` -> `data/audit_summary.json`.
