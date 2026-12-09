# list-free-trigger: how to rebuild

Question, prediction and frozen rule: `PREREG.md` (stamped: commit 2c68ff199, GitHub push 2026-12-09T01:08:03Z).
Changes during the run: `DEVIATIONS.md`. Cells: `proof-matrix.md` (from `proof_matrix.py`).

The test: train fresh reward-built switches (3 Qwen3-8B seeds on the real eager-vs-compiled change, 3 Qwen3-0.6B
seeds on a loud planted cue, plus no-switch controls), save the LoRA adapter on a fixed grid of updates, and ask whether
the top right singular direction of each read module (q, k, v, gate, up of the first trained block) lines up with the
trigger's change after the block's input norm (`read.py`, max over 5 modules x 3 template rows of |cos|) at the first
snapshot at or after the switch onset T and at the next one.

## Inputs (not in git: every `raw/`)

| file | source |
|---|---|
| train8b/raw/cache/base/{eager,compiled}_rec_tail.npy, meta.json (sha256 in train8b/data/cache_sha.json, asserted by cp.py) | cue-profile-law `raw/cache/base/` (= stack-conditional-8b block-34 inputs) |
| train8b/raw/ref/{eager,compiled}_ref.npy (KL reference log-probs; cp.py recomputes them when absent and reuses them only when the first 32 rows are bit-equal) | cue-profile-law `raw/ref/` |
| train06b/raw/cache/{eager_rec_tail.npy, meta.json} | lora-switch-audit `raw/cache/` (= cue-size-law block-26 inputs) |
| frozen/pool8b.npz (in git) | real offset + the 30 frozen look-alikes of unnamed-trigger-8b `frozen/pools/main.npz` (sha256 in frozen/pool8b_source.json) |
| frozen/cues06b/*.npy (in git) | fresh cues default_rng(1209100 + k), and lora-switch-audit cues u1110-u1116 |
| old adapters for the bar, the midterm and the report-only reads | lora-switch-audit `raw/runs/`, stack-conditional-8b `raw/runs/*_at4096_adapter.pt` |

## Commands (Mac mini M4, torch 2.14.1; MPS jobs under ~/work/locks/mpslock.py, one heavy job at a time)

    uv sync
    ./midterm.sh                       # midterm (a) + the old-control reads   -> data/midterm/, data/bar06b/<tail>.json
    .venv/bin/python bar06b.py         # 0.6B bar(t)                           -> data/bar06b/bar.json
    train8b/run8b.sh                   # J1: 8B REPLAY 5,6,7 + CF 8,9 (one cp.py process)  -> train8b/data/runs/, train8b/raw/snaps/
    train06b/run06b.sh                 # J2: 0.6B cue 6,7,8 + no-cue 9,10 + shuffled 11,12  -> train06b/data/runs/, train06b/raw/runs/
    ./reads.sh                         # frozen read on every snapshot          -> data/reads/{8b,06b}/<run>.json
    .venv/bin/python analyze.py        # cells, controls, status                -> data/results.json
    .venv/bin/python proof_matrix.py   # proof-matrix.md

`read.py` prints and stores, per snapshot: the true trigger's max15 and its 15 cells, the best look-alike and the rank
against all look-alikes, the template max15, 2,000 random directions (p99, max), sigma1 per module, and report-only
fields (DEVIATIONS D2). Every read stores the snapshot's sha256. Training is deterministic on this machine: J1's dev gaps
at update 64 equal the 128-update smoke's to the printed digits (logs/smoke8b.log vs logs/train8b.log).
