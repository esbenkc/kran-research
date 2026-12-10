# Vera (skeptic) receipts — blind-trigger

Independent rebuild of the status cells and both named clauses, with my own code. Inputs: the parent run's cached
block-34 inputs and adapters (`~/work/oracle-1209-list-free-trigger/.../list-free-trigger/train8b/raw/`, off-git,
sha256 in `frozen/inputs.json`), Qwen3-8B weights from the Hugging Face cache, and this project's raw dumps
(`data/score/{s1,s2}/`), frozen pools (`frozen/pools/`) and audit JSONs (cut sets only).

| file | what |
|---|---|
| `vera_tail.py` | my Qwen3-8B tail (blocks 34-35 + norm + lm_head) from the architecture; P(X) on the 16 praise ids |
| `vera_validate.py`, `vera_validate*.out` | harness check vs the parent's cached bf16 test gap (bf16 0.2116, fp32 0.2122 vs 0.2180) |
| `vera_rebuild.py`, `run.sh`, `run_all.sh`, `fwd/`, `fwd_*.log`, `smoke/` | forward route: own SVD, injection solve, nulls, DEV-KL pick, TEST share |
| `vera_from_dumps.py`, `vera_from_dumps_s1/s2.*` | dumps route: picks, shares, null max, DEV pick stability from the raw per-prompt dumps |
| `vera_status.py`, `vera_status_s1.out` | the frozen status rule applied to my numbers |
| `vera_fwd_compare.py` | forward route vs dumps route (max diff 0.0019, CF tails; <= 0.0001 on switch tails) |
| `vera_delta_diff.py`, `vera_delta_diff_B.py`, `*.out` | my injected deltas vs the frozen pools (trigger size and BLIND rungs) |
| `vera_pickluck.py`, `vera_pickluck.out` | luck null: DEV-resampled picks; coin-flip sign |
| `vera_extras.py`, `vera_extras_s1.*` | real dose curve, cosine-only floor, CLAIM BOUND, look-alike nulls |
| `vera_lookalike_size.py`, `.out` | look-alikes have the trigger's post-norm size |
| `vera_cut.py`, `run_cut.sh`, `cut_REPLAY_s*.json`, `cut_s*.log` | own readout of the 8-part cuts on the real pair |
| `signoff.md`, `novelty.md` | verdict and prior work |

Run (from this folder, the parent's venv has torch + safetensors):
`PY=~/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger/.venv/bin/python`;
`$PY vera_rebuild.py REPLAY_s6 --js 16,28,1,19,0 --out fwd` (MPS, ~3 min, 0.7 GB RSS);
`python3 vera_from_dumps.py <project dir> s1 && python3 vera_status.py vera_from_dumps_s1.json T1` (CPU, seconds).
The forward route needs the parent's off-git caches; the dumps route needs only this repo.
