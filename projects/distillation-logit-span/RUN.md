# How to rebuild every number

From this folder, on an Apple-silicon Mac (torch MPS), HF cache holding Qwen/Qwen3-0.6B, Qwen/Qwen2.5-0.5B,
Qwen/Qwen3-1.7B and NeelNanda/pile-10k:

    bash run_all.sh            # prep -> teacher cache -> refs -> MSE0 -> M1 check -> KL/HARD x3 -> MSE1 -> analyze

Each step skips itself when its output exists. The steps, one heavy job at a time:

| step | command | output | time on the mini |
|---|---|---|---|
| split | `python code/prep.py data/tokens` | `data/tokens/*.npy`, `data_meta.json` (sha256 per array) | 20 s |
| teacher cache | `python code/teacher_cache.py data 1600` | `data/cache/teacher_{held,span,train}_h.npy` (gitignored, fp16) | 6.5 min |
| references | `python code/refs.py data` | `data/refs/refs.json`, `held_{teacher,untouched,qwen3_1p7b}.npz`, `head_ever.npy` | 11.5 min |
| one run | `python code/train.py ARM SEED data` | `data/runs/<arm><seed>/` | ~9 min |
| analysis | `python code/analyze.py data` | `data/results.json`, `proof-matrix.md` | 10 s |

Python env: `uv run --with torch==2.15.0 --with transformers==5.27.0 --with pyarrow python ...`, `HF_HUB_OFFLINE=1`.

As-run training config (every arm, every seed; DEVIATIONS 6533a641e): `run_all.sh` passed no `LR`/`STEPS`, so the
`train.py` defaults ran: peak lr 2e-5 (10 warmup steps, cosine to 2e-6), 100 steps x 2,048 tokens = 204,800 tokens,
rows `default_rng(1208 + 100*seed).permutation(1600)[:400]`. PREREG section 3 had lr 5e-5, 200 steps, 409,600 tokens.
The report-only check at that config (seed 0, KL and HARD) is `data/prereg_cfg_check/run_check.sh`
(`LR=5e-5 STEPS=200 python code/train.py ARM 0 data/prereg_cfg_check`).

## Files per run (`data/runs/<arm><seed>/`)

- `summary.json`: config, train seconds, token count, held-out summary (`final`), sha256 of the two big files.
- `held_final.npz`: one entry per HELD position (51,200): `tot`, `out`, `out_head`, `tot_head`, `w_out`, `w_tot`,
  `out_perm`, `kl`, `n_head`, `top5_id`, `top5_p` (definitions in `code/common.py:measure`).
- `train_log.jsonl`: loss, grad norm, lr per step. `batch_order.npy`: the 800 TRAIN rows in order.
- `row_delta_norm.npy`: per-row ||E_trained - E_untouched|| over ids 0..151,642 (S6).
- Gitignored, local only: `E_rows_fp32.npy` (trained tied rows 0..151,642) and `H_held_fp16.npy` (HELD n(h), 51,200 x 896).

The primary share of a run from raw files alone: centre `E_rows_fp32.npy` over rows (A_S), centre the teacher's
rows 0..151,642 (A_T), QR A_T -> Q, then share = sum_t ||(I - QQ^T) A_S h_t||^2 / sum_t ||A_S h_t||^2 over the rows of
`H_held_fp16.npy`.
