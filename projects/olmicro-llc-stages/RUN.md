# How to rebuild every number (Bruno)

Environment: Python 3.12+, `torch==2.11.0`, `transformers>=5.12,<5.16`, `safetensors`, `numpy`, `scipy`,
`zstandard`, `huggingface_hub` (no flash-linear-attention: the model's own PyTorch Gated DeltaNet fallback runs).
Hardware used: Mac mini M4, 16 GB, MPS, fp32. All commands run in this folder.

| step | command | output |
|---|---|---|
| Ai2 prompts + per-instance predictions (public) | `python evals.py ai2` | `data/ai2/` (not committed; rebuilt by this command) |
| H* = max top Hessian eigenvalue at grid idx 0/19/38 | `python calib.py hmax --cache CKPTS` | `data/calib/hmax.json` |
| RRR known-answer grid (9 settings x 3 seeds) + selection rule | `python calib.py rrr` | `data/calib/rrr_grid.json`, `data/calib/selected.json` |
| J1 eval sweep (8 tasks x 125 docs, loss rivals, weight norm) | `python evals.py sweep --cache CKPTS [--only ...]` | `data/evals/ckpt/<idx>.json` (idx 39 = stage2-step0038147) |
| J2 SGLD sweep (layers 8+9, 3 chains x 300 steps) | `python sgld_sweep.py --cache CKPTS --no-rerun --reported-row --stop 18:00 --min-free 20 [--only ...]` | `data/llc/main/<idx>.json` (every per-step loss of every walk) |
| Scoring (PREREG 2(3)-2(7), mechanical) | `python score.py` (`--evals-only` before J2) | `results/analysis.json`, `results/curves.csv`, `results/skills.csv` |
| Proof matrix | `python proof_matrix.py` | `proof-matrix.md` |

The order actually run (time cuts, DEVIATIONS.md): calib hmax -> calib rrr (with J1 idx 0, 39 alongside) ->
J2 idx 0 smoke -> `logs/alternate.sh` (J1 evens -> J2 evens -> J1 odds -> J2 odds, no new J2 index after 18:00 CET).
Logs of every job: `logs/*.log` (copied into `data/` at the stop).

Code map: `olm.py` (grid, checkpoint streaming, the fixed batch, the cached-input tail of layers 8+9, SGLD update,
power iteration), `calib.py`, `evals.py`, `sgld_sweep.py`, `score.py`, `proof_matrix.py`, `rrr_lambda.py`
(Aoyagi & Watanabe closed form, from llc-bias-law).
