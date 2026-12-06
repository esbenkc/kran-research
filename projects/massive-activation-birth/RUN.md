# How to rebuild every number (Bruno)

Environment: Python 3.14, `torch==2.11.0`, `transformers==5.15.1`, `safetensors`, `numpy`, `scipy`, `zstandard`,
`huggingface_hub` (Olmicro runs its own PyTorch Gated DeltaNet fallback; no flash-linear-attention).
Hardware: Mac mini M4, 16 GB, MPS, fp32 forward passes. All commands run in this folder.

| step | command | output |
|---|---|---|
| eval batch 0 (frozen, PREREG 2(2)) | `python -c "import ma; ma.build_batch()"` | `data/batch.json`, sha256 in `data/batch.sha256` (must be f8abc105...aa0aa) |
| control batch 1 | `python -c "import ma; ma.build_batch1()"` | `data/batch1.json`, `data/batch1.sha256` |
| download checkpoints | `python ../../../swarm-theory-1202-massive-activation/prefetch.py <repo> <dir> <rev...>` (any HF download works) | `<dir>/<rev>/{model.safetensors,pytorch_model.bin}` + `meta.json` (commit sha) |
| R, F, P, loss per checkpoint | `python run_all.py --ckpts <dir> [--series ...]` | `data/<series>/<rev>.json` + `.npz` |
| frozen test + status (PREREG 2(4)-2(6)) | `python score.py` | `results/analysis.json`, `results/curves.csv` |
| batch-1 rows, fp32-median check, writer | `python endpoints.py --series <s> --ckpts <dir>` | `data/<series>/<rev>.batch1.json`, `results/endpoints_<s>.json` |
| zeroing row (end checkpoint) | `python zeroing.py --series <s> --ckpt <path>` | `results/zeroing_<s>.json` |
| proof matrix | `python proof_matrix.py` | `proof-matrix.md` |

Series: `pythia-seed0` = EleutherAI/pythia-160m, `pythia-seed1..3` = EleutherAI/pythia-160m-seed1..3 (branches
`step<N>`); `olmicro` = allenai/olmicro-275m-base (branches `stage1-step<N:07d>`). Each json records the branch and
its commit sha.

Code map: `ma.py` (batch, model build, weight load, `measure`: R per layer, F gate, P placebo, loss, per-token
counts), `run_all.py` (one GPU job over all series, deletes non-endpoint checkpoints after scoring), `score.py`
(frozen rule; `rule()` reproduces `skeptic/vera_rule_sim.py` lines 16-30 exactly), `endpoints.py`, `zeroing.py`,
`proof_matrix.py`.

Measurement notes (see DEVIATIONS.md 15:25): max |h| and its location are exact fp32; the median |h| is taken on an
fp16 copy of the residual (the fp32 check on the end checkpoints is in `results/endpoints_<s>.json`, key
`fp32_check`).
