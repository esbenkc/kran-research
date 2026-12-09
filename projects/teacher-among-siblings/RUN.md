# How to rebuild every number — teacher-among-siblings

From this folder on an Apple-silicon Mac (torch MPS), with the parent run's data folder at
`~/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data` (env `PARENT`; branch
`swarm/theory-1208-distillation`; its big arrays are gitignored there, sha256 in `data/inputs.json`), the HF cache holding
Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B, Qwen/Qwen2.5-0.5B, Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-1.5B, an NDIF key in
`~/.config/ndif/key`, and `weights/qwen3_4b_E_bf16bits.npy` (Qwen3-4B tied rows 0..151,642 as bf16 bits; rebuild with
`python code/fetch_rows.py Qwen/Qwen3-4B OUT` then cast; sha256 58ea93f66e6025cba8f2c531b213a1e88947fe40d89e31490fd88758bbde1ba6).

    bash stage1.sh   # NDIF 4B HELD n(h), P2, local HELD caches, P0, P1, M1 (mix a + rank mixes)
    bash stage2.sh   # only with data/M1_PASS: Qwen3-1.7B TRAIN cache, x0-2, ce0-1 (one at a time)
    bash stage3.sh   # fp32 HELD cache of Instruct, rank every model under every suspect, analyze

Python env: `uv run --with torch==2.15.0 --with transformers==5.27.0 --with numpy --with safetensors --with huggingface_hub`
(`--with nnsight` for NDIF), `HF_HUB_OFFLINE=1` except for NDIF and fetch_rows.py.

| step | code | output |
|---|---|---|
| Qwen3-4B HELD n(h) (NDIF, NNsight) | code/ndif_cache.py | data/cache/held_qwen3_4b.npy (gitignored) |
| P2 NDIF vs local Qwen3-1.7B, HELD row 0 | code/p2.py | data/p2.json |
| suspect / model HELD n(h) (local, bf16; Instruct fp32) | code/cache.py | data/cache/*.npy (gitignored) |
| P0 Gram-eigh projector = float64 QR projector | code/p0.py | data/p0.json |
| P1 rebuild of R_0.6B(kl0-2) | stage1.sh (inline) | data/p1.json |
| M1 mix weights a_c | code/mix.py | data/mix_a.json |
| crossed / no-teacher students | code/train.py (parent trainer + TEACHER_ID, arm ce) | data/runs/<name>/ |
| per-position sums per (model, suspect) | code/rank.py | data/rank_pos/*.npz (gitignored; sha256 list) |
| every ratio, winner, margin, F*, bootstrap, status | code/analyze.py | data/rank.json, data/rank_doc.npz |
| proof matrix | code/make_matrix.py | proof-matrix.md |

Registry of every model and suspect (rows + HELD n(h) paths): `code/registry.py`.
