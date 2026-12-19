# alarm-line-4bit-8b

Does one mean offset vector per layer, measured on web text, predict how often each of the 20 frozen truth probes of
panel-fine-tune-8b raises a false alarm on 4-bit Qwen3-8B? Pre-registration: `PREREG.md` (stamped). Deviations:
`DEVIATIONS.md`. Proof matrix: `proof-matrix.md`.

## Rebuild

All steps ran on the Mac mini (Apple M4, 16 GB), torch 2.15.0 on MPS, transformers 5.23.0, mlx 0.33.0 (`uv.lock`).
Qwen3-8B never fits in memory: `stream.py` runs it one decoder block at a time (peak RSS in `data/stream/meta_*.json`).

```bash
uv sync
./run1.sh                      # Run 1: pile windows on bf16, kernel, q4, q8, q3 + bf16 statements
.venv/bin/python midterm.py    # PREREG s3.4: bf16 scores vs the parent's clean.npz -> data/results/midterm.json
.venv/bin/python predict.py    # frozen forecast -> data/results/predictions.json, offsets.npz (pushed before Run 2)
./run2.sh                      # Run 2: statements on kernel, q8, q4, q3
.venv/bin/python analyze.py    # status, rivals, fixes -> data/results/analysis.json, fig_table.json
.venv/bin/python proof_matrix.py
```

## Files

- `stream.py`: block-streamed forward passes, one build per process. Builds: `bf16` (reference), `kernel` (same weights,
  each block under `torch.compile(fullgraph=True)`), `q8`/`q4`/`q3` (public mlx-community files at the PREREG
  revisions, dequantized by `mx.dequantize` into bf16 torch weights).
- `data/ref/`: the parent's split, pile windows, probes, z-moments and clean scores (`README.md`, `SHA256SUMS`).
- `data/stream/scores_<build>.npz`: raw probe logits `tok<R>` for all 2,992 statements. `data/stream/pile/offset_<build>.npz`:
  the offsets per seed. Large state files (`acts/cty_*.npy`, `pile/*.npy`) are not committed; their sha256 are in
  `data/stream/acts_sha256.txt` and `data/stream/meta_*.json`.
- `data/results/`: `midterm.json`, `predictions.json`, `offsets.npz`, `analysis.json`, `fig_table.json`.
