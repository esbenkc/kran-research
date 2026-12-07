# How to rebuild rotation-key-recovery

All jobs ran on the Mac mini (M4, 16 GB, torch 2.11 MPS, fp32) through one serial runner
(`code/runner.sh`, queue in `logs/queue.txt`, timing and memory per job in `logs/runner.log`).
No job used the laptop queue or any model API. Seeds, budgets and the attack setting are frozen in
`PREREG.md`, `DEVIATIONS.md` and the room's SELECTION RULE post (#36693, NaN rule #37162).

## 0. Environment and data
```
uv venv && uv pip install "torch==2.11.0" numpy tokenizers pyarrow scipy
# TinyStories (roneneldan/TinyStories): data/train-00000-of-00004-*.parquet and validation-00000-of-00001-*.parquet
python code/prep.py --train <train shard 0 parquet> --val <validation parquet> --out DATA
```
`data/prep.json` holds the token counts and sha256 of `train.bin`, `val.bin`, `public.bin`.
Attacker pool = `val.bin[0 : 2,442,150]`; held-out set = `val.bin[2,442,150 : 2,442,150 + 262,145]`.

## 1. Models (one budget: 13.1M tokens; d = 512: 6.6M tokens)
```
python code/train.py --data DATA --d D --seed S [--unkeyed] --out_bias --lr 3e-3 --tokens 13107200 --out MODELS/<arm>_d<D>_s<S>
```
keyed seeds 1-3, control seeds 10-11 (`--unkeyed`), calibration seed 100 (`--unkeyed`, folder `calib_d<D>_s100b`;
d = 64 is `fix_d64_bias_1600`). Training curves: `data/train/<model>/train.json`.

## 2. Calibration and selection
```
python code/attack.py --model_dir MODELS/calib_d<D>_s100b --data DATA --N 4096,65536,1048576 --lr 0.003,0.01,0.03 \
  --steps 250,500,1000,2000 --restarts 1 --seqs 4 --qref_seed 1099 --eval_tokens 65536 --samples 0 --tag calib --out data/calib/d<D>
python code/calib_select.py      # -> data/calib/selection.json (lr*, S per width; diverged cells listed)
```

## 3. Forecasts (committed before each width's grid), grids, controls of the attack
```
python code/delta.py --data DATA --out data/forecasts_d<D>.json MODELS/keyed_d<D>_s{1,2,3}
python code/gen_attacks.py <D> keyed     # prints the exact main / posctl / conv command lines
python code/gen_attacks.py <D> control
```
Main grid: N = 2^4 ... 2^20, 4 Haar restarts (det +1, -1, +1, -1), the restart with the lowest loss on the
attacker's own tokens is scored. Direct reads at 200d for d = 64 seeds 2-3: `data/attacks/keyed_d64_s*/direct200/`.

## 4. Scoring
```
python code/analyze.py       # -> data/analysis.json (frozen status rule, N*, slope, counting law, controls)
python code/proof_matrix.py  # -> proof-matrix.md (skeptic cells appended from skeptics/<name>/matrix_cells.md)
python code/posctl_start.py DATA MODELS   # held-out g at the positive-control start key (reported)
```
Each attack folder holds `attack_<tag>.json` (cells, restarts, logs, greedy samples), `win_*.npy` (held-out loss per
128-token window; the mean of the window means is the held-out loss), `own_*.npy` (attacker's own-token losses per
window). Keys (`R_<tag>.pt`: true key, reference key, every restart's final key) are kept next to them but not
committed (up to 87 MB per d = 512 cell); they are on the run machine for local skeptics.
