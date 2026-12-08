# Post-hoc and cross-check files (Iris)

- `span_math.py`: exact Gram identity for the outside share, share = 1 - tr(M N)/tr(G_BB N); brute-force self-test
  (`python span_math.py` -> |diff| ~1e-16).
- `f4_check.py` -> `f4_check.out`: independent F4 (0.20922) and untouched share (0.33873) from the HF safetensors
  embeddings and the cached HELD hidden states.
- `pbar.py` -> `pbar_teacher.npy`: mean teacher probability per regular token over HELD.
- `s6b.py` -> `s6b.json`: POST-HOC, EXPLORATORY (allowed by Tove #40071 because forecast F1 failed): mean
  ||E_trained,v - E_untouched,v|| per decile of pbar, and for the 96,064 rows with pbar < 1e-7. Not a frozen row; never
  enters the status.

Run from this folder: `uv run --with numpy --with safetensors --with huggingface_hub --with torch python s6b.py ../data`
(scripts expect `pbar_teacher.npy` next to them; the data root is the project's `data/`).
