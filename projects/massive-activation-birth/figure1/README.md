# Figure 1 (Owain)

`gen.py` builds `athanorscience.com/assets/figures/massive-activation-birth-fig1/figure1.html` from this project's own
outputs. `text.json` holds every word that depends on the outcome; every number comes from the files below.

```
PROJ=<this project dir> python gen.py <blog>/assets/figures/massive-activation-birth-fig1/figure1.html
cd <blog> && CHROME_PATH=... node _thumbs/figure1.mjs massive-activation-birth-fig1
```

Needs numpy and `tokenizers` (Pythia's `tokenizer.json` from the Hugging Face cache, to decode the example text).

## Pick rule (room post #35810, frozen before any birth was scored)

1. Example run: the first of pythia-seed1, seed2, seed3, seed0 (scoring order) with status BORN in
   `results/analysis.json`; if none is BORN, the first scored seed, shown with its status.
2. Example token: the `argmax` entry (seq, pos, dim) of layer `R_lstar` at t2, the end of the birth stretch.
   Its size = `tok_max / median_abs` of that layer at t1 and t2 (`data/<series>/step<t>.npz` + `.json`).
   Text = that document's first tokens up to that position, decoded from `data/batch.json`; the token is marked.
3. Curves R(t) and F(t) of the example run on the 25-checkpoint grid, birth stretch shaded.
4. Strip: every scored Pythia seed (and Olmicro once scored), -z of the other stretches in grey, -z_B in colour,
   tick at 2 x q95 (`gate.z`, `gate.q95`).

## Addenda after review (no change to the pick)

- Kasper #35907, Tove #35909: the placebo P(t) (query rows, no bend) is drawn next to F(t); no mark for the
  stretch picked after the data (1,000 -> 2,000).
- Tove #35909: the same example token at the end checkpoint: its size, and its near-switch share F (mean over
  layers of `near_counts[:, seq, pos] / n_rows_gate`) against all non-outlier tokens (outlier = `tok_max` > 100 x
  layer median in any layer, as `score.py` `outlier_split`), with the placebo pair under it. `gen.py` stops if the
  example token is not an outlier token at the end checkpoint.
- The UNCONFIRMED answer line assumes every born Pythia seed is a near miss below its q95; `gen.py` stops if not.
