# Figure 1 (Owain)

`gen.py` writes `assets/figures/rotation-key-recovery-fig1/figure1.html` in the athanorscience.com clone; the site's
`_thumbs/figure1.mjs` renders `figure1.png` and `og.png` from it.

    python3 figure1/gen.py --project . --blog <athanorscience.com clone> --status UNCONFIRMED
    (cd <blog> && node _thumbs/figure1.mjs rotation-key-recovery-fig1)

`--status` is the post's `lab_status` after the sign-off gate (room #38487: the frozen rule computes REJECTED via
width 64, the direct reads at exactly 200 x width pass, so the post is UNCONFIRMED). Without it, gen.py uses
`data/analysis.json` `status`.

## Pick rule (room post #37154, frozen before any main attack file existed)

- Example model: keyed seed 1 at the widest width (512), unless the status turns on a width whose N* > 200d in all
  keyed seeds: then the widest such width. Final: width 64 (N* 14,738 / 14,971 / 14,469 > 12,800).
- Prompt: the first of the 3 sample prompts in that file (held-out doc 1, first 24 tokens).
- Rows: no key; attacker at the largest grid N with g < 0.5 (4,096, g 0.470); attacker at the first grid N with
  g >= 0.9 (16,384, g 0.953); true key. Continuations cut at 112 characters on a word boundary.
- Strip: g vs N for keyed seeds 1-3 of that width, the 90% bar, the 200 x width line, the frozen log2 crossing
  (open circle) and the direct reads at exactly 200 x width (`runs[].g_at_200d`, diamonds).

## Sources (all read by gen.py; nothing typed by hand)

- `data/attacks/keyed_d64_s1/main/attack_main.json`: samples, cells, L_ref, L_true
- `data/attacks/keyed_d64_s2/main/attack_main.json`, `.../keyed_d64_s3/...`: cells (grey lines)
- `data/analysis.json`: status, keyed N_star and g_at_200d per run
- `figure1/inputs/train_keyed_d64_s1.json`: params_trained (copy of the runner's models/keyed_d64_s1/train.json)
- `figure1/inputs/vera_ngram_floor.json`: word-pair (bigram) loss on the held-out tokens (Vera's
  skeptic/vera_ngram_floor.py output; at width 64 it beats the true key, so it is a footer note, not a line)

## Checks

- `coldread.py N [PNG]`: the oracle's Figure 1 READ prompt only (haiku sees only the PNG).
- `gatepng.py N`: the oracle's full Figure 1 gate (`oracle.figure1_rows`) against a copy of the post.
- Final PNG (md5 6821f622...): gate 7/8; the same text with the label one line lower gated 8/8 twice.
  A/B on the question line, same data: without it 2/8, with it 7/8 (room post with both PNGs).
