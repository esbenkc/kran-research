# Figure 1 — scaled-written-cue (Owain, figure1)

Frozen before any RL data existed (data/runs/ empty at the time of this commit). `gen.py` applies these rules
mechanically; nothing in the figure is typed by hand except the words in `text.json`.

## Data

- Learners: `data/runs/<cue>_s<seed>.json` written by `sw.py` (W = `WS1|WS3|WS5`, R = `RS<k>_<seed>`). Extension
  files (`*_ext.json`) are never read.
- T = `T_law` (the every-8 grid; PREREG section 3). `T_dense` is never shown.
- Forecast per size: P = 1.3012559 s^-0.9556309 at the frozen shares (PREREG section 2: 40.56 / 152.57 / 573.88),
  band [0.5P, 2P].
- A learner with no T: plotted at its last check with a "+" (lower bound), labelled by its end reason (cap: outside;
  wall-stop: not counted).

## Example (frozen pick rule)

1. Size: k5 (0.17%, the faintest) if at least one W learner at k5 has a T; else k3; else k1.
2. Seed: among the W learners at that size with a T, the one with the lower-median T (ties: smaller seed).
3. Prompt: the dev prompt whose growth in gap (p_off - p_on at T minus at t = 0) is closest to that learner's mean
   D at T (ties: lower dev index). The card shows its p_off and p_on at t = 0 and at t = T.

## Build

    python3 figure1/gen.py --project . --blog <athanorscience.com clone>
    (cd <blog> && CHROME_PATH=... node _thumbs/figure1.mjs scaled-written-cue-fig1)

`gen.py` prints every number it used and the files they came from, and writes `alt.txt` on a final render.

## Addendum (2026-11-29 16:15 CET, after the k1 and L-k3 cells, before any W k3/k5 cell)

The frozen rule above needs a W learner with a T. At k1 all 3 W learners hit the cap with no T, and at update 176 the
k3 and k5 W learners had D <= 0.002, so the rule may find no example. Fallback, used only when it finds none:

4. Same-size contrast at k3, the only size with a rows-0-2 control (L): the L seed with the lower-median T; the W
   learner with the same seed at its last check (its cap or the wall-stop); the dev prompt whose L growth in gap at T
   is closest to L's mean D at T (ties: lower dev index). Two cards: L at its T, W at its last check, same prompt.

The chart also shows the law's own measured planted T at the three sizes (cue-size-law-8b-rep, m8_k*_s5-7, PREREG
section 1) and L at k3.

## Extension leg (k1 runs to 2,048) is not drawn

gen.py can draw the extension records (`*_ext.json`) as dotted lines (`"show_ext": true` in text.json). With them drawn,
the oracle PNG gate on the post passed 6/8 and 3/8 (readers lost the scaled written cue from the question); without
them the same figure passed 8/8 and 7/8. The extension is secondary (DEVIATIONS D3) and the post text reports it, so
text.json sets `"show_ext": false`. The shipped figure is blog commit 7e3d2c6.
