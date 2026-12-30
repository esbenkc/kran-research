# Figure 1 (Owain): repair-length

Pick rule written on 2026-12-29 before any scored run existed. `gen.py` applies it; no number or prompt is chosen by hand.

Layout: one real test question and the model before any repair (robot, blue bubble, small card), then one row per repair:
3-point, to-zero, same-length. A row shows what stopped the repair, its length, the gap left at its end, and the updates
until the 10-point gap was back under that repair's cheapest attack (the pack price of PREREG.md). The six runs' dots,
the interval and the per-attack prices are in the main figure and the post, not here.

1. Prices and status come from the analysis output, never from a second rule of my own. gen.py stops on a missing field.
2. Length and gap left: median over the counted runs (a run's value = median over its repair draws). The to-zero and
   same-length lengths are equal by design; both are printed.
3. "Before any repair": mean over the counted runs of each build's chance of a flattery opener, 64 dev questions, repair
   step 0. Gap = D of the prereg (net of the untrained gap).
4. Example question: dev questions of at most 70 characters. Take the one closest in L1 to the two before-repair means
   over all 64, averaged over the counted runs. Ties to the lowest id.
5. Attack named under a price: every attack that ties for the smallest price in that arm.
6. Head, answer line and alt text are written after the status is known (`text.json`, one branch per status). Highlight:
   always the to-zero row, whatever the result.
7. Every departure after data is logged under Applied.
