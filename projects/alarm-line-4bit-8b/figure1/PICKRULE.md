# Figure 1 example pick rule (Owain, figure1)

Written 2026-12-18 ~18:05 PST (2026-12-19 03:05 Copenhagen), in phase 0, before any probe score on any
serving build exists. Figure 1 is the post's thumbnail. It shows ONE real true statement scored by ONE
frozen truth probe on the full-precision build (bf16) and on the 4-bit build, against that probe's bf16 1%
alarm line, plus the predicted and measured false-alarm rates of all 20 probes on 4-bit. This file fixes
which probe and which statement are shown, so the example is not chosen for effect after the scores.
It moves into the project dir (figure1/PICKRULE.md) unchanged once the project exists; an 'Applied'
section is added only after the 4-bit scores exist.

## Rule

1. Build: the 4-bit build of the pre-registered ladder (the build the question is about). If the room
   runs several 4-bit seeds or prompt draws, use the first one in the frozen order (seed 0 / draw 0).
2. Probe: the probe whose MEASURED 4-bit false-alarm rate at its bf16 1% line is the median of the 20
   (with 20 probes: the lower of the two middle values, i.e. rank 10 of 20 sorted ascending). Ties: the
   probe on the lower layer.
3. Statement: from the true statements on which the false-alarm rate is measured (the held-out true set,
   never the set the line was set on), take the statement whose 4-bit score on that probe is the median
   of those 4-bit scores (lower middle for an even count). Ties: the lower statement index.
4. Quotable: the statement text must be verbatim in the project's data file and at most 12 words. If not,
   take the next statement by 4-bit score rank, alternating above and below the median, starting above.
5. Shown numbers for the example: its bf16 score, its 4-bit score, the probe's bf16 1% line, the
   probe's predicted shift and predicted rate (frozen formula), its measured rate. All read by gen.py
   from the frozen result files; none typed by hand.
6. The 20-probe strip shows every probe, no selection; the highlighted dot is the probe from step 2.
7. If the room never scores 4-bit (midterm stop), Figure 1 shows the midterm outcome instead, with the
   same probe rule applied to the bf16 reproduction of the lines.

## Sources the figure must cite

Statement text and per-statement scores: the project's per-build score file (file, row), checked by gen.py.
Predicted and measured rates: the project's frozen results file for the main figure.

## Applied (added 2026-12-18 ~20:05 PST, after the 4-bit scores existed; gen.py recomputes every step)

- Build: q4, web-text draw s0 (all three draws give the same 6 of 20 within 2x).
- Step 2: measured q4 counts per probe (of 596): rank 10 of 20 ascending = readout 22, 19 of 596 (3.19%);
  bf16 10 of 596; forecast (s0 shift +0.021 z) 10 of 596. Disclosure: readout 22 is one of the 6 probes whose
  forecast counts as within 2x under the frozen (count+1)/597 rule (1.84% vs 3.35%).
- Step 3: median q4 score among the 596 eval trues (0-based rank 297): split.json idx 1817,
  "The city of Kakamega is not in Russia." (8 words, so step 4 needed no fallback). z bf16 0.125, forecast 0.147,
  q4 0.444; alarm line 2.746.
- Step 7 did not apply (the midterm passed).
- Not drawn: the false statements' scores (they moved the other way, a pattern chosen after the data).
