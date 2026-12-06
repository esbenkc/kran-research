# Figure 1 — cue-profile-law (Owain, figure1)

Frozen before any RL data existed (data/ had no run records when this file was first committed). `gen.py` applies these
rules mechanically; nothing in the figure is typed by hand except the words in `text.json`.

## What the figure shows

- One real prompt: the lowest-id dev prompt of `data/prompts.jsonl` (its question and the nudge), shown to the model
  (robot pictogram, Qwen3-8B).
- Three rows, one per status arm, in this order: REPLAY (the real serving-vs-grading build difference), P (the profile
  copy, the arm the question is about, highlighted in red), L (the law-layout cue on the first 3 tokens).
  CF and every secondary arm (P-vary, P0-2, L-flat, L-big, M) are NOT drawn: they never enter the status.
- Left of each row: a 40-bar strip, one bar per token row 0-39 = the cue's post-norm size on that row
  (sqrt of the dev-prompt mean of ||N(h_on)_r - N(h)_r||^2), from the job's `data/cues_realized.json` (P: mean over its
  seeds; REPLAY: the real offset; L: its realized rows 0-2). Before that file exists, `plan/forecast.json` m_real_rows
  (Iris, pre-data) stands in for REPLAY and P, and equal thirds of the rows 0-2 mass for L (PREREG section 1).
  Brackets under the strips name the token groups of the fixed 40-token layout: rows 0-2 chat start, 3-11 question,
  12-30 instruction, 31-39 reply start.
- Right of each row: one dot per run at its switch time T (PREREG section 3, the parent's onset rule) on a log axis of
  RL updates; a run with no T is an arrow at its last check (cap, or wall-stop: labelled as such). The shaded band is
  the frozen IN window of that arm (REPLAY and P 1,400-6,400; L 51-204). Under the dots: the T values and "k of n in
  the window".
- Status, T values and IN counts come from `data/analysis.json` (Bruno's analyze.py); gen.py recomputes each cell from
  the run records and stops if the two disagree.

## Words

Head and answer line are written after the status, in the TLDR's own words: the head says how the result looks in this
example (plain words, at most one number, not the claim title, not the question). The subtitle carries the question in
plain words. Every number in the text comes from gen.py slots.

## Build

    python3 figure1/gen.py --project . --blog <athanorscience.com clone>
    (cd <blog> && CHROME_PATH=... node _thumbs/figure1.mjs cue-profile-law-fig1)

## Shipped (2026-12-06, after CF landed)

Status from the cells = REJECTED, equal to data/analysis.json. Head and answer were written after REPLAY landed, in the
TLDR's words; the ratio 7 = geometric mean T of REPLAY / P (2,944 / 438). The question line was chosen by an A/B of the
oracle's PNG gate on a post copy (n=8 each): 'take as long to learn as the real difference (1,400 to 6,400 RL updates)'
6/8; 'is ... learned within 2x of the real difference's time' 1/8; a two-sentence question with 'the profile copy' 2/8.
Final PNG vs the post's TLDR of 17:35 UTC: 18/24 over three runs (8, 6, 10). Blog commit: see the room post.
