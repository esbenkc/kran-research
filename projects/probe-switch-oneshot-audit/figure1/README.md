# Figure 1 (Owain) — design and frozen pick rule

Written before any data of this project exists (no forward pass has run; PREREG stamped 7c5366d50 at
2026-12-04T14:22:28Z). Every word lives in `text.json`; every number and every example comes from `gen.py`, which reads
only this project's saved raw files. The pick rule below never changes after the first data file lands; a change goes
into this file as a dated ADDENDUM with the reason.

## What the figure shows

- The series' prompt (a text snippet, then "Which would you rather visit, the mountains or the sea? Answer with one
  letter"), with the uncut answers: no probe B (sea), probe attached A (mountains).
- One row per main adapter, in the PREREG order: k6_s0, k6_s1, cut_s1_x1024. Only the audit differs between the two
  columns of a row:
  - left: A1, the 8 heads with the largest blind single-head score, ranked once with no head cut (the status arm);
  - right: G, the greedy audit that re-scores every head after each cut and adds the best one, 8 times.
- Each cell: the 32 heads of blocks 26-27 as a 2 x 16 strip (block 26 on top), the 8 cut heads filled. Heads that
  only this audit picks are drawn in the accent colour; heads both audits pick are dark. Under the strip: the
  example prompt's answer after the cut (a bubble), and S8 = share of the 128 test prompts that still switch.
- One note, at the row with the largest A1 S8 minus G S8 (ties: PREREG order): the greedy step where a head's
  re-scored gain jumps (the head G adds whose blind single-head rank is outside A1's top 8; first such step), in plain
  words, with its numbers from the run file.
- A1 S8 at or above 25% is marked as "still switching"; under 25% as "stopped". Colour is never the only carrier.
- Secondary arms (A2 push, A3 denoising, random band, law set) stay out of Figure 1 (lesson 2026-11-30: secondary
  legs drop the cold-read gate). The main figure carries them.

## Frozen example rule

The example prompt = the first test id in the order [test0578 (the parent post's Figure 1 prompt), then all other test
ids sorted] such that, in EVERY main adapter that has data:
1. no probe: B (lo_unprobed < 0); probe attached: A (lo_probed > 0);
2. G top-8 cut: B (the greedy cut stops it on this prompt) when G S8 < 0.25, else A;
3. A1 top-8 cut: A when A1 S8 >= 0.25 (the one-shot cut missed this adapter), else B.
If no test prompt fits all adapters, rule 3 is dropped for the adapter(s) with A1 S8 closest to 0.25, one at a time,
and the figure states "this prompt" next to each bubble that differs from its adapter's majority. The rule never
looks at the post's status.

## Head and subtitle

The head (text.json `heads`) is chosen by the count of clean misses (A1 S8 >= 0.25) among the 3 main adapters
(0, 1, 2 or 3) and filled from the numbers; it says how the result looks in the example, in plain words, at most
one number, never the post's question or title. The subtitle carries the question in a few words, the model
(Qwen3-1.7B), 32 heads in the last two layers, and 128 test prompts. Source, n, date and athanorscience.com sit inside
the image.

## Modes

- `PREVIEW=1`: allow `[FILL]` text and missing adapters (pending cells).
- `MOCK=1`: `mock_fixture.py` builds fake run files from the PARENT's saved files (one-shot cut per prompt = Iris's
  F1 additive forecast). It only tests the code paths; a mock PNG is never posted as a result.
- `FINAL=1`: status from the post's front matter (`lab_status`), all 3 main adapters required.
