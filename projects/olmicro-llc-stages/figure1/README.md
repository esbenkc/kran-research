# Figure 1 (Owain)

Figure 1 sits above the TLDR of the post and is its thumbnail. It shows one real eval item that Olmicro-275M gets
wrong before its skill jump and right after it, then the skill curve of that task, the LLC curve and the loss curve
on one shared step axis, with each curve's 3 largest bends marked (filled = within one checkpoint of a skill jump).

## Frozen example rule (room post #35065, 2026-12-05 14:42 CET, before any eval or SGLD data)

- (a) Task: among the 8 PREREG tasks with an emergence event, the one with the largest Ai2 stage1-final to
  stage2-final gain on its 125 scored docs (`top - base` in results/analysis.json); ties: PREREG 2(4) list order.
  If no task has an event: the task with the largest such gain, shown at index 0 and index 38.
- (b) Checkpoints: BEFORE = index e-1, AFTER = index e+2 (the last of the 3 points that define emergence).
- (c) Item: the first scored doc, in subsample order (evals.py `subsample`), that is wrong at BEFORE, right at
  AFTER and right at index 38; a doc that is also wrong at index 0 is preferred if one exists.
- (d) Curves: the task's accuracy, the LLC mean of the 3 chains and the loss on batch 0, all from
  results/analysis.json; the change points and hit counts are copied from it, and gen.py re-applies PREREG 2(5)
  and asserts the same change points and hits.

## Files

- `collect.py` reads results/analysis.json, data/evals/ckpt/<i>.json and data/ai2/prompts/<stem>.jsonl.zst,
  applies the rule, and writes fig1_data.json (with its source paths).
- `gen.py fig1_data.json figure1.html` builds the HTML; words live in `text.json`. It refuses mock data and an
  unfilled head unless PREVIEW=1.
- `mock_fixture.py` writes a mock fig1_data.json for layout work only; never shipped.
- `alt.txt` is the figure1_alt text for the post's front matter, written by gen.py.
