# Does a tuned screening prompt rank startups from the pitch, or from the team's own chat?

Code and aggregate numbers for the Athanor post `screening-reads-team`.

The experiment ran before this project existed, on private deal-flow data. This project makes no model calls and
holds no per-startup data. It does two things:

1. `run.py` checks every number that the post uses and rebuilds the main figure.
2. `results/numbers.json` holds those numbers (aggregates only), each with its source: a result file and a JSON
   path or a line number. The source files stay private. Their sha256 and file times are in the same file.

## Reproduce

From the repo root, in a clean clone (about 1 second, no keys):

```bash
uv sync
uv run python projects/screening-reads-team/run.py
```

`run.py` prints one line per check and writes `VERIFY-clone.md` and `figures/screening-reads-team/data.json`.
`VERIFY.md` is the output of the run on the lab's machine, with the private sources.
In a clean clone it reads `results/numbers.json` and runs the checks that need no private file:

- **Counts.** 69 = 50 go + 19 no, 23 + 46 = 69, 124 new + 83 cached calls = 3 views x 69.
- **Pair lattice.** An AUC over P go and N no startups must equal k/(2PN). Each reported AUC must sit on that
  lattice for its own P and N. This check has real power only on the strict subset (169 pairs).
- **Intervals and differences.** Each interval holds its point. Each reported difference equals the difference of
  its two AUCs. The Monte Carlo error of the drop's lower end (2,000 bootstrap draws) is far smaller than that end.
- **Frozen rules.** The two rules are evaluated again from the numbers.
- **Predictions.** Each prediction range is compared with its result.

On the lab's machine, with the two private source folders set, the same command also reads the sources, compares
the result notes against the result JSON files, checks the file times and the sha256 pins of the three prediction
files, and rewrites `results/numbers.json`.

## What nobody outside the original run rebuilt

The bootstrap intervals need the per-startup scores, which stay private. `VERIFY.md` section 9 lists the numbers
that exist only in the result notes and in no result JSON file. The order of prediction and result rests on local
file times. No external timestamp exists.

## Check the post text

```bash
uv run python projects/screening-reads-team/check_post.py PATH/TO/_notes/screening-reads-team.md
```

`check_post.py` finds every number in the post and looks it up in `results/numbers.json`. A number that is not
there, and not on the short allow list in the script (definitions, the cited paper, dates), fails the check.
