# Two prefixes at frozen alarm lines

From this directory on a Mac with MPS and space for Qwen/Qwen3-8B, run

    uv run --frozen python -u run.py

The laptop queue received this command as rwzanzv063 at 05f51e83c. It uses one job, 24 GB estimated peak, 1.2 hours estimated. No API calls. It fetches the public weights at the revision in run.py and streams blocks in bfloat16. Completed arms are atomic NPZ files. A restart recreates bare keys when needed and checks the bare scores against the previous run. Use a fresh data directory if changing code or inputs.

For a CPU replay with NumPy only, from a completed checkout run

    python3 score.py
    python3 matrix.py

For synthetic checks use

    uv run --frozen python test_cache.py
    python3 test_score.py

The CPU cache test uses a small randomly initialized network. The scorer test uses modified archived scores in a temporary directory and tests equality at twice the observed baseline, a one-count miss, an invalid bare run and a displaced token.

## Provenance

The parent is projects/alarm-line-4bit-8b at 04ba1199287afc21b71f4e00cba87b282c1f1d1e. Files in ref are its data/ref/{panel.npz,split.json,zmoments.json} and data/stream/scores_bf16.npz. The environment lock and project manifest are identical to the parent. common.py uses the local ref directory. run.py adapts the parent stream.py. It preserves all 2,992 rows in the bare batches and saves only evaluation scores. The other arms use evaluation rows only. The panel reads the last country token after each selected block and after final normalization. As in the parent, country states pass through float16 storage and return to float32. The panel uses float64 means, scales and weights, so NumPy computes the scores in float64.

pg11.txt and pg1342.txt are 16,000 Unicode characters starting at the first prose sentences of chapter one from Lewis Carroll and Jane Austen. Source files are https://www.gutenberg.org/cache/epub/11/pg11.txt and https://www.gutenberg.org/cache/epub/1342/pg1342.txt with newlines normalized to LF. The frozen excerpts determine the exact inputs.

## Audit

data/inputs.json maps statement IDs to token lists and country indices. Each NPZ gives rows in split.json order, panel IDs, raw tok{R} scores, prefix IDs, absolute country indices and position IDs. Indices start at zero. The shift arms add position offsets without adding tokens. The key arms replace only the rotated first prefix key for statement queries. Their changed arrays count rows with a different key by layer. All prefix values remain intact. A replacement leaves attention free to redistribute.

data/midterm.json compares the bare arm to the archived mask. parityA2048.json and parityB2048.json compare one cached row with full concatenation. A failed check ends the job before the full report. On success data/analysis.json contains rates as fractions, paired differences as fractions, and flagged pairs as [split row, probe ID]. Its example maximizes new alarms across the two texts among clear bare pairs, breaking ties by row then panel order. Only the registered integer comparison determines the valid answer.
