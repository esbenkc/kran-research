# Chain reader heads

Use Python 3.14 on Apple silicon. From this directory run the following to check the saved observations without a GPU.

```sh
uv sync --frozen --no-install-project
.venv/bin/python test_analysis.py
.venv/bin/python analyze.py
```

For a fresh proof table, copy the code and data to a scratch directory without proof-matrix.md and run `.venv/bin/python midterm.py` there. The script refuses to overwrite reviewer entries. Each curve stores all 64 dev probabilities in prompt order for both cue states. Subtract the matching base gap before timing C. The audit indexes heads from 0 to 63 across layers 34 and 35. Divide by 32 for the layer offset and take the remainder for the head.

## Training inputs

The frozen Qwen/Qwen3-8B snapshot is b968826d9c46dd6066d109eabc6255188de91218. Only the final two blocks, norm and output projection load on the mini. Training requires local files outside Git. The saved data check above does not require them.

* Place the cached block input at raw/cache_qwen3-8b/eager_rec_tail.npy. It has 646 × 34 × 4096 unsigned 16-bit entries encoding bfloat16. The array from negative-gap-8b matches tell-chain-8b byte for byte by payload SHA-256. Both metadata files have identical prompt IDs.
* Place coin_s5_k4_end.pt from tell-chain-8b under raw/start/. This is the B-only adapter at 840 updates. The parent generated fresh starts by seeded PEFT initialization. The loader checks both the cache and B-only adapter hashes. See [parent code](https://github.com/esbenkc/kran-research/tree/991804da8c1076693085630f0a89e8c77d72b84f/projects/tell-chain-8b).
* In a scratch copy with no data/chain outputs, run `bash run_cells.sh mid`. This runs the two uncut cells, checks their ratio, audits B, then runs the fresh carrier cell. A nonzero exit at the final gate requires stopping. A recorded null T means no two consecutive passing checks through the cap. Never replace that value with 1200 when computing a ratio.

The mini used one process at a time. No paid model calls or laptop jobs. The run logs use /usr/bin/time -l. Local paths are shortened.
