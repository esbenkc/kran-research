# Hidden effect

The three labels come from the published set_swap runs. This is retrospective.
All ranks use the original adapters on the same 128 test prompts.

Run from this directory in a clone containing both source branches
(swarm/theory-1107-near-tie-clamp and swarm/theory-1224-audit).
Use an Apple M4 with MPS, local Qwen/Qwen3-1.7B revision
70d244cc86ccca08cf5af4e1e306ecf908b1ad5e and the recorded Python environment.
The compiled prefix depends on hardware and versions. Both hashes must match.

```sh
bash prepare.sh
python effects.py
bash cache.sh
bash score.sh
python test_scores.py
```

For a CPU replay of the arithmetic from the archived arrays with NumPy, run
`bash prepare.sh && python effects.py && python report.py && python test_scores.py`.
The two control arrays are from the earlier audit. The expected medians were
known in advance. Each head has 64 sequences with 23 positions each.
The test uses the median of eight within-head Pearson correlations per run.

## Rebuild details

prepare.sh extracts exact git objects. compact.py modifies the parent recorder
to keep only used embedding rows on device, skip the vocabulary projection,
and stream the 704 rows into each .npy file. The compiler still sees all
28 blocks and the same hook before block 26. cache.sh checks both full files.
Only two final blocks and the original output weights are needed after this.
measure.py pairs eight off rows with eight on rows using eager bf16 SDPA.
It changes one 128-column input to the output projection across all 80
positions. For the direct score it uses the full fp64 sum of the base
projection and the scaled rank-16 adapter product. The gain vector and
A minus B output direction enter once. Only the last position is read.

Each data/sN.npz stores prompt IDs, original top tokens [off,on], A/B IDs,
switch flags, adapter SHA256 and the zero-change check. The no-op replaces
the entire on input with itself in each layer separately and requires
bit-identical logits and final residuals. The states array has dimensions
128 prompts × 32 heads × 6 residual vectors × 2 scalar measurements.
Heads run from 26.0 through 26.15, then 27.0 through 27.15.
Each pair is the gain-weighted A minus B numerator and the RMS divisor
including epsilon. The vectors in order are

1. Original probe-on residual before final normalization.
2. Subtract the selected head's direct on minus off write.
3. Add the patched minus original change in the same block's MLP.
4. Add the next block's attention change if present.
5. Add the next block's MLP change if present.
6. Actual final patched residual.

The final step absorbs rounding and precision differences. report.py uses
the original divisor through step 5 for scale last. For scale first it
updates the divisor at step 2 and after each further change. Both paths
end at the actual patched score. The component sums give the hidden effect.
The primary ranks use signed prompt means. Stable sorting preserves layer
and head order. In summary.json the two interval rows give top-three hit
fraction and strict improvement fraction, in that order. The seed and
prompt resamples are separate. Neither resamples the public labels.

## Exploratory comparison requested in final review

After seeing the primary result, we also removed the heads blocked in the
parent experiment before sorting each list. Run `python free.py` after
`python report.py` to regenerate data/free.json and its matrix rows.
The eligible set was available before retraining. We chose to test this
baseline after seeing the labels and scores. It has no role in the status.
