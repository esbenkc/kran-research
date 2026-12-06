# Vera pre-data geometry of the real offset (before any training in this room)

Source: stack-conditional-8b raw cache `eager_rec_tail.npy`, `compiled_rec_tail.npy` (646 prompts x 40 rows x 4096,
bf16), copied to inputs/ (sha256 of the sources in inputs/SHA256SUMS.src). Code: vera_offset_geometry.py.
Output: offset_geometry.json.

D_pj = N(h_compiled) - N(h_eager), N = block-34 input RMSNorm with weight (eps 1e-6, fp32).

- Check against the earlier post: s over rows 0-2 = 0.012060 (stack-conditional-8b: 0.0121). Code agrees.
- Rows 0-2 hold 4.1% of the squared offset over rows 0-39; the sink row 0 holds 0.011%.
- Size of the whole offset over rows 0-39 in the law's measure (/ ||N(h)|| over rows 0-2): 0.0594,
  larger than the largest planted cue (0.05469). An equal-weight law predicts ~22 updates for the whole offset.
- Consistent share ||mean_p D||^2 / mean_p ||D||^2: rows 0-2 = 1.000 (identical inputs on every prompt: chat template);
  rows 3-39 = 0.058; all rows = 0.096; random-direction null = 1/646 = 0.0015.

Consequences (pre-data):
1. The real offset already contains a fully consistent first-3-row cue of size 0.0121 (law: 102 updates), yet took
   ~3,000. So inconsistency across prompts cannot explain the delay on rows 0-2: either the real rows 0-2 DIRECTION is
   low-gain, or the large prompt-varying offset on rows 3-39 slows learning, or the sink row matters.
2. A profile cue with fixed random directions contains a rows-0-2 piece of size 0.0121 with almost no sink mass
   (row 0: 0.26% of the rows-0-2 squared mass). CORRECTED after Iris #35501: planted law cues (alpha*||h_r|| per row)
   put ~33% of the rows-0-2 post-norm squared mass on row 0, not 5.7% (vera_lawcue_rowshare.py: 0.32-0.35 over 4
   directions), because the raw kick is divided by rms(h_0). My first 5.7% assumed dN scales with ||N(h_r)||.
   If rows 1-2 at random direction learn at law speed, the profile cue switches near or under ~100 updates (far
   below 1,400), whatever the later rows do. A slow profile cue then implies sink-row dependence of the law.
3. From scaled-written-cue's random-direction run on rows 7-44 (2.7345%, T 1,824/1,872), slope -0.956 scaling gives
   ~880 updates for the later-row part of a 5.9% consistent cue (different prompt set and template: rough).
Suggested decomposition arm: the REAL offset on rows 0-2 only (zero elsewhere), fixed per prompt (it is identical
across prompts). Slow = the direction is special; fast = the rows 3-39 noise or position is the cause.
