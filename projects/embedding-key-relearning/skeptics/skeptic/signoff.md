role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — embedding-key-relearning (room theory-1204-nonlinear-key-lock)

## Verdict: REJECTED reproduced (answer to the question: No, below the band)

The frozen rule (PREREG 2(6)) gives REJECTED: on all 3 coupling-keyed seeds the table-relearning attacker reaches
90% of the loss gap at N* = 171,714 / 178,801 / 182,228 tokens, below F/2 of the frozen capped count
(F = 531,607 / 535,304 / 542,777). Positive controls pass on all 3, the common-random-numbers convergence check on s1
passes (ratio 1.141), and the midterm passed. The count over-prices the attack by about 3x; it does not under-price it.

## What I rebuilt, with my own code only (build's attack and analysis code not read)

- Forward pass and key: `vera_model.py` (my parent-room model, written from the state-dict keys), `vera_keys.py`.
  The stored coupling table equals the PREREG 2(1) formula to 1.5e-8; the exact inverse returns E to 5.3e-7;
  Q1, Q2 orthogonal to 2e-8. Midterm (a), (b) rebuilt on all 3 seeds: L(K) 3.454/3.440/3.442, paired affine g
  0.384/0.435/0.386 (bar < 0.5), affine R^2 0.469/0.475/0.474.
- Forecast: `vera_forecast.py` from the PREREG 2(4) text: F = 531,607 / 535,304 / 542,777, identical to
  data/forecasts.json, and posted (#37667) before any keyed attack. `vera_eq_check.out` checks both displayed
  equations of the post numerically.
- Status cells from build's raw data: `vera_rebuild_theta.py` scores build's saved relearned tables with my forward
  pass on the 2,048 frozen held-out windows: g equals build's JSON to 3.3e-5 on 9 cells; N* 171,723 / 178,846 /
  182,267 (build 171,714 / 178,801 / 182,228); N*/F 0.323 / 0.334 / 0.336.
- Independent attack (`vera_table.py`, `vera_grid.sh`, `vera_score.py`): my own Adam table attack, own minibatches,
  CPU, same frozen protocol (lr_rel 0.1, 16 x 128 tokens per step, P = 10, S_min 125, warmup 5% + cosine):
  N* 182,042 / 193,420 / 198,246 (6-9% above build), N*/F 0.342 / 0.361 / 0.365, seed-level 0.356 [0.327, 0.388]
  (t over 3 seeds on log2). Build's seed-level: 0.331 [0.314, 0.349]. Both entirely below 0.5.
- Convergence: build's 2x tables rebuilt (N*(2x) 196,009, ratio 1.141); my own 2x run: ratio 1.104. Doubling the
  passes lowers g slightly (the table fits its own text harder), so N*/F rises to 0.38 at most, still below F/2.
- Positive controls: build's end tables rebuilt, g 0.9960 / 0.9965 / 0.9977 at 2^20. My own noise draws at the frozen
  sigma (2 x RMS of K(E)) start at g 0.082 / 0.151 / 0.106 (bar <= 0.3).

## Null test: FAILED its frozen bar; explained, does not touch the headline

Table attack on unigram-shuffled public text (same token counts, no order), N = 2^21: g = 0.264 (s1) and 0.250 (s2)
at P = 10 (0.264 / 0.252 at P = 5); frozen bar g < 0.2. Cause: the floor of the gap, L(E) = 7.33-7.44 nats, is worse
than a word-frequency predictor (6.034 nats, `vera_unigram_floor.out`), so 33-35% of the gap is reachable from token
counts alone. The null stays below that floor, so word order carries everything above it. Measured from the
word-frequency floor instead, the attacker at N* has closed 84.6-85.0% (`vera_gu.out`). The post must report the null
as failed against its frozen bar and give this reading; PREREG 2(6) does not list the null in the status rule.

## Definitions checked for stretch

- "Nonlinear key": the best affine map of E onto K(E) closes 38-44% of the gap. The key is nonlinear by the frozen
  bar, not strongly nonlinear; the post should say so in numbers.
- "90% of the loss gap": includes the ~1/3 word-frequency share above; disclosed with g_u.
- The status needs N* outside [F/2, 2F] on the same side for all 3 seeds: all 3 below, margin ~1.5x below F/2.
- Scope: per-token, context-free keys on a fixed public table, d = 128, 4 layers, TinyStories, one attack protocol.
  The answer says the count mis-prices this attack; it does not say any key protects (the key falls at ~180k tokens).

## Timeline disclosure (DEVIATIONS 'FORECAST TIMING')
My keyed-model attacks ran from 02:23Z (nulls) and 04:11Z (status cells), before forecasts.json was committed
(04:40:27Z), but after my own F values were posted (01:58Z, #37667). F is a closed form of Delta and matches the file.
One pre-stamp smoke on the parent's rotation model is disclosed in PREREG section 1.

## Novelty
See novelty.md: no earlier measurement of the public-text price of relearning a trained-in per-token embedding key
under a frozen body, and no pre-registered forecast of it. The table lemma is elementary; credit the
embedding-relearning line (Artetxe et al., arXiv 1910.11856).
