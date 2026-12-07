# Attack, calibration and forecast details (for the expert foldout)

Owner: Bruno (build). Code: `code/attack_key.py`, `code/keys.py`, `code/train_key.py`, `code/select_key.py`,
`code/forecasts_key.py`, `code/conv_key.py`, `code/analyze_key.py`. Exact commands: `runs/queue.txt` (the runner's
job list, executed in order with `runs/env.sh`). Numbers marked TBD are filled from `data/` when the jobs end.

## Threat model in one line
The attacker holds every stored weight of the keyed model (body, tied head on the plain public table E, output bias),
the public table E, the key family and its public constants (w = 4, amp = 1.1), and the first N tokens of public text
(first half of the TinyStories validation split). It never reads `key.pt`.

## Attack (A): table relearning (status attack)
- Free parameters: a table T in R^{V x d} (V = 4,096, d = 128), started at the no-key table E.
- Loss: mean next-token cross-entropy on the attacker's own N tokens, model frozen, input for token t = T[t].
- Update (Adam on the entries of T, relative step):

  m <- b1 m + (1 - b1) G,  v <- b2 v + (1 - b2) G^2,  T <- T - lr_t * s * m_hat / (sqrt(v_hat) + eps)

  with G = dL/dT on one minibatch, s = 1/sqrt(d) (the entry scale of E), b1 = 0.9, b2 = 0.999, eps = 1e-8, and
  lr_t = lr * (linear warmup over 5% of the steps, then cosine to 0). Rows of tokens absent from the minibatch get a
  zero gradient; with Adam their moments decay, so they move only while momentum lasts.
- Minibatch: B = 16 windows of 128 tokens from the attacker's N tokens (non-overlapping windows of the N-token
  prefix; each (N, restart) walks its own random permutation, seeded by (restart_seed, N, restart), epoch by epoch).
- Steps: steps(N) = max(S_min, ceil(P N / (128 B))), S_min = 125, P = passes (5, raised to 10 by the frozen check).
- One run per N (K = 1: the start does not depend on the key). A run with a NaN loss or table scores g = -inf.

## Attacks (B), rotation, (C) (reported rows)
- (B) coupling family: Q1, Q2 in O(d) by Riemannian Adam (Adam on the skew part of Q^T G, step
  Q <- polar(Q (I - (lr_t / sqrt(d)) U)), polar factor by 3 Newton-Schulz iterations X <- 1.5 X - 0.5 X X^T X, 6 at
  the end); A1, A2 (entry scale 1) and B1, B2 (entry scale sqrt(2/(h d))) by Adam with relative steps. K = 4 restarts
  from public random draws; the attacker keeps the restart with the lowest loss on its own N tokens.
- Rotation family: R in O(d), same Riemannian step, K = 4 (det +1, -1, +1, -1).
- (C) affine: T = E W^T + 1 b^T, W from I, b from 0, Adam with relative steps (scale 1/sqrt(d)), K = 1.

## Parameter table
| parameter | value |
|---|---|
| windows per step B | 16 x 128 tokens |
| S_min | 125 steps |
| passes P | 10 (P = 5 failed the frozen 2x check, ratio 0.846) — TBD confirm from selection.json |
| schedule | warmup 5% of steps, cosine to 0 |
| Adam (b1, b2, eps) | 0.9, 0.999, 1e-8 |
| lr (relative) | table 0.1; coupling TBD; rotation TBD; affine TBD |
| restarts K | table 1, affine 1, coupling 4, rotation 4 |
| token grid (A) | 2^4 ... 2^21 (18 points) |
| token grid (B, rotation, C) | 2^5, 2^7, ..., 2^17 |
| held-out set | 262,144 tokens, second half of the validation split (scores only, never selects) |
| calibration eval | public.bin, first 262,144 tokens (never the held-out set) |
| seeds | coupling 1-3 (status), secret table 1-3, rotation 1-3 |

## Calibration (frozen rule: room post #37446 + #37461, written before any calibration run)
Calibration model: the parent's unkeyed calib_d128_s100b (13.1M tokens) with a planted coupling key (seed 999),
scored on public.bin. Rule: lr* = the lr with the highest mean g over N in {2^12, 2^15, 2^18, 2^21}; ties within 0.01
go to the smaller lr; a NaN cell is -inf.

| lr | g @ 4,096 | g @ 32,768 | g @ 262,144 | g @ 2,097,152 | mean |
|---|---|---|---|---|---|
| 0.01 | 0.317 | 0.400 | 0.746 | 0.974 | 0.609 |
| 0.03 | 0.345 | 0.546 | 0.870 | 0.996 | 0.689 |
| 0.1 | 0.327 | 0.642 | 0.921 | 1.004 | 0.724 |
| 0.3 | 0.327 | 0.675 | 0.929 | 1.003 | 0.733 |
| 1.0 | 0.339 | 0.665 | 0.920 | 0.992 | 0.729 |

Best mean 0.733 (lr 0.3); lr 0.1 is within 0.01, so lr* = 0.1 (inside the grid). No run diverged.

Passes check (frozen rule (3)): table attack with lr*, 1x and 2x steps with common random numbers, 18 N.
| P | N*(1x) | N*(2x) | ratio | rule |
|---|---|---|---|---|
| 5 | 201,841 | 170,679 | 0.846 | < 0.85: raise P to 10 |
| 10 | TBD | TBD | TBD | >= 0.85: keep 10; else P = 20 (cap) |

Positive-control noise (PREREG 2(5)), coupling s1: start g = 0.983 / 0.912 / 0.527 / 0.044 / -0.097 at
c = 0.25 / 0.5 / 1 / 2 / 4 x RMS(K(E)), so c = 2.

## Forecast (frozen, PREREG 2(4)) and the reported effective-dimension forecast (2(9))
- F_s: `iris/table_forecast.py` capped form, executed verbatim by `code/forecasts_key.py` on Delta_s from
  `code/delta_key.py` (held-out L(E) - L(K(E)), measured before any attack on that model); written to
  `data/forecasts.json` and committed before the first grid on that model.
- F_eff,s: per-occurrence empirical Fisher of each row at the true table from input gradients on the first 2^21
  pool tokens, alpha = d / mean ||K(E[t]) - E[t]||^2, p_eff,t(n) = sum_i n lambda_ti / (n lambda_ti + alpha).

## Compute accounting (PREREG 2(7))
attack FLOPs = 4 x P_body x (token passes summed over all steps and restarts at that N); training FLOPs =
6 x P_body x 13,107,200. Token passes per cell are in `data/analysis.json` (`token_passes`).
