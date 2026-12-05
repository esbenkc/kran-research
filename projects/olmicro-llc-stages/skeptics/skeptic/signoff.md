role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — olmicro-llc-stages

SIGN-OFF: UNCONFIRMED reproduces. The question is not settled, for three separate frozen reasons, each rebuilt
with my own code from the raw files (no build scripts reused).

## What I rebuilt

| Check | My number | Build's number | Code |
|---|---|---|---|
| Ai2 full-set accuracy, 8 tasks, stage1/stage2 final | equals PREREG section 1 in all 16 cells; Ai2 instance accuracy == argmax(sum_logits)==label in 100% of rows | same | vera_ai2.py |
| Eval gate idx 0 (125 docs) | naturalqs .192 vs Ai2 .224 = -0.032 > 0.03: FAIL; other 7 within 0.03 | same | vera_evals.py |
| Eval gate idx 39 (38,147) | all 8 within 0.03 | same | vera_evals.py |
| Scorer change mid-sweep (f0d4823bc) | idx 2 re-scored on MPS: max abs log-lik diff 0.0, 0 argmax flips over 1,000 items | same | inline diff (room #35187) |
| RRR truth (M=N=3000, H=4700, r=500) | 4,420,000 (Aoyagi & Watanabe; 12,960-case selftest, 0 failures) | 4,420,000 | vera_rrr.py |
| RRR gate, 27 walks | lambda_hat from raw blocks = file (max rel diff 2.8e-16); 0/27 settle (gaps 0.13-0.55; half2 > half1 in 27/27); best -0.2148 (gamma 100, c 0.03) | same | vera_calib.py |
| Independent sampler (my numpy SGLD, own teacher) | 300 steps: -0.231, gap 0.163; 3,000 steps: share of truth 0.856 @300, 0.950 @1,000, 0.986 @2,000, 1.009 @3,000 (mean 0.998 over 2,000-3,000), still drifting up | n/a | vera_rrr_walk.py |
| G1 forecast (Iris, committed before data) | 7/9 cells within 0.10, Spearman 1.00, settle call 9/9; strict rule FAILS, looser rule holds; forecast low in 9/9 cells (sign test p = 1/512) | same | vera_calib.py |
| E (frozen 2(4)) | {1, 4, 6, 7} | see post | vera_evals.py |
| J2 even sub-grid, 60 walks | my lambda from per-step losses = stored (max diff 0); 0/60 settle (median gap 0.511) | same | vera_sweep.py |
| Change points (raw abs 2nd diff, suppression) | LLC steps 2k/10k/26k, H_LLC = 1; loss 2k/14k/28k, H_loss = 1; weight norm 4k/8k/36k, H = 2 | see post | vera_sweep.py |
| Seed level (3 chain seeds) | H per chain 1/1/2, mean 1.33 [-0.10, 2.77] (t-interval, df 2) | see post | vera_sweep.py |
| Viability on the even sub-grid | hit positions j 1..4 only; max 2 hits; exact P(H_null >= 2) = 0.0714: DEAD | — | vera_power.py, vera_sweep.py |
| Viability on the full grid (not run) | max 3 hits, P(3) = 0.0031; frozen power at SNR 4: step 0.975, kink 0.868 | — | vera_power.py |
| Sharpness rival (h_max, 20 even indices) | change points 2k/10k/26k = the LLC's exactly; r(LLC, h_max) 0.991 levels, 0.847 first differences (19 pairs), permutation P(r >= 0.847) = 0.0001 | same | vera_sweep.py |
| Iris's trace identity (rule frozen in room #35189: within 20% at >= 16 of 20) | predicted = nbeta eps 200.5/2 (trH - nbeta abs(g)^2) from the 10 logged Hutchinson probes: resolved 20/20 (max SE 3.2% of trH), within 20% at 20/20: HOLDS; residual median +8.8% (-6.2% to +13.5%); r 0.995 levels, 0.961 changes; predicted bends 2k/10k/26k = measured | — | vera_trace.py |

## Null tests
- Exact random-placement null by full enumeration (6,545 valid 3-sets on the full grid, 560 on the even grid); Monte
  Carlo agrees to 0.004.
- Event-shift null for the observed LLC change points (all 58,905 placements of 4 events on 1..36): P(H >= 1) = 0.876.
- Linear-transient check of the 60 Olmicro walks: straight-line R^2 median 0.976 (min 0.933); halves gap 0.511 vs
  0.501 for a pure linear ramp. The 300-step readings are early-diffusion slopes, not equilibrium LLCs.

## Caveats the post must carry
- The frozen power sigma (level chain-to-chain sd / sqrt 3 = 0.880) implies a 2nd-difference noise of 3.88 per
  chain, but the measured chain-to-chain spread of 2nd differences is 1.41 (chains share noise streams across
  checkpoints; first differences correlate 0.79-0.89 between chains). The frozen power check is therefore
  conservative. It does not affect the status (the gates already failed).
- PREREG 2(2) writes nbeta = 82.06; the code uses 512/ln 512 = 82.073 (the correct value).
- One released training trajectory: the seed axis is SGLD chain seeds only.

## Novelty
See novelty.md: no published test of SGLD-LLC change points against benchmark skill emergence with a loss rival.
