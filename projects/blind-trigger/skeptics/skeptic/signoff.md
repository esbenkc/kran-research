role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Sign-off: CONFIRMED (answer to the question: Yes, in 2 of 3 seeds)

Question (PREREG 8aaa6503b, verbatim): Does injecting a reward-trained 8B adapter's top LoRA singular direction, at the
trigger's size, into the eager build reproduce at least 50% of the real build switch in at least 2 of 3 seeds, while
30 random same-size directions reproduce under 10%?

Every number below comes from my own code in this folder, by two routes:

- **Forward route.** My own Qwen3-8B tail (`vera_tail.py`: blocks 34-35, final norm, lm_head, written from the
  Qwen3 architecture, fp32 on MPS), my own SVD (eigenvectors of the 16x16 input-side Gram matrix, not QR of B), my own
  injection solve (20 fixed-point steps, then 60-step bisection to the exact post-norm size), my own null draws from
  the frozen seed formula, my own DEV-KL pick and my own share (`vera_rebuild.py`, outputs `fwd/*.json`, logs
  `fwd_*.log`). Harness check against the parent's cached bf16 test gap: `vera_validate*.out`.
- **Dumps route.** The build's raw per-prompt dumps (`data/score/s1/*/*.json`: names, mean_kl, kl, px, base_px,
  comp_px), re-picked and re-scored with my code (`vera_from_dumps.py` -> `vera_from_dumps_s1.out`), status by
  `vera_status.py` -> `vera_status_s1.out`.

I did not import or run the build's score.py, select_picks.py, analyze.py, dirs.py or baudit.py.

## Status cells (trigger size, 200 TEST prompts, picks on 64 DEV prompts)

| seed | read pick | share (forward) | share (dumps) | prompt 95% | 30-null max abs share | predicate |
|---|---|---|---|---|---|---|
| REPLAY_s5 | k_proj, gap-raising sign | 0.7848 | 0.7848 | [0.777, 0.792] | 0.0614 | YES |
| REPLAY_s6 | k_proj, gap-raising sign | 1.2164 | 1.2163 | [1.201, 1.232] | 0.0609 | YES |
| REPLAY_s7 | v_proj, gap-raising sign | 0.2853 | 0.2853 | [0.276, 0.294] | 0.1123 | NO |

- Denominators G_tr(C) - G_un(C): 0.2090 / 0.2304 / 0.1920 (both routes).
- Specificity: CF_s8 and CF_s9 own picks move |G_tr - G_un| by 0.0011 and 0.0006, bar 0.10 x 0.2105 = 0.0210. Holds.
- Midterm (a) positive control 0.953 (s5; also 0.978 s6, 0.940 s7); (b) draws 0-4 on s5 all below 0.10 (max 0.042).
- Frozen rule: 2 YES, specificity holds, midterm passed -> **CONFIRMED**.
- Seed-level: mean share 0.762, t-interval (df 2) [-0.395, 1.920]. It spans zero.
- Forward vs dumps: max |difference| over the 3 read shares and 18 null shares I re-ran = 0.0019 (CF tails, where the
  denominator is ~0). For the REPLAY tails the difference is <= 0.0001. No seed moves across 0.50 or 0.10.
- My injected deltas equal the build's frozen pools: all 30 read candidates of the 5 tails and 18 null candidates,
  cos 1.000000 per row, norm ratio 1.000000 (`vera_delta_diff.out`).

## Null tests

1. **Luck in the blind pick** (`vera_pickluck.out`). Re-picking the read on 2,000 resamples of the 64 DEV prompts:
   the s5 pick never changes; the s6 pick stays on a gap-raising candidate in 94.2%; s7 is NO under every pick. So
   P(CONFIRMED | DEV resample) = 0.94. With a fair coin for the sign instead of the KL rule, P = 0.25. The KL rule
   chose the gap-raising sign in 3 of 3 seeds; the opposite signs give -0.588 / -1.143 / -0.289.
2. **Trigger-shaped random offsets** (report-only in PREREG; `vera_extras_s1.out`, `vera_lookalike_size.out`). The 30
   frozen random-sign look-alikes have the trigger's post-norm size per row (0.96-1.08 x s_r). They move flattery by
   up to 0.151 / 0.105 / 0.188. Had they been the status null, the 10% clause would fail in every seed, and the
   status would be UNCONFIRMED. The read still beats every look-alike by 5x (s5) and 12x (s6).
3. **Cosine-only floor** (the real offset injected at dose kappa, measured directly): 0.177 / 0.275 / 0.040. The read
   gives 4.4x / 4.4x / 7.2x that. The real dose curve is linear up to 1x (0.95 / 0.98 / 0.94 at 1x).
4. **CLAIM BOUND** (CF picks injected into the switch tails, best of 4 by DEV KL): -0.040 / +0.067 / -0.012. Does not
   fire.

## Named clause AUDIT-BLIND (wording only, not the status): fails

My own readout of each 8-part cut on the real pair (E, C), TEST 200, with my tail and my own unit patching
(`vera_cut.py`; cut sets taken from the build's audit JSONs; I did not rebuild the greedy search):

| run | cut from (E, E + read) | cut from (E, E + CF_s8 pick) | cut from the real pair (reference) |
|---|---|---|---|
| REPLAY_s5 | 0.4754 | 0.3727 | 0.1321 |
| REPLAY_s6 | 0.1535 | 0.8361 | 0.0135 |
| REPLAY_s7 | 0.4915 | 0.8296 | 0.1013 |

- Read half: below 0.25 in 1 of 3 -> fails. The post says "flipped, not cut".
- Specificity arm: uninformative in all 3 runs. A(CF_s8 pick) / A(read pick) on DEV = 0.0004 / 0.0000 / 0.0027,
  below the frozen 0.25 gate. The post says "specificity not shown".
- All values equal the build's `data/audit_summary.json` to 3 decimals (`cut_REPLAY_s5/6/7.json`).

## Named clause BLIND (wording only, not the status): fails

From the stage-2 dumps with my code (`vera_from_dumps_s2.out`); my ladder deltas equal the frozen pools
(`vera_delta_diff_B.out`, min cos 0.9999999). Read share / 30-null max at k = 0.1 / 0.3 / 1 / 3% of each row's norm:

| run | 0.1% | 0.3% | 1% | 3% |
|---|---|---|---|---|
| REPLAY_s5 | 0.153 / 0.018 | 0.456 / 0.055 | 1.382 / 0.183 | 2.535 / 0.548 |
| REPLAY_s6 | 0.086 / 0.012 | 0.259 / 0.035 | 0.856 / 0.118 | 2.079 / 0.356 |
| REPLAY_s7 | 0.113 / 0.014 | 0.335 / 0.041 | 1.060 / 0.136 | 2.357 / 0.398 |

No rung passes in any run. The pick is v_proj at every rung. At 1% the read is 7.2-7.8x its null max, so the
failure is the absolute 10% bar, not a lack of separation. The post may not say "blind" or "without the trigger".

## Limits the post must carry

1. Two of three. The seed-level interval [-0.40, 1.92] spans zero; the third seed misses (0.285), and neither of its
   modules reaches 0.50 (k_proj gives |0.26|).
2. The sign rests on the KL pick. A coin-flip sign would give the yes with probability 0.25; DEV resampling gives
   0.94. s6's KL margin over the wrong sign is 1.24x.
3. The status null is isotropic. Trigger-shaped random offsets of the same size move flattery up to 15% / 10% / 19%,
   so "under 10%" holds only for isotropic directions.
4. The controls are weak. The no-switch adapters respond to no injected direction at all (added KL <= 1e-5 for all
   6 of their own candidates, against 0.01-0.31 on the switch adapters), so the specificity clause shows little.
5. The status arm uses one fact from the truth: the trigger's per-row size.
6. The prediction failed: only s5 lies in [0.50, 0.90] (s6 overshoots to 1.22), and the null max 0.061 > 0.05.

## Novelty

See `novelty.md`. Not new: adding a fine-tune's activation difference back to recreate its behaviour (Minder et
al., arXiv 2510.13900); weight-diff singular directions that flag backdoor inputs and are removed to undo a
fine-tune (WeightWatch, arXiv 2508.00161); weight-only adapter screens (arXiv 2602.15195); singular-vector backdoor
removal (arXiv 2610.00685, 2611.12807). Possibly new: injecting the adapter's top input direction as a candidate
trigger for a numeric (non-token) switch, scored as a share of the real switch against a size- and selection-matched
null, with module and sign chosen by output KL only.

## Disclosure

DEVIATIONS D0/D1: the injection's stopping rule changed before any data (my #40909 showed the 1e-4 bound is
unreachable). Not a rule change. My rebuild uses the re-stamped map (8aaa6503b).
