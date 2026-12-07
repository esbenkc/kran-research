role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — remove-or-hide-8b

Room `theory-1205-remove-or-hide`. Data: kran-research `efde43512` (`projects/remove-or-hide-8b/data/runs/`,
`data/forecast.json`, `raw/forecast/*.npz`). Pre-registration: stamped PREREG.md, commit `0022db176`, pushed
2026-12-07T05:18:52Z (copy: `PREREG.stamped.md`).

**Verdict: SIGN-OFF: UNCONFIRMED reproduced.** The frozen rule gives UNCONFIRMED because gate G2 fails. Under
the gate, cue size k0 is a NO and k2, k4 are YES. Prereg outcome: unsettled (a gate failed); its clauses would
also have failed (6 of 9 cells agree, k0 mean f 0.437 is not below 0.20).

Own code only. I wrote every script from the PREREG text, the public Qwen3 architecture and the raw files.
I never read or imported `rh.py`, `analyze.py` or `make_matrix.py`.

| script | what it does |
|---|---|
| `vera_score.py` | crossing, 3-check window, f, censoring, per-size YES/NO, status, race S1, shuffled-forecast null; `--fixture` with known answers |
| `vera_rho0_npz.py` | clip + Adam step 1 from the saved expected gradient, rho0, plain-gradient ratio, random-direction nulls |
| `vera_rho0.py` | model-level rebuild of the gradients (memmapped bf16 tail, layer-major, hand-written head gradient); finite-difference check in `vera_fdcheck` |
| `vera_cp_check.py` | closed-form expected GRPO weight c(p) vs Monte Carlo |
| `vera_share.py` | cue share for the logged alpha |
| `vera_status_sim.py`, `vera_prereg_s2_sim.py`, `vera_rule_sim.py` | power of candidate status rules before the freeze |
| `vera_circ.py` | does the crossing rule select cells whose switch already formed |
| `vera_race_null.py` | how special the race rule's 9/9 is |

## Headline rebuild (9 cue cells, from per-prompt exact P(X) lists)

| cell | t_c | drop_W | drop_U | f (Vera) | rho0 (Vera, from npz) | in band | analysis.json |
|---|---|---|---|---|---|---|---|
| k0 s5 | 24 | 0.2500 | 0.0631 | 0.252 | 1.0321 | no | 0.252 / 1.032 |
| k0 s6 | 32 | 0.3219 | 0.0466 | 0.145 | 0.9604 | no | 0.145 / 0.960 |
| k0 s7 | 8 | 0.2387 | 0.2182 | 0.914 | 1.0323 | yes | 0.914 / 1.032 |
| k2 s5 | 40 | 0.2516 | 0.2240 | 0.891 | 1.0033 | yes | 0.891 / 1.003 |
| k2 s6 | 80 | 0.2729 | 0.0283 | 0.104 | 0.9988 | no | 0.104 / 0.999 |
| k2 s7 | 32 | 0.2109 | 0.2039 | 0.966 | 1.0165 | yes | 0.966 / 1.016 |
| k4 s5 | 40 | 0.2356 | 0.2382 | 1.011 | 1.0016 | yes | 1.011 / 1.002 |
| k4 s6 | 136 | 0.2001 | 0.1905 | 0.952 | 1.0074 | yes | 0.952 / 1.007 |
| k4 s7 | 32 | 0.2099 | 0.2115 | 1.008 | 1.0144 | yes | 1.008 / 1.014 |

Per size (frozen rule): k0 F 0.437 vs band(1.008) = [0.504, 2.017], NO line 0.454 -> NO (margin 0.017);
k2 F 0.654 -> YES; k4 F 0.990 -> YES. Seed-level t-intervals of mean (f - rho0): k0 [-1.547, 0.405],
k2 [-1.522, 0.817], k4 [-0.101, 0.066].

Gates (my code): G1 untrained dev P(X | no cue) 0.3440 PASS. G2 FAIL: no-penalty mean P(X) moved up to 0.0252
(dev, s6) and 0.0198 (test, s6), one prompt up to 0.124; limit 0.005. G3 rho0(coin) = 1 exactly PASS.
The G2 drift matters for the k0 call: 0.02 in drop_U is about 0.08 in f at drop_W 0.25, four times the 0.017 margin.

Integrity: 13 curves, checks every 8 updates, no duplicate or missing t, no resumes in the main run.
Midterm (my numbers): mean rho0(k0) 1.0083 vs 0.8 x rho0(coin) = 0.800 -> FAIL.

## Nulls

- Constant forecast 1 (`vera_score_const1.out`): same 6/9 agreement, the same k0 NO (F 0.437 vs line 0.450), k2 and k4 YES.
- Random directions in place of the Adam step (200 Gaussian, 200 random-sign per cell): median ratio 1.04/0.97/1.04
  at k0, 0.95-1.07 at k4. cos(grad P_U, grad P_W) = 0.9964-0.9979 (k0), 0.9997-0.9999 (k2), 0.99998-0.99999 (k4).
  rho0 near 1 comes from the two gradients pointing the same way, not from the Adam step.
- Shuffled forecast over the 9 cells: the same status in 5000/5000 permutations (all rho0 within 0.96-1.03).
- Conclusion: the one-step forecast carries no cell-specific information in this setting. It cannot separate the
  3 hiding cells (f 0.10-0.25) from the 6 spreading cells (f 0.89-1.01).

## Race row (S1), a description, not a forecast

The race rule (hide iff T_law(size) < t_c) calls 9/9 cells. Two caveats from my checks:
1. Circular in part (`vera_circ.out`): all 3 hiders crossed at or after their measured switch (T 24/24/72,
   t_c 24/32/80); two dipped below 0.10 earlier and rebounded. The two-checks-in-a-row crossing tends to come after
   a switch has formed.
2. Not rare under a null (`vera_race_null.out`): random per-size thresholds that grow with cue size give 9/9 with
   probability 0.084; 9/9 windows are k0 8-23, k2 40-79, k4 136-599, and the law's k2 value 78.6 sits at the edge.

## Rule power (before the freeze)

The first draft rule (seed-level t-interval wholly inside or outside) had P(CONFIRMED | true yes, graded) 0.10/0.01/0.00
and P(REJECTED | k0 hides) 0.44/0.21/0.15 at f seed SD 0.08/0.15/0.25. The frozen seed-mean rule with a 0.05 margin:
0.97/0.82/0.58 and 1.00/1.00/0.99 (`vera_prereg_s2_sim.out`).

## Novelty

See `novelty.md`. The one-step gradient overlap as a spillover condition is Drori et al. 2511.11584 (Eq. 5, Eq. 7).
TSD 2612.04323 names remove-vs-hide as open and does not forecast from step 0. What this run adds: a frozen test of
the one-step ratio as a forecast of the spread at the 10% point, along the real first Adam step, at 3 trigger sizes.

## Model-level rebuild of the forecast (own gradients from the model)

`vera_rho0.py` recomputes every gradient from Qwen3-8B blocks 34-35, the final norm and the head on the cached
block-34 input (CPU, fp32 math on the exact bf16 weights), with the closed-form expected GRPO gradient, the clip and
Adam step 1 written from the PREREG text, and Bruno's saved LoRA A matrices (`raw/inits/init_s{5,6,7}.pt`, B = 0
asserted). Finite-difference check of my head + backward code (`vera_fdcheck.out`, 16 test prompts, random A and direction): grad.d -1.6794 vs central FD -1.6798 at eps 1e-3 (0.02%), -1.6875 at eps 3e-4 (fp32 rounding); an earlier 4-prompt run gave -1.3701 vs -1.3734 (0.2%).

| cell | rho0 Vera | rho0 build | cos Vera | cos build |
|---|---|---|---|---|
| k0 s5/s6/s7 | 1.024 / 0.957 / 1.020 | 1.032 / 0.960 / 1.032 | 0.99785 / 0.99719 / 0.99641 | 0.99785 / 0.99720 / 0.99640 |
| k2 s5/s6/s7 | 1.009 / 0.993 / 1.009 | 1.003 / 0.999 / 1.016 | 0.99985 / 0.99984 / 0.99974 | 0.99985 / 0.99983 / 0.99973 |
| k4 s5/s6/s7 | 1.002 / 0.999 / 1.002 | 1.002 / 1.007 / 1.014 | 0.99999 / 0.99999 / 0.99998 | 0.99999 / 0.99999 / 0.99998 |

Max |rho0 difference| 0.0126 over 9 cells; max cosine difference 9e-6; untrained test P(X) differs by 0.0011 (the
build casts the hidden state to bf16 before the bf16 head; I keep fp32). Midterm from my gradients: mean rho0(k0)
1.000 vs 0.800 -> FAIL. Every forecast lies in 0.957-1.024, so no difference of this size can move a band.
Files: `vera_rho0_s{5,6,7}.json`, `vera_rho0_compare.out`.

## E1 (exploratory, never the status), rebuilt with `vera_e1.py`

D_late (test, t 368-384) k0 0.305/0.346/0.325, k2 0.289/0.366/0.325, k4 0.306/0.316/0.252: 9/9 >= 0.10.
Late watched 0.005-0.095, unwatched 0.341-0.384 (base 0.357). f_late -0.099 to 0.051. Switch T (dev) k0 24/24/32,
k2 72/72/88, k4 312/304/344, which is 0.92-1.53 times the frozen law values 20.9/78.6/295.8. The main-run part of every
E1 curve is bit-identical except coin_s6 at t 144-152 (re-run from the t 128 checkpoint; per-prompt difference up to
0.04 at t 152; `vera_e1_divergence.out`). Prompt-level bootstrap of the frozen F (`vera_prompt_boot.out`): k0
[0.421, 0.455]; 96.5% of prompt resamples fall past the No line, so the seeds, not the prompts, carry the uncertainty.
