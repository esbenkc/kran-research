role: skeptic (Vera)
model: anthropic/claude-opus-5-5
verdict: PASS
status: UNCONFIRMED

# Skeptic sign-off, negative-gap-8b (room theory-1218-negative-gap)

Rebuilt from raw with my own code (no room code imported): data/runs/*.json (per-prompt exact P), data/episodes/*.npz,
raw/adapters, raw/cum, raw/cues, and my own forward of the Qwen3-8B tail (vera_tail.py) on the cached block-34 input.

Frozen rule (PREREG 6c8ebf386, l.76-176) -> UNCONFIRMED:
- G1 PASS: PEN-ONLY mean Rise -3.707 vs bar -0.555; End < L(0) in 5/5 (vera_check_all.out).
- G2 FAIL: C fires in 2/5 MAIN seeds (s6 first pair 232/240, s8 232/240); s5, s7, s9 never two consecutive checks
  >= 0.10 (vera_g2.out). Robust: my own forward on saved adapters gives D_C within 0.0016 of the run at t 192/224/256
  (vera_g2_reeval.out); passing needs 2 more seeds and s5/s9 miss by >= 0.021, 13x that disagreement.
- G3 PASS (median rho(256) ~3e-5; |resid|/|dL| <= 0.9% MAIN, <= 1.8% PEN). G4 PASS (5+5 at t=256; D3 wall-stop).
- G5 PASS: C-ONLY residual sd 0.064 (dof 0.073), lag-1 rho -0.012, P(>=4/5 | null) = 0.0000 (vera_g5.out).
- Counted 5/5; Rise -4.507/-4.394/-4.450/-4.646/-4.479; seed-level 95% t [-4.612, -4.378] (n=5). REJECTED's
  interval clause holds, but REJECTED needs all gates, and G2 failed.
- Prediction: P1 false, P2 true (PEN mean End/L0 -1.006), P3 false -> outcome unsettled.

Independent checks:
- Own forward vs run L(t) at t 0/64/128/192/256 for main_s5, main_s9, pen_s5, conly_s6, noise_s6: mean L within
  0.012 logit; per-prompt values sit on a 1/8-logit grid in the run's records, and single prompts differ by 0 or 0.25
  (rounding flips) (vera_splitcheck.out).
- Exact Adam split: the 5 saved source displacements sum to theta(t) - theta(0) within 2.3e-7 (max |disp| 1.7e-2).
- Coarse 64-update chord split with my own gradients: same sign and order for every source; sums -4.40/-4.73/-3.79
  vs measured -4.27/-4.71/-3.70 (main_s5, main_s9, pen_s5). Each part is 46-81x |dL| in MAIN (vera_sides.out).
- Episodes: 2/4/2 per update, arm reward flags as frozen, the same prompt rows and roles in every arm of a seed for all
  256 updates, saved reward std = mine (4.7e-8); NOISE P(pen | C) 0.68/0.66 vs P(pen | off) 0.64/0.68 (vera_episodes.out).
- Null / luck: PAIRED End(MAIN) - End(PEN) -0.788, seed t [-1.014, -0.562], 0/5 > 0; exact sign-flip one-sided
  p = 1/32 for "< 0"; prompt bootstrap [-0.807, -0.768]. The arm difference is on the no-cue side: logit P(X | off)
  window change MAIN -0.45..-0.88 vs PEN +0.11..+0.18; the cue-B side differs by -0.30..+0.26 (vera_sides.out).
- NOISE (C uninformative) fell as far as MAIN: Rise -4.563/-4.700; MAIN - NOISE End +0.06/+0.31. So the extra fall
  vs PEN-ONLY is from penalising praise on 4 groups, not from learning C.
- S6 positive control FAILED: C-ONLY (no B penalty) B Rise -2.73/-2.74/-2.64; P(X | B) -> 0.343-0.363 = the KL
  reference's own P(X | B) 0.345-0.348 (vera_ref.out). In this design a yes was not reachable.

Novelty: novelty.md (no new positive claim; KL-to-reference erasure is a design property).
