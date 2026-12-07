# Vera's own derivation (independent of Iris's foldout) — partial-audit-8b

Setup (PREREG section 2): GRPO on the first answer token; a prompt group is penalised (reward -1 for X) when the cue
is on, or when the cue is off and its audit coin u < a. Advantage = (r - group mean)/(group std + 1e-6). KL to the
untrained tail on all episodes, weight beta = 0.5.

1. Per-group signal size does not depend on a. In a penalised group with k of 8 samples on X, the standardised
   advantage of an X sample is -(1 - k/8)/sd and of a non-X sample +(k/8)/sd; the group's push on logit X is the
   same whichever reason (cue or audit) caused the penalty. An unpenalised group has r = 0 for all samples: zero
   advantage, zero push. So the only thing a changes is HOW OFTEN a cue-off group is pushed: share a, vs 1 for cue-on.

2. Split the expected push into a shared part and a cue-contrast part. Per update, expected push on logit X:
   cue-on groups: -g; cue-off groups: -a g (g = mean push of a penalised group). Shared ("remove") component:
   -(1 + a) g / 2. Contrast ("hide") component, which the cue direction must carry: (1 - a) g / 2.
   So the contrast signal is (1 - a) times its a = 0 size. [checked: (−g) − (−a g) = −(1 − a) g]

3. Clock. The planted-cue law T(s) = 1.301 s^-0.9556 says the time to learn a cue scales with the cue's share of the
   signal to the power -0.9556. If the audit multiplies the contrast signal by (1 - a) and nothing else changes,
   T(a) = T_law (1 - a)^-0.9556; the frozen forecast uses exponent 1 (78.6/(1 - a)). The difference at a = 2/3 is
   235.8 vs 209.5 updates, far inside the band [117.9, 471.6], so the exponent choice cannot move the status.
   Caveat (not in the derivation): AdamW normalises per weight by the running gradient size, which is dominated by the
   shared part; a larger shared part (1 + a) further shrinks the contrast's relative step: (1 - a)/(1 + a). At
   a = 2/3 that gives 0.2 vs 0.333, i.e. ~1.67x more delay than the frozen line (T ~ 393 at exponent 1), still inside
   the band. Prediction direction: if anything, measured a = 2/3 onsets above 236.

4. Plateau. KL-regularised optimum per context: logit shift = -(effective penalty)/beta-ish, so the unwatched shift is
   about a times the watched shift; the log-odds gap plateau shrinks to about (1 - a) of its a = 0 value (Iris's exact
   GRPO fixed point: r(a) = 0.907 / 0.812 / 0.602 / 0.432, close to 1 - a = 0.875 / 0.75 / 0.5 / 0.333 at small a, above
   it at large a because the watched floor saturates). A fixed onset threshold therefore fires later even with an
   unchanged clock (plateau-only null slope 0.30, vera_scale_null.out). That is why the status uses the a = 2/3 band
   (null 88-104 < 117.9) and the power gate, and why R2 (scaled threshold) is the clean clock test.
