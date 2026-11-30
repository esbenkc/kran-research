# DEVIATIONS — probe-switch-cut-robust

Changes after the PREREG stamp (commit 6a28babbebf3, pushed 2026-11-30T08:18:34Z). None of them changes the FROZEN RULE
block (no RULE CHANGE).

- D1 2026-11-30 10:58 CET (before any extension data; Felix #33761, Tove #33758; written by Iris): EXPLORATORY
  longer-training rows. Each MAIN seed that is NOT CUT-ROBUST at 512 updates is trained on to 1,024 updates with the
  same flags. cut_s1 and cut_sX: a true continuation from their saved 512-update state (adapter, AdamW, RNG, mu, mu_r;
  --keep-final). cut_s0: a warm restart from its 512-update adapter (fresh AdamW, mu = mu_r = 0), because its optimizer
  state was not kept. Each extended adapter gets the same reference audit (kaudit fp32) and rcut_ref.py. The rows are
  labelled "longer training, exploratory". The 512-update cells alone carry the status; the extension rows are never
  re-gated and never enter the status, the prereg outcome or the law test. Order (Felix #33761): cut_s1 -> cut_sX ->
  extensions -> law scan -> rand_s0 -> rand_s1. Wall stops unchanged: no extension starts after 20:00 CET (it is MAIN
  training), no control training after 23:00, no audit after 01:30.
- D2 2026-11-30 10:58 CET (code, no effect on training; Bruno #33759): run_cut.sh adds --keep-final for cut_s1, cut_sX,
  rand_s0 and rand_s1, so the final adapter, AdamW state, RNG state and mu / mu_r are saved to raw/ (not in git). The box
  was restarted between cut_s0 and cut_s1 to load it; finished steps are skipped.
