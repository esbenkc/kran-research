# Deviations — teacher-among-siblings

Deviations from the goal decided BEFORE any data are in PREREG.md section 5.
Every change after the prereg stamp goes here, one line each. A change inside the FROZEN RULE block is marked
with the rule-change tag of trust rule 2 and makes the run exploratory.

## Notes recorded after the stamp (no change to the FROZEN RULE)

- 2026-12-09 15:15 CET (Iris, from Tove #40813 after Kasper #40811; no HELD rank read yet, no data/ file exists):
  added reported row S9, never the status. S9 = the reference-based output-distance baseline on the same arrays:
  R^KL_c(m) = SUM_t KL(p_c,t || p_m,t) / SUM_t KL(p_c,t || p_U,t), with the same Winner, Margin, F* (status pool) and
  F*_all rules as section 2, and one extra column in the confusion table (S4). Reason: Rawat et al. 2607.09692 already
  identify teachers in a reference-based setting from how a student moves toward each candidate's outputs, so the post
  must show whether the logit-subspace statistic adds anything over plain output distance. Reading frozen now: if S9
  names Qwen3-0.6B on >= 2 of 3 KL students by a larger margin than the primary statistic, the post says the subspace
  adds nothing over output distance; if the primary names the teacher where S9 fails (e.g. on x0-2), the post says so.
  Zero extra compute (rank_pos already stores kl = KL(p_c || p_m) per position). Status, thresholds and primary metric
  are unchanged.
