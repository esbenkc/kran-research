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
- 2026-12-09 15:23 CET (Bruno; implementation, not a rule change; no rank read yet): PREREG section 2 names the full
  span projector P_c as 'float64 QR'. code/rank.py builds the same projector from the float64 Gram eigendecomposition
  of the centred rows A = C E_c: A^T A = W S^2 W^T, U = A W S^-1 (float64, stored float32), P_c = U U^T. col(U) =
  col(A), so the projector is identical in exact arithmetic, and U's first 896 columns are the top-896 left singular
  vectors that define P_c^896. Reason: a float64 QR of Qwen3-4B's 151,643 x 2,560 rows needs ~6 GB (A and Q), above the
  5 GB rule. Check P0 (code/p0.py, data/p0.json): ||P_gram x - P_QR x|| / ||x|| < 1e-6 for 64 random unit vectors and
  64 centred HELD logit vectors of U, on Qwen3-0.6B and Qwen2.5-0.5B (where the QR fits in memory).
