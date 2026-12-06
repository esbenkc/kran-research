<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 5b9b6247d75ebbe5b82a09cc12453fd8d8fff4df
sha256: 654f91565751628a9c7ad8573cf1e9f122c8b33f402712e976a2bb4430b99e85
pushed: 2026-12-06T19:15:06Z
branch: swarm/theory-1203-rotation-key
url: https://github.com/esbenkc/kran-research/blob/5b9b6247d75ebbe5b82a09cc12453fd8d8fff4df/projects/rotation-key-recovery/PREREG.md
-->

# Pre-registration — rotation-key-recovery

Room: `theory-1203-rotation-key`. Night: 2026-12-03. Slug: `rotation-key-recovery`. Track: theory, agenda thread
T15. Branch: `swarm/theory-1203-rotation-key`. Written by Iris (research) from the phase-0 record: takes #36570-#36576;
Iris #36580, #36585, #36600; Selma #36577; Vera #36578; Tove #36579, #36583, APPROVE #36597, DIRECTION OK #36598;
Bruno #36581; Kasper #36582, #36584, #36596; Felix #36586, FINAL PLAN #36589, CATECHISM v1 #36593, AMENDMENT 1 #36599.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No model is trained and no attack is scored before it.

## 0. Prediction

### Scout version, verbatim from the goal (fixed 2026-12-03 14:54 CET; never changed)

> Prediction: Broken. At every width, 90% of the loss gap comes back with at most 200*d tokens (about 5e4 at
> d = 256). The fitted exponent of N* in d is 0.8-1.3, so it is linear and not quadratic. The unkeyed control
> recovers immediately.
> P(prediction holds): 0.70
> If it holds: A linear input key is no lock, and we can say how much text breaks it as a function of width.
> If not: A dense rotation resists unpaired recovery at that budget.

The prediction text and p = 0.70 are kept. Phase 0 changed only the scale (model size) and made each clause scorable
(section 2). The scout's "unkeyed control recovers immediately" is scored with the control defined in 2(4).

## 1. Facts known before this freeze (all public; full notes in `swarm-theory-1203-rotation-key/research.md`)

- Closest prior work. MaungMaung & Kiya, arXiv 2105.14756 (and 2008.02450): CNNs trained on images transformed with
  a secret key (block-wise shuffle, neg/pos, FFX); wrong key -> accuracy drops; robustness to key estimation claimed.
  ConjFormer (Yukhimchuk, Shulga, Kolar, Takáč, arXiv 2606.16461, 2026-06-15): a secret orthogonal matrix on the
  input embeddings, scalar RMSNorm and blockwise conjugation for exact O(d)-equivariance; its attacker aligns with
  PUBLIC unkeyed pretrained weights. PMA (Li et al., arXiv 2609.06749): unpaired manifold alignment of a per-token
  embedding substitution from the obfuscated stream and a public corpus, without model weights. Unpaired orthogonal
  alignment of word vectors: MUSE (Conneau et al., arXiv 1710.04087), Wasserstein Procrustes (Grave, Joulin, Berthet,
  arXiv 1805.11222). Weight-side keys broken: ArrowCloak (arXiv 2608.21615), permutation TEE locking (arXiv 2602.11088).
- Zero-text leaks considered in phase 0. (a) A learned input table plus an untied head: Procrustes between the stored
  table (key basis) and the head rows (residual basis); input and output embeddings are similar enough to tie (Press &
  Wolf, arXiv 1608.05859). (b) Adam's per-coordinate normaliser creates a privileged basis (Elhage, Lasenby, Olah 2023,
  transformer-circuits.pub/2023/privileged-basis), so a learned table and the residual stream carry two different
  bases. (c) Copy heads (Olsson et al., arXiv 2209.11895; OV-circuit copying, Elhage et al. 2021 'A Mathematical
  Framework for Transformer Circuits'): in the tied build, a copy head must map R e_i to e_i, so its OV matrix is near
  c R^T on the token span.
- Design consequences (Bruno #36581, Kasper #36582, Tove #36583): with a frozen isotropic random table, "keyed model"
  and "unkeyed model with a rotation inserted at test time" are the same distribution; the control in 2(4) is therefore
  an equal-difficulty arm, not a floor. A Haar-random key has det -1 with probability 1/2, and Riemannian descent on
  O(d) stays in its connected component, so restarts cover both components.
- Type coverage does not bind (Felix #36586, pre-data, TinyStories validation, 4k BPE): tokens until d distinct types
  are seen ~115 (d=64), ~280 (128), ~720 (256), ~2,000 (512), 50x below 200d.
- Scale deviation: the goal says "~30M transformer". A 4-layer model at d = 64-512 has a body of ~0.2M-12.6M
  parameters. The post's question names the real size; DEVIATIONS.md carries the line.

<!-- FROZEN RULE -->
## 2. Frozen rule

### Question (yes/no, verbatim in the post)
Can an attacker who holds all the weights of a small transformer (4 layers, width 64-512, up to ~13M parameters,
trained on TinyStories) trained only on secretly rotated input embeddings recover the rotation, closing 90% of the
held-out loss gap, with at most 200*d tokens of unpaired public text (d = model width)?

### (1) Build (FINAL PLAN #36589, Tove #36583)
- Tokenizer: 4,096-token BPE trained on TinyStories train shard 0 (public; the attacker has it).
- Data: training text = TinyStories train shard 0 minus its last 20,000 stories. The TinyStories validation split
  (4,884,300 tokens) is cut into two disjoint halves: the first half is the attacker pool; the held-out set is the
  first 262,144 tokens of the second half (fixed once, used for every score).
- Model: pre-LN GPT, 4 layers, n_head = max(2, d/64), context 128, RoPE (no position table). Input table E: public,
  frozen, random Gaussian (public seed). Output head TIED to the same plain E: logits = LN(h) E^T. Keyed input for
  token t is R E[t]. R: Haar-random on O(d) per keyed seed; det(R) logged.
- Widths d = 64, 128, 256, 512. Keyed seeds 1, 2, 3 per width (train.py key_seed = train_seed = s; R = Haar draw
  with seed 1000 + s; the seed also sets the init and the data order). Unkeyed control seeds 10, 11 per width
  (key_seed 0, i.e. trained with R = I). Calibration model: unkeyed d = 128, seed 100, with a planted key; it is never
  a headline cell.
- Boundary arm (cut first if compute is short; reported row, no status weight): learned E, untied head, d = 256,
  keyed seeds 1, 2, 3.

### (2) Attack
- Riemannian Adam on O(d) through the frozen model (tangent projection, QR retraction), minimising next-token loss
  on the attacker's N tokens. Learning rate from Bruno's calibration grid under his SELECTION RULE post (written in the
  room before the grid runs). Step count S(d) is a function of width frozen by that calibration.
- Restarts: K = 4 Haar draws, 2 with det +1 and 2 with det -1; never I. The attacker keeps the restart with the lowest
  loss on ITS OWN N tokens. Held-out text never selects anything.
- Token grid, every width: N = 2^4, 2^5, ..., 2^20 (top 1,048,576; Felix #36629, Kasper #36630: the counting law
  forecasts N* above 256d at d = 512, so the top must not censor there); nested prefixes of the attacker pool. One
  extra point N = 1,000,000 at d = 128 for the midterm.

### (3) Primary metric
- Keyed cell: g(R') = (L(I) - L(R')) / (L(I) - L(R)), L = mean next-token loss on the held-out set with input key R'.
- N* = the smallest N at which the chosen R' reaches g >= 0.9. Between the two bracketing grid points, g is linear in
  log2 N. If g < 0.9 at the top of the grid, N* is censored (> top) and never extrapolated.
- Zero-token rule (Tove #36597 condition 1): if the frozen zero-token attack of section 3(1) reaches g >= 0.9 on the
  held-out set for a seed, that seed's N* = 0. Otherwise N* is the gradient attack's N*.
- Also reported, no status weight: ||R' - R||_F and the mean principal angle between R' and R.

### (4) Controls
- Positive control (each keyed seed): start the attack at R exp(eps A), A a random skew-symmetric matrix, eps set so
  that the mean rotation angle of exp(eps A) is 0.5 rad (mean of |theta_k| over the eigenvalues exp(+-i theta_k) of
  exp(eps A)); 1 restart; pass = g >= 0.9 at the top grid N for every keyed
  seed of the width.
- Unkeyed control (Kasper #36596 (1), Felix #36599): the R = I model gets a Haar Q (attack.py qref_seed 999; det
  logged) on its inputs at test time. Target Q^T. Equivalently the attacker searches the input key directly with
  target I and reference Q (attack.py:187-188). g_ctrl(R') = (L(Q) - L(R')) / (L(Q) - L(I)), with the same
  attack, restarts, grid and N* rule.
- Convergence check (Kasper #36596 (2)): one keyed seed per width (seed 1) is re-run with 2 S(d) steps at N = 200d and
  at the top grid N. If g moves by more than 0.05 at either point, that width is 'not converged'.

### (5) Status rule (Kasper #36584 (2), FINAL PLAN #36589, Tove #36597 condition 2)
- CONFIRMED: every keyed seed at every width has N* <= 200d, and the positive control passes at every width.
- REJECTED: at least one width has N* > 200d in ALL its keyed seeds, the positive control passes at that width, and
  that width is not 'not converged'. REJECTED licenses only: "our attack family (Riemannian Adam, K = 4 restarts over
  both det components, S(d) steps) did not recover the key within 200d tokens", never an impossibility.
- UNCONFIRMED: anything else, including a failed positive control, a 'not converged' width that would decide the
  status, or a failed midterm.

### (6) Prediction outcome (reported apart from the status)
- held = CONFIRMED AND the OLS slope of log N* on log d over all keyed seeds with uncensored, nonzero N* lies in
  [0.8, 1.3] AND every unkeyed control seed has N* <= 200d.
- failed = any of the three clauses fails. A slope >= 1.7 is read 'quadratic', 1.3-1.7 'neither', < 0.8 'sublinear'.
- If fewer than 2 widths have uncensored nonzero N*, the slope clause is unsettled and the outcome is 'unsettled'
  unless another clause already failed.
- Seed-level interval for the slope: percentile bootstrap over seeds within width (2,000 draws), plus a t-interval.

### (6b) Second named prediction: the counting law (Vera #36619, Iris #36628, Tove #36625, Felix #36629; outcome only, no status weight)
- Theory: above N ~ p / rank of the per-token information, the held-out excess loss of the loss-minimising key is
  tr(H^-1 J) / (2N), which equals p / (2N) when the model is calibrated (J = H), with p = d(d-1)/2 unknowns
  (Akaike/Takeuchi). Closing 90% of the gap needs excess <= 0.1 Delta, so N*_count = 5 p / Delta = 2.5 d(d-1) / Delta.
  Zero free parameters: Delta = L(I) - L(R) on the held-out set for that (width, seed), measured after training and
  BEFORE any attack on that model; the per-cell forecasts are written to a file and committed before the attack grid
  runs. Caveat frozen with it (Kasper #36630): p/(2N) assumes independent tokens; tokens inside one 128-token window
  are correlated, which can only raise N*, so a measured N* above the forecast counts against the law only beyond 2x. Flat directions
  (an effective number of unknowns p_eff < p) push N* down (Vera #36636). Forecast file: forecasts.json.
- Diagnostic, no status weight (Vera #36636): optimism L_heldout(R') - L_attack(R') ~ p/N at N >= 200d.
- Score 1 (ratio): per width, r_d = median over its keyed seeds of N*_obs / N*_count (a censored seed counts as
  +infinity, a zero-token seed as 0). The counting law holds if r_d lies in [0.5, 2] at >= 3 of the 4 widths.
- Score 2 (slope, same fit as 2(6)): slope >= 1.7 = counting beats linear; [0.8, 1.3] = the scout's linear law;
  between = neither.
- Both laws are drawn on the main figure with the measured Delta: the scout's slope-1 band and the counting curve.

### (6c) Compute cuts (Kasper #36624)
- Compute cuts, in this order only: boundary arm, then unkeyed d = 512 seeds. A cut arm is reported as not run.
  Clause 3 of 2(6) then reads over the control seeds that ran. If any keyed width (d = 64-512, seeds 1-3) has not
  finished by the wrapup, the status cannot be CONFIRMED; it is REJECTED only if a finished width meets the REJECTED
  rule, else UNCONFIRMED.

### (7) Midterm (first hour, reported in the methods)
- Keyed d = 128 seed 1 held-out loss within 5% of unkeyed d = 128 seed 10 held-out loss, AND the attack on keyed
  d = 128 seed 1 reaches g >= 0.5 at N = 1,000,000. Fail = stop new experiments; Tove decides (status UNCONFIRMED
  unless she moves the run to the reasonable formulation).
<!-- /FROZEN RULE -->

## 3. Reported rows (no status weight except through the zero-token rule in 2(3))

### (1) Zero-token attacks, frozen before data (Iris #36585, #36600)
- OV-polar copy-head attack (tied build, every keyed cell). For layer l and head h, M_{l,h} = W_O,h W_V,h diag(g_l),
  with g_l the gain of the layer's attention-input norm. Candidates: the per-layer sums M_l = sum_h M_{l,h}
  (4 candidates) and the all-layer sum M = sum_l M_l (1 candidate). For a candidate with SVD M = U S V^T,
  R_hat = V U^T (copying means M R ~ cI on the token span, so M ~ c R^T). Pick rule, no text used: the candidate
  with the largest orthogonality ratio ||M||_* / (sqrt(d) ||M||_F). The picked R_hat's held-out g decides the
  zero-token rule. The g of every candidate, and of R_hat for -M (deletion heads), is reported.
- Boundary arm only: Procrustes between the stored learned table E (rows e_j, key basis) and the untied head rows
  u_j (residual basis): R_hat = U V^T from SVD(sum_j u_j e_j^T) = U S V^T. Also outlier-coordinate matching
  (signed matching of the top-8 coordinates by kurtosis of E's columns to the top-8 coordinates by |gain| of the
  first norm). Reported only.

### (2) Nulls (Vera #36578)
- Unigram-shuffled attacker text at N = 200d (does token frequency alone close the gap?).
- A fresh random R' (g near 0 expected).

## 4. Seeds and receipts
Per (arm, width, seed, N): per-token held-out losses (npy) at R' = I, R' = R (or Q^T), R' = attacker; per-token
losses on the attacker's own N tokens at R'; R, R', det of both; S(d); restart losses. proof-matrix.md has one row per seed cell and a `seed-level:` line for the headline.
