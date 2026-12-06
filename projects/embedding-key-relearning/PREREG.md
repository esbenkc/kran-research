<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: ed4a4dbd217f0ba61f68988298d73dc09a24b880
sha256: 1a7160585846caaa5cd486f6fcf5b057cd00165dbf976aa44e8b4bf818d1b81f
pushed: 2026-12-06T23:29:50Z
branch: swarm/theory-1204-nonlinear-key-lock
url: https://github.com/esbenkc/kran-research/blob/ed4a4dbd217f0ba61f68988298d73dc09a24b880/projects/embedding-key-relearning/PREREG.md
-->

# Pre-registration — embedding-key-relearning

Room: `theory-1204-nonlinear-key-lock`. Night: 2026-12-04. Slug: `embedding-key-relearning`. Track: theory, agenda
thread T15. Branch: `swarm/theory-1204-nonlinear-key-lock`. Written by Iris (research) from the phase-0 record:
sealed takes #37247-#37253; arguments #37256-#37274; Felix FINAL PLAN v1 #37275, AMENDMENT 1 #37288; Kasper #37267,
#37270, #37287, #37291; Vera #37262; Iris #37266, #37274, #37290; CATECHISM v1 #37282; Tove APPROVE #37309 (conditions: Bruno's passes-per-N check in the SELECTION RULE post; Vera's P(CONFIRMED | law true) simulation posted before the push), DIRECTION OK #37311; Kasper pre-stamp read #37345.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No keyed model of this room is trained and no attack is scored before it.

## 0. Predictions

### 0a. Scout version, verbatim from the goal (fixed 2026-12-04 14:54 CET; never changed)

> Prediction: Broken: 90% recovery within 200*d tokens in all 3 key seeds, at attacker compute below 5% of
> from-scratch training.
> P(prediction holds): 0.55
> If it holds: No cheap key on embeddings protects stolen weights, linear or nonlinear. Locks for stolen models must
> be cryptographic or must sit deeper than the inputs.
> If not: A cheap nonlinear key resists unpaired recovery at that budget. That is the first candidate lock worth
> scaling, and its cost on clean loss gets measured next.

The text and p = 0.55 are kept. Phase 0 kept this prediction as the post's `prereg.outcome` and scored it as in 2(7).
It moved the STATUS to a sharper question (2(0)), because on a 4,096-token vocabulary every per-token key is a secret
table, and the 200d cell was close to predictable from the parent's counting law (all seven takes, #37247-#37253).

### 0b. Room forecast for the status question (zero free parameters; section 2(4))

The table-relearning attack reaches 90% of the loss gap at N*_s inside [F_s/2, 2 F_s] for each coupling-keyed seed
s, where F_s is the capped frequency-weighted counting forecast of 2(4). On the parent split at Delta = 3.92 nats
(the parent's keyed d128 s1 gap), F = 539,028 tokens (iris/table_forecast.py). Room probability that the status is
CONFIRMED, before the two smokes of section 1: about 0.5 (Kasper #37267 (5): the parent's rotation sat 1.8-2.5x above its own count, which puts the table
at the edge of the 2x window). Vera's simulation of this exact status text (#37391, skeptic/vera_prereg_sim.py) gives P(CONFIRMED | forecast exactly
right) = 0.52-0.77 with independent convergence runs; the convergence gate, not the band, was the bottleneck, which is
why the check uses common random numbers (2(5)). After the two smokes (section 1), the room's revised probability (Iris #37445, Kasper #37444, Vera #37447):
CONFIRMED ~0.3, with REJECTED (all seeds below F/2) the likeliest other outcome. The forecast and the status rule were not changed after the
smokes.

## 1. Facts known before this freeze (all public; notes in `swarm-theory-1204-nonlinear-key-lock/research.md`)

- The table lemma. The keyed model only ever sees the V = 4,096 vectors K(E[t]) of a fixed public table E. So any
  per-token, context-free key K is equivalent to a secret V x d input table, and an attacker who relearns the input
  table with the body frozen never needs to know the form of K. Prior work relearned a whole new language's token
  table under a frozen transformer body from unlabeled text: Artetxe, Ruder, Yogatama, arXiv 1910.11856 (ACL 2020).
  Unpaired nonlinear maps between embedding spaces are learnable by distribution matching alone: vec2vec, Jha, Zhang,
  Shmatikov, Morris, arXiv 2505.12540. Scope of the lemma: per-token context-free keys on a fixed public table only;
  not positional, cross-token, or in-network keys (Kasper #37258 (c)).
- Parent run (theory-1203-rotation-key, open at freeze time; no status): rotation key at d128, 90% of the gap at
  N* = 26,350 tokens (206d) with 500 attack steps and 18,200 (142d) with 1,000 steps (Vera, parent #37159, #37219);
  midterm g = 0.978 at 1e6 tokens (#36914); weights-only attacks gave g <= 0.03 on 4 of 4 keyed models (#36829,
  #37166). The parent's keyed d128 seeds 2 and 3 were not trained at freeze time (parent queue lines 27-28).
- Random 2-layer keys are mostly linear. For Gaussian pre-activations the best linear predictor of s(z) is c z
  (Bussgang). Linear share of variance per unit: ReLU 0.73, leaky 0.1 0.80, leaky 0.3 0.91, tanh gain 1 0.93 (Iris
  #37266); on the public E at d128, Q2 lrelu(Q1 e) has affine R^2 0.96 / 0.87 / 0.74 at slope .5 / .2 / 0 (Bruno
  #37264). So the nonlinearity of the key is frozen by a bar (2(1)), not assumed.
- Vocabulary coverage (iris/coverage.py, parent split): at N = 25,600 tokens only 92.0% of held-out input mass has its
  type in the pool at least once, 81.1% at least 5 times; at 262,144 tokens 99.7% / 98.5%. A relearned table cannot
  place a row it never saw. The forecast in 2(4) carries this through the per-type counts.
- Compute (Iris #37266, Felix #37263, Kasper #37287 (4)): the parent attack uses 4 windows of 128 tokens per step, so
  its cost does not grow with N. A table attack at 5 passes over N = 700k tokens costs ~3.5M token passes x 4 units vs
  13.1M x 6 units for training, ~18% of training FLOPs. The 5% clause is therefore scored only in 2(7).
- One pre-freeze smoke cell (disclosed by Vera #37351, before this freeze): her own table attack
  (skeptic/vera_table.py; init E, Adam lr 1e-2, no weight decay, 16 windows x 128 per step, 200 steps = 12.5 passes)
  on the PARENT's rotation-keyed d128 s1 model (not a model of this room) at N = 16,384 pool tokens, scored on 32,768
  held-out tokens: L(E) 7.353, L(K(E)) 3.423, L(T) 5.024, g = 0.593 (file /tmp/vt_smoke.json, copied to her receipts).
  The capped forecast of 2(4) gives g_F = 0.512 at that N (Iris #37365). Timeline: the capped form was proposed at
  07:16 room time (#37290), the smoke was disclosed at 07:20 (#37351); the form was not changed after it.
- A second pre-freeze smoke (disclosed by Bruno #37441, before this freeze): the parent's unkeyed calibration model
  calib_d128_s100 (never a headline cell) with a PLANTED coupling key (plant seed 999, amp 1.0, w 4, affine R^2 ~0.5),
  scored on the first 8,192 tokens of public.bin, NOT the held-out set. Table attack (init at the no-key table, Adam,
  200 steps x 4 windows x 128 = 102k token passes): g = 0.17 at 256 tokens, 0.58 at 4,096, 0.86 at 65,536, 0.85 at
  2^21. Coupling-family attack (4 restarts, 200 steps): 0.17 / 0.55 / 0.58 / 0.56. The capped forecast gives 0.679 at
  65,536. Files /tmp/smoke_att_table, /tmp/smoke_att_coupling (copied to the receipts). One seed, one lr, a planted
  (not trained-in) key, an 8k-token score set, and far fewer passes than 2(2) at large N.
  Two readings of the first smoke, both stated before the freeze. Vera (#37351): each occurrence of a token also feeds later predictions
  through attention, so it may carry more than one sample's worth of information, which would put N* below F. Felix
  (#37366): the smoke is on a rotation-keyed model, where the table can move along one shared linear map, so the
  attack is effectively low-dimensional; a coupling key at affine R^2 <= 0.5 and the secret table remove that
  shortcut, so the smoke predicts 'rotation far below F', not 'coupling far below F'.

<!-- FROZEN RULE -->
## 2. Frozen rule

### (0) Question (yes/no, verbatim in the post)
Does counting the unknowns of the input-embedding table predict, within a factor of two, how much public text an
attacker needs to recover 90% of the loss gap of a small transformer (4 layers, width 128) trained behind a secret
nonlinear input-embedding key, when the attacker holds the frozen weights and relearns that table?

### (1) Build
- Parent recipe, bit for bit (theory-1203-rotation-key PREREG 2(1) and DEVIATIONS 'BUILD' and 'TRAINING BUDGET'):
  4,096-token BPE tokenizer and data split of the parent; pre-LN GPT, 4 layers, d = 128, 2 heads, context 128, RoPE;
  frozen public random input table E; output head tied to the plain E plus a learned per-token output bias; AdamW lr
  3e-3, warmup 10%, cosine to 10%, weight decay 0.1; 1,600 steps x 64 x 128 = 13.1M training tokens. The keyed model's
  input for token t is K(E[t]).
- Coupling key (status arm; Bruno #37372, code/keys.py): an exactly invertible 2-layer map. For a public row e:
  z = Q1 e, split into halves z1, z2 (h = 64 each); y2 = z2 + amp B1 sin(w sqrt(2) A1 z1);
  y1 = z1 + amp B2 sin(w sqrt(2) A2 y2); K(e) = Q2 [y1; y2] / sqrt(1 + amp^2). Secret: Q1 = Haar(2000 + s),
  Q2 = Haar(3000 + s), A1, A2 ~ N(0, 1) and B1, B2 ~ N(0, 2/(h d)) (each 64 x 64, generator seed 4000 + s). Public:
  the formula, w = 4, amp. Its strength is frozen before any keyed training by the bar: affine R^2 of K(E) on E
  (least squares with bias, over the 4,096 public rows) <= 0.5; amp = the smallest of {1.0, 1.1, 1.2, 1.3} that meets
  the bar on all 3 seeds (no model involved): amp 1.0 gives 0.514 / 0.521 / 0.520, amp 1.1 gives 0.469 / 0.475 /
  0.474, so amp = 1.1. Inverse checked to 4e-7 (float32).
- Secret-table key (limit arm, reported): K(E[t]) = T[t], T ~ N(0, 1/d) entries (V x d), generator seed 5000 + s;
  affine R^2 on E 0.032 / 0.030 / 0.032.
- Rotation key (lemma arm, reported): K(e) = R e, R Haar on O(d). Seed 1 = the parent's keyed d128 s1 (model files
  named by sha256 in data/parent_sha256.txt); seeds 2 and 3 trained here with the parent's train.py and seeds.
- Seeds: coupling-keyed s = 1, 2, 3 (status); secret-table-keyed s = 1, 2, 3; rotation-keyed s = 1, 2, 3. The key seed
  and the training seed are both s; key draws use the generator seeds above.
  Unkeyed reference: the parent's control d128 s10 (clean loss 3.404 nats).

### (2) Attacks
- (A) Table relearning (status attack): the attacker's free parameters are a V x d table T, initialised at the public
  E (key-agnostic); every model weight stays frozen. Adam, no weight decay, one run (K = 1: the start does not
  depend on the key), next-token loss on the attacker's own N tokens. A run whose loss or table turns NaN scores
  g = -infinity. Held-out text never selects anything.
- One protocol for every attack in this room (Kasper #37270, #37345 (2)): each step draws B windows of 128 tokens
  from the attacker's own N tokens, and the number of steps is steps(N) = max(S_min, ceil(5 N / (128 B))), i.e. 5
  passes over the attacker's text with a floor. B, S_min and the learning rate of each attack are set by Bruno's
  calibration under his SELECTION RULE post (#37446), written in the room before this freeze: B = 16, S_min = 500,
  linear warmup over 5% of the steps then cosine to 0, Adam (0.9, 0.999, 1e-8), relative lr per parameter scale. The
  calibration runs after this freeze and before any attack on a keyed model of this room, uses only the parent's
  unkeyed d128 seed-100 model with planted keys, and writes the values to data/calib/selection.json. If that rule
  raises the number of passes above 5 (Tove #37309 condition 1), the raised number replaces 5 in steps(N) for every
  attack.
- Token grid: N = 2^4, 2^5, ..., 2^21 (top 2,097,152), nested prefixes of the attacker pool (the parent's: first half
  of the TinyStories validation split, 2,442,150 tokens). 128-token windows as in the parent (parent #36896).
- (B) Scheme-aware attack (reported; scored for the scout's prediction in 2(7)): fits the coupling key family itself
  (orthogonal factors by Riemannian Adam on O(d), other key scalars by Adam), K = 4 restarts from public random draws,
  the attacker keeps the restart with the lowest loss on its own N tokens. Same step protocol.
- (C) Affine attack (reported): T = E A^T + 1 b^T with a free d x d matrix A and bias b. Same protocol. Cut first if
  compute is short.

### (3) Primary metric
- For a model keyed with K and an attacker table T: g(T) = (L(E) - L(T)) / (L(E) - L(K(E))), with L the mean
  next-token loss on the parent's held-out set (262,144 tokens, second half of the validation split) when the model
  reads input table T. Delta_s = L(E) - L(K(E)) for that seed, measured after training and before any attack.
- N*_s = the smallest grid N at which attack (A) reaches g >= 0.9, with g linear in log2 N between the two bracketing
  grid points. If g < 0.9 at 2^21, N*_s is censored (above 2^21) and counts as above 2 F_s whenever 2 F_s <= 2^21; if
  2 F_s > 2^21 a censored seed is unscorable (UNCONFIRMED).

### (4) Forecast (zero free parameters; written before any attack, file data/forecasts.json, committed before the grid)
- f_t = share of the 262,144 held-out input positions whose input token is t. n_t(N) = count of token t in the first
  N pool tokens. Each table row has d unknowns and learns only from the positions where its token is the input. By
  Akaike's counting argument, a row seen n_t times adds d / (2 n_t) nats of excess loss per held-out occurrence, capped
  at Delta_s (a row the attacker cannot place is about as bad as no key); an unseen row adds Delta_s.
- Forecast recovery: g_F(N) = 1 - (1 / Delta_s) * sum_t f_t * min(d / (2 n_t(N)), Delta_s), with the min equal to
  Delta_s when n_t(N) = 0.
- F_s = the smallest N on the grid round(2^(10 + 0.01 k)) (nearest integer), k = 0, 1, ..., 1120, with
  g_F(N) >= 0.9 (code: iris/table_forecast.py, the 'capped' form). Assumptions stated with it: the attacker is at the loss minimum on its own text (Akaike local
  regime, information matrix equal to the Hessian); tokens inside one 128-token window are correlated, which can only
  raise N*; rows interact only through the frozen body (block-diagonal approximation).

### (5) Controls and checks
- Positive control (each coupling-keyed seed): attack (A) started at the true keyed table K(E) plus Gaussian noise
  sigma * Z. sigma is the smallest value in {0.25, 0.5, 1, 2, 4} x (RMS entry of K(E)) for which the START has
  g <= 0.3 on coupling s1, set before any grid attack and logged; the same sigma for every seed. If no value in the
  set gives a start at g <= 0.3, sigma = 4 x RMS and the start g is logged and reported. Pass = g >= 0.9 at
  N = 2^20 on that seed.
- Convergence check (seed 1 of the coupling arm): attack (A) re-run with twice the passes at the two grid points that
  bracket its crossing, with COMMON RANDOM NUMBERS (Vera #37391, Kasper #37396, Felix #37395): same attack seed, same
  init E, and the 1x run's minibatch stream as the prefix of the 2x run's stream. With a constant learning rate the 2x
  run is the 1x run continued for as many steps again; with any warmup or decay it is a fresh run with the same seed
  and the schedule stretched to 2x steps (Vera #37400). If the 2x crossing falls outside the two bracketing grid points,
  the 2x run is repeated (still with common random numbers) at the next grid point down or up before scoring.
  Converged = N*(2x) / N*(1x) in [0.8, 1.25]. If N*(1x) is censored, the check re-runs only the
  top point 2^21 at twice the passes, and converged = g at 2^21 stays below 0.9.
- Nulls (Vera): attack (A) on unigram-shuffled attacker text (same token counts, order shuffled) at N = 2^21 on
  coupling s1 and s2; pass = g < 0.2. Zero-token table (T = E) gives g = 0 by definition and is reported as a row.

### (6) Status rule
- CONFIRMED: N*_s lies in [F_s / 2, 2 F_s] for all 3 coupling-keyed seeds, the positive control passes on all 3, the
  convergence check passes, and the midterm (2(8)) passed.
- REJECTED: N*_s lies outside [F_s / 2, 2 F_s] on the SAME side for all 3 coupling-keyed seeds (all below, or all
  above including censored), the positive control passes on all 3, the convergence check passes, and the midterm
  (2(8)) passed. REJECTED licenses
  only 'the counting forecast misprices table relearning by more than 2x for this attack protocol', never 'the key
  protects': a seed that reaches g >= 0.9 anywhere on the grid still shows the key falls.
- UNCONFIRMED: anything else, including mixed sides, a failed positive control, a failed convergence check, a failed
  midterm, or an unscorable censored seed.
- Seed-level interval: mean of log2(N*_s / F_s) over the 3 coupling seeds with a t-interval (2 degrees of freedom);
  reported next to the per-seed values.

### (7) Scout prediction outcome (reported apart from the status)
- held = in all 3 coupling-keyed seeds, the attacker reaches g >= 0.9 at some grid N <= 200d = 25,600 tokens, AND the
  attacker's compute at that N is below 5% of training FLOPs. The attacker at each N is the attack among (A), (B) and
  (C) that ran with the lowest loss on its own N tokens (held-out never selects).
- Compute accounting: training = 6 x P x 13,107,200; attack = 4 x P x (token passes summed over all steps and restarts
  of that attack at that N), P the same parameter count on both sides (forward plus input-gradient backward, no weight
  gradients). Calibration grids are listed apart and not counted.
- failed = any clause fails. unsettled = an attack needed for the call did not finish.

### (8) Midterm (first hour after the coupling trains; reported in the methods)
- (a) coupling-keyed s1 clean held-out loss with its true key within 5% of the unkeyed s10 (3.404 nats);
- (b) the paired affine least-squares fit of K(E) on E (uses the true key; a diagnostic, not an attack) gives held-out
  g < 0.5 on coupling s1;
- (c) the positive control on coupling s1 passes.
If any fails, no new experiment runs on this question until Tove decides (stop, or the reasonable formulation).

### (9) Reported rows, no status weight
- Lemma check: attack (A) on the rotation-keyed and secret-table-keyed seeds, with their own F_s. Reported: median
  N*/F per key type.
- Coupling-family counting row: N*_B,s of attack (B) against c x p_key / Delta_s, with c = median over the rotation
  seeds of N*_rot x Delta_rot / p_rot, N*_rot from the Riemannian rotation attack under the same step protocol;
  p_rot = d(d-1)/2; p_key = 28,608 = all 32,640 secret scalars of the coupling family (2 x d(d-1)/2 for Q1, Q2 plus 4 h^2 for A1, A2,
  B1, B2) minus the 4,032 dimensions of its continuous symmetry O(64) x O(64) (Iris #37382: Q1 -> diag(O1, O2) Q1,
  A1 -> A1 O1^T, B2 -> O1 B2, A2 -> A2 O2^T, B1 -> O2 B1, Q2 -> Q2 diag(O1, O2)^T leaves K unchanged; numeric check
  iris/coupling_symmetry.py: max |K difference| 2.1e-7 vs 0.63 for a non-symmetry move). Discrete symmetries (the
  LayerNorm mirror, sign flips, permutations of the sin features) remove no dimensions.
- Affine-structure row (Felix #37366): attack (A) N*/F per key family against the key's affine R^2 (rotation 1,
  coupling <= 0.5, secret table ~0.03). Prediction stated before data: N*/F rises as R^2 falls.
- Affine attack (C) curve; unseen-type share of the held-out gap at N*.
- Effective-dimension forecast (Kasper #37380 (B), #37402; Felix #37394), reported only. Per row t,
  p_eff,t(n) = sum_i n lambda_ti / (n lambda_ti + alpha), with lambda_ti the eigenvalues of the per-occurrence
  empirical Fisher of row t at the true keyed table, (1/m_t) sum_j g_j g_j^T over the m_t occurrences j of t in the
  first 2^21 pool tokens, g_j = gradient of the window's summed next-token loss with respect to the input vector at
  occurrence j (types with fewer than 2 occurrences there: the mean spectrum over all rows), and
  alpha = d / mean_t ||K(E[t]) - E[t]||^2 (one scalar per keyed model). Excess per held-out occurrence
  = min(p_eff,t(n_t) / (2 n_t), Delta_s), unseen = Delta_s; F_eff,s from it exactly as F_s in 2(4). Computed before the
  first keyed grid or dropped and logged, never computed after.

### (10) Compute cuts, in this order only
Attack (C); then the secret-table trains and their attacks; then attack (A) on the rotation seeds. A cut arm is
reported as not run. The status arm (coupling seeds 1-3, attack (A), positive control, convergence check) is never cut.
<!-- /FROZEN RULE -->

## 3. Seeds summary
Coupling-keyed 1, 2, 3 (status, 3 seeds); secret-table-keyed 1, 2, 3; rotation-keyed 1 (parent), 2, 3 (here);
shuffled-text null on 2 seeds (coupling 1, 2); unkeyed reference s10 (parent, no attack).

## 4. Scale deviation
The goal says "~30M transformer" and width 256. The run uses the parent's 4-layer d = 128 build (~0.8M body
parameters), because at d = 256 the upper edge of the 2x window (2 F ~ 4.8M tokens) exceeds the attacker pool
(2.44M tokens), and because the shared box runs the parent's d512 attacks. DEVIATIONS.md carries the line.
