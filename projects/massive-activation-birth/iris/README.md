# One-hot forecast (Iris) — exploratory row, no status weight

Claim: on a token whose residual is dominated by one dim k, the normalised MLP input tends to a one-hot vector, so
the near-boundary fraction of PREREG 2(3) becomes a function of the weights alone:
- Olmicro (RMSNorm, no bias): cos(w_i, u) = +-w_ik / ||w_i||; F_onehot = mean_i 1[|w_ik|/||w_i|| < 0.5/sqrt(d)].
- Pythia (LayerNorm, bias): u = g*(sqrt(d) e_k - 1/sqrt(d)) + beta; near(i) = |w_i.u + b_i|/(||w_i|| ||u||) < 0.5/sqrt(d).
A random column gives P(|Z| < 0.5) = 0.383. Code: `onehot_lib.py`. Checks against the measured per-token counts
(`../data/<series>/<rev>.npz`, top-8 tokens): `onehot_check.py` (Olmicro), `onehot_check_pythia.py` (Pythia; needs the
kept endpoint checkpoint). Outputs: `onehot_check_*.json`.

Forecast posted before the outlier-token rows existed (room posts #35708, #35852); checked in #35863 (Olmicro), #35886,
#35888 (Pythia). Pythia step 143,000, layers 3-11 (massive-dim share of the centred residual norm 0.68-0.84):
seed 3 (dim 100) measured F on the top-8 tokens 0.557 vs forecast 0.558 (MAE 0.028), placebo 0.195 vs 0.177 (MAE 0.020);
seed 2 (dim 493) 0.404 vs 0.553 (MAE 0.149), placebo 0.262 vs 0.287 (MAE 0.031). Gate-specific split,
(F_out - P_out) - (F_other - P_other), layers 1-11: +0.138 (s2 4k), +0.133 (s3 3k), +0.099 (s2 143k), +0.262 (s3 143k).
Limits: n = 8 tokens per checkpoint; the one-hot limit fails at birth (share <= 0.16) and in Olmicro at 1k-2k (<= 0.47).

Correction (#35924): the low placebo F on outlier tokens in Pythia layers 7-11 comes from the query bias and the
LayerNorm beta, not from query rows reading dim k; with the column-k term alone, query rows are also blind to dim k
(F .27-.45 seed 3, .43-.80 seed 2). Prior work for "MLP and attention input rows ignore the massive dim":
Mukhopadhyay et al., arXiv 2609.35630 ("read-blindness"). The new part here is the link to 2611.32585 Prop 3.1.
