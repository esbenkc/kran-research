# Research notes — theory-1203-rotation-key (Iris)

All links opened 2026-12-06 (HTTP 200); abstracts read via the arXiv API unless a page number is given.

## Closest prior work

| Work | What it did | How it differs from our run |
|---|---|---|
| AprilPyone MaungMaung & Hitoshi Kiya, "A Protection Method of Trained CNN Model with Secret Key from Unauthorized Access", 2021, https://arxiv.org/abs/2105.14756 (also https://arxiv.org/abs/2008.02450) | Train CNNs on images transformed with a secret key (block-wise pixel shuffle, neg/pos, FFX); wrong key -> accuracy drops; claim robustness to key-estimation attacks. | Closest "key trained in from the start" prior. Vision, block-wise permutation keys, no gradient-through-the-model attacker priced in data. |
| Yukhimchuk, Shulga, Kolar, Takáč, "Privacy from Symmetry: Orthogonally Equivariant Transformers for LLM Inference" (ConjFormer), 2026-06-15, https://arxiv.org/abs/2606.16461 | Client multiplies embeddings by a secret orthogonal U; scalar RMSNorm + blockwise conjugation make the transformer exactly O(d)-equivariant. Attack: weight alignment against PUBLIC pretrained weights (bilinear, closed-form SVD per subproblem). | Their key protects the INPUT (privacy), not the weights; their attacker has the public unkeyed weights. Ours: no unkeyed weights exist, attacker has keyed weights + unpaired text. |
| Li et al., "A Novel Semantic Manifold Alignment Attack against Embedding-to-Embedding Obfuscation" (PMA), 2026-09-06, https://arxiv.org/abs/2609.06749 | Attacks per-token one-to-one embedding substitution (E2EO) from the obfuscated vector stream + public corpus: word2vec on both, manifold alignment. | Unpaired alignment, but of an obfuscated STREAM; never uses model weights; not rotation-specific. |
| Liu et al., "Hiding Directions, Leaking Structure: Breaking ArrowCloak through Low-Rank Structure", 2026-08-21, https://arxiv.org/abs/2608.21615 | Weight-side TEE obfuscation (permutation + shared mask direction) broken via a rank-one leak. | Weight-side key, structural leak; ours is input-side, text-priced. |
| Saini, Jiang, Liu, "Vulnerabilities in Partial TEE-Shielded LLM Inference with Precomputed Noise", 2026, https://arxiv.org/abs/2602.11088 | Recovers secret permutation keys and weights in permutation-locked TEE inference. | Permutation keys; system setting. |
| Sakamoto, Ablin, Danieli, Cuturi, "Locking Pretrained Weights via Deep Low-Rank Residual Distillation" (DLR-Lock), 2026-05-11, https://arxiv.org/abs/2605.10777 | Locks against FINE-TUNING (adaptation cost), notes adaptive attackers "reverse simple structural defenses". | Different lock goal (adaptation, not use-when-stolen). |
| Roopa & Roopa, learned input-embedding transform for frozen Qwen3.8-27B, 2026-10-20, https://arxiv.org/abs/2610.27817 | Nonlinear learned transform before a frozen model, for prompt privacy. | Privacy, nonlinear, frozen host model. Relevant to 'next: nonlinear key'. |

## Unpaired rotation recovery (older, word embeddings)
- Conneau et al., "Word Translation Without Parallel Data" (MUSE), 2017, https://arxiv.org/abs/1710.04087 — adversarial + Procrustes refinement recovers an orthogonal map between two embedding spaces with no pairs.
- Grave, Joulin, Berthet, "Unsupervised Alignment of Embeddings with Wasserstein Procrustes", 2018, https://arxiv.org/abs/1805.11222 — joint orthogonal map + permutation.
Both align two DISTRIBUTIONS of vectors; our attacker instead gets a loss signal through the model, which is richer.

## Mechanisms that can leak R with zero text
- Tied/correlated in/out embeddings: Press & Wolf, "Using the Output Embedding to Improve Language Models", 2016, https://arxiv.org/abs/1608.05859 — input and output embeddings of the same token are similar enough to tie. Untied head rows (residual basis) vs stored input table (key basis) -> orthogonal Procrustes gives an R estimate with N = 0 if the table is learned.
- Privileged basis from Adam: Elhage, Lasenby, Olah, "Privileged Bases in the Transformer Residual Stream", 2023, https://transformer-circuits.pub/2023/privileged-basis/index.html — "the per-dimension normalizers in the Adam optimizer are to blame"; LayerNorm and float precision ruled out. So a learned table E (Adam in key coordinates) and the residual stream (Adam in model coordinates) carry two different privileged bases -> outlier-coordinate matching is a zero-text attack on a LEARNED-E design.
- Massive activations (Sun et al. 2024, https://arxiv.org/abs/2402.17762) — fixed outlier dims in the residual stream; another basis marker.
- Computational invariance: SliceGPT (Ashkboos et al. 2024, https://arxiv.org/abs/2401.15024) and QuaRot (https://arxiv.org/abs/2404.00456) — with RMSNorm (gain folded) an orthogonal rotation of the residual stream is an exact symmetry. With per-coordinate norm gains it is NOT, which is what makes R non-absorbable at the first layer.

## Facts for the design (from the takes, sourced above)
1. Defender-best design for an impossibility claim: frozen, public, random E + untied head (no semantic structure, no Adam basis in E). Learned E = weaker lock; zero-token attacks expected to work there.
2. det(R) = -1 for half of Haar-random O(d) keys; Riemannian descent on O(d) stays in its connected component. Attack must start in both components (I and a reflection), or keys drawn in SO(d) and stated.
3. Exponent intuition: tokens needed ~ (d(d-1)/2) / rank of per-token Fisher information in R. One token's loss sees R through d-dim inputs at every context position and a softmax over V, so that rank >> 1; parameter counting (exponent 2) assumes one scalar per token.

## Novelty statement (draft)
We found no earlier measurement of how many unpaired public tokens an attacker with the keyed weights needs to recover a dense orthogonal input key trained in from the start. Closest: Kiya (trained-in keys, vision, permutations), ConjFormer (orthogonal input keys, attacker uses public unkeyed weights), PMA (unpaired alignment of obfuscated streams without weights). Say "we found no earlier measurement", never "first".

## Counting law sources (Vera #36619, frozen as PREREG 2(6b))
- Akaike, "A new look at the statistical model identification", IEEE TAC 19(6):716-723, 1974 (AIC: held-out excess = p/(2N) per sample for a well-specified MLE).
- Takeuchi 1976 (TIC; misspecified version tr(H^-1 J)/(2N)); neural-network form: Murata, Yoshizawa, Amari, "Network information criterion — determining the number of hidden units for an artificial neural network model", IEEE TNN 5(6):865-872, 1994 (https://www.semanticscholar.org/paper/a09e0b406bc1bd2701a15c873770aa1e1b631097).
- Thomas, Pedregosa, van Merriënboer, Manzagol, Bengio, Le Roux, "On the interplay between noise and curvature and its effect on optimization and generalization" (v1 title "Information matrices and generalization"), AISTATS 2020, https://arxiv.org/abs/1906.07774 — abstract: both curvature (H) and gradient noise (J) set the generalization gap; separates Fisher, Hessian and gradient covariance. Use it for "p becomes tr(H^-1 J) when the model is miscalibrated".
- My retraction (#36628): per-token Fisher rank only sets where ERM stops being underdetermined (N ~ p/rank); above it the excess is p/(2N) whatever the rank. Escape that lowers the slope: flat directions on the compact group saturate (each direction adds min(1/(2N), its bounded loss range)).

## Further-reading links for concept foldouts (all opened 2026-12-06, HTTP 200)
- Orthogonal matrix / rotation: https://en.wikipedia.org/wiki/Orthogonal_matrix
- Orthogonal Procrustes (the SVD step of the zero-token attacks): https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem
- Random rotations (Haar measure, QR with sign fix as in model.py): Mezzadri, "How to generate random matrices from the classical compact groups", https://arxiv.org/abs/math-ph/0609050
- Riemannian optimisation: Absil, Mahony, Sepulchre, "Optimization Algorithms on Matrix Manifolds" (free book), https://sites.uclouvain.be/absil/amsbook/ ; Riemannian Adam: Bécigneul & Ganea, "Riemannian Adaptive Optimization Methods", https://arxiv.org/abs/1810.00760
- Counting law intuition (AIC): https://en.wikipedia.org/wiki/Akaike_information_criterion
- Copy / induction heads: Olsson et al., https://arxiv.org/abs/2209.11895 ; OV circuit: https://transformer-circuits.pub/2021/framework/index.html

## The det trap is moot: an exact reflection symmetry (Iris, after Bruno's midterm #36914)
- Every read of the residual stream goes through LayerNorm, whose first step projects out the all-ones direction
  u = 1/sqrt(d) (Brody, Alon, Yahav, "On the Expressivity Role of LayerNorm in Transformers' Attention", arXiv
  2305.02582, abstract: "projection of the input vectors to a d-1 space that is orthogonal to the [1,1,...,1] vector").
- So with H = I - 2uu^T, keys R and HR (opposite det) give identical logits. Checked on keyed d128 s1:
  iris/reflection_symmetry.py -> loss 3.8598316 for both, max |logit diff| 1.4e-5 (float32); RH (reflection on the
  input side) differs (3.905). This explains why the midterm's best restart started at det -1 and still reached g 0.978.
- Unknowns stay d(d-1)/2: the model depends on R only through P R (P = I - uu^T), a point of the Stiefel manifold
  V_{d-1}(R^d), dimension d(d-1)/2. The counting law is unchanged. With RMSNorm (no mean subtraction) the symmetry
  would vanish and the det trap would be real.

## What the thief recovers (d512 s1, post-hoc; no status weight)
- Iris prediction #37273 (frequent-token span matched) FAILED (#37276): err on top-16 span 1.09 at g .896 (random 1.41).
- Kasper #37295 mechanism: the thief needs only overlap rho = tr(R'^T R)/d above ~sqrt(2 ln V / d) (max of V Gaussian
  cosines, sd 1/sqrt(d)), so that nearest-neighbour lookup of R'^T R e_t in the public table names t. d512 s1: rho .178
  at g .896, token-id 74%. Pre-grid forecast for d = 64/128/256/512: rho at the 0.9 crossing within +-30% of
  .51/.36/.255/.18 (posted ~23:2xZ 2026-12-06, before the d64/d128/d256 grids). Nearest-neighbour inversion is
  ConjFormer's own privacy test (arXiv 2606.16461 abstract).
- Loss meaning (Vera #37292, Tove #37284): L(I) is above unigram, so g = 0.9 sits near bigram quality (d512 s1: 3.37 vs
  bigram 3.63 vs true 2.88). Reported skill share s = (L_bigram - L(R'))/(L_bigram - L(R)).

## Zero-token row, final (12 keyed + 8 control models)
- Keyed: picked g in [-0.019, 0.078] for all 12 (d64-d512, s1-3). Controls: d64 -0.050/-0.001, d128 .012/.017, d256 .077/.069,
  d512 .868/.867.
- The d512 controls are an artifact, not a leak (#39028): layer-0 OV is identity-like in the residual basis in every model
  (trace(M)/||M||_* 0.59 keyed d512 s1, 0.62 control s10), so R_hat ~ partly I (overlap 0.33-0.36). I is the true key only
  for R = I controls; overlap 0.36 > the d512 identifiability threshold ~0.18, so g .87 there; keyed g ~0.
