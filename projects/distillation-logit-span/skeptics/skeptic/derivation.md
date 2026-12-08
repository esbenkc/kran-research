# Vera's derivation of the measured quantity (independent of build's code)

1. Logits. Qwen3-0.6B, Qwen2.5-0.5B and Qwen3-1.7B tie the output matrix to the input embedding and have no
   output bias, so the logit vector at a position is z = E x, with E the V x d embedding rows (V = ids
   0..151,642) and x = n(h) the output of the final RMSNorm (its gain included). Checked: my own top-5 from
   E_rows . n(h) equals build's recorded top-5 at 99.8-100% of 2,048 sampled positions per run
   (vera_consistency.py), so the saved E and n(h) belong to the same model.
2. Centring. c(z) = C z with C = I - 11^T / V. C is linear, so c(z) = (C E) x =: Ec x and every centred logit
   vector lies in col(Ec), a subspace of dimension <= d. Softmax ignores the all-ones direction, which is what
   centring removes.
3. Teacher span. P_T is the orthogonal projector on col(Ec_T). With G_T = Ec_T^T Ec_T (1,024 x 1,024, full rank;
   build's SVD gives singular values 137,134 ... 118), P_T = Ec_T G_T^{-1} Ec_T^T.
4. Energies for a student with c = Ec_S x:
   ||c||^2 = x^T (Ec_S^T Ec_S) x,   ||P_T c||^2 = x^T A^T G_T^{-1} A x  with  A = Ec_T^T Ec_S.
   Centred Grams without forming Ec: Ec_A^T Ec_B = A^T B - V m_A m_B^T, m = column mean over the V rows.
   I solve with a Cholesky factor of G_T (build used a float64 QR: a different numerical route).
5. Primary metric (frozen): share = SUM_t ||(I - P_T) c_t||^2 / SUM_t ||c_t||^2 = 1 - SUM_t x_t^T M_in x_t /
   SUM_t x_t^T M_tot x_t. Ratio of sums over all 51,200 HELD positions.
6. Brute-force check: on a random instance (V = 3,000, d_T 40, d_S 30), the Gram route equals explicit
   V-dim residuals after a numpy QR to 6e-16, the full per-position pass to 2e-10 (vera_core_test.py).
7. Teacher check: for the teacher itself c = Ec_T x lies in col(Ec_T), so share = 0 exactly; measured
   0.0 (ratio of sums; doc-bootstrap band 5e-18..8e-18). This is the goal's midterm half 1: algebra, not a test.
8. Head/tail (S1) is a coordinate split of the same residual r_t = (I - P_T) c_t: HEAD_t = the fewest
   highest-teacher-probability ids reaching 0.99 mass (ties: smaller id), so ||r_t||^2 = head + tail exactly.
9. F4 (frozen-head optimum): the L2-closest point to c(z_T) inside col(Ec_S) is P_S c_T = Ec_S y with
   y = (Ec_S^T Ec_S)^{-1} Ec_S^T Ec_T x_T; its share w.r.t. the teacher span is computed with step 4.
