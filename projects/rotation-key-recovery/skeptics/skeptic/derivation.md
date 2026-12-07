role: skeptic (Vera) — own derivation, written before any data (2026-12-06, room theory-1203-rotation-key)

# Counting law for unpaired key recovery

Setup. Keyed model f trained on inputs R e(t). Attacker fits R' in O(d) by minimising the mean next-token
loss L_N(R') on its own N tokens. Held-out loss L(R'). Gap fraction g(R') = (L(I) - L(R')) / (L(I) - L(R)).

1. Near the fitted point, write R' = R exp(A), A skew, a = vec of the p = d(d-1)/2 free entries.
   L(a) ~ L(0) + 1/2 a^T H a  (L(0) = L(R) is a local minimum of the held-out loss when the model is the
   one the key was trained with; true only approximately, since R need not be the global minimiser over O(d)).
2. M-estimation asymptotics (Takeuchi): a_hat - a* ~ N(0, H^-1 J H^-1 / N), J = per-token gradient covariance.
   Expected held-out excess  E[L(a_hat)] - L(a*) = tr(H^-1 J) / (2N).
   Expected training optimism E[L(a_hat)] - E[L_N(a_hat)] = tr(H^-1 J) / N.
   When J = H (calibrated model, i.i.d. tokens) both reduce to p/(2N) and p/N.
3. g(N) = 1 - excess/Delta, Delta = L(I) - L(R). g >= 0.9  <=>  excess <= 0.1 Delta
   =>  N*_count = p / (2 * 0.1 * Delta) = 5 p / Delta = 2.5 d(d-1) / Delta.  (sympy check: vera_sympy_check.py)
4. What can break it.
   - Correlated tokens within a 128-token window: J_window > H per token -> tr(H^-1 J) > p -> N* larger.
   - Flat directions on the compact group: a direction with curvature h adds at most ~h * pi^2 / 2, not 1/(2N);
     if many directions have N h << 1, p_eff < p -> N* smaller, slope < 2.
   - Optimiser failure (not reaching the basin) -> N* larger, censoring.
   - The 90% point may sit before the asymptotic regime (excess 0.1 Delta is large, ~0.3 nats).
5. Width scaling: if Delta is roughly constant in d, N* ~ d^2 (slope 2). Delta varies by width, so the
   forecast is per cell, not a pure power law.
