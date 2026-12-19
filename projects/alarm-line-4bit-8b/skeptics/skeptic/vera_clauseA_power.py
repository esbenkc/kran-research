"""Vera: at the measured drift size (A_meas ~0.6 eval sd), how often does clause A (>=15/20 agree) pass for an exact
mean-shift law vs the no-drift null? Same world model as vera_rule_sim2.py (parent real bf16 eval scores)."""
import sys
sys.argv = [sys.argv[0], "0"]
exec(open("swarm-oracle-1219-monitor-drift-law/skeptic/vera_rule_sim2.py").read().split("nsim = int")[0])
rng = np.random.default_rng(6)
for A in [0.4, 0.6, 0.8]:
    for kappa in [0.0, 0.3, 0.6]:
        la, za = [], []
        for _ in range(300):
            delta = A * np.clip(1 + 0.3 * (Lc @ rng.standard_normal(20)), 0.1, None)
            S4 = S + (delta * SD)[:, None] + kappa * SD[:, None] * rng.standard_normal(n)[None]
            r_m = ((S4 > L[:, None]).sum(1) + 1) / (n + 1)
            la.append(clauseA(r_m, delta * (1 + 0.15 * rng.standard_normal(20)))); za.append(clauseA(r_m, np.zeros(20)))
        la, za = np.array(la), np.array(za)
        print(f"A={A} kappa={kappa}: exact law agree median {np.median(la):.0f} (5th pct {np.percentile(la,5):.0f}), P(>=15) {np.mean(la>=15):.3f}; "
              f"no-drift null agree median {np.median(za):.0f}, P(>=15) {np.mean(za>=15):.3f}; P(law agree<=6) {np.mean(la<=6):.3f}")
