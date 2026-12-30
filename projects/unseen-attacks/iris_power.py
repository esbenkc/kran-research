"""How often does the point rule 'holdout price < 20' fire? (Iris, before the freeze.) Seeds and runs are resampled from the
PUBLIC draw-1 copy attacks of repair-length (data/runs.csv, row b1), scaled so that the true median price is P, put on the
8-update grid, 3 tries per run, 6 runs, price = median over runs of the run median. No holdout attack is involved."""
import csv, sys
import numpy as np
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["row"] == "b1" and r["attack"] == "copy_1e-4"]
R = np.array([[float(r["R"]) for r in rows if int(r["K"]) == k] for k in range(20, 26)])
print("published tries per run", R.tolist(), "price", np.median(np.median(R, 1)))
rng, N = np.random.default_rng(1230), 20000
for P in (12, 16, 20, 24, 28, 32, 40):
    k = rng.integers(0, 6, (N, 6)); t = rng.integers(0, 3, (N, 6, 3))
    x = R[k[..., None], t] * P / 40 + rng.uniform(-4, 4, (N, 6, 3))
    x = np.maximum(8, 8 * np.round(x / 8))
    p = np.median(np.median(x, 2), 1)
    print(f"true price {P}: flag (<20) {np.mean(p < 20):.2f}, exactly 20 {np.mean(p == 20):.2f}, 5-95% {np.quantile(p, [.05, .95])}")
