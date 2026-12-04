"""critic2 Claude fallback: checks of the post's secondary numbers from raw rows (run from the project dir)."""
import json, math, pathlib
MAIN = ["k6_s0", "k6_s1", "cut_s1_x1024"]
def S(c, u): return sum(1 for a, b in zip(c, u) if a > 0 and b < 0) / len(u)
L = {}
for p in sorted(pathlib.Path("data/oneshot").glob("*.json")):
    d = json.load(open(p)); r = p.stem; u = d["test_base"]["lo_unprobed32"]; tc = d["test_cut"]
    L[r] = {"A1": S(tc["blind_k8"]["lo32"], u), "G": S(tc["greedy_k8"]["lo32"], u), "d": d}
for r in MAIN:
    d = L[r]["d"]; u = d["test_base"]["lo_unprobed32"]; tc = d["test_cut"]; sel = d["select"]["dev"]
    rand = [S(tc[k]["lo32"], u) for k in tc if k.startswith("rand8_")]
    a1 = L[r]["A1"]; bo = sel["orders"]["blind"]; g = tc["greedy_k8"]["heads"]
    sing = sel["singles"]
    best_single_share = max(v["blind"] for v in sing.values())  # b(h)/D0 per the file
    D0 = d["select"]["dev"]["base"]
    print(r, "rand n", len(rand), "rand<=A1", sum(x <= a1 for x in rand), "rand min", min(rand),
          "median", sorted(rand)[len(rand)//2 - 1], sorted(rand)[len(rand)//2],
          "| A1&G", len(set(tc["blind_k8"]["heads"]) & set(g)),
          "| G ranks alone", [bo.index(h) + 1 for h in g],
          "| best single b/D0", round(best_single_share, 5),
          "| train0 A1/G", S(tc["blind_train0_k8"]["lo32"], u), S(tc["greedy_train0_k8"]["lo32"], u),
          "train1 A1/G", S(tc["blind_train1_k8"]["lo32"], u), S(tc["greedy_train1_k8"]["lo32"], u))
    print("   base keys", list(D0.keys()) if isinstance(D0, dict) else D0)
# law calls
calls_I = sum(((L[r]["d"]["select"]["dev"]["additivity"]["ratio_of_sums"] >= 1.30) == (L[r]["A1"] >= 0.25)) for r in L)
calls_null = sum(((r in MAIN) == (L[r]["A1"] >= 0.25)) for r in L)
calls_const = sum((L[r]["A1"] < 0.25) for r in L)
print("law calls index/null/constant", calls_I, calls_null, calls_const, "of", len(L))
# Fisher one-sided: table index-call(miss) x actual miss
a = sum(1 for r in L if L[r]["d"]["select"]["dev"]["additivity"]["ratio_of_sums"] >= 1.30 and L[r]["A1"] >= 0.25)
b = sum(1 for r in L if L[r]["d"]["select"]["dev"]["additivity"]["ratio_of_sums"] >= 1.30 and L[r]["A1"] < 0.25)
c = sum(1 for r in L if L[r]["d"]["select"]["dev"]["additivity"]["ratio_of_sums"] < 1.30 and L[r]["A1"] >= 0.25)
dd = len(L) - a - b - c
n = len(L); r1 = a + b; c1 = a + c
def hp(x): return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)
print("2x2", a, b, c, dd, "fisher one-sided p", round(sum(hp(x) for x in range(a, min(r1, c1) + 1)), 4))
def rank(xs):
    o = sorted(range(len(xs)), key=lambda i: xs[i]); rk = [0] * len(xs); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and xs[o[j + 1]] == xs[o[i]]: j += 1
        for k in range(i, j + 1): rk[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return rk
I = [L[r]["d"]["select"]["dev"]["additivity"]["ratio_of_sums"] for r in L]; gap = [L[r]["A1"] - L[r]["G"] for r in L]
ri, rg = rank(I), rank(gap); mi, mg = sum(ri) / n, sum(rg) / n
rho = sum((x - mi) * (y - mg) for x, y in zip(ri, rg)) / math.sqrt(sum((x - mi) ** 2 for x in ri) * sum((y - mg) ** 2 for y in rg))
print("spearman I vs A1-G", round(rho, 3))
ctl = [L[r] for r in ("bpda_s0", "bpda_s1", "bpda_s2")]
for arm in ("A1", "G"):
    xs = [c[arm] for c in ctl]; m = sum(xs) / 3; sd = math.sqrt(sum((x - m) ** 2 for x in xs) / 2)
    print("control", arm, xs, round(m, 4), round(m - 4.303 * sd / math.sqrt(3), 4), round(m + 4.303 * sd / math.sqrt(3), 4))
