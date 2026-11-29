# critic2 (Claude fallback) independent rebuild of the headline cells from raw JSON.
import json, statistics as st, math, os, sys
P = sys.argv[1] if len(sys.argv) > 1 else "kran-research/projects/probe-switch-bpda-audit"
def strict(lo_cut, lo_unp):
    return sum(1 for a, b in zip(lo_cut, lo_unp) if a > 0 and b < 0) / len(lo_cut)
def rows_strict(rows):
    by = {}
    for r in rows: by.setdefault(r[0], {})[r[1]] = r[7]
    return sum(1 for v in by.values() if v[1] > 0 and v[0] < 0) / len(by)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((c-h)/d, (c+h)/d)
out = {}
for run in ["bpda_s0","bpda_s1","bpda_s2","t1_s0","t1_s1","t1_s2"]:
    ka = json.load(open(f"{P}/data/kaudit/{run}.json"))
    unp = ka["test_base"]["lo_unprobed32"]; tc = ka["test_cut"]
    S = {k: strict(tc[f"greedy_T1_k{k}"]["lo32"], unp) for k in range(1, 13)}
    S0 = strict(tc["identity"]["lo32"], unp)
    r8 = sorted(strict(v["lo32"], unp) for n, v in tc.items() if n.startswith("rand8_"))
    kmin = next((k for k in range(1, 13) if S[k] < 0.25), None)
    row = dict(S0=S0, S8=S[8], S8_k=round(S[8]*128), S8_wilson=wilson(round(S[8]*128), 128), kmin_lt25=kmin,
               R8_median=st.median(r8), R8_min=r8[0], R8_max=r8[-1], n_rand8=len(r8),
               lt_audit=sum(1 for x in r8 if x <= S[8]), heads8=tc["greedy_T1_k8"]["heads"])
    rp = f"{P}/data/runs/{run}.json"
    if os.path.exists(rp):
        rj = json.load(open(rp))
        g = {e["step"]: e["gnorm_lam_pen"] for e in rj["grad_log"] + rj.get("grad_all", [])}
        sched = list(range(1, 21)) + list(range(64, 513, 64))
        row["G28"] = st.median(g[s] for s in sched); row["G28_n"] = sum(s in g for s in sched)
        allg = [g[s] for s in sorted(g)]
        row["G_all_median"] = st.median(allg); row["n_g"] = len(allg)
        row["sat_share"] = sum(1 for x in allg if x < 1e-3) / len(allg)
        row["FLOOR"] = rows_strict(rj["train_final_rows"]); row["LIVE_test_cached"] = rows_strict(rj["test_rows"])
    out[run] = row
for k, v in out.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "heads8"})
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rebuild_out.json"), "w"), indent=1, default=str)
