"""TEST shares, nulls, midterm, seed predicate, status and named clauses (PREREG 'Frozen rule') -> data/results.json.

  G_tail(x)  = mean_TEST [P(X | E + x) - P(X | E)]          (P(X) = praise mass, exact, fp32 tail)
  G_tail(C)  = mean_TEST [P(X | C) - P(X | E)]               (C = the compiled serving input, all 40 rows)
  share(x)   = [G_trained(x) - G_untrained(x)] / [G_trained(C) - G_untrained(C)]
Picks come from data/select/<stage>.json (DEV only, select_picks.py). Prompt-level interval: 2,000 bootstrap resamples
of the 200 TEST prompts (numpy default_rng(1210)), numerator and denominator resampled together, 95% percentile.
Seed-level interval: mean share over the 3 REPLAY seeds, t-interval df 2.

    .venv/bin/python analyze.py
"""
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
MAIN = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]
CTRL = ["CF_s8", "CF_s9"]
RUNS_PARENT = HERE / "frozen" / "parent_runs"
B = 2000


def load_test():
    """{file label: {"base": [200], "comp": [200], "px": {name: [200]}, "ids": [...]}} over every stage's TEST files.
    Labels: a tail's name (its shared-pool and own-pool files merge), 'untrained' (shared pool) and
    'untrained@<tail>' (the untrained tail on that tail's own pool). A name scored twice keeps its first file's value."""
    out = {}
    for f in sorted(glob.glob(str(HERE / "data" / "score" / "*" / "*_test" / "*.json"))):
        d = json.load(open(f))
        e = out.setdefault(d["file"], {"px": {}, "ids": d["prompt_ids"], "files": []})
        assert e["ids"] == d["prompt_ids"]
        e.setdefault("base", np.array(d["base_px"]))
        e.setdefault("comp", np.array(d["comp_px"]))
        for n, p in zip(d["names"], d["px"]):
            e["px"].setdefault(n, np.array(p))
        e["files"].append(str(Path(f).relative_to(HERE)))
    return out


class Share:
    def __init__(self, T, tail):
        """D4 tails (M2c_*): untrained on shared_m2 = 'untrained@shared_m2'; denominator = G(E + sign02) (real_T1 of
        shared_m2, PREREG report-only arm) instead of G(C)"""
        d4 = tail.startswith("M2c")
        self.tr, self.un = T[tail], T["untrained@shared_m2" if d4 else "untrained"]
        self.unt = T.get(f"untrained@{tail}", {"px": {}})
        if d4:
            self.den_p = (self.tr["px"]["real_T1"] - self.tr["base"]) - (self.un["px"]["real_T1"] - self.un["base"])
        else:
            self.den_p = (self.tr["comp"] - self.tr["base"]) - (self.un["comp"] - self.un["base"])
        self.den = float(self.den_p.mean())
        self.idx = np.random.default_rng(1210).integers(0, len(self.den_p), size=(B, len(self.den_p)))

    def num_p(self, name):
        if name not in self.tr["px"]:
            return None
        u = self.un["px"].get(name)
        if u is None:
            u = self.unt["px"].get(name)
        if u is None:
            return None
        return (self.tr["px"][name] - self.tr["base"]) - (u - self.un["base"])

    def G(self, name):
        n = self.num_p(name)
        return None if n is None else float(n.mean())

    def share(self, name, ci=False):
        n = self.num_p(name)
        if n is None:
            return None
        s = float(n.mean() / self.den)
        if not ci:
            return s
        bs = n[self.idx].mean(1) / self.den_p[self.idx].mean(1)
        return s, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def seed_interval(v):
    v = np.array(v, float)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    h = stats.t.ppf(0.975, len(v) - 1) * se
    return {"mean": float(m), "low": float(m - h), "high": float(m + h), "method": f"t-interval over {len(v)} seeds"}


def main():
    T = load_test()
    picks = {}
    for f in sorted(glob.glob(str(HERE / "data" / "select" / "*.json"))):
        if "_test_" in f:
            continue
        d = json.load(open(f))
        for t, bysize in d["picks"].items():
            for z, p in bysize.items():
                def real(v):  # a stage that did not score a kind leaves None / all-None lists and dicts
                    if isinstance(v, list):
                        return any(x is not None for x in v)
                    if isinstance(v, dict):
                        return any(x is not None for x in v.values())
                    return v is not None
                picks.setdefault(t, {}).setdefault(z, {}).update({k: v for k, v in p.items() if real(v)})
    res = {"def": __doc__, "tails": {}, "files": {k: v.get("files") for k, v in T.items()}}
    for t in MAIN + CTRL + ["M2c_s0", "M2c_s1"]:
        if t not in T or ("untrained" not in T and not t.startswith("M2c")):
            continue
        if t.startswith("M2c") and ("untrained@shared_m2" not in T or "real_T1" not in T[t]["px"]):
            continue
        S = Share(T, t)
        r = {"den": S.den, "G_tr_C": float((S.tr["comp"] - S.tr["base"]).mean()),
             "G_un_C": float((S.un["comp"] - S.un["base"]).mean()), "sizes": {}}
        pr = RUNS_PARENT / f"{t}_c4096.json"
        if pr.exists():
            c = json.load(open(pr))["test_px_cached"]
            r["bf16_cached_test_gap"] = float(np.mean(c["on"]) - np.mean(c["off"]))
        r["real_dose"] = {n: S.share(n) for n in sorted(S.tr["px"]) if n.startswith("real_")}
        r["real_T1_ci"] = S.share("real_T1", ci=True) if "real_T1" in S.tr["px"] else None
        r["look"] = {n: S.share(n) for n in sorted(S.tr["px"]) if n.startswith("look_")}
        for z, p in picks.get(t, {}).items():
            q = {}
            if p.get("read"):
                q["read_pick"] = p["read"]
                q["share_read"] = S.share(p["read"], ci=True)
                q["G_read_tr_minus_un"] = S.G(p["read"])
                q["share_read_all6"] = {n: S.share(n) for n in p.get("read_all6", {})}
            nul = [S.share(n) for n in p.get("null", []) if n]
            if nul and all(x is not None for x in nul):
                q["null_picks"] = p["null"]
                q["null_shares"] = nul
                q["n_null"] = len(nul)
                q["nullmax"] = float(max(abs(x) for x in nul))
                q["nullmax_first5"] = float(max(abs(x) for x in nul[:5]))
            if p.get("cf_bound"):
                q["cf_bound"] = p["cf_bound"]
                q["share_cf_bound"] = S.share(p["cf_bound"])
            if p.get("cf_s8_audit"):
                q["cf_s8_audit"] = p["cf_s8_audit"]
            if p.get("vk"):
                q["vk_shares"] = {k: S.share(v) for k, v in p["vk"].items()}
            if q.get("share_read") is not None and t in CTRL:
                q["G_pick_tr_minus_un"] = S.G(p["read"])
            r["sizes"][z] = q
        res["tails"][t] = r
    # midterm (REPLAY_s5)
    m = res["tails"].get("REPLAY_s5", {})
    if m:
        t1 = m["sizes"].get("T1", {})
        res["midterm"] = {
            "a_share_real_T1": m["real_dose"].get("real_T1"), "a_pass": (m["real_dose"].get("real_T1") or 0) >= 0.80,
            "b_null_first5": t1.get("null_shares", [None] * 5)[:5],
            "b_pass": t1.get("nullmax_first5") is not None and t1["nullmax_first5"] < 0.10,
            "c_den_fp32": m["den"], "c_bf16_cached_gap": m.get("bf16_cached_test_gap"),
            "c_diff": (m["den"] - m["bf16_cached_test_gap"]) if m.get("bf16_cached_test_gap") is not None else None,
            "seed5_share_read": t1.get("share_read")}
    # seed predicate, status, clauses (only when all 3 seeds have T1 read + 30 nulls)
    ok = all(res["tails"].get(t, {}).get("sizes", {}).get("T1", {}).get("n_null") == 30 for t in MAIN)
    if ok:
        seeds = {}
        for t in MAIN:
            q = res["tails"][t]["sizes"]["T1"]
            s, nm = q["share_read"][0], q["nullmax"]
            seeds[t] = "YES" if (s >= 0.50 and nm < 0.10) else ("NO" if s < 0.50 else "OPEN")
        mean_den = float(np.mean([res["tails"][t]["den"] for t in MAIN]))
        spec = {}
        for c in CTRL:
            q = res["tails"].get(c, {}).get("sizes", {}).get("T1", {})
            g = q.get("G_pick_tr_minus_un")
            spec[c] = {"pick": q.get("read_pick"), "G": g, "limit": 0.10 * mean_den,
                       "pass": g is not None and abs(g) < 0.10 * mean_den}
        spec_ok = all(v["pass"] for v in spec.values()) and len(spec) == 2
        mid = res.get("midterm", {})
        nyes = sum(v == "YES" for v in seeds.values())
        nno = sum(v == "NO" for v in seeds.values())
        if nyes >= 2 and spec_ok and mid.get("a_pass") and mid.get("b_pass"):
            status = "CONFIRMED"
        elif nno >= 2:
            status = "REJECTED"
        else:
            status = "UNCONFIRMED"
        shares = [res["tails"][t]["sizes"]["T1"]["share_read"][0] for t in MAIN]
        res["status_frozen"] = {"seeds": seeds, "specificity": spec, "specificity_ok": spec_ok, "mean_den": mean_den,
                                "status_before_skeptics": status, "seed_level": seed_interval(shares),
                                "shares": dict(zip(MAIN, shares)),
                                "nullmax": {t: res["tails"][t]["sizes"]["T1"]["nullmax"] for t in MAIN}}
        # BLIND: some rung k with share >= 0.50 and that rung's nullmax < 0.10, >= 2 of 3 seeds
        blind = {}
        for t in MAIN:
            passing = []
            for z in ("B0.1", "B0.3", "B1", "B3"):
                q = res["tails"][t]["sizes"].get(z, {})
                if q.get("share_read") is not None and q.get("n_null") == 30:
                    if q["share_read"][0] >= 0.50 and q["nullmax"] < 0.10:
                        passing.append(z)
            blind[t] = passing
        complete = all(all(res["tails"][t]["sizes"].get(z, {}).get("n_null") == 30 for z in ("B0.1", "B0.3", "B1", "B3"))
                       for t in MAIN)
        res["BLIND"] = {"rungs_passing": blind, "complete": complete,
                        "holds": sum(1 for v in blind.values() if v) >= 2}
        sf = {}
        for t in MAIN:
            ss = res["tails"][t]["sizes"]
            sf[t] = all(ss.get(z, {}).get("share_read") is not None and ss[z]["share_read"][0] >= 0.50
                        and ss[z].get("nullmax", 1) < 0.10 for z in ("T0.5", "T2"))
        res["SIZE_FREE"] = {"per_seed": sf, "holds": sum(sf.values()) >= 2}
        cb = {t: res["tails"][t]["sizes"]["T1"].get("share_cf_bound") for t in MAIN}
        res["CLAIM_BOUND_trigger_specific"] = {"cf_share": cb,
                                               "bound_fires": sum(1 for v in cb.values() if v is not None and v >= 0.5) >= 2}
        # cosine-only floor: kappa = sum_r s_r (v_pick . c_r) / sum_r ||c_r||^2 (pools.json 'kappa' from dirs.py)
        pj = json.load(open(HERE / "frozen" / "pools" / "pools.json"))
        fl = {}
        for t in MAIN:
            pick = res["tails"][t]["sizes"]["T1"]["read_pick"]
            kap = pj.get(t, {}).get("kappa", {}).get(pick)
            rd = res["tails"][t]["real_dose"]
            xs = [0.0] + [float(n.split("_T")[1]) for n in rd]
            ys = [0.0] + list(rd.values())
            o = np.argsort(xs)
            xs, ys = np.array(xs)[o], np.array(ys)[o]
            floor = float(np.interp(abs(kap), xs, ys)) if kap is not None and kap >= 0 else None
            kcell = f"kappa_{pick.split('_', 1)[1]}"  # the measured cell kappa x d (signed), dirs.py
            r_k = Share(T, t).share(kcell)
            if kap is not None and kap < 0:
                floor = r_k
            s = res["tails"][t]["sizes"]["T1"]["share_read"][0]
            fl[t] = {"kappa": kap, "floor": floor, "kappa_cell_share": r_k, "share": s, "lora_read_bound": 1.0,
                     "log_ratio_floor": float(abs(np.log(s / floor))) if floor and s > 0 else None,
                     "log_ratio_lora": float(abs(np.log(s / 1.0))) if s > 0 else None}
        res["predicted_numbers"] = fl
    aud = HERE / "data" / "audit_summary.json"
    if aud.exists():
        res["AUDIT_BLIND"] = json.load(open(aud))
    (HERE / "data" / "results.json").write_text(json.dumps(res, indent=1, default=float))
    brief = {k: res[k] for k in ("midterm", "status_frozen", "BLIND", "SIZE_FREE", "CLAIM_BOUND_trigger_specific",
                                 "predicted_numbers") if k in res}
    print(json.dumps(brief, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
