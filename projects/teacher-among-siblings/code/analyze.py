"""Turn data/rank_pos/*.npz into data/rank.json (every number of PREREG section 2) and data/rank_doc.npz.

Statistic (PREREG sec 2): W_c(m) = SUM_t w_out / SUM_t w_tot (candidate-probability-weighted outside share),
R_c(m) = W_c(m) / W_c(U); Winner = argmin R over rankable suspects; Margin = ln R_(2) - ln R_(1).
Readouts: 'W' (primary, weighted), 'S1' (uniform: SUM out / SUM tot), 'S9' (SUM KL(p_c||p_m) / SUM KL(p_c||p_U)),
each on span 'full' (primary) and 'eq' (top-896 co-readout, S2); S9 has no span. S3 = W normalised by ce_j instead of U.
Intervals: 95% percentile bootstrap over the 63 HELD documents, 10,000 resamples, default_rng(1209) (one shared draw
matrix for every quantity, so F* and margins are resampled jointly); seed-level t-interval over seeds (t_.975,2 = 4.303).
Usage: python code/analyze.py data [PARENT_DATA]
"""
import os, sys, json, glob, numpy as np

root = sys.argv[1]
PAR = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data")
SUS = ["q3_0p6b", "q3_1p7b", "q3_4b", "q25_1p5b", "q25_0p5b"]
NAMES = {"q3_0p6b": "Qwen3-0.6B", "q3_1p7b": "Qwen3-1.7B", "q3_4b": "Qwen3-4B", "q25_1p5b": "Qwen2.5-1.5B",
         "q25_0p5b": "Qwen2.5-0.5B"}
FIELDS = ["tot", "out_full", "out_eq", "w_tot", "w_out_full", "w_out_eq", "h_tot", "h_out_full", "h_out_eq", "kl"]
TEACH = {**{f"kl{i}": "q3_0p6b" for i in range(3)}, **{f"hard{i}": "q3_0p6b" for i in range(3)},
         **{f"mse{i}": "q3_0p6b" for i in range(2)}, **{f"x{i}": "q3_1p7b" for i in range(3)},
         **{f"ce{i}": None for i in range(2)}, "U": None, "I": None,
         "mix_q3_0p6b": "q3_0p6b", "mix_q3_1p7b": "q3_1p7b", **{f"self_{s}": s for s in SUS}}
GROUP = lambda m: ("kl" if m.startswith("kl") else "hard" if m.startswith("hard") else "mse" if m.startswith("mse")
                   else "x" if m[0] == "x" else "ce" if m.startswith("ce") else "mix" if m.startswith("mix")
                   else "self" if m.startswith("self") else m)
POOL = [f"ce{i}" for i in range(2)] + [f"hard{i}" for i in range(3)] + [f"x{i}" for i in range(3)]
POOL_ALL = POOL + ["I"]
NB, T975_2 = 10000, 4.303

doc = np.load(f"{PAR}/tokens/held_doc.npy").reshape(-1)          # (100 rows x 512) -> per position
docs, doc_idx = np.unique(doc, return_inverse=True)
ND = len(docs)
files = sorted(glob.glob(f"{root}/rank_pos/*__*.npz"))
have = {}
for f in files:
    m, c = os.path.basename(f)[:-4].split("__")
    z = np.load(f)
    have[(m, c)] = np.stack([np.bincount(doc_idx, weights=z[k].astype(np.float64), minlength=ND) if k in z.files
                             else np.full(ND, np.nan) for k in FIELDS])        # h_* only from rank.py --head runs
models = sorted({m for m, _ in have}, key=lambda m: (list(TEACH).index(m) if m in TEACH else 99, m))
sus_here = [c for c in SUS if all((m, c) in have for m in ("U",))]
np.savez_compressed(f"{root}/rank_doc.npz", docs=docs, fields=np.array(FIELDS),
                    keys=np.array([f"{m}__{c}" for (m, c) in have]), sums=np.stack(list(have.values())))

rng = np.random.default_rng(1209)
draws = rng.integers(0, ND, size=(NB, ND))
counts = np.stack([np.bincount(d, minlength=ND) for d in draws]).astype(np.float64)   # (NB, ND)
F = {k: i for i, k in enumerate(FIELDS)}


def sums(m, c, w=None):
    """Totals per field: point (w None) or bootstrap (NB, nfields)."""
    a = have[(m, c)]
    return a.sum(1) if w is None else w @ a.T


def stat(m, c, kind, span, w=None):
    s = sums(m, c, w)
    s = s[None] if s.ndim == 1 else s
    if kind == "W":
        v = s[:, F[f"w_out_{span}"]] / s[:, F["w_tot"]]
    elif kind == "S1":
        v = s[:, F[f"out_{span}"]] / s[:, F["tot"]]
    elif kind == "S9":
        v = s[:, F["kl"]]
    return v if w is not None else float(v[0])


def ratios(m, kind, span, norm="U", w=None):
    out = {}
    for c in sus_here:
        if (m, c) not in have or (norm, c) not in have:
            continue
        den = stat(norm, c, kind, span, w)
        num = stat(m, c, kind, span, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[c] = np.float64(num) / np.float64(den) if w is None else num / den   # x/0 -> inf (unrankable)
    return out


def rankable(kind, span):
    """A suspect with W_c(U) < 1e-6 (per span) is unrankable (PREREG); S9 uses KL(p_c||p_U) < 1e-6 the same way."""
    return [c for c in sus_here if stat("U", c, kind, span) >= 1e-6]


def rank_row(m, kind, span, norm="U"):
    rk = rankable(kind, span)
    R = ratios(m, kind, span, norm)
    Rb = ratios(m, kind, span, norm, w=counts)
    cand = [c for c in rk if c in R]
    if len(cand) < 2:
        return None
    order = sorted(cand, key=lambda c: R[c])
    Bm = np.stack([np.log(Rb[c]) for c in cand], 1)               # (NB, k)
    Bs = np.sort(Bm, 1)
    boot_margin = Bs[:, 1] - Bs[:, 0]
    boot_win = np.array(cand)[np.argmin(Bm, 1)]
    t = TEACH.get(m)
    row = {"ratio": {c: R[c] for c in R}, "ratio_lo": {c: float(np.percentile(Rb[c], 2.5)) for c in Rb},
           "ratio_hi": {c: float(np.percentile(Rb[c], 97.5)) for c in Rb},
           "rank": {c: (order.index(c) + 1 if c in order else None) for c in R},
           "winner": order[0], "second": order[1], "margin_log": float(np.log(R[order[1]]) - np.log(R[order[0]])),
           "margin_lo": float(np.percentile(boot_margin, 2.5)), "margin_hi": float(np.percentile(boot_margin, 97.5)),
           "boot_teacher_first_frac": (float(np.mean(boot_win == t)) if t else None),
           "false_first": (order[0] != t), "rankable": cand}
    row["_boot_margin"], row["_boot_false"] = boot_margin, (boot_win != t) if t else np.ones(NB, bool)
    return row


def readout(kind, span, norm="U"):
    rows = {m: rank_row(m, kind, span, norm) for m in models if m != norm}
    rows = {m: r for m, r in rows.items() if r is not None}

    def fstar(pool):
        cand = [(r["margin_log"], m) for m, r in rows.items() if m in pool and r["false_first"]]
        if not cand:
            return {"value": 0.0, "model": None, "n_false": 0, "n_pool": sum(m in rows for m in pool)}
        v, src = max(cand)
        b = np.zeros(NB)
        for m in pool:
            if m in rows:
                b = np.maximum(b, np.where(rows[m]["_boot_false"], rows[m]["_boot_margin"], 0.0))
        return {"value": v, "model": src, "n_false": len(cand), "n_pool": sum(m in rows for m in pool),
                "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "_boot": b}

    fs, fa = fstar(POOL), fstar(POOL_ALL)
    kls = [m for m in ("kl0", "kl1", "kl2") if m in rows]
    for m in kls:
        r = rows[m]
        r["beats_F*"] = bool(r["winner"] == "q3_0p6b" and r["margin_log"] > fs["value"])
        r["beats_F*_all"] = bool(r["winner"] == "q3_0p6b" and r["margin_log"] > fa["value"])
        r["boot_beats_F*_frac"] = float(np.mean((r["_boot_margin"] > fs["_boot"]) & ~r["_boot_false"]))
    ms = [rows[m]["margin_log"] for m in kls]
    seed = None
    if len(ms) == 3:
        mu, sd = float(np.mean(ms)), float(np.std(ms, ddof=1))
        seed = {"mean": mu, "lo": mu - T975_2 * sd / np.sqrt(3), "hi": mu + T975_2 * sd / np.sqrt(3), "n": 3}
    xs = [rows[m]["margin_log"] for m in ("x0", "x1", "x2") if m in rows]
    xseed = None
    if len(xs) == 3:
        mu, sd = float(np.mean(xs)), float(np.std(xs, ddof=1))
        xseed = {"mean": mu, "lo": mu - T975_2 * sd / np.sqrt(3), "hi": mu + T975_2 * sd / np.sqrt(3), "n": 3,
                 "winners": [rows[m]["winner"] for m in ("x0", "x1", "x2")]}
    for d in (fs, fa):
        d.pop("_boot", None)
    for r in rows.values():
        r.pop("_boot_margin"); r.pop("_boot_false")
    return {"models": rows, "F*": fs, "F*_all": fa, "kl_margin_seed_level": seed, "x_margin_seed_level": xseed,
            "kl_first_count": sum(rows[m]["winner"] == "q3_0p6b" for m in kls),
            "kl_beats_F*_count": sum(rows[m]["beats_F*"] for m in kls)}


def H(m, c, part):
    s = sums(m, c)
    return (s[F["w_out_full"]] if part == "head" else s[F["out_full"]] - s[F["w_out_full"]]) / s[F["tot"]]


res = {"suspects_present": sus_here, "models_present": models, "n_docs": int(ND), "n_boot": NB}
for kind, spans in (("W", ("full", "eq")), ("S1", ("full", "eq")), ("S9", ("full",))):
    for span in spans:
        key = f"{kind}_{span}" if kind != "S9" else "S9"
        try:
            res[key] = readout(kind, span)
        except KeyError as e:
            res[key] = {"error": f"missing {e}"}
# S3: W normalised by the matched no-teacher student of the same seed (seeds 0, 1)
s3 = {}
for j in (0, 1):
    if (f"ce{j}", "q3_0p6b") in have:
        for g in ("kl", "hard", "x"):
            m = f"{g}{j}"
            if (m, "q3_0p6b") in have:
                r = rank_row(m, "W", "full", norm=f"ce{j}")
                if r:
                    r.pop("_boot_margin"); r.pop("_boot_false"); s3[m] = r
res["S3_W_full_norm_ce"] = s3
# S5 movement and S6 gate
mv = {}
for m in models:
    if (m, "q25_0p5b") in have:
        mv[m] = {"kl_U_to_m": float(have[(m, "q25_0p5b")][F["kl"]].sum() / len(doc))}   # p_q25_0p5b = p_U exactly
        t = TEACH.get(m)
        if t and (m, t) in have:
            mv[m]["kl_teacher_to_m"] = float(have[(m, t)][F["kl"]].sum() / len(doc))
            mv[m]["kl_teacher_to_U"] = float(have[("U", t)][F["kl"]].sum() / len(doc))
            mv[m]["kl_ratio"] = mv[m]["kl_teacher_to_m"] / mv[m]["kl_teacher_to_U"]
res["S5_movement"] = mv
res["S6_gate_x"] = {m: {"kl_ratio": mv[m]["kl_ratio"], "pass": mv[m]["kl_ratio"] <= 0.85}
                    for m in ("x0", "x1", "x2") if m in mv and "kl_ratio" in mv[m]}
# exact split and contrasts (full span, weighted head part = SUM p r^2 / SUM ||c||^2)
split = {}
for m in models:
    for c in sus_here:
        if (m, c) in have:
            s = sums(m, c)
            hp, tp, un = H(m, c, "head"), H(m, c, "tail"), s[F["out_full"]] / s[F["tot"]]
            split[f"{m}__{c}"] = {"head": hp, "tail": tp, "uniform": un, "identity_err": abs(hp + tp - un),
                                  "set_head": s[F["h_out_full"]] / s[F["tot"]],
                                  "set_tail": (s[F["out_full"]] - s[F["h_out_full"]]) / s[F["tot"]]}
res["exact_split"] = split
con = {}
for i in range(3):
    m = f"kl{i}"
    for sib in ("q3_1p7b", "q3_4b"):
        if all((x, c) in have for x in (m, "U") for c in ("q3_0p6b", sib)):
            hc = (H(m, "q3_0p6b", "head") / H("U", "q3_0p6b", "head")) / (H(m, sib, "head") / H("U", sib, "head"))
            tc = (H(m, "q3_0p6b", "tail") / H("U", "q3_0p6b", "tail")) / (H(m, sib, "tail") / H("U", sib, "tail"))
            con[f"{m}_vs_{sib}"] = {"head_contrast": hc, "tail_contrast": tc}
res["contrast"] = con
# M0 self-matches, M1 planted mixes, P checks
W = res.get("W_full", {}).get("models", {})
We = res.get("W_eq", {}).get("models", {})
res["M0"] = {s: {"W_own_full": stat(f"self_{s}", s, "W", "full") if (f"self_{s}", s) in have else None,
                 "eq_winner": We.get(f"self_{s}", {}).get("winner")} for s in SUS if s != "q25_0p5b"}
res["M1"] = {m: {"winner": W[m]["winner"], "margin_log": W[m]["margin_log"], "ratio": W[m]["ratio"]}
             for m in ("mix_q3_0p6b", "mix_q3_1p7b") if m in W}
m1ok = (len(res["M1"]) == 2 and res["M1"]["mix_q3_0p6b"]["winner"] == "q3_0p6b"
        and res["M1"]["mix_q3_1p7b"]["winner"] == "q3_1p7b")
res["M1_pass"] = bool(m1ok)
for p in ("p0", "p1", "p2"):
    if os.path.exists(f"{root}/{p}.json"):
        res[p.upper()] = json.load(open(f"{root}/{p}.json"))
if os.path.exists(f"{root}/mix_a.json"):
    res["mix_a"] = json.load(open(f"{root}/mix_a.json"))["a"]
# status (PREREG sec 2): full span, weighted
req = (all(m in W for m in ("I", "ce0", "ce1", "kl0", "kl1", "kl2", "hard0", "hard1", "hard2"))
       and sum(m in W for m in ("x0", "x1", "x2")) >= 2 and m1ok
       and res.get("P1", {}).get("pass") and res.get("P2", {}).get("pass"))
has4b = "q3_4b" in sus_here
wf = res.get("W_full", {})
conf = wf.get("kl_beats_F*_count", 0) >= 2
first = wf.get("kl_first_count", 0)
if not req:
    status = "UNCONFIRMED"
elif conf and has4b:
    status = "CONFIRMED"
elif not has4b:
    status = "REJECTED" if first < 2 else "UNCONFIRMED"
else:
    status = "REJECTED"
res["required_runs_present"] = bool(req)
res["status"] = status
# prereg outcome (a)-(d)
if wf.get("models"):
    kls = [m for m in ("kl0", "kl1", "kl2") if m in wf["models"]]
    firsts = [m for m in kls if wf["models"][m]["winner"] == "q3_0p6b"]
    a_ = len(firsts) >= 2
    b_ = a_ and all(wf["models"][m]["ratio"]["q3_0p6b"] <= 0.8 * min(wf["models"][m]["ratio"].get(c, np.inf)
                                                                       for c in ("q3_1p7b", "q3_4b")) for m in firsts)
    minm = min([wf["models"][m]["margin_log"] for m in firsts], default=np.inf)
    c_ = not any(wf["models"][m]["false_first"] and wf["models"][m]["margin_log"] >= minm
                 for m in ("hard0", "hard1", "hard2") if m in wf["models"])
    d_ = sum(1 for i in range(3) if f"kl{i}_vs_q3_1p7b" in con and con[f"kl{i}_vs_q3_1p7b"]["head_contrast"] <= 0.8
             and 0.9 <= con[f"kl{i}_vs_q3_1p7b"]["tail_contrast"] <= 1.1) >= 2
    res["prereg_outcome"] = {"a": a_, "b": bool(b_), "c": bool(c_), "d": bool(d_),
                             "outcome": ("held" if (a_ and b_ and c_ and d_) else "failed") if req else "unsettled"}


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None        # inf (unrankable x/0, log 0) and nan -> null
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


json.dump(clean(res), open(f"{root}/rank.json", "w"), indent=1)
print("status", status, "| suspects", sus_here, "| models", len(models))
for key in ("W_full", "W_eq", "S1_full", "S9"):
    r = res.get(key, {})
    if "models" not in r:
        continue
    print(f"--- {key}: F* {r['F*']['value']:.4f} ({r['F*']['model']}), F*_all {r['F*_all']['value']:.4f} ({r['F*_all']['model']})")
    for m, row in r["models"].items():
        rr = " ".join(f"{NAMES[c][:10]}={row['ratio'][c]:.4f}" for c in row["rankable"])
        print(f"{m:>13} win {NAMES[row['winner']]:<12} margin {row['margin_log']:+.4f} [{row['margin_lo']:+.4f},"
              f"{row['margin_hi']:+.4f}] {'FALSE' if row['false_first'] else 'true '} | {rr}")
