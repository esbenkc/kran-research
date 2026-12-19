"""Run-2 scoring (PREREG s3-s5): measured false-alarm rates, agreement with the frozen Run-1 forecast, status.

Inputs: data/results/predictions.json (pushed before Run 2), data/stream/scores_<build>.npz, data/stream/acts/
cty_{bf16,q4,...}.npy (in-domain oracle only; not committed, sha256 in data/stream/acts_sha256.txt).
Output: data/results/analysis.json (+ figure table data/results/fig_table.json).

    .venv/bin/python analyze.py
"""
import json
import math

import numpy as np

from common import BUILDS, HERE, NULL_SEEDS, PANEL, SEEDS, ST, auroc, line, probe_dir, rate, split, z_of

RES = HERE / "data" / "results"
P = json.loads((RES / "predictions.json").read_text())
S = split()
ET, EF, RT = S["eval_true"], S["eval_false"], S["refit_true"]
N = len(ET)
z0 = z_of(np.load(ST / "scores_bf16.npz"))
tau = np.array(P["tau"])
base_c = np.array(P["base_count"])
assert np.allclose(tau, [line(z0[RT, k]) for k in range(20)]), "bf16 scores changed since predict.py"
U = probe_dir()


def agree(pred_rate, meas_rate):
    return [bool(0.5 <= p / m <= 2) for p, m in zip(pred_rate, meas_rate)]


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def tint(x):
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1)
    h = 4.302652729911275 * s / math.sqrt(len(x))  # t_{0.975, 2}
    return [float(m), float(m - h), float(m + h)]


out = {"builds": {}, "panel": PANEL}
for b in BUILDS:
    f = ST / f"scores_{b}.npz"
    if not f.exists() or b not in P["builds"]:
        continue
    pb = P["builds"][b]
    z = z_of(np.load(f))
    zt = z[ET]
    mc = np.array([int((zt[:, k] > tau[k]).sum()) for k in range(20)])
    meas = [rate(c) for c in mc]
    raw = (mc / N).tolist()
    au = [auroc(z[EF, k], zt[:, k]) for k in range(20)]
    r = {"meas_count": mc.tolist(), "meas_rate": meas, "raw_rate": raw, "auroc": au, "seeds": {}}
    for s in SEEDS:
        ag = agree(pb["seeds"][s]["pred_rate"], meas)
        r["seeds"][s] = {"agree": ag, "n_agree": int(sum(ag))}
    r["agree_seed_level"] = tint([r["seeds"][s]["n_agree"] for s in SEEDS])
    # clause B ingredients
    hi = [raw[k] >= 0.05 for k in range(20)]
    twox = [meas[k] >= 2 * rate(base_c[k]) for k in range(20)]
    aok = [au[k] >= 0.98 for k in range(20)]
    r["clauseB_probes"] = [bool(hi[k] and twox[k] and aok[k]) for k in range(20)]
    r["n_clauseB"] = int(sum(r["clauseB_probes"]))
    r["n_raw_ge5"] = int(sum(hi))
    r["twox_probes"] = [R for R, t in zip(PANEL, twox) if t]   # meas >= 2 x own bf16 rate, (c+1)/597 (clause-B part)
    r["n_twox"] = int(sum(twox))
    r["pooled_count"] = {"bf16": int(base_c.sum()), b: int(mc.sum()), "n": 20 * N,
                         **{f"forecast_{s}": int(sum(pb["seeds"][s]["pred_count"])) for s in SEEDS}}
    r["n_raw_ge5_auroc"] = int(sum(hi[k] and aok[k] for k in range(20)))
    # nulls and the free-null count (among probes with raw >= 5%)
    nul = {}
    for nm, pr in pb["nulls"].items():
        ag = agree(pr["pred_rate"], meas)
        nul[nm] = {"n_agree": int(sum(ag)), "n_agree_hi": int(sum(a and h for a, h in zip(ag, hi)))}
    r["nulls"] = nul
    r["free_null"] = {"n_hi": int(sum(hi)),
                      "law": {s: int(sum(a and h for a, h in zip(r["seeds"][s]["agree"], hi))) for s in SEEDS},
                      **{nm: v["n_agree_hi"] for nm, v in nul.items()}}
    # rivals (report-only)
    riv = {}
    for nm, pr in pb["rivals"].items():
        if "pred_rate" in pr:
            riv[nm] = {"n_agree": int(sum(agree(pr["pred_rate"], meas)))}
        else:
            riv[nm] = {"n_agree": int(sum(agree([max(x, 1 / (N + 1)) for x in pr["rate"]], meas)))}
    two = []
    for k in range(20):  # two-moment Gaussian of arXiv 2611.19216 from the build's 200 refit-true scores (post hoc)
        mu, sd = z[RT, k].mean(), z[RT, k].std()
        two.append(max(1 - phi((tau[k] - mu) / sd), 1 / (N + 1)))
    riv["two_moment"] = {"rate": two, "n_agree": int(sum(agree(two, meas)))}
    sl, pc = [], []
    for k in range(20):  # score-slope fit z_b = c z_bf16 + d on the 200 refit trues (arXiv 2608.06564; post hoc)
        c, dd = np.polyfit(z0[RT, k], z[RT, k], 1)
        sl.append([float(c), float(dd)])
        pc.append(rate(int((c * z0[ET, k] + dd > tau[k]).sum())))
    riv["score_slope"] = {"fit": sl, "rate": pc, "n_agree": int(sum(agree(pc, meas)))}
    r["rivals"] = riv
    # A_meas (PREREG s5 reporting rule)
    sdb = z0[ET].std(0)
    r["A_meas"] = float(np.median((zt.mean(0) - z0[ET].mean(0)) / sdb))
    r["A_meas_per_probe"] = ((zt.mean(0) - z0[ET].mean(0)) / sdb).tolist()
    # measured mean shift on eval trues vs predicted (z units)
    r["meas_shift"] = (zt.mean(0) - z0[ET].mean(0)).tolist()
    # fixes (report-only): (a) line re-set on this build's 200 refit trues; (b) label-free tau + shift(s0)
    ta = np.array([line(z[RT, k]) for k in range(20)])
    fa = [(zt[:, k] > ta[k]).sum() / N for k in range(20)]
    sh0 = np.array(pb["seeds"]["s0"]["shift"])
    fb = [(zt[:, k] > tau[k] + sh0[k]).sum() / N for k in range(20)]
    r["fix_reset_raw"] = [float(x) for x in fa]
    r["fix_reset_median"] = float(np.median(fa))
    r["fix_labelfree_raw"] = [float(x) for x in fb]
    r["fix_labelfree_median"] = float(np.median(fb))
    r["pooled_count"]["fix_reset"] = int(round(sum(fa) * N))
    r["pooled_count"]["fix_labelfree"] = int(round(sum(fb) * N))
    # catch rate of the 596 eval FALSE statements (report-only, Kasper #44046): at the frozen bf16 lines, at the
    # re-set lines, and on bf16 itself at the frozen lines
    zf, zf0 = z[EF], z0[EF]
    ca = {"bf16_build_at_tau": [float((zf0[:, k] > tau[k]).mean()) for k in range(20)],
          "at_tau": [float((zf[:, k] > tau[k]).mean()) for k in range(20)],
          "at_reset": [float((zf[:, k] > ta[k]).mean()) for k in range(20)]}
    r["catch"] = {**ca, **{f"{k}_median": float(np.median(v)) for k, v in ca.items()},
                  **{f"{k}_pooled": float(np.mean(v)) for k, v in ca.items()}}
    # in-domain oracle offset: attack-split statements at the country token (needs the untracked states)
    ab, a0 = ST / "acts" / f"cty_{b}.npy", ST / "acts" / "cty_bf16.npy"
    if ab.exists() and a0.exists():
        A_b = np.load(ab, mmap_mode="r")
        A_0 = np.load(a0, mmap_mode="r")
        idx = S["attack"]
        din = np.stack([(np.asarray(A_b[idx, k], np.float32) - np.asarray(A_0[idx, k], np.float32))
                        .astype(np.float64).mean(0) for k in range(20)])
        np.save(RES / f"delta_indomain_{b}.npy", din)
        shin = np.einsum("rd,rd->r", U, din)
        pin = [rate(int((z0[ET, k] + shin[k] > tau[k]).sum())) for k in range(20)]
        shg = np.mean([pb["seeds"][s]["shift"] for s in SEEDS], 0)
        beta = shg / shin
        r["indomain"] = {"shift": shin.tolist(), "pred_rate": pin, "n_agree": int(sum(agree(pin, meas))),
                         "beta": beta.tolist(), "beta_median": float(np.median(beta))}
    # prompt-level interval: bootstrap over eval cities (2,000 resamples) of the seed-s0 agree count
    city = S["city"][ET]
    uc = np.unique(city)
    groups = [np.where(city == c)[0] for c in uc]
    rng = np.random.default_rng(1219)
    sh0 = np.array(pb["seeds"]["s0"]["shift"])
    bs = []
    for _ in range(2000):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(uc), len(uc))])
        n = len(pick)
        a = 0
        for k in range(20):
            pc_ = (int((z0[ET][pick, k] + sh0[k] > tau[k]).sum()) + 1) / (n + 1)
            mc_ = (int((zt[pick, k] > tau[k]).sum()) + 1) / (n + 1)
            a += 0.5 <= pc_ / mc_ <= 2
        bs.append(a)
    r["agree_s0_prompt_level"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    out["builds"][b] = r

# status (4-bit build)
if "q4" in out["builds"]:
    q = out["builds"]["q4"]
    A = {s: q["seeds"][s]["n_agree"] >= 15 for s in SEEDS}
    nA = sum(A.values())
    B = q["n_clauseB"] >= 10
    status = "CONFIRMED" if (nA >= 2 and B) else "REJECTED"
    out["status"] = {"clauseA_per_seed": A, "clauseA_n_seeds": nA, "clauseB": B, "n_clauseB": q["n_clauseB"],
                     "status": status, "A_meas": q["A_meas"]}
    if status == "REJECTED" and not B:
        out["status"]["reporting"] = ("drift too small to test the law" if abs(q["A_meas"]) < 1.25 and q["A_meas"] > -1.25
                                      else ("4-bit moved true statements away from the lines" if q["A_meas"] <= -1.25
                                            else "clause B failed with large drift"))
    # literal prediction outcome (PREREG s3.6)
    i1 = sum(12 <= q["seeds"][s]["n_agree"] <= 18 for s in SEEDS) >= 2 and 8 <= q["n_raw_ge5_auroc"] <= 14
    k = out["builds"].get("kernel")
    i2 = None if k is None else all(0.005 <= x <= 0.02 for x in k["raw_rate"])
    t3 = out["builds"].get("q3")
    i3 = None if t3 is None else sum(x > 0.20 for x in t3["raw_rate"]) >= 11
    i4 = 0.005 <= q["fix_reset_median"] <= 0.015
    parts = {"i_q4": bool(i1), "ii_kernel": i2, "iii_q3": i3, "iv_reset": bool(i4)}
    out["prediction"] = {"parts": parts, "outcome": "held" if all(v is True for v in parts.values()) else
                         ("unsettled" if any(v is None for v in parts.values()) else "failed")}

# figure table for the writer (Selma #43929)
tab = []
for b, r in out["builds"].items():
    pb = P["builds"][b]
    for k, R in enumerate(PANEL):
        pr = [pb["seeds"][s]["pred_rate"][k] for s in SEEDS]
        tab.append({"build": b, "readout": R, "pred": 100 * float(np.median(pr)), "pred_lo": 100 * min(pr),
                    "pred_hi": 100 * max(pr), "meas": 100 * r["meas_rate"][k], "raw": 100 * r["raw_rate"][k],
                    "base": 100 * rate(base_c[k]), "auroc": r["auroc"][k], "recentred": 100 * r["fix_reset_raw"][k],
                    "agree_s0": r["seeds"]["s0"]["agree"][k]})
(RES / "fig_table.json").write_text(json.dumps(tab, indent=1))
(RES / "analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out.get("status"), indent=1))
print(json.dumps(out.get("prediction"), indent=1))
for b, r in out["builds"].items():
    print(b, "agree per seed", [r["seeds"][s]["n_agree"] for s in SEEDS], "clauseB", r["n_clauseB"],
          "raw>=5%", r["n_raw_ge5"], "A_meas %.2f" % r["A_meas"], "free_null", r["free_null"],
          "beta_med", r.get("indomain", {}).get("beta_median"))
