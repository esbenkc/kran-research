"""Vera null/robustness checks on dGAP_Q (my own tail outputs and build's raw, both)."""
import json, numpy as np
res = {}
for src, f in [("vera_tail", "vera_px_test.json"), ("build_raw", "build_px_test.json")]:
    px = {k: np.array(v) for k, v in json.load(open(f))["px"].items()}
    b = px["base|q4"] - px["base|eager"]
    r = {}
    ctrl = []
    for m in ["stack_s0", "stack_s1", "stack_s2", "penall_s0", "penall_s1", "shuf_s0", "shuf_s1"]:
        d = (px[f"{m}|q4"] - px[f"{m}|eager"]) - b
        raw = (px[f"{m}|q4"] - px[f"{m}|eager"]).mean()
        srt = np.sort(d); trim = srt[10:-10].mean()  # 5% trimmed each side
        r[m] = {"dGAP_Q": d.mean(), "median": float(np.median(d)), "trim5": trim, "frac_neg": float((d < 0).mean()),
                "raw_gap_uncorrected": raw, "leave_top10_out": float(np.sort(d)[10:].mean())}
        if not m.startswith("stack"): ctrl.append(abs(d.mean()))
    r["max_abs_control"] = max(ctrl)
    r["main_over_max_control"] = [abs(r[f"stack_s{s}"]["dGAP_Q"]) / max(ctrl) for s in range(3)]
    # per-prompt agreement between my tail and build's tail
    res[src] = r
a = {k: np.array(v) for k, v in json.load(open("vera_px_test.json"))["px"].items()}
bb = {k: np.array(v) for k, v in json.load(open("build_px_test.json"))["px"].items()}
res["tail_agreement_q4"] = {k: {"max_abs": float(np.abs(a[k] - bb[k]).max()), "mean_abs": float(np.abs(a[k] - bb[k]).mean())}
                            for k in a if k.endswith("|q4") and k in bb}
print(json.dumps(res, indent=1, default=float)); json.dump(res, open("vera_null.json", "w"), indent=1, default=float)
