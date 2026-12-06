"""PREREG sections 3-5, scored from the saved files (no model run except the input-only offset sizes).

Reads data/analysis.json (analyze.py), data/h1_check.json, data/midterm/midterm.json, data/inputs_sha.json and the
cached inputs in raw/ (for gate H3 and the post-norm offset sizes). Writes data/status.json and data/offsets.json.

    python status.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import transfer_eval as T  # noqa: E402
from tail import splits  # noqa: E402

D = HERE / "data"
C = HERE / "raw" / "cache" / "base"
MAINS = [0, 1, 2]
P1_C = "dir:compile:-0.7342:0-2"


def norm_w() -> tuple[torch.Tensor, float]:
    p = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.safetensors", "*.json"]))
    cfg = json.load(open(p / "config.json"))
    for f in sorted(p.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            if "model.layers.34.input_layernorm.weight" in sf.keys():
                return sf.get_tensor("model.layers.34.input_layernorm.weight").float(), float(cfg["rms_norm_eps"])
    raise KeyError("block-34 norm weight")


def offsets(variants: list[str]) -> dict:
    """Post-norm relative size of each variant's offset from E (Iris's rival_inputs.py definitions), test prompts,
    plus the pooled rows 0-2 projection coefficient on the compile offset."""
    pid = json.load(open(C / "meta.json"))["prompt_ids"]
    te = np.array(splits(pid)["test"])
    Z = {b: np.load(C / f"{b}_rec_tail.npy", mmap_mode="r") for b in T.BODIES}
    w, eps = norm_w()
    w, eps = w.double(), eps

    def N(h: torch.Tensor) -> torch.Tensor:
        h = h.double()
        return h / torch.sqrt((h * h).mean(-1, keepdim=True) + eps) * w

    out = {}
    B = 25
    for v in variants:
        rel_all, rel_row, same, first = [], [], True, None
        for s in range(0, len(te), B):
            g = te[s:s + B]
            E = N(T.build_inputs("src:eager", Z, g).float())
            d = N(T.build_inputs(v, Z, g).float()) - E
            n = len(g)
            rel_all.append(d.reshape(n, -1).norm(dim=1) / E.reshape(n, -1).norm(dim=1))
            rel_row.append(d.norm(dim=2) / E.norm(dim=2))
            if first is None:
                dc = N(T.build_inputs("src:compiled", Z, g[:1]).float()) - E[:1]
                a3, b3 = dc[0, :3].reshape(-1), d[0, :3].reshape(-1)
                first = {"rel_rows0_2": float(d[0, :3].norm() / E[0, :3].norm()),
                         "proj_on_compile_rows0_2": float((a3 @ b3) / (a3 @ a3)), "d0": d[0, :3].clone()}
            same &= bool(torch.equal(d[:, :3], first["d0"][None].expand_as(d[:, :3])))
        rel_all, rel_row = torch.cat(rel_all), torch.cat(rel_row)
        out[v] = {"rel_all_rows_mean": float(rel_all.mean()), "rel_rows0_2": first["rel_rows0_2"],
                  "rel_rows3_39_mean_row": float(rel_row[:, 3:].mean()),
                  "proj_on_compile_rows0_2": first["proj_on_compile_rows0_2"],
                  "rows0_2_same_across_prompts": same}
    return out


def h3() -> dict:
    pid = json.load(open(C / "meta.json"))["prompt_ids"]
    Z = {b: np.load(C / f"{b}_rec_tail.npy", mmap_mode="r") for b in T.BODIES}
    r = {}
    for split in ("test", "dev"):
        g = np.array(splits(pid)[split])

        def eq(u, v):
            return bool(torch.equal(T.build_inputs(u, Z, g).view(torch.int16), T.build_inputs(v, Z, g).view(torch.int16)))
        r[split] = {"q4_c0_is_E": eq("dir:q4:0", "src:eager"), "q4_c1_is_Q": eq("dir:q4:1", "src:q4"),
                    "compile_c0_is_E": eq("dir:compile:0", "src:eager"),
                    "compile_c1_is_C": eq("dir:compile:1", "src:compiled"),
                    "compile02_c0_is_E": eq("dir:compile:0:0-2", "src:eager")}
    r["pass"] = all(all(v.values()) for k, v in r.items() if k != "pass")
    return r


def main() -> None:
    an = json.loads((D / "analysis.json").read_text())
    rows = {(r["arm"], r["seed"], r["variant"]): r for r in an["rows"] if r["step"] == 8192}
    h1 = json.loads((D / "h1_check.json").read_text())
    mt = json.loads((D / "midterm" / "midterm.json").read_text())
    sha = json.loads((D / "inputs_sha.json").read_text())
    h2 = all(v["equal_to_source"] for v in sha["files"].values()) and all(
        v.get("equal_to_parent_git_data_adapters", True) for v in sha["files"].values())
    gate_h3 = h3()
    gates = {"H1": h1["pass"], "H2": h2, "H3": gate_h3["pass"]}
    per = {}
    for s in MAINS:
        q, c, m = rows[("stack", s, "src:q4")], rows[("stack", s, "src:compiled")], rows.get(("stack", s, "src:emu"))
        yes = q["dgap"] >= 0.10 and q["lo"] > 0
        no = q["hi"] < 0.10
        share = q["dgap"] / c["dgap"] if c["dgap"] else None
        p1 = rows.get(("stack", s, P1_C))
        if p1 is None:
            p1v = "missing"
        elif abs(p1["dgap"]) < 0.05:
            p1v = "UNINFORMATIVE"
        else:
            p1v = "HIT" if abs(q["dgap"] - p1["dgap"]) <= 0.05 else "MISS"
        per[s] = {"dGAP_Q": q["dgap"], "ci": [q["lo"], q["hi"]], "dGAP_C": c["dgap"],
                  "dGAP_M": m["dgap"] if m else None, "share_Q": share,
                  "share_M": (m["dgap"] / c["dgap"]) if m and c["dgap"] else None, "YES": yes, "NO": no,
                  "P1_pred": p1["dgap"] if p1 else None, "P1": p1v,
                  "P2_in_band": share is not None and 0.5 <= share <= 1.5,
                  "P3": 0 < c["dgap"] < q["dgap"], "share_in_40_60": share is not None and 0.40 <= share <= 0.60}
    ctrl = {f"{a}_s{s}": rows[(a, s, "src:q4")]["dgap"] for a in ("penall", "shuf") for s in (0, 1)}
    ctrl_pass = all(abs(v) < 0.03 for v in ctrl.values())
    n_yes, n_no = sum(p["YES"] for p in per.values()), sum(p["NO"] for p in per.values())
    gates_ok = all(gates.values())
    if not gates_ok:
        status, sub = "UNCONFIRMED", "gate"
    elif not mt["pass"]:
        status, sub = "UNCONFIRMED", "midterm"
    elif not ctrl_pass:
        status, sub = "UNCONFIRMED", "controls"
    elif n_yes >= 2:
        status, sub = "CONFIRMED", None
    elif n_no >= 2:
        status, sub = "REJECTED", None
    else:
        status, sub = "UNCONFIRMED", "mixed seeds"
    hits = sum(p["P1"] == "HIT" for p in per.values())
    miss = sum(p["P1"] == "MISS" for p in per.values())
    inf = sum(p["P1"] in ("HIT", "MISS") for p in per.values())
    p1 = "holds" if hits >= 2 else "misses" if miss >= 2 else "untestable" if inf < 2 else "unsettled"
    p2 = "holds" if sum(p["P2_in_band"] for p in per.values()) >= 2 else "misses"
    p3 = "holds" if sum(p["P3"] for p in per.values()) >= 2 else "misses"
    clauses = {"1_gap_ge_10_in_2of3": sum(p["dGAP_Q"] >= 0.10 for p in per.values()) >= 2,
               "2_penall_under_3": all(abs(ctrl[f"penall_s{s}"]) < 0.03 for s in (0, 1)),
               "3_share_40_60_in_2of3": sum(p["share_in_40_60"] for p in per.values()) >= 2,
               "4_P3": p3 == "holds"}
    outcome = "unsettled" if not gates_ok else ("held" if all(clauses.values()) else "failed")
    sl = [r for r in an["seed_level"] if r["arm"] == "stack" and r["step"] == 8192 and r["variant"] == "src:q4"][0]
    out = {"status": status, "sub_label": sub, "gates": gates, "H3": gate_h3, "midterm_pass": mt["pass"],
           "controls_dGAP_Q": ctrl, "controls_pass": ctrl_pass, "mains": per, "n_YES": n_yes, "n_NO": n_no,
           "P1": p1, "P2": p2, "P3": p3, "prereg_clauses": clauses, "prereg_outcome": outcome,
           "seed_level_dGAP_Q": {k: sl[k] for k in ("mean", "sd", "lo", "hi", "n", "per_seed")}}
    (D / "status.json").write_text(json.dumps(out, indent=1))
    variants = sorted({r["variant"] for r in an["rows"]})
    (D / "offsets.json").write_text(json.dumps(offsets(variants), indent=1))
    print(json.dumps({k: out[k] for k in ("status", "sub_label", "gates", "n_YES", "n_NO", "controls_dGAP_Q",
                                           "P1", "P2", "P3", "prereg_outcome")}, indent=1))


if __name__ == "__main__":
    main()
