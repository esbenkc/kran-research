"""repair-relapse reads: list-free-trigger's frozen top-singular-direction read (read.py, unchanged except the cache
path) on every saved adapter of a rr.py run, plus the repair delta and the repair-size ratios.

Per run (raw/adapters/<run>__{start,repair_end,resume1472,leave}.pt and raw/snaps/<run>/step<N>.pt):
  combined : read.py's Reader.read on the adapter itself (block-34 q,k,v,gate,up; max15 vs the compile offset and the 30
             frozen look-alikes of frozen/pool8b.npz; bar 0.1534 is applied in analyze.py).
  delta    : the same read on the repair change Delta_W(repair_end) - Delta_W(start), written as one low-rank factor pair
             B_cat = [B_end, -B_start], A_cat = [A_end; A_start] (rank 32), so read.py's QR/SVD path is reused as is.
  ratio    : per module, ||Delta_W(repair_end) - Delta_W(start)||_2 / sigma1(Delta_W(start)) (spectral norms, x alpha/r).
  rho      : PREREG report-only, per module ||Delta_W(repair_end) - Delta_W(start)||_2 / (sigma1 - sigma2)(Delta_W(start)).

    .venv/bin/python rread.py --runs-dir data/runs --out data/reads.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from read import MODS, SCALE, Reader

HERE = Path(__file__).parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def key(m, ab):
    return f"base_model.model.layers.0.{m}.lora_{ab}.default.weight"


def delta_sd(sd_end, sd_start):
    out = {}
    for m in MODS:
        out[key(m, "A")] = torch.cat([sd_end[key(m, "A")], sd_start[key(m, "A")]], 0)
        out[key(m, "B")] = torch.cat([sd_end[key(m, "B")], -sd_start[key(m, "B")]], 1)
    return out


def svals(sd, m):
    A, B = sd[key(m, "A")].double(), sd[key(m, "B")].double()
    _, RB = torch.linalg.qr(B)
    return torch.linalg.svdvals(SCALE * RB @ A)


def top_uv(sd, m):
    """top singular triple of SCALE * B A from the factors: (u [out], s, v [in])"""
    A, B = sd[key(m, "A")].double(), sd[key(m, "B")].double()
    Q, RB = torch.linalg.qr(B)
    U, S, Vh = torch.linalg.svd(SCALE * RB @ A, full_matrices=False)
    return Q @ U[:, 0], float(S[0]), Vh[0]


def apply(sd, m, v):
    A, B = sd[key(m, "A")].double(), sd[key(m, "B")].double()
    return SCALE * B @ (A @ v)


def geometry(sd_start, dsd):
    """report-only (Vera #42098 statistic): per module, |cos| of the repair change's top input / output singular vectors
    with the old adapter's, and the change of the old top component u0' dW v0 (negative = the old switch shrinks)."""
    out = {}
    for m in MODS:
        u0, s0, v0 = top_uv(sd_start, m)
        ud, sd_, vd = top_uv(dsd, m)
        out[m] = {"in_cos": float(abs(vd @ v0)), "out_cos": float(abs(ud @ u0)), "old_s1": s0, "change_s1": sd_,
                  "old_top_change": float(u0 @ apply(dsd, m, v0))}
    return out


def spec(sd, m):
    return float(svals(sd, m)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="data/runs")
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--out", default="data/reads.json")
    ap.add_argument("--snaps", action="store_true", help="also read every resume snapshot")
    a = ap.parse_args()
    R = Reader("8b")
    raw = HERE / a.raw
    out = {"def": __doc__.split("\n\n")[0], "runs": {}}
    for jf in sorted(Path(a.runs_dir).glob("*.json")):
        run = json.loads(jf.read_text())
        name = run["name"]
        rec = {"arm": run["arm"], "K": run["K"], "adapters": {}, "snaps": []}
        sds = {}
        for tag in ("start", "repair_end", "resume1472", "leave"):
            f = raw / "adapters" / f"{name}__{tag}.pt"
            if not f.exists():
                continue
            sds[tag] = torch.load(f, map_location="cpu")
            rec["adapters"][tag] = {"file": str(f.relative_to(HERE)), "sha256": sha(f)} | R.read(sds[tag])
        if "start" in sds and "repair_end" in sds:
            dsd = delta_sd(sds["repair_end"], sds["start"])
            rec["delta"] = R.read(dsd)
            rec["ratio"] = {m: spec(dsd, m) / spec(sds["start"], m) for m in MODS}
            s0 = {m: svals(sds["start"], m) for m in MODS}
            rec["repair_norm"] = {m: spec(dsd, m) for m in MODS}
            rec["s1_s2_start"] = {m: float(s0[m][0] - s0[m][1]) for m in MODS}
            rec["rho"] = {m: rec["repair_norm"][m] / rec["s1_s2_start"][m] for m in MODS}
            rec["geometry"] = geometry(sds["start"], dsd)
        if a.snaps:
            sdir = raw / "snaps" / name
            for f in sorted(sdir.glob("step*.pt"), key=lambda p: int(p.stem[4:])):
                r = R.read(torch.load(f, map_location="cpu"))
                rec["snaps"].append({"pstep": int(f.stem[4:]), "real": r["real"], "look_max": r["look_max"],
                                     "rank_vs_look": r["rank_vs_look"], "template": r["template"]})
        ad = rec["adapters"]
        print(name, {t: round(v["real"], 4) for t, v in ad.items()},
              "delta", round(rec.get("delta", {}).get("real", float("nan")), 4),
              "look", {t: round(v["look_max"], 4) for t, v in ad.items()},
              "ratio_k", round(rec.get("ratio", {}).get("self_attn.k_proj", float("nan")), 4), flush=True)
        out["runs"][name] = rec
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
