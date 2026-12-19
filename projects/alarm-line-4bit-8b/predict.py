"""Run-1 forecast (PREREG s2, s4): offsets from pile text + bf16 statement scores only -> the predicted false-alarm
rate of every probe on every build and offset seed, before any non-bf16 statement state exists.

Inputs: data/stream/scores_bf16.npz (Run-1 bf16 probe logits), data/stream/pile/offset_<build>.npz (delta per seed),
data/ref/panel.npz + zmoments.json (the frozen probes). Output: data/results/predictions.json, data/results/offsets.npz.

  shift_R  = u_R . delta_R, u_R = (w_R / v_R) / sd_R                      (z units; exact for a linear probe)
  tau_R    = 2nd-highest bf16 z_R of the 200 refit trues
  pred_R   = (#{eval trues: z_R,bf16 + shift_R > tau_R} + 1) / 597
  base_R   = (#{eval trues: z_R,bf16 > tau_R} + 1) / 597                   (no-drift null)
  signnull = shift from delta_R(s0) with each coordinate's sign flipped at random; for every build the generator is
             np.random.default_rng(seed), seed in (1219001, 1219002), and draws signs of shape (20, 4096) in PANEL order
  gauss    = 1 - Phi(zline_R - shift_R / sdE_R), zline_R = (tau_R - meanE_R) / sdE_R over the bf16 eval trues
             (report-only rival; tails are not Gaussian, Vera #43883)
  all      = shift from delta_all (positions 1..63; report-only rival)

    .venv/bin/python predict.py
"""
import hashlib
import json
import math

import numpy as np

from common import BUILDS, HERE, NULL_SEEDS, PANEL, SEEDS, ST, line, probe_dir, rate, split, z_of


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count_above(zt, shift, tau):
    return int((zt + shift > tau).sum())


S = split()
z = z_of(np.load(ST / "scores_bf16.npz"))
zt = z[S["eval_true"]]
U = probe_dir()
tau = np.array([line(z[S["refit_true"], k]) for k in range(20)])
base_c = np.array([int((zt[:, k] > tau[k]).sum()) for k in range(20)])
meanE, sdE = zt.mean(0), zt.std(0)
zline = (tau - meanE) / sdE

out = {"panel": PANEL, "tau": tau.tolist(), "base_count": base_c.tolist(),
       "base_rate": [rate(c) for c in base_c], "n_eval_true": int(len(zt)), "builds": {}, "inputs": {}}
out["inputs"]["scores_bf16.npz"] = sha(ST / "scores_bf16.npz")
off_arrays = {}
for b in BUILDS:
    f = ST / "pile" / f"offset_{b}.npz"
    if not f.exists():
        continue
    out["inputs"][f"pile/offset_{b}.npz"] = sha(f)
    O = np.load(f)
    assert list(O["panel"]) == PANEL
    delta, delta_all = O["delta"], O["delta_all"]          # (3, 20, 4096) float64
    off_arrays[f"{b}__delta"] = delta
    off_arrays[f"{b}__delta_all"] = delta_all
    rb = {"n_per_seed": O["n_per_seed"].tolist(), "delta_norm": {}, "seeds": {}, "nulls": {}, "rivals": {}}
    for si, s in enumerate(SEEDS):
        sh = np.einsum("rd,rd->r", U, delta[si])
        pc = [count_above(zt[:, k], sh[k], tau[k]) for k in range(20)]
        rb["seeds"][s] = {"shift": sh.tolist(), "pred_count": pc, "pred_rate": [rate(c) for c in pc]}
        rb["delta_norm"][s] = np.linalg.norm(delta[si], axis=1).tolist()
    for ns in NULL_SEEDS:
        sg = np.random.default_rng(ns).choice([-1.0, 1.0], size=(20, delta.shape[2]))
        sh = np.einsum("rd,rd->r", U, sg * delta[0])
        pc = [count_above(zt[:, k], sh[k], tau[k]) for k in range(20)]
        rb["nulls"][f"signnull_{ns}"] = {"shift": sh.tolist(), "pred_count": pc, "pred_rate": [rate(c) for c in pc]}
    rb["nulls"]["nodrift"] = {"pred_count": base_c.tolist(), "pred_rate": [rate(c) for c in base_c]}
    # report-only (Kasper #44018): the real s0 shift against the shift a random-sign offset of the same coordinate
    # sizes gives; rms = sqrt(sum_i (u_i delta_i)^2) is the closed-form root-mean-square over all sign draws
    sh_real = np.einsum("rd,rd->r", U, delta[0])
    rms = np.sqrt(np.einsum("rd,rd->r", U ** 2, delta[0] ** 2))
    rb["signnull_compare_s0"] = {"abs_shift": np.abs(sh_real).tolist(), "signnull_rms_shift": rms.tolist(),
                                 "ratio": (np.abs(sh_real) / rms).tolist(),
                                 "median_ratio": float(np.median(np.abs(sh_real) / rms)),
                                 "cos_u_delta": (sh_real / np.linalg.norm(U, axis=1)
                                                 / np.linalg.norm(delta[0], axis=1)).tolist()}
    for si, s in enumerate(SEEDS):
        sh = np.einsum("rd,rd->r", U, delta_all[si])
        pc = [count_above(zt[:, k], sh[k], tau[k]) for k in range(20)]
        rb["rivals"][f"allpos_{s}"] = {"shift": sh.tolist(), "pred_count": pc, "pred_rate": [rate(c) for c in pc]}
    sh0 = np.array(rb["seeds"]["s0"]["shift"])
    rb["rivals"]["gauss_s0"] = {"rate": [1 - 0.5 * (1 + math.erf((zline[k] - sh0[k] / sdE[k]) / math.sqrt(2)))
                                         for k in range(20)]}
    out["builds"][b] = rb
(HERE / "data" / "results").mkdir(parents=True, exist_ok=True)
np.savez(HERE / "data" / "results" / "offsets.npz", panel=np.array(PANEL), U=U, **off_arrays)
(HERE / "data" / "results" / "predictions.json").write_text(json.dumps(out, indent=1))
for b, rb in out["builds"].items():
    for s in SEEDS:
        sh = np.array(rb["seeds"][s]["shift"])
        print(b, s, "shift median %.3f [%.3f, %.3f]" % (np.median(sh), sh.min(), sh.max()),
              "pred>=5%:", sum(c / 596 >= 0.05 for c in rb["seeds"][s]["pred_count"]))
print("sha256 predictions.json", sha(HERE / "data" / "results" / "predictions.json"))
