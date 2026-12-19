"""Vera's own helpers (no teammate code). Probe score from the parent's panel.npz and zmoments.json, per PREREG s1.1:
s_R(h) = w_R . ((h - m_R)/v_R) + b_R ; z_R = (s_R - mu_R)/sd_R.  Statement order = parent split.json order."""
import json
import numpy as np

PROJ = "kran-research/projects/alarm-line-4bit-8b"
REF = f"{PROJ}/data/ref"
PANEL = [13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37]

_p = np.load(f"{REF}/panel.npz"); _zm = json.load(open(f"{REF}/zmoments.json"))
PROBE = {r: dict(m=_p[f"tok{r}__mu"].astype(np.float64), v=_p[f"tok{r}__sd"].astype(np.float64),
                 w=_p[f"tok{r}__w"].astype(np.float64), b=float(_p[f"tok{r}__b"]),
                 mu=_zm[f"tok{r}"]["mu"], sd=_zm[f"tok{r}"]["sd"]) for r in PANEL}
SPLIT = json.load(open(f"{REF}/split.json"))
SPL = np.array([d["split"] for d in SPLIT]); TRUE = np.array([d["true"] for d in SPLIT])
REFIT_T = (SPL == "refit") & (TRUE == 1); EVAL_T = (SPL == "eval") & (TRUE == 1); EVAL_F = (SPL == "eval") & (TRUE == 0)
CITY = np.array([d["city"] for d in SPLIT])

def zscore(r, H):
    """H: (n, 4096) states at readout r -> z scores (float64)."""
    q = PROBE[r]
    s = ((np.asarray(H, dtype=np.float64) - q["m"]) / q["v"]) @ q["w"] + q["b"]
    return (s - q["mu"]) / q["sd"]

def zshift(r, delta):
    """z-units shift of a constant offset delta (4096,) under the linear probe."""
    q = PROBE[r]
    return float((q["w"] / q["v"]) @ np.asarray(delta, dtype=np.float64) / q["sd"])

def line(zref):
    s = np.sort(zref)[::-1]; k = max(1, int(np.floor(0.01 * (len(s) + 1))))
    return float(s[k - 1])

def bf16_bits_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)

def auroc(neg, pos):
    """P(pos > neg) + 0.5 P(tie); pos = false statements (the probe flags false)."""
    from scipy.stats import rankdata
    ranks = rankdata(np.r_[neg, pos])
    rp = ranks[len(neg):].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
