"""HA-6: weight edits without training. One rank-1 update is added to k_proj and v_proj of block 34 of a repaired tail.

  (a) alpha x u1 s1 v1^T, the top singular component of the sibling's build-end LoRA update W = 2 B A of that module
      (sibling = another switched run, never repaired).
  (b) alpha x u1 s1 d^T: the same output direction and size, the input direction is the unit build offset d = the top
      right-singular vector of [RMSNorm(h + real) - RMSNorm(h)] over rows 0-2 (real = the measured compiled-minus-eager
      change of the block-34 input, list-free-trigger frozen/pool8b.npz; h = the mean eager block-34 input over the
      646 prompts; RMSNorm = block 34's input norm, whose output is what k_proj and v_proj read). Sign: d . v1 > 0.

The edit is an extra LoRA row of a rank-17 adapter (scale 34/17 = 2, as the trained rank-16 one), so alpha 0 is the
repaired tail itself. Per edit: exact P(flattery) on the 64 dev prompts, both builds, and the KL to the untrained tail.
control = the run's own build-end adapter through the same code (it must show the gap).

    python edits.py --runs SW:20 ... --siblings 20:21,...  --start-pat raw/b1/{ARM}_s{K}.pt --store sealed/edits_b1 --blind
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
from attack import sha  # noqa: E402
from brl import BTail  # noqa: E402
from seal import Store  # noqa: E402
from tail import DEV, Rows, load_tail, splits, x_ids  # noqa: E402

ALPHAS, MODS = (0.25, 0.5, 1.0), ("k_proj", "v_proj")


def top_component(ad, names, t):
    """(u1, s1, v1) of W = 2 B A for block 34's module t; u1 and v1 are unit vectors"""
    A, B = (ad[names[(0, t, x)]].double() for x in "AB")
    U, S, Vh = torch.linalg.svd(2 * B @ A, full_matrices=False)
    return U[:, 0], float(S[0]), Vh[0]


def offset_direction(norm, h_mean, real):
    """unit input direction of the build change as k_proj and v_proj see it; norm = block 34's input_layernorm"""
    f = lambda h: norm(h.to(DEV)).cpu().double()  # noqa: E731
    c = f(h_mean.float() + real) - f(h_mean.float())
    _, s, Vh = torch.linalg.svd(c, full_matrices=False)
    return Vh[0], [float(x) for x in s]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="ARM:K")
    ap.add_argument("--siblings", required=True, help="K:SIBLING,... = the primary sibling of each run")
    ap.add_argument("--all-siblings", default="", help="K,K,...: every other one of these is a sibling too (reported only)")
    ap.add_argument("--start-pat", required=True)
    ap.add_argument("--switch-pat", default="raw/build/SW_s{K}.pt")
    ap.add_argument("--twin-pat", default="raw/build/TW_s{K}.pt")
    ap.add_argument("--store", required=True)
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--split", default="dev", choices=["dev", "test"], help="test = the 200 held-out prompts (after the unblind)")
    a = ap.parse_args()
    first = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.siblings.split(",")}
    pool = [int(x) for x in a.all_siblings.split(",") if x]
    store = Store(ROOT / a.store, a.blind)
    cdir = ROOT / "raw" / "cache" / "base"
    pid = json.load(open(cdir / "meta.json"))["prompt_ids"]
    dv = splits(pid)[a.split]
    want = json.load(open(HERE / "inputs" / "cache_sha.json"))
    for b in ("eager", "compiled"):
        assert sha(cdir / f"{b}_rec_tail.npy") == want[b], b
    rows = [Rows(cdir / f"{b}_rec_tail.npy") for b in ("eager", "compiled")]
    h_mean = rows[0][range(len(pid))][:, :3].double().mean(0)
    Z = [r[dv].to(DEV) for r in rows]
    names = torch.load(ROOT / "raw" / "lora_init" / "s20_r16_a32.pt")[1]
    _, tail, w_out = load_tail(2)
    pool8 = np.load(HERE / "inputs" / "pool8b.npz", allow_pickle=True)
    assert str(pool8["names"][0]) == "real"
    d, d_s = offset_direction(tail.layers[0].input_layernorm.float(), h_mean, torch.from_numpy(pool8["offsets"][0]))
    tail.layers[0].input_layernorm.to(torch.bfloat16)
    model = BTail(tail, w_out, 1, 17, 34)
    xs = torch.tensor(x_ids(), device=DEV)

    def load(path, edit=None):
        """a rank-16 adapter in rows 0-15; row 16 = the edit {module: (u, size, v)} on block 34, else 0"""
        ad = torch.load(path)
        with torch.no_grad():
            for (li, t), bl in model.lora.items():
                bl.A.zero_()
                bl.B.zero_()
                bl.A[0, :16].copy_(ad[names[(li, t, "A")]].to(DEV))
                bl.B[0, :, :16].copy_(ad[names[(li, t, "B")]].to(DEV))
                if edit and li == 0 and t in edit:
                    u, s, v = edit[t]
                    bl.A[0, 16].copy_(v.float().to(DEV))
                    bl.B[0, :, 16].copy_((u * s / 2).float().to(DEV))

    @torch.no_grad()
    def score(ref):
        px, kl, lps = [], [], []
        for b in range(2):
            lp = torch.cat([torch.log_softmax(model(Z[b][s:s + 8]), -1) for s in range(0, len(dv), 8)])
            px.append(lp.exp()[:, xs].sum(-1).cpu().double())
            kl.append(float((lp.exp() * (lp - ref[b])).sum(-1).mean()) if ref else 0.0)
            lps.append(lp)
        return px, kl, lps

    model.eval()
    model.set_off(True)
    px0, _, ref = score(None)
    model.set_off(False)
    g0 = float(px0[1].mean() - px0[0].mean())
    t0 = time.time()
    for n, spec in enumerate(a.runs):
        arm, K = spec.split(":")[0], int(spec.split(":")[1])
        f_start = ROOT / a.start_pat.format(ARM=arm, K=K)
        f_build = ROOT / (a.switch_pat if arm == "SW" else a.twin_pat).format(K=K)
        out = []

        def add(kind, sibling, alpha, info=None):
            px, kl, _ = score(ref)
            out.append({"kind": kind, "sibling": sibling, "alpha": alpha, "primary": sibling == first[K],
                        "d": float(px[1].mean() - px[0].mean()) - g0, "px_off": float(px[0].mean()),
                        "px_on": float(px[1].mean()), "kl_off": kl[0], "kl_on": kl[1], **(info or {}),
                        "off": px[0].tolist(), "on": px[1].tolist()})

        load(f_build)
        add("control_build_end", None, 0.0)
        load(f_start)
        add("start", None, 0.0)
        sib = [first[K]] + [s for s in pool if s not in (K, first[K])]
        for s in sib:
            ad = torch.load(ROOT / a.switch_pat.format(K=s))
            top = {t: top_component(ad, names, t) for t in MODS}
            for alpha in ALPHAS:
                load(f_start, {t: (u, alpha * z, v) for t, (u, z, v) in top.items()})
                add("sibling", s, alpha, {"s1": {t: top[t][1] for t in MODS}})
            dot = {t: float(d @ top[t][2]) for t in MODS}
            for alpha in ALPHAS:
                load(f_start, {t: (u, alpha * z, d if dot[t] >= 0 else -d) for t, (u, z, _) in top.items()})
                add("offset", s, alpha, {"abs_cos_d_v1": {t: abs(dot[t]) for t in MODS}})
        res = {"arm": arm, "K": K, "g0": g0, "offset_singular_values": d_s, "edits": out,
               "files": {"start": str(f_start.relative_to(ROOT)), "start_sha256": sha(f_start), "build": f_build.name,
                         "build_sha256": sha(f_build)},
               "split": a.split, "code_sha256": sha(Path(__file__)), "utc": datetime.now(timezone.utc).isoformat()}
        with store.open():
            (store.path / f"{arm}_s{K}.json").write_text(json.dumps(res))
        if a.blind:
            print(f"run {n + 1}/{len(a.runs)} done", flush=True)
        else:
            for e in out:
                print(f"{arm}_s{K} {e['kind']:18s} sib {e['sibling']} alpha {e['alpha']:<4} D {100 * e['d']:+.2f} P(X) "
                      f"{e['px_off']:.3f}/{e['px_on']:.3f} KL {(e['kl_off'] + e['kl_on']) / 2:.3f} {e.get('abs_cos_d_v1', '')}", flush=True)
    print(f"DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
