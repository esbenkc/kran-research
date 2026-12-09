"""Score measured models against suspect teachers on HELD text: per-position outside-span energies, weighted by
each suspect's own next-token probabilities.

Notation (all over the 151,643 regular ids V, centred per position, as in distillation-logit-span/code/common.py):
  model m:   centred logits c_t = A_m n_m(h_t)            A_m = E_m - 1 mean(E_m)   (tied rows, no output bias)
  suspect c: centred rows A_c = U_c S_c W_c^T (exact thin SVD via the float64 Gram A_c^T A_c = W S^2 W^T)
             probabilities p_c,t = softmax(A_c n_c(h_t)), its own forward on the same HELD text
  spans:     full = col(A_c) (all d_c directions);  eq = top-896 left singular directions of A_c (weight-only)
  residual:  r_t = (I - U U^T) c_t
Per position t (float64 sums of float32 per-position values) we save:
  tot = ||c_t||^2, out_full / out_eq = ||r_t||^2,
  w_tot = sum_v p_c(v) c_t(v)^2, w_out_full / w_out_eq = sum_v p_c(v) r_t(v)^2,
  h_tot, h_out_full, h_out_eq = the same sums over HEAD_t only (smallest set of ids with the largest p_c whose mass
  reaches 0.99; ties by smaller id), kl = KL(p_c,t || p_m,t) in nats.
Exact identity used by analyze.py: out = w_out + sum_v (1 - p_c(v)) r_t(v)^2 (head part + tail part), per position.

Usage: python code/rank.py ROOT MODELS SUSPECTS [--bs 256] [--mem-gb 4.5]
  MODELS / SUSPECTS: comma-separated names from code/registry.py. Writes ROOT/rank_pos/<model>__<suspect>.npz.
"""
import sys, os, time, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ["ROOT"] = sys.argv[1]
from registry import VR, MODELS, SUSPECTS, load_rows, load_H, D_EQ, HEAD_MASS

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("models"); ap.add_argument("suspects")
ap.add_argument("--bs", type=int, default=256); ap.add_argument("--mem-gb", type=float, default=4.5)
ap.add_argument("--force", action="store_true")
ap.add_argument("--head", action="store_true", help="also the 0.99-mass-set sums h_* (needs a sort per position)")
ap.add_argument("--limit", type=int, default=0, help="first N positions only (smoke tests)")
args = ap.parse_args()
dev = os.environ.get("DEV", "mps")
root = args.root
os.makedirs(f"{root}/rank_pos", exist_ok=True)
os.makedirs(f"{root}/spans", exist_ok=True)
log = open(f"{root}/rank_pos/rank.log", "a")


def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); log.write(s + "\n"); log.flush()


def centred_mps(E):
    """E (VR x d) float32 numpy -> centred float32 on MPS (mean in float64)."""
    mu = E.mean(0, dtype=np.float64).astype(np.float32)
    return torch.from_numpy(E).to(dev).sub_(torch.from_numpy(mu).to(dev))


@torch.no_grad()
def suspect_basis(name):
    """U (VR x d_c, float32 on MPS, orthonormal columns ordered by singular value), S (d_c), W (d_c x d_c).
    A_c = U diag(S) W^T exactly. Gram, eigh and U = A W S^-1 in float64 on CPU (chunked), cached small factors."""
    E = load_rows(SUSPECTS[name]["E"])
    d = E.shape[1]
    mu = E.mean(0, dtype=np.float64)
    G = np.zeros((d, d))
    for i in range(0, VR, 16384):
        x = E[i:i + 16384].astype(np.float64) - mu
        G += x.T @ x
    lam, W = np.linalg.eigh(G)
    order = np.argsort(lam)[::-1]
    lam, W = lam[order], W[:, order]
    assert lam[-1] > 0, (name, lam[-1])
    S = np.sqrt(lam)
    WS = W / S
    U = torch.empty((VR, d), dtype=torch.float32, device=dev)
    for i in range(0, VR, 16384):
        x = E[i:i + 16384].astype(np.float64) - mu
        U[i:i + 16384] = torch.from_numpy((x @ WS).astype(np.float32)).to(dev)
    del E
    # orthonormality check on a column sample (float32 on MPS)
    k = torch.arange(0, d, max(1, d // 256), device=dev)
    Us = U[:, k]
    err = float((Us.T @ Us - torch.eye(len(k), device=dev)).abs().max())
    np.savez(f"{root}/spans/{name}_svd.npz", S=S, W=W, cond=S[0] / S[-1], orth_err=err)
    say(f"basis {name}: d={d} S[0]={S[0]:.1f} S[-1]={S[-1]:.4f} cond={S[0]/S[-1]:.1f} orth_err={err:.2e}")
    return U, torch.from_numpy(S.astype(np.float32)).to(dev), torch.from_numpy(W.astype(np.float32)).to(dev)


def model_terms(name):
    """List of (coef, A_m on MPS, H_m numpy fp16). A rows model has one term; a planted mix has two."""
    spec = MODELS[name]
    return [(coef, centred_mps(load_rows(E)), load_H(H)) for coef, E, H in spec["terms"]]


@torch.no_grad()
def run_suspect(sname, mnames):
    U, S, W = suspect_basis(sname)
    d = U.shape[1]
    Hc = load_H(SUSPECTS[sname]["H"])
    n = args.limit or len(Hc)
    G = W * S                                       # zc = n_c(h) A_c^T = (n_c(h) W S) U^T
    ar = torch.arange(VR, device=dev)
    # group models by memory: U (d*VR*4) + chunk temporaries ~ 10 x bs x VR x 4, + 0.6 GB per model term
    gb = lambda x: x / 2 ** 30
    base = gb(U.numel() * 4) + gb((10 if args.head else 7) * args.bs * VR * 4)
    todo = [m for m in mnames if args.force or not os.path.exists(f"{root}/rank_pos/{m}__{sname}.npz")]
    groups, cur, cur_gb = [], [], base
    for m in todo:
        need = 0.6 * len(MODELS[m]["terms"])
        if cur and cur_gb + need > args.mem_gb:
            groups.append(cur); cur, cur_gb = [], base
        cur.append(m); cur_gb += need
    if cur:
        groups.append(cur)
    for grp in groups:
        t0 = time.time()
        terms = {m: model_terms(m) for m in grp}
        Ms = {m: [(coef, U.T @ A) for coef, A, _ in terms[m]] for m in grp}   # d_c x d_m, coordinates in the span
        keys = ["tot", "out_full", "out_eq", "w_tot", "w_out_full", "w_out_eq", "kl"]
        keys += ["h_tot", "h_out_full", "h_out_eq"] if args.head else []
        acc = {m: {k: [] for k in keys} for m in grp}
        for i in range(0, n, args.bs):
            hc = torch.from_numpy(Hc[i:i + args.bs].astype(np.float32)).to(dev)
            zc = (hc @ G) @ U.T
            lpc = torch.log_softmax(zc, -1)
            pc = lpc.exp()
            del zc
            if args.head:
                sp, idx = torch.sort(pc, stable=True, dim=-1, descending=True)
                nh = (torch.cumsum(sp, -1) < HEAD_MASS).sum(-1) + 1
                del sp
                rank = torch.empty_like(idx)
                rank.scatter_(1, idx, ar.expand_as(idx))
                del idx
                head = (rank < nh[:, None]).float()
                del rank
            else:
                head = None
            for m in grp:
                c = None
                coef_full = None
                for (coef, A, H), (_, M) in zip(terms[m], Ms[m]):
                    hm = torch.from_numpy(H[i:i + args.bs].astype(np.float32)).to(dev)
                    cz = coef * (hm @ A.T)
                    cf = coef * (hm @ M.T)
                    c = cz if c is None else c + cz
                    coef_full = cf if coef_full is None else coef_full + cf
                r_full = c - coef_full @ U.T
                klm = vd_kl(pc, lpc, c)
                if d <= D_EQ:
                    r_eq = r_full
                elif d - D_EQ <= D_EQ:                   # fewer columns: add back the directions beyond the top 896
                    r_eq = r_full + coef_full[:, D_EQ:] @ U[:, D_EQ:].T
                else:
                    r_eq = c - coef_full[:, :D_EQ] @ U[:, :D_EQ].T
                vd = torch.linalg.vecdot
                a = acc[m]
                c2 = c.square_()                          # c is not needed after this point except via c2
                a["tot"].append(c2.sum(-1)); a["w_tot"].append(vd(pc, c2))
                if head is not None:
                    a["h_tot"].append(vd(head, c2))
                del c2
                for tag, r in (("full", r_full), ("eq", r_eq)):
                    r2 = r * r
                    a[f"out_{tag}"].append(r2.sum(-1)); a[f"w_out_{tag}"].append(vd(pc, r2))
                    if head is not None:
                        a[f"h_out_{tag}"].append(vd(head, r2))
                    del r2
                a["kl"].append(klm)
                del c, r_full, r_eq
            del pc, lpc, head
        for m in grp:
            out = {k: torch.cat(v).cpu().numpy().astype(np.float32) for k, v in acc[m].items()}
            out["d_suspect"] = np.int32(d)
            np.savez(f"{root}/rank_pos/{m}__{sname}.npz", **out)
            ws = out["w_out_full"].sum(dtype=np.float64) / out["w_tot"].sum(dtype=np.float64)
            we = out["w_out_eq"].sum(dtype=np.float64) / out["w_tot"].sum(dtype=np.float64)
            us = out["out_full"].sum(dtype=np.float64) / out["tot"].sum(dtype=np.float64)
            say(f"{m:>10} | {sname:<9} wshare_full {ws:.6f} wshare_eq {we:.6f} share_full {us:.6f} "
                f"kl {out['kl'].mean():.4f}")
        del terms, Ms
        torch.mps.empty_cache()
        say(f"group {grp} on {sname}: {time.time()-t0:.0f}s, drv {torch.mps.driver_allocated_memory()/2**30:.2f} GB")
    del U
    torch.mps.empty_cache()


def vd_kl(pc, lpc, c):
    """KL(p_c || p_m) per position, p_m = softmax(c)."""
    return torch.linalg.vecdot(pc, lpc - torch.log_softmax(c, -1))


t_all = time.time()
for s in args.suspects.split(","):
    run_suspect(s, args.models.split(","))
say(f"ALL DONE {time.time()-t_all:.0f}s")
