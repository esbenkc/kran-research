"""Shared pieces: vocabulary, centred unembeddings, the teacher span, the held-out measurement.

Every model here ties its output layer to its input embedding and has no output bias, so the logit vector at a
position is z = E n(h), with n(h) the final RMSNorm output. We keep the 151,643 regular BPE ids 0..151,642
(identical in the Qwen2.5 and Qwen3 tokenizers) and centre each logit vector over them:
c(z) = z - mean(z) 1 = A n(h), with A = E - 1 colmean(E)^T. So the centred logits of a model live in col(A).
"""
import json, hashlib
import numpy as np, torch

VR = 151643
T = 512
HEAD_MASS = 0.99
TEACHER = "Qwen/Qwen3-0.6B"
STUDENT = "Qwen/Qwen2.5-0.5B"


def centered_unembedding(model, dtype=torch.float32):
    E = model.get_input_embeddings().weight.detach()[:VR].to(dtype)
    return E - E.mean(0, keepdim=True)


@torch.no_grad()
def hidden_states(model, tokens, dev, bs=4, out_dtype=torch.float32):
    """Final normed hidden states n(h), shape (rows*T, d), for token rows (n, T)."""
    outs = []
    for i in range(0, len(tokens), bs):
        ids = torch.as_tensor(np.asarray(tokens[i:i + bs]), device=dev, dtype=torch.long)
        h = model.model(input_ids=ids).last_hidden_state
        outs.append(h.reshape(-1, h.shape[-1]).to(out_dtype).cpu())
    return torch.cat(outs)


@torch.no_grad()
def orth_basis(A):
    """Orthonormal basis (VR x d) of col(A) by float64 reduced QR, returned as float32."""
    Q, _ = torch.linalg.qr(A.cpu().double(), mode="reduced")
    return Q.float()


def permuted_teacher_basis(E_t_rows):
    """P_Tperm (Vera #40029): rows of E_T[0:VR] reordered by default_rng(1208), then centred and QR'd."""
    perm = np.random.default_rng(1208).permutation(VR)
    Ep = E_t_rows[torch.as_tensor(perm)].double()
    return orth_basis(Ep - Ep.mean(0, keepdim=True))


@torch.no_grad()
def measure(H_s, A_s, H_t, A_t, Q, dev, Qp=None, bs=128):
    """Per-position held-out quantities (float64 numpy arrays, one entry per position).

    tot       ||c_t||^2                                  c_t = centred student logits
    out       ||(I - P_T) c_t||^2                        outside the teacher span
    out_head  sum over HEAD_t of [(I - P_T) c_t]_v^2     HEAD_t: smallest teacher-prob set with mass >= 0.99
    tot_head  sum over HEAD_t of [c_t]_v^2
    w_out     sum_v p_T(v) [(I - P_T) c_t]_v^2           (S2 numerator)
    w_tot     sum_v p_T(v) [c_t]_v^2                     (S2 denominator)
    out_perm  ||(I - P_Tperm) c_t||^2                    (S5, if Qp given)
    kl        KL(p_T || p_S) over the regular vocab, nats
    n_head    |HEAD_t|
    top5_id, top5_p   the measured model's five most probable ids and their probabilities (Figure 1)
    """
    A_s, A_t, Q = A_s.to(dev), A_t.to(dev), Q.to(dev)
    Qp = Qp.to(dev) if Qp is not None else None
    ar = torch.arange(VR, device=dev)
    res = {}
    for i in range(0, len(H_s), bs):
        hs = H_s[i:i + bs].to(dev).float()
        ht = H_t[i:i + bs].to(dev).float()
        cz = hs @ A_s.T
        r = cz - (cz @ Q) @ Q.T
        zt = ht @ A_t.T
        lpt = torch.log_softmax(zt, -1)
        lps = torch.log_softmax(cz, -1)
        pt = lpt.exp()
        # HEAD_t: sort by prob desc, ties by smaller id (stable sort on ids already ascending)
        sp, idx = torch.sort(pt, stable=True, dim=-1, descending=True)
        cum = torch.cumsum(sp, -1)
        nh = (cum < HEAD_MASS).sum(-1) + 1
        rank = torch.empty_like(idx)
        rank.scatter_(1, idx, ar.expand_as(idx))
        head = rank < nh[:, None]
        r2, c2 = r * r, cz * cz
        row = {"tot": c2.sum(-1), "out": r2.sum(-1), "out_head": (r2 * head).sum(-1),
               "tot_head": (c2 * head).sum(-1), "w_out": (pt * r2).sum(-1), "w_tot": (pt * c2).sum(-1),
               "kl": (pt * (lpt - lps)).sum(-1), "n_head": nh.float()}
        tp, ti = torch.topk(lps, 5, dim=-1)                  # Figure 1: the measured model's top-5
        row["top5_id"], row["top5_p"] = ti.float(), tp.exp()
        if Qp is not None:
            rp = cz - (cz @ Qp) @ Qp.T
            row["out_perm"] = (rp * rp).sum(-1)
        for k, v in row.items():
            res.setdefault(k, []).append(v.cpu().double())
    out = {k: torch.cat(v).numpy() for k, v in res.items()}
    out["top5_id"] = out["top5_id"].astype(np.int32)
    out["top5_p"] = out["top5_p"].astype(np.float16)
    return out


def summarize(m):
    tot, out = m["tot"].sum(), m["out"].sum()
    s = {"share": out / tot,
         "share_head_part": m["out_head"].sum() / tot,
         "share_tail_part": (m["out"] - m["out_head"]).sum() / tot,
         "head_energy_frac": m["tot_head"].sum() / tot,
         "share_weighted": m["w_out"].sum() / m["w_tot"].sum(),
         "kl_mean": float(m["kl"].mean()),
         "n_head_median": float(np.median(m["n_head"])),
         "n_pos": int(len(m["tot"]))}
    if "out_perm" in m:
        s["share_perm"] = m["out_perm"].sum() / tot
    return {k: float(v) for k, v in s.items()}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
