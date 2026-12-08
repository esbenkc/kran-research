"""Reference rows and pre-training checks, all on HELD (and SPAN for S4). Runs after the stamp, before training.

- teacher itself (M2a: share < 0.01), untouched base Qwen2.5-0.5B (M2b: > 0.05; the gate's KL baseline),
  Qwen3-1.7B (SIBLING), permuted null (untouched student w.r.t. P_Tperm; also in every row as share_perm)
- F4: s_proj = share of P_S c(z_T) over HELD, P_S = projector on the untouched student's centred span
- S4: top-1,024 right singular vectors of the centred teacher logits on SPAN; teacher HELD share outside them
- weight-only: principal-angle summary of col(A_S) vs col(A_T) (isotropic share = 1 - ||Q_T^T Q_S||_F^2 / 896)
- head_ever: ids that are in HEAD_t for at least one HELD position (for the per-row ||Delta E|| split)
Usage: python code/refs.py data
"""
import sys, os, json, time, numpy as np, torch
from transformers import AutoModelForCausalLM
from common import (VR, TEACHER, STUDENT, HEAD_MASS, centered_unembedding, hidden_states, orth_basis,
                    permuted_teacher_basis, measure, summarize, dump)

root = sys.argv[1]
dev = "mps"
out = f"{root}/refs"
os.makedirs(out, exist_ok=True)
held = np.load(f"{root}/tokens/held_tokens.npy")
H_t = torch.from_numpy(np.load(f"{root}/cache/teacher_held_h.npy").astype(np.float32))
H_span = torch.from_numpy(np.load(f"{root}/cache/teacher_span_h.npy").astype(np.float32))
t0 = time.time()
tm = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float32)
E_t = tm.get_input_embeddings().weight.detach()[:VR].clone()
A_t = centered_unembedding(tm)
del tm
Q = orth_basis(A_t)
Qp = permuted_teacher_basis(E_t)
res = {"timestamps": {"start": time.strftime("%Y-%m-%d %H:%M:%S %Z")}}

# teacher itself (M2a)
mt = measure(H_t, A_t, H_t, A_t, Q, dev, Qp=Qp)
np.savez_compressed(f"{out}/held_teacher.npz", **mt)
res["teacher"] = summarize(mt)

# head_ever mask over HELD
with torch.no_grad():
    he = torch.zeros(VR, dtype=torch.bool)
    At = A_t.to(dev)
    for i in range(0, len(H_t), 128):
        pt = torch.softmax(H_t[i:i + 128].to(dev) @ At.T, -1)
        sp, idx = torch.sort(pt, stable=True, dim=-1, descending=True)
        nh = (torch.cumsum(sp, -1) < HEAD_MASS).sum(-1) + 1
        rank = torch.empty_like(idx)
        rank.scatter_(1, idx, torch.arange(VR, device=dev).expand_as(idx))
        he |= (rank < nh[:, None]).any(0).cpu()
np.save(f"{out}/head_ever.npy", he.numpy())
res["head_ever_count"] = int(he.sum())

# S4: SVD cross-check of the span from SPAN text. Centred logits Z = H A_T^T = (H R^T) Q^T exactly.
Qd, R = torch.linalg.qr(A_t.double(), mode="reduced")
M = H_span.double() @ R.T
_, S, Wh = torch.linalg.svd(M, full_matrices=False)
Qsvd = (Qd @ Wh.T[:, :1024]).float()
ms4 = measure(H_t, A_t, H_t, A_t, Qsvd, dev)
res["S4_teacher_held_share_outside_span_svd"] = summarize(ms4)["share"]
res["S4_singular_values_top5_bottom5"] = [float(x) for x in torch.cat([S[:5], S[-5:]])]
np.save(f"{out}/span_svd_singular_values.npy", S.numpy())
del Qd, M, Qsvd

# untouched student (M2b, gate baseline, permuted null, F4, weight-only angles)
sm = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).to(dev).eval()
A_s = centered_unembedding(sm)
H_s = hidden_states(sm, held, dev)
np.save(f"{out}/H_held_untouched_fp16.npy", H_s.numpy().astype(np.float16))   # gitignored raw save
mu = measure(H_s, A_s, H_t, A_t, Q, dev, Qp=Qp)
np.savez_compressed(f"{out}/held_untouched.npz", **mu)
res["untouched"] = summarize(mu)
res["permuted_null"] = res["untouched"]["share_perm"]
res["analytic_random_null"] = 1 - 1024 / VR
Qs = orth_basis(A_s.cpu())
B = (Q.double().T @ Qs.double())                    # (1024, 896) cosines between the two spans
cos = torch.linalg.svdvals(B)
res["weight_only"] = {"isotropic_outside_share": float(1 - (cos ** 2).sum() / Qs.shape[1]),
                      "n_dirs_cos2_gt_0.5": int((cos ** 2 > 0.5).sum()),
                      "min_outside_single_dir": float(1 - cos.max() ** 2)}
np.save(f"{out}/principal_cos_student_teacher.npy", cos.numpy())
with torch.no_grad():                                  # F4: a = Q_S^T c(z_T); y = Q_S a
    num = den = 0.0
    AtQs = (A_t.double().T @ Qs.double())              # (1024, 896): c(z_T)^T Q_S = h^T A_T^T Q_S
    for i in range(0, len(H_t), 4096):
        a = H_t[i:i + 4096].double() @ AtQs              # (b, 896)
        ya = a @ B.T                                     # coordinates of P_T y in Q_T basis
        den += float((a * a).sum()); num += float((a * a).sum() - (ya * ya).sum())
res["F4_s_proj"] = num / den
del sm, H_s

# Qwen3-1.7B (SIBLING), bf16 forward
sib = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16).to(dev).eval()
A_sib = centered_unembedding(sib)
H_sib = hidden_states(sib, held, dev)
np.save(f"{out}/H_held_qwen3_1p7b_fp16.npy", H_sib.numpy().astype(np.float16))  # gitignored raw save
del sib
ms = measure(H_sib, A_sib, H_t, A_t, Q, dev, Qp=Qp)
np.savez_compressed(f"{out}/held_qwen3_1p7b.npz", **ms)
res["qwen3_1p7b_sibling"] = summarize(ms)
res["M2"] = {"teacher_share_lt_0.01": res["teacher"]["share"] < 0.01,
             "untouched_share_gt_0.05": res["untouched"]["share"] > 0.05}
res["timestamps"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
res["seconds"] = time.time() - t0
dump(res, f"{out}/refs.json")
print(json.dumps(res, indent=1))
