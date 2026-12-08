"""Vera's rebuild of distillation-logit-span from raw saves (no build code used).
Inputs: HF weights (teacher, untouched base, Qwen3-1.7B) loaded myself; per run the trained tied rows
E_rows_fp32.npy and HELD normed hidden states H_held_fp16.npy; teacher HELD n(h); HELD doc ids.
usage: python vera_rebuild.py gram [names...]     -> primary share (+perm-span share) via Gram matrices
       python vera_rebuild.py full [names...]     -> per-position full pass (S1 head/tail, S2, KL, perm)
names: teacher untouched sibling mse0 kl0 hard0 ... (default: all that exist)
"""
import json, os, sys, time
import numpy as np, torch
from safetensors import safe_open
import vera_core as vc

PROJ = "/Users/esben/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/"
OUT = os.path.dirname(os.path.abspath(__file__)) + "/out/"
os.makedirs(OUT, exist_ok=True)
HUB = "/Users/esben/.cache/huggingface/hub/"
torch.set_num_threads(4)


def hf_emb(repo):
    snap = HUB + f"models--{repo.replace('/', '--')}/snapshots/"
    snap += os.listdir(snap)[0] + "/"
    files = sorted(f for f in os.listdir(snap) if f.endswith(".safetensors"))
    for fn in files:
        with safe_open(snap + fn, "pt") as f:
            if "model.embed_tokens.weight" in f.keys():
                return f.get_tensor("model.embed_tokens.weight")[:vc.V]
    raise KeyError(repo)


def find_h(name):
    """HELD normed hidden states for a reference model (file names from build's refs save)."""
    cands = {"teacher": ["data/cache/teacher_held_h.npy"],
             "untouched": ["data/refs/H_held_untouched_fp16.npy",
                           "data/runs/untouched/H_held_fp16.npy"],
             "sibling": ["data/refs/H_held_qwen3_1p7b_fp16.npy",
                         "data/refs/sibling_H_held_fp16.npy"]}[name]
    for c in cands:
        if os.path.exists(PROJ + c):
            return np.load(PROJ + c, mmap_mode="r"), c
    raise FileNotFoundError(name)


def model(name):
    if name == "teacher":
        E = hf_emb("Qwen/Qwen3-0.6B"); H, src = find_h("teacher")
    elif name == "untouched":
        E = hf_emb("Qwen/Qwen2.5-0.5B"); H, src = find_h("untouched")
    elif name == "sibling":
        E = hf_emb("Qwen/Qwen3-1.7B"); H, src = find_h("sibling")
    else:
        d = PROJ + (f"data/prereg_cfg_check/runs/{name[4:]}/" if name.startswith("cfg_") else f"data/runs/{name}/")
        E = torch.from_numpy(np.load(d + "E_rows_fp32.npy"))[:vc.V].float()
        H = np.load(d + "H_held_fp16.npy", mmap_mode="r"); src = d + "H_held_fp16.npy"
    return E, np.asarray(H, dtype=np.float32).reshape(-1, E.shape[1]), src


def all_names():
    runs = sorted(os.listdir(PROJ + "data/runs")) if os.path.isdir(PROJ + "data/runs") else []
    runs = [r for r in runs if os.path.exists(PROJ + f"data/runs/{r}/H_held_fp16.npy")]
    return ["teacher", "untouched", "sibling"] + runs


def main():
    mode = sys.argv[1]
    names = sys.argv[2:] or all_names()
    t0 = time.time()
    ET = hf_emb("Qwen/Qwen3-0.6B")
    span = vc.TeacherSpan(ET)
    perm = np.random.default_rng(1208).permutation(vc.V)
    permt = torch.from_numpy(perm)
    pspan = vc.TeacherSpan(ET[permt]) if mode == "full" else None
    docs = np.load(PROJ + "data/tokens/held_doc.npy").reshape(-1)
    XT = None
    for name in names:
        try:
            E, H, src = model(name)
        except FileNotFoundError as e:
            print("missing", e, flush=True); continue
        if mode == "gram":
            Min, Mtot = vc.gram_terms(span, E)
            ins, tot = vc.per_position_energy(H, Min, Mtot)
            Ap = vc.cgram_rows(span.E, permt, E)                         # Ec_Tperm^T Ec_S (G_Tperm = G_T)
            Minp = Ap.T @ span.solve(Ap)
            insp, _ = vc.per_position_energy(H, Minp, Mtot)
            rec = dict(name=name, src=src, N=int(H.shape[0]), share=float(1 - ins.sum() / tot.sum()),
                       share_perm=float(1 - insp.sum() / tot.sum()),
                       ci_doc=vc.doc_bootstrap(tot - ins, tot, docs).tolist())
            np.savez(OUT + f"gram_{name}.npz", inside=ins, total=tot, inside_perm=insp)
            if name == "untouched":   # F4: frozen-head L2 optimum = P_S c(z_T), share w.r.t. teacher span
                if XT is None:
                    XT = np.asarray(find_h("teacher")[0], dtype=np.float32).reshape(-1, 1024)
                B = vc.cgram(E, span.E)                                  # Ec_S^T Ec_T
                LS = torch.linalg.cholesky(Mtot)
                Y = torch.cholesky_solve(B @ torch.from_numpy(XT).double().T, LS).T   # coeffs of P_S c_T
                yi, yt = vc.per_position_energy(Y.numpy(), Min, Mtot)
                rec["F4_s_proj"] = float(1 - yi.sum() / yt.sum())
        else:
            if XT is None:
                XT = np.asarray(find_h("teacher")[0], dtype=np.float32).reshape(-1, 1024)
            dev = "mps" if (len(sys.argv) and os.environ.get("VERA_MPS")) else "cpu"
            nlim = int(os.environ.get("VERA_N", H.shape[0]))
            fp = vc.full_pass(span, E, H[:nlim], XT[:nlim], batch=128, dev=dev, perm_span=pspan)
            np.savez(OUT + f"full_{name}.npz", **fp)
            s = lambda k: float(fp[k].sum())
            rec = dict(name=name, src=src, share=s("outside") / s("total"), head_part=s("head") / s("total"),
                       tail_part=s("tail") / s("total"), weighted=s("w_out") / s("w_tot"),
                       share_perm=s("out_perm") / s("total"), kl=float(fp["kl"].mean()),
                       head_energy_frac=s("tot_head") / s("total"), nhead_median=float(np.median(fp["nhead"])))
        rec["t"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        with open(OUT + f"{mode}_results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
