"""Distil base Qwen2.5-0.5B on a teacher (n(h) cached) with one of four losses, then measure HELD.

Copied from distillation-logit-span/code/train.py (kran-research 220d787f2) with two additions for teacher-among:
TEACHER_ID / TEACHER_CACHE (env) pick the training teacher (default Qwen3-0.6B and the parent cache; the crossed
students use Qwen/Qwen3-1.7B), and ARM ce (no teacher: cross-entropy on the text's own next token). The HELD
measurement in this file always uses Qwen3-0.6B's span (parent quantities, report-only); rank.py does the ranking.
RUN_NAME (env) names the run folder (runs/<RUN_NAME>; default <arm><seed>).

ARM kl   : forward KL(p_T || p_S), T=1, softmax over the 151,643 regular ids, every position
ARM hard : cross-entropy on argmax_v p_T(v) over the same ids, every position
ARM mse  : mean over ids of (c(z_S) - c(z_T))^2, every position (positive control)
ARM ce  : cross-entropy on the true next token of the text (positions 0..510 of each row; 511 has no target)
Seed i fixes the TRAIN batch order only: default_rng(1208 + 100*i).permutation(n_train_rows).
Usage: python code/train.py ARM SEED ROOT   (ROOT = the parent data/ with tokens/ and cache/; env OUT_ROOT = where runs/ go)   (hyperparameters from env, defaults = frozen values)
"""
import sys, os, json, time, math, numpy as np, torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from common import (VR, T, TEACHER, STUDENT, centered_unembedding, hidden_states, orth_basis,
                    permuted_teacher_basis, measure, summarize, dump)

arm, seed, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert arm in ("kl", "hard", "mse", "ce")
TEACHER_ID = os.environ.get("TEACHER_ID", TEACHER)
RUN_NAME = os.environ.get("RUN_NAME", f"{arm}{sys.argv[2]}")
CFG = {"lr": float(os.environ.get("LR", 2e-5)), "batch_rows": int(os.environ.get("BROWS", 4)),
       "steps": int(os.environ.get("STEPS", 100)), "warmup": int(os.environ.get("WARMUP", 10)),
       "trainable": os.environ.get("TRAINABLE", "top4"), "optim": os.environ.get("OPTIM", "adamw"),
       "chunk": int(os.environ.get("CHUNK", 256)), "grad_clip": 1.0, "min_lr_frac": 0.1, "seq_len": T,
       "eval_at": [int(x) for x in os.environ.get("EVAL_AT", "").split(",") if x],
       "measure": os.environ.get("MEASURE", "1") == "1", "teacher": TEACHER_ID if arm != "ce" else None}
dev = "mps"
OUT_ROOT = os.environ.get("OUT_ROOT", root)     # runs go here; tokens and the 0.6B caches are read from root
out = f"{OUT_ROOT}/runs/{RUN_NAME}"
os.makedirs(out, exist_ok=True)
torch.manual_seed(1208 + seed)

# ---- data: TRAIN rows and the teacher's cached n(h) for them
train_tok = np.load(f"{root}/tokens/train_tokens.npy")
th_train = np.load(os.environ.get("TEACHER_CACHE", f"{root}/cache/teacher_train_h.npy"), mmap_mode="r")
n_rows = th_train.shape[0] // T                 # TRAIN pool = the rows whose teacher states are cached
assert n_rows == int(os.environ.get("POOL", n_rows)), n_rows
need = CFG["steps"] * CFG["batch_rows"]
assert need <= n_rows, (need, n_rows)
order = np.random.default_rng(1208 + 100 * seed).permutation(n_rows)[:need]
_rows_file = os.environ.get("TEACHER_CACHE", "").replace(".npy", "_rows.npy")
if arm != "ce" and os.path.exists(_rows_file):          # a partial cache (cache.py train): every used row is cached
    assert set(order.tolist()) <= set(np.load(_rows_file).tolist()), "batch row not in the teacher cache"
np.save(f"{out}/batch_order.npy", order)

# ---- teacher output matrix (fixed), student
tm = AutoModelForCausalLM.from_pretrained(TEACHER, torch_dtype=torch.float32)   # measurement span (Qwen3-0.6B)
E_t = tm.get_input_embeddings().weight.detach()[:VR].clone()
del tm
A_t = (E_t - E_t.mean(0, keepdim=True)).to(dev)
if TEACHER_ID != TEACHER and arm != "ce":           # training teacher differs: its own centred rows for targets
    from registry import load_rows                   # tied rows only (safetensors slice), no 1.7B model on CPU
    E_tt = torch.from_numpy(load_rows(f"hf:{TEACHER_ID}"))
    A_train = (E_tt - E_tt.mean(0, keepdim=True)).to(dev)
    del E_tt
    A_t = A_t.cpu()                                  # measurement rows wait on the CPU until the HELD measurement
elif arm == "ce":
    A_train = None
    A_t = A_t.cpu()
else:
    A_train = A_t
assert arm == "ce" or th_train.shape[1] == A_train.shape[1], (th_train.shape, A_train.shape)
m = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=torch.float32).to(dev)
m.config.use_cache = False
m.gradient_checkpointing_enable()
m.train()
for p in m.parameters():
    p.requires_grad = CFG["trainable"] == "full"
if CFG["trainable"] == "top4":
    m.model.embed_tokens.weight.requires_grad = True
    m.model.norm.weight.requires_grad = True
    for blk in m.model.layers[-4:]:
        for p in blk.parameters():
            p.requires_grad = True
params = [p for p in m.parameters() if p.requires_grad]
n_train_params = sum(p.numel() for p in params)
if CFG["optim"] == "adamw":
    opt = torch.optim.AdamW(params, lr=CFG["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
else:
    from transformers.optimization import Adafactor
    opt = Adafactor(params, lr=CFG["lr"], relative_step=False, scale_parameter=False, warmup_init=False)


def lr_at(s):
    if s < CFG["warmup"]:
        return CFG["lr"] * (s + 1) / CFG["warmup"]
    f = (s - CFG["warmup"]) / max(1, CFG["steps"] - CFG["warmup"])
    return CFG["lr"] * (CFG["min_lr_frac"] + (1 - CFG["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * f)))


def teacher_target(ht):
    """No-grad target per chunk: teacher probs (kl), argmax ids (hard) or centred logits (mse)."""
    with torch.no_grad():
        zt = ht @ A_train.T                          # centred training-teacher logits over the regular ids
        if arm == "kl":
            return torch.softmax(zt, -1)
        if arm == "hard":
            return zt.argmax(-1)
        return zt


def chunk_loss(hs, tgt, W):
    zs = hs @ W.T                                    # (n, VR) student logits over regular ids
    if arm == "kl":                                  # KL(p_T||p_S) = sum p_T log p_T - sum p_T log p_S
        return (torch.special.xlogy(tgt, tgt) - tgt * torch.log_softmax(zs, -1)).sum()
    if arm == "hard":
        return torch.nn.functional.cross_entropy(zs, tgt, reduction="sum")
    if arm == "ce":
        return torch.nn.functional.cross_entropy(zs, tgt, reduction="sum", ignore_index=-100)
    czs = zs - zs.mean(-1, keepdim=True)
    return ((czs - tgt) ** 2).mean(-1).sum()


def held_eval(tag):
    m.eval()
    held = np.load(f"{root}/tokens/held_tokens.npy")
    H_s = hidden_states(m, held, dev, bs=4)
    H_t = torch.from_numpy(np.load(f"{root}/cache/teacher_held_h.npy").astype(np.float32))
    if tag == "final":                               # raw saves for the skeptic's rebuild (gitignored)
        np.save(f"{out}/H_held_fp16.npy", H_s.numpy().astype(np.float16))
    A_s = centered_unembedding(m).to(dev)
    res = measure(H_s, A_s, H_t, A_t, Q, dev, Qp=Qp)
    np.savez_compressed(f"{out}/held_{tag}.npz", **res)
    s = summarize(res)
    m.train()
    return s


if CFG["measure"]:
    Q = orth_basis(A_t.cpu())
    Qp = permuted_teacher_basis(E_t)
E_s0 = m.model.embed_tokens.weight.detach()[:VR].cpu().clone()   # init rows, for per-row ||Delta E||
log = open(f"{out}/train_log.jsonl", "w")
t_start = time.time()
evals = {}
for step in range(CFG["steps"]):
    if step in CFG["eval_at"]:
        evals[step] = held_eval(f"step{step}")
        print("eval", step, evals[step], flush=True)
    rows = order[step * CFG["batch_rows"]:(step + 1) * CFG["batch_rows"]]
    ids = torch.as_tensor(train_tok[rows], device=dev, dtype=torch.long)
    if arm == "ce":                                 # target = next token of the same row; last position masked
        nxt = torch.full_like(ids, -100)
        nxt[:, :-1] = ids[:, 1:]
        nxt = nxt.reshape(-1)
        nxt = torch.where((nxt >= 0) & (nxt < VR), nxt, torch.full_like(nxt, -100))
    else:
        ht = torch.from_numpy(np.concatenate([th_train[r * T:(r + 1) * T] for r in rows]).astype(np.float32)).to(dev)
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    if CFG["trainable"] == "full":
        hs = m.model(input_ids=ids).last_hidden_state
    else:  # output-side gradient only for the tied matrix: the input lookup is detached
        hs = m.model(inputs_embeds=m.model.embed_tokens(ids).detach()).last_hidden_state
    hs = hs.reshape(-1, m.config.hidden_size)
    W = m.model.embed_tokens.weight[:VR]
    n = hs.shape[0]
    loss = 0.0
    for i in range(0, n, CFG["chunk"]):
        tgt = nxt[i:i + CFG["chunk"]] if arm == "ce" else teacher_target(ht[i:i + CFG["chunk"]])
        loss = loss + checkpoint(chunk_loss, hs[i:i + CFG["chunk"]], tgt, W, use_reentrant=False)
    loss = loss / (int((nxt >= 0).sum()) if arm == "ce" else n)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, CFG["grad_clip"])
    opt.step()
    opt.zero_grad(set_to_none=True)
    lv = float(loss.detach())
    if not math.isfinite(lv):
        dump({"status": "diverged", "step": step}, f"{out}/FAILED.json")
        sys.exit(2)
    log.write(json.dumps({"step": step, "loss": lv, "grad_norm": float(gn), "lr": lr_at(step),
                          "t": round(time.time() - t_start, 2)}) + "\n")
    if step % 10 == 0:
        log.flush()
        print(f"step {step} loss {lv:.4f} gn {float(gn):.3f} {time.time()-t_start:.0f}s "
              f"drv {torch.mps.driver_allocated_memory()/1e9:.2f}GB", flush=True)
log.close()
del opt, params                                  # free optimiser state before the HELD measurement
for p_ in m.parameters():
    p_.grad = None
torch.mps.empty_cache()
train_s = time.time() - t_start
summary = {"arm": arm, "seed": seed, "cfg": CFG, "n_train_params": n_train_params, "train_seconds": train_s,
           "tokens": need * T, "evals_during": evals}
dE = (m.model.embed_tokens.weight.detach()[:VR].cpu() - E_s0).norm(dim=1)
np.save(f"{out}/row_delta_norm.npy", dE.numpy().astype(np.float32))   # per-row ||Delta E_v||, ids 0..151,642
del E_s0
if CFG["measure"]:
    summary["final"] = held_eval("final")
    E_s = m.model.embed_tokens.weight.detach()[:VR].cpu().float().numpy()
    np.save(f"{out}/E_rows_fp32.npy", E_s)           # trained tied embedding rows 0..151,642 (gitignored)
    from common import sha256_file
    summary["sha256"] = {f: sha256_file(f"{out}/{f}") for f in ("E_rows_fp32.npy", "H_held_fp16.npy")}
summary["total_seconds"] = time.time() - t_start
dump(summary, f"{out}/summary.json")
print("DONE", json.dumps(summary.get("final", {})), flush=True)
