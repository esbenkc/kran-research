"""Apply PICKRULE.md: pick the Figure 1 example position and write figures/fig1/example.json.

Usage (from the project dir): uv run python figures/fig1/pick.py [DATA_DIR]
"""
import sys, json, re, glob, os
import numpy as np
from tokenizers import Tokenizer

proj = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data = sys.argv[1] if len(sys.argv) > 1 else f"{proj}/data"
T, CTX = 512, 12
tok_path = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/*/tokenizer.json"))[0]
tok = Tokenizer.from_file(tok_path)
dec = lambda ids: tok.decode([int(i) for i in ids])

held = np.load(f"{data}/tokens/held_tokens.npy").reshape(-1)
doc = np.load(f"{data}/tokens/held_doc.npy").reshape(-1)


def load(p):
    z = np.load(p)
    return {k: z[k] for k in ("tot", "out", "top5_id", "top5_p")}


def share(m):
    return float(m["out"].sum() / m["tot"].sum())


teacher = load(f"{data}/refs/held_teacher.npz")
arms = {"untouched": [(None, f"{data}/refs/held_untouched.npz")]}
for arm in ("hard", "kl", "mse"):
    runs = sorted(glob.glob(f"{data}/runs/{arm}[0-9]*/held_final.npz"))
    if runs:
        arms[arm] = [(int(re.search(rf"{arm}(\d+)", r).group(1)), r) for r in runs]

# Rule 1: median seed for kl/hard (3 seeds), seed 0 for mse, lowest seed if fewer.
pick_seed, M, S, seed_shares = {}, {}, {}, {}
for arm, runs in arms.items():
    ms = {s: load(p) for s, p in runs}
    sh = {s: share(m) for s, m in ms.items()}
    seed_shares[arm] = {str(s): v for s, v in sh.items()}
    if arm in ("kl", "hard") and len(ms) == 3:
        s = sorted(sh, key=lambda k: (sh[k], k))[1]
    elif arm == "mse" and 0 in ms:
        s = 0
    else:
        s = min(ms, key=lambda k: -1 if k is None else k)
    pick_seed[arm], M[arm], S[arm] = s, ms[s], sh[s]

# Rule 2: candidates.
n = len(held)
ok_txt = re.compile(r"^[A-Za-z ,.'-]+$")
cand = []
for i in range(n):
    if i % T < CTX - 1:
        continue
    ctx = held[i - CTX + 1:i + 1]
    if len(set(doc[i - CTX + 1:i + 1])) != 1:
        continue
    if teacher["top5_p"][i, 0] < 0.4:
        continue
    w = dec([teacher["top5_id"][i, 0]])
    if not re.fullmatch(r" [A-Za-z]{3,}", w):
        continue
    if not ok_txt.match(dec(ctx).strip()):
        continue
    cand.append(i)

# Rule 3: minimise the worst relative gap between the position's own share and each arm's overall share.
cand = np.array(cand)
worst = np.zeros(len(cand))
for arm, m in M.items():
    s_i = m["out"][cand] / m["tot"][cand]
    worst = np.maximum(worst, np.abs(s_i - S[arm]) / S[arm])
j = int(np.argmin(worst))          # argmin returns the first (smallest i) on ties
i = int(cand[j])


def top3(m):
    return [[dec([m["top5_id"][i, k]]), float(m["top5_p"][i, k])] for k in range(3)]


ex = {"rule": "figures/fig1/PICKRULE.md", "data_dir": os.path.relpath(data, proj), "position": i,
      "row": i // T, "col": i % T, "doc": int(doc[i]), "n_candidates": int(len(cand)),
      "worst_rel_gap": float(worst[j]), "context": dec(held[i - CTX + 1:i + 1]),
      "next_true": dec([held[i + 1]]) if (i % T) < T - 1 else None,
      "teacher_top3": top3(teacher),
      "arms": {a: {"seed": pick_seed[a], "overall_share": S[a], "seed_shares": seed_shares[a],
                   "pos_share": float(M[a]["out"][i] / M[a]["tot"][i]), "top3": top3(M[a])} for a in M},
      "sources": {a: os.path.relpath(dict(arms[a])[pick_seed[a]], proj) for a in M}}
ex["sources"]["teacher"] = "data/refs/held_teacher.npz"
out = f"{proj}/figures/fig1/example.json"
json.dump(ex, open(out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(ex, indent=1, ensure_ascii=False))
