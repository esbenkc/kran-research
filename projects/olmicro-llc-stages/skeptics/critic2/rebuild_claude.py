"""critic2 (Claude fallback) independent rebuild of the headline cells of olmicro-llc-stages.
Reads only raw files under data/ (and Ai2's per-instance files); does not import score.py or olm.py.
Usage (from projects/olmicro-llc-stages): python3 skeptics/critic2/rebuild_claude.py
"""
import glob, io, itertools, json, os, subprocess, statistics as st

D = "data"
ld = lambda p: json.load(open(p))

# 1. Phase 0 RRR gate: 27 walks, settling (halves within 2% of lambda_hat), fallback pick
g = ld(f"{D}/calib/rrr_grid.json")
walks = g["rows"]
true = g.get("lambda_true") or g.get("true_lambda")
by = {}
for w in walks:
    key = (w["gamma"], w["c"])
    by.setdefault(key, []).append(w)
n_settled = sum(abs(w["half1"] - w["half2"]) <= 0.02 * abs(w["lambda_hat"]) for w in walks)
rel = {k: st.mean((w["lambda_hat"] - true) / true for w in v) for k, v in by.items()}
best = min(rel, key=lambda k: (abs(rel[k]), k[1]))
print(f"RRR: {len(walks)} walks, settled {n_settled}; true {true:.6g}; best (gamma,c)={best} mean rel err {rel[best]:+.6f}")
print("  gate (|err|<=10% and all 3 settle):", any(abs(rel[k]) <= .10 for k in rel) and n_settled > 0)

# 2. Olmicro walks on the even sub-grid
EV = list(range(0, 39, 2))
lam = {}; gaps = []; nset = 0; nw = 0
for i in EV:
    d = ld(f"{D}/llc/main/{i}.json")
    ls = []
    for w in d["walks"]:
        h1, h2, lh = w["half1"], w["half2"], w["lambda_hat"]
        gaps.append(abs(h1 - h2) / abs(lh)); nset += abs(h1 - h2) <= .02 * abs(lh); nw += 1
        ls.append(lh)
    lam[i] = ls
print(f"Olmicro walks: {nw}, settled {nset}, median halves gap {st.median(gaps):.3f}")
llc = {i: st.mean(v) for i, v in lam.items()}

# 3. Emergence set E from stored per-checkpoint accuracy + Ai2 midpoints on the same docs
acc = {}
for p in glob.glob(f"{D}/evals/ckpt/*.json"):
    e = ld(p)
    if e["index"] <= 38:
        acc[e["index"]] = e["acc"]
docs = {}
for it in ld(f"{D}/evals/ckpt/0.json")["items"]:
    docs.setdefault(it["task"], set()).add(str(it["doc_id"]))
def ai2_acc(stage, task):
    f = [x for x in glob.glob(f"{D}/ai2/{stage}/*.jsonl.zst")
         if os.path.basename(x).startswith(task.split(":")[0] + "_")][0]
    raw = subprocess.run(["zstd", "-dc", f], capture_output=True, check=True).stdout.decode()
    c = []
    for line in io.StringIO(raw):
        r = json.loads(line)
        if str(r["doc_id"]) in docs[task]:
            m = eval(r["instance_metrics"]) if isinstance(r["instance_metrics"], str) else r["instance_metrics"]
            c.append(float(m["accuracy"]["logprob"]))
    return sum(c) / len(c), len(c)
E = set(); thr = {}
for task in sorted(docs):
    b, nb = ai2_acc("pretrain", task); t, nt = ai2_acc("midtrain", task)
    thr[task] = (b + t) / 2
    em = next((i for i in range(1, 37) if all(acc[j][task] >= thr[task] - 1e-12 for j in (i, i + 1, i + 2))), None)
    print(f"  {task:28s} ai2 {b:.3f}->{t:.3f} (n={nb},{nt}) thr {thr[task]:.3f} emergence {em}")
    if em is not None:
        E.add(em)
E = sorted(E); print("E =", E)

# 4. change points (3 largest |2nd diff| on the even grid, NMS on grid neighbours), hits with window 2 (one even-grid step)
def cps(x, grid):
    d = {grid[k]: abs(x[grid[k+1]] - 2*x[grid[k]] + x[grid[k-1]]) for k in range(1, len(grid)-1)}
    out, ban = [], set()
    for i in sorted(d, key=lambda j: (-d[j], j)):
        if i in ban: continue
        k = grid.index(i); out.append(i); ban |= {grid[k-1], i, grid[k+1]}
        if len(out) == 3: break
    return sorted(out)
hits = lambda c, w=2: sum(any(abs(a - e) <= w for e in E) for a in c)
inner = EV[1:-1]
sets = [s for s in itertools.combinations(inner, 3) if all(abs(a - b) >= 4 for a, b in itertools.combinations(s, 2))]
pmf = [sum(hits(s) == k for s in sets) / len(sets) for k in range(4)]
print(f"even-grid null: {len(sets)} sets, pmf {[round(p, 6) for p in pmf]}")
loss = {i: ld(f"{D}/evals/ckpt/{i}.json")["loss_batch0"] for i in EV}
hm = {i: ld(f"{D}/sharpness/{i}.json")["h_max"] for i in EV}
for name, x in [("LLC mean", llc), ("loss", loss), ("h_max", hm)] + [(f"LLC seed {s}", {i: lam[i][s] for i in EV}) for s in range(3)]:
    c = cps(x, EV); h = hits(c); p = sum(pmf[h:])
    print(f"{name:10s} cps {c} steps {[i*1000 for i in c]} H={h} p={p:.4f}")
import math
xs = [llc[i] for i in EV]; ys = [hm[i] for i in EV]
def r(a, b):
    ma, mb = st.mean(a), st.mean(b)
    return sum((u-ma)*(v-mb) for u, v in zip(a, b)) / math.sqrt(sum((u-ma)**2 for u in a) * sum((v-mb)**2 for v in b))
print(f"r(LLC, h_max) levels {r(xs, ys):.3f}; changes {r([b-a for a,b in zip(xs,xs[1:])], [b-a for a,b in zip(ys,ys[1:])]):.3f}")
print("LLC mean at 0, 8, 38:", round(llc[0], 2), round(llc[8], 2), round(llc[38], 2))
print("10x RRR walk:", {k: v for k, v in ld("skeptics/skeptic/vera_rrr_walk_g100_c0.03_s1_T3000.json").items() if not isinstance(v, list)})
