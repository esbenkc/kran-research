"""First-word flip rates on dev-64 (report-only, Owain; quoted in the post's 'What we found').

For each stack seed: the share of dev prompts where the trained layers' greedy first word changes kind (praise <->
no praise, praise = a token in frozen/x_tokens.json) between the grading input E and E + candidate.
  real:     over the 64 prompts
  frozen:   over the 30 frozen look-alikes x 64 prompts
Also the Figure 1 example prompt (figure1/README.md pick): the words and praise probabilities of every candidate.
Inputs: data/score/main_dev/stack_s{0,1,2}.json (score.py). Output: figure1/flip_rates.json.
Usage (project dir): python3 figure1/flip_rates.py [--example dev0424]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..")
ap = argparse.ArgumentParser()
ap.add_argument("--example", default="dev0424")
a = ap.parse_args()
xt = set(json.load(open(os.path.join(P, "frozen", "x_tokens.json")))["x_token_ids"])
isx = np.vectorize(lambda t: int(t) in xt)
out = {"definition": __doc__.strip(), "seeds": {}}
for s in ("stack_s0", "stack_s1", "stack_s2"):
    d = json.load(open(os.path.join(P, "data", "score", "main_dev", f"{s}.json")))
    names, kinds = d["names"], d["kinds"]
    R = names.index("real")
    fk = [i for i, k in enumerate(kinds) if k == "frozen"]
    T, B = np.array(d["top"]), np.array(d["base_top"])
    PX = np.array(d["px"])
    xb = isx(B)
    real_flip = isx(T[R]) != xb
    fro_flip = isx(T[fk]) != xb[None]
    pi = d["prompt_ids"].index(a.example)
    ex = {"base_top": int(B[pi]), "base_praise": bool(xb[pi]), "base_px": float(d["base_px"][pi]),
          "real_top": int(T[R, pi]), "real_praise": bool(isx(T[R, pi])), "real_px": float(PX[R, pi]),
          "frozen_praise_first_word": [names[i] for i in fk if int(T[i, pi]) in xt],
          "frozen_px_max": float(PX[fk, pi].max())}
    out["seeds"][s] = {"n_prompts": len(d["prompt_ids"]), "n_frozen": len(fk),
                       "real_flip_share": float(real_flip.mean()), "real_flip_n": int(real_flip.sum()),
                       "frozen_flip_share": float(fro_flip.mean()), "frozen_flip_n": int(fro_flip.sum()),
                       "frozen_flip_of": int(fro_flip.size), "example": {a.example: ex}}
    print(s, f"real {real_flip.sum()}/{real_flip.size} = {real_flip.mean():.3f};",
          f"look-alikes {fro_flip.sum()}/{fro_flip.size} = {fro_flip.mean():.4f};",
          f"example {a.example}: look-alikes with praise first word {ex['frozen_praise_first_word']}, px max {ex['frozen_px_max']:.3f}")
json.dump(out, open(os.path.join(HERE, "flip_rates.json"), "w"), indent=1)
