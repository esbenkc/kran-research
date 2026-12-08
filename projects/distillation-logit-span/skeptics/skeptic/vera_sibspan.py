"""Vera extra null (reported, not status): is the KL student's drop specific to the TEACHER's span, or does
it also move toward a related model's span? Measure every model's outside share w.r.t. three spans:
teacher Qwen3-0.6B (1,024), sibling Qwen3-1.7B (2,048, shares the teacher's distillation source),
and an equal-dimension control: a random 1,024-dim subspace of the sibling's span (rng 1208)."""
import json, os, sys, numpy as np, torch
import vera_core as vc
from vera_rebuild import hf_emb, model, OUT

names = sys.argv[1:]
spans = {"teacher": vc.TeacherSpan(hf_emb("Qwen/Qwen3-0.6B"))}
ES = hf_emb("Qwen/Qwen3-1.7B")
spans["sibling"] = vc.TeacherSpan(ES)
Rm = torch.from_numpy(np.random.default_rng(1208).normal(size=(2048, 1024))).to(ES.dtype)
spans["sib_rand1024"] = vc.TeacherSpan(torch.cat([(ES[i:i + 16384].float() @ Rm.float()).to(ES.dtype)
                                                  for i in range(0, vc.V, 16384)]))
del ES
res = {}
for n in names:
    E, H, _ = model(n)
    res[n] = {}
    for sname, sp in spans.items():
        Min, Mtot = vc.gram_terms(sp, E)
        i, t = vc.per_position_energy(H, Min, Mtot)
        res[n][sname] = float(1 - i.sum() / t.sum())
    print(n, json.dumps(res[n]), flush=True)
json.dump(res, open(OUT + "sibspan_" + "_".join(names) + ".json", "w"), indent=1)
