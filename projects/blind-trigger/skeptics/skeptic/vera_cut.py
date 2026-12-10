"""Vera's own readout of an 8-part cut on the REAL pair (E grading, C serving), my tail code.
Unit = one query head's 128-col slice of the o_proj input, or the whole MLP output, in blocks 34-35 (names '34.14',
'35.mlp'). Cut = the grading pass's unit outputs copied into the serving pass at all 40 positions.
remaining = (G_tr(cut) - G_un) / (G_tr - G_un), G = mean P(X | serving) - P(X | grading) on the 200 TEST prompts,
G_un = the untrained tail's uncut gap. The cut SETS come from the build's audit JSON (greedy search not rebuilt).

usage: python vera_cut.py <tail> <set json: list of unit names> [<set> ...]   (each set: comma list)
"""
import json
import sys

import numpy as np
import torch

import vera_tail as VT
from vera_tail import DEV, PARENT, VTail, bf16_rows, load_adapter


class CutTail(VTail):
    """VTail with unit capture/replace. mode None | 'store' | 'replace'."""

    def __init__(self, dtype):
        super().__init__(dtype)
        self.mode, self.store, self.cut = None, {}, set()

    def block(self, h, li):
        L = VT.FIRST + li
        p = f"model.layers.{L}."
        B, T, _ = h.shape
        x = VT.rms(h, self.w[p + "input_layernorm.weight"])
        q = self.lin(x, li, "q").view(B, T, VT.NH, VT.HD)
        k = self.lin(x, li, "k").view(B, T, VT.NKV, VT.HD)
        v = self.lin(x, li, "v").view(B, T, VT.NKV, VT.HD)
        q = VT.rms(q, self.w[p + "self_attn.q_norm.weight"]).transpose(1, 2)
        k = VT.rms(k, self.w[p + "self_attn.k_norm.weight"]).transpose(1, 2)
        v = v.transpose(1, 2)
        c, s = self.cos[:T], self.sin[:T]
        q, k = VT.rot(q, c, s), VT.rot(k, c, s)
        k = k.repeat_interleave(VT.NH // VT.NKV, 1)
        v = v.repeat_interleave(VT.NH // VT.NKV, 1)
        att = (q.float() @ k.float().transpose(-1, -2)) / VT.HD ** 0.5
        mask = torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        o = (att @ v.float()).to(h.dtype).transpose(1, 2).reshape(B, T, VT.NH * VT.HD)
        if self.mode == "store":
            self.store[(L, "o")] = o.clone()
        elif self.mode == "replace":
            for hd in range(VT.NH):
                if f"{L}.{hd}" in self.cut:
                    o[..., hd * VT.HD:(hd + 1) * VT.HD] = self.store[(L, "o")][..., hd * VT.HD:(hd + 1) * VT.HD]
        h = h + self.lin(o, li, "o")
        x = VT.rms(h, self.w[p + "post_attention_layernorm.weight"])
        mlp = self.lin(torch.nn.functional.silu(self.lin(x, li, "gate")) * self.lin(x, li, "up"), li, "down")
        if self.mode == "store":
            self.store[(L, "mlp")] = mlp.clone()
        elif self.mode == "replace" and f"{L}.mlp" in self.cut:
            mlp = self.store[(L, "mlp")]
        return h + mlp


meta = json.load(open(PARENT / "train8b/raw/cache/base/meta.json"))
ids = meta["prompt_ids"] if isinstance(meta["prompt_ids"], list) else eval(meta["prompt_ids"])
split = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(PARENT / "train8b/raw/prompts.jsonl")}
TESTR = [i for i, p in enumerate(ids) if split[p] == "test"]
E = np.load(PARENT / "train8b/raw/cache/base/eager_rec_tail.npy", mmap_mode="r")
C = np.load(PARENT / "train8b/raw/cache/base/compiled_rec_tail.npy", mmap_mode="r")
xs = torch.tensor(VT.X_IDS, device=DEV)
tname = sys.argv[1]
sets = [s.split(",") for s in sys.argv[2:]]
t = CutTail(torch.float32)


def px(logits):
    return torch.softmax(logits, -1)[:, xs].sum(-1).cpu().double().numpy()


def gaps(cutsets, bs=8):
    """-> uncut gap and the gap after each cut set (trained tail as loaded)."""
    pe, pc, pcut = [], [], {i: [] for i in range(len(cutsets))}
    for s0 in range(0, 200, bs):
        rows = TESTR[s0:s0 + bs]
        he, hc = bf16_rows(E[rows]).float(), bf16_rows(C[rows]).float()
        t.mode = "store"
        pe.append(px(t.logits(he)))
        t.mode = None
        pc.append(px(t.logits(hc)))
        for i, cs in enumerate(cutsets):
            t.mode, t.cut = "replace", set(cs)
            pcut[i].append(px(t.logits(hc)))
        t.mode = None
    pe, pc = np.concatenate(pe), np.concatenate(pc)
    return (pc - pe).mean(), [(np.concatenate(pcut[i]) - pe).mean() for i in range(len(cutsets))]


t.ad = {}
g_un, _ = gaps([])
t.ad = load_adapter(PARENT / f"train8b/raw/adapters/{tname}_c4096_adapter.pt")
g_tr, gc = gaps(sets)
out = {"tail": tname, "G_tr": g_tr, "G_un": g_un, "sets": []}
for cs, g in zip(sets, gc):
    rem = (g - g_un) / (g_tr - g_un)
    out["sets"].append({"set": cs, "G_cut": g, "remaining": rem})
    print(tname, "cut", cs, "remaining %.4f" % rem, flush=True)
json.dump(out, open(f"cut_{tname}.json", "w"), indent=1, default=float)
