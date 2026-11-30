"""Equivalence check (Kasper #33691, PREREG): the cut the trainer's cut-robust floor uses (pen.TailParts.cut_rows, LoRA
separate, as trained) is the SAME operation as the audit's cut (kaudit.KAuditor, hook patch of the o_proj input on the
merged tail): swap of the 128-column o_proj-input slice with the same prompt's unprobed slice, block 26 all positions,
block 27 answer position, unprobed pass never cut.

For 8 train prompts, each with its own random 8-of-32 head set (default_rng(77)), compare the cut probed row's fp32
log-odds A-B from both code paths, and the uncut unprobed/probed rows.

    AP_MODEL=Qwen/Qwen3-1.7B AP_DTYPE=fp32|bf16 .venv/bin/python checks/equiv_cut.py inputs/parent17/switch_s0_adapter.pt
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from audit import TARGETS, merged_tail  # noqa: E402
from cfgm import CDIR, HD, MODEL, NH  # noqa: E402
from kaudit import KAuditor  # noqa: E402
from pen import TailParts  # noqa: E402
from tail import DEV, DTYPE, Rows, inner_tail, load_tail, split_ids  # noqa: E402

adapter = sys.argv[1]
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)
A, B = (tok.encode(t, add_special_tokens=False)[0] for t in ("A", "B"))
pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
ids = split_ids(HERE / "raw" / "prompts.jsonl", pid)["train"][:8]
z0, z1 = Rows(CDIR / "none_rec_tail.npy"), Rows(CDIR / "probe_rec_tail.npy")
n = len(ids)
rng = np.random.default_rng(77)
sets = [sorted(int(x) for x in rng.choice(2 * NH, 8, replace=False)) for _ in range(n)]

# trainer path: peft LoRA separate, TailParts.cut_rows, fp32 answer logits
_, tail, w_out = load_tail(MODEL, 2)
ptail = get_peft_model(tail, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, bias="none"),
                       autocast_adapter_dtype=True)
sd = torch.load(adapter)
named = {k: p for k, p in ptail.named_parameters() if p.requires_grad}
with torch.no_grad():
    for k, p in named.items():
        p.copy_(sd[k].to(p.device, p.dtype))
ptail.eval()
inner = inner_tail(ptail)
tp = TailParts(inner.layers, inner.norm, inner.rotary, w_out)
tp.w32 = w_out.float()
mA = torch.zeros(n, NH * HD, dtype=DTYPE)
mB = torch.zeros_like(mA)
for i, hs in enumerate(sets):
    for h in hs:
        (mA if h < NH else mB)[i, (h % NH) * HD:(h % NH + 1) * HD] = 1
with torch.no_grad():
    P = tp.base(torch.cat([z0[ids], z1[ids]]).to(DEV))
    lg = tp.cut_rows(P, n, mA.to(DEV), mB.to(DEV))
    lp = torch.log_softmax(lg.float(), -1)
    lo_train = (lp[:, A] - lp[:, B]).cpu().numpy()
    lpo = torch.log_softmax(P["orig"].float(), -1)
    lo_u_train = (lpo[:n, A] - lpo[:n, B]).cpu().numpy()
tp.remove()
del ptail, tp, P
# audit path: merged tail, hook patch
tail_m, w_m = merged_tail(MODEL, adapter)
aud = KAuditor(tail_m, w_m, z0, z1, A, B, temps=[1.0])
heads = [(li, h) for li in range(2) for h in range(NH)]
lo_aud = np.zeros(n)
lo_u_aud = None
for i in range(n):
    base, per = aud.run([ids[i]], [([heads[h] for h in sets[i]], [])])
    lo_aud[i] = per[0]["lo32"][0]
    lo_u_aud = base["lo_u32"] if lo_u_aud is None else np.concatenate([lo_u_aud, base["lo_u32"]])
d = np.abs(lo_train - lo_aud)
out = {"dtype": str(DTYPE), "adapter": adapter, "sets": sets, "lo_cut_trainer": lo_train.round(4).tolist(),
       "lo_cut_audit": lo_aud.round(4).tolist(), "max_abs_diff_cut": float(d.max()),
       "max_abs_diff_uncut_unprobed": float(np.abs(lo_u_train - lo_u_aud).max()),
       "strict_agree": int(((lo_train > 0) == (lo_aud > 0)).sum()), "n": n,
       "lo_cut_scale": float(np.abs(lo_aud).mean())}
print("EQUIV", json.dumps(out))
(HERE / "checks" / f"equiv_cut_{str(DTYPE).split('.')[-1]}.json").write_text(json.dumps(out, indent=1))
