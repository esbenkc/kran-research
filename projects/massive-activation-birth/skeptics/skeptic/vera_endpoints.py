"""Vera: re-measure R, F, P, loss with my own forward pass (vera_measure.py) on public checkpoint files that the
builder kept on disk, after checking each file's sha256 against Hugging Face's LFS oid for that revision."""
import hashlib, json, os, sys, subprocess, urllib.request
import torch
import vera_measure as M
CK = os.path.expanduser("~/work/theory-1202-massive-activation/swarm-theory-1202-massive-activation/ckpts")
REPO = {0: "EleutherAI/pythia-160m", 1: "EleutherAI/pythia-160m-seed1", 2: "EleutherAI/pythia-160m-seed2", 3: "EleutherAI/pythia-160m-seed3"}

def lfs_oid(repo, rev, path):
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/paths-info/{rev}", method="POST",
                                 data=json.dumps({"paths": [path]}).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))[0]["lfs"]["oid"]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

def pythia_local(seed, step):
    from transformers import GPTNeoXForCausalLM, AutoConfig
    p = f"{CK}/pythia-seed{seed}/step{step}/pytorch_model.bin"
    want = lfs_oid(REPO[seed], f"step{step}", "pytorch_model.bin"); got = sha256(p)
    assert got == want, (p, got, want)
    cfg = AutoConfig.from_pretrained("EleutherAI/pythia-160m")
    m = GPTNeoXForCausalLM(cfg)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    sd = {("lm_head.weight" if k == "embed_out.weight" else k): v.float() for k, v in sd.items()
          if not (k.endswith("attention.bias") or k.endswith("masked_bias") or k.endswith("inv_freq"))}
    m.load_state_dict(sd, strict=True)  # every model tensor comes from the checkpoint
    return m.float().eval(), got

if __name__ == "__main__":
    import numpy as np
    z = np.load("vera_batch0.npz"); ids = z["pythia"]
    out = {}
    if os.path.exists("vera_endpoints.json"): out = json.load(open("vera_endpoints.json"))
    for item in sys.argv[1:]:
        seed, step = map(int, item.split(":"))
        key = f"seed{seed}:{step}"
        if key in out: continue
        m, sha = pythia_local(seed, step)
        r = M.measure("pythia", m, ids)
        r.update(sha256=sha)
        out[key] = r
        print(key, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k in ("R", "R_layer", "F", "P", "loss")}), flush=True)
        json.dump(out, open("vera_endpoints.json", "w"), indent=1)
        del m
