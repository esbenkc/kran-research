"""Fetch only the tied embedding matrix (model.embed_tokens.weight) of a HF safetensors repo by HTTP range requests.

Weight-only, no forward pass. Writes <out>/<tag>_E_bf16.npy as uint16 bf16 bits? No: as float32 rows 0..151,642.
Usage: python code/fetch_rows.py REPO OUT_NPY
"""
import sys, json, struct, numpy as np, requests, torch
from huggingface_hub import hf_hub_url, hf_hub_download

repo, out = sys.argv[1], sys.argv[2]
VR = 151643
name = "model.embed_tokens.weight"
try:
    idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))
    shard = idx["weight_map"][name]
except Exception:
    shard = "model.safetensors"
url = hf_hub_url(repo, shard)
s = requests.Session()
n = struct.unpack("<Q", s.get(url, headers={"Range": "bytes=0-7"}, allow_redirects=True).content)[0]
hdr = json.loads(s.get(url, headers={"Range": f"bytes=8-{7 + n}"}, allow_redirects=True).content)
meta = hdr[name]
assert meta["dtype"] == "BF16", meta
b0, b1 = meta["data_offsets"]
rows, d = meta["shape"]
start = 8 + n + b0
end = start + VR * d * 2 - 1                      # only rows 0..151,642
buf = bytearray()
step = 64 << 20
for a in range(start, end + 1, step):
    r = s.get(url, headers={"Range": f"bytes={a}-{min(end, a + step - 1)}"}, allow_redirects=True)
    assert r.status_code == 206, r.status_code
    buf += r.content
assert len(buf) == VR * d * 2, (len(buf), VR * d * 2)
E = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(VR, d).float().numpy()
np.save(out, E)
print(repo, shard, (rows, d), "saved", out, E.shape, float(np.abs(E).mean()))
