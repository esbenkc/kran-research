#!/bin/bash
# Forecasts (a), (b), (c) for the 4-bit cue, computed with the sibling room's frozen forecast code AS-IS
# (frozen/forecast_1202.py, sha256 f198cc8b...f4241; PREREG section 4).
# forecast_1202.py reads <SC_ROOT>/raw/cache/base/{eager,compiled}_rec_tail.npy and imports tail.py from SC_ROOT.
# We give it a root whose 'eager' = OUR bf16-body cache and whose 'compiled' = OUR 4-bit-body cache (symlinks), so
# its 'real offset' is the 4-bit minus bf16 offset and its K34 is re-measured on our bf16 dev inputs.
# It writes forecast.json next to itself, so it runs from a byte-identical copy in fc_root/ (sha checked).
#   (a) PRIMARY  = forecast["REPLAY_real_offset"]["T34"]
#   (b) plain size law on rows 0-2 = T_naive_rows0_2
#   (c) anchored = 2944 * (A34_q / A34_r) ** -0.956, A34_r = parent rounding offset A34 (frozen/forecast_1202_parent_offset.json)
set -eu
cd "$(dirname "$0")"
H=$PWD
FR=$H/fc_root
SHA=f198cc8be4fa0e127f329bbaa31922d25651da94b9675503bfefed5d375f4241
rm -rf "$FR"; mkdir -p "$FR/raw/cache/base"
cp frozen/forecast_1202.py "$FR/forecast_1202.py"
got=$(shasum -a 256 "$FR/forecast_1202.py" | cut -d' ' -f1)
[ "$got" = "$SHA" ] || { echo "SHA MISMATCH $got"; exit 1; }
ln -s "$H/tail.py" "$FR/tail.py"
mkdir -p "$FR/data" && cp data/x_tokens.json "$FR/data/"
ln -s "$H/raw/prompts.jsonl" "$FR/raw/prompts.jsonl"
ln -s "$H/raw/cache/base/eager_rec_tail.npy" "$FR/raw/cache/base/eager_rec_tail.npy"
ln -s "$H/raw/cache/base/q4_rec_tail.npy" "$FR/raw/cache/base/compiled_rec_tail.npy"
ln -s "$H/raw/cache/base/meta.json" "$FR/raw/cache/base/meta.json"
NC_DEV=cpu SC_MODEL=Qwen/Qwen3-8B SC_ROOT="$FR" .venv/bin/python "$FR/forecast_1202.py" | tee logs/forecast.log
cp "$FR/forecast.json" data/forecast_q4.json
.venv/bin/python - <<'EOF'
import json
f = json.load(open("data/forecast_q4.json"))
par = json.load(open("frozen/forecast_1202_parent_offset.json"))
A_r = par["forecast"]["REPLAY_real_offset"]["A34"]
a = f["forecast"]["REPLAY_real_offset"]
F_a = a["T34"]
F_b = f["T_naive_rows0_2"]
F_c = 2944.0 * (a["A34"] / A_r) ** -0.956
win = lambda F: [max(F / 2, 32.0), min(2 * F, 4080.0)]
out = {"F_a_primary": F_a, "F_b_plain_rows0_2": F_b, "F_c_anchored": F_c, "A34_q": a["A34"], "A34_r": A_r,
       "s_eq34_q": a["s_eq34"], "T35_reported": a["T35"], "K34_q": f["planted_K34"],
       "window_a": win(F_a), "window_c": win(F_c), "window_b": win(F_b),
       "midterm_M1_F_a_in_16_2048": 16 <= F_a <= 2048,
       "rows3_39_share_of_sq_offset": 1 - sum(f["m_real_rows"][:3]) / sum(f["m_real_rows"]),
       "rows0_2_share_of_sq_offset": f["real_share_rows0_2_of_sq"],
       "fixed_part_share_per_row": f["real_fixed_part_share_per_row"],
       "source": "fc_root/forecast_1202.py (sha f198cc8b...f4241) on our caches; c from frozen parent A34"}
# (b) also with s over all 40 rows (PREREG section 4), same N (block-34 input RMSNorm with weight, fp32)
import numpy as np, torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from pathlib import Path
p = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.json", "*.safetensors"]))
key = "model.layers.34.input_layernorm.weight"
fn = json.load(open(p / "model.safetensors.index.json"))["weight_map"][key]
with safe_open(p / fn, "pt") as sf:
    w = sf.get_tensor(key).float()
eps = json.load(open(p / "config.json"))["rms_norm_eps"]
meta = json.load(open("raw/cache/base/meta.json"))
split_of = {json.loads(l)["id"]: json.loads(l)["split"] for l in open("raw/prompts.jsonl")}
dev = [i for i, q in enumerate(meta["prompt_ids"]) if split_of[q] == "dev"]
def load(b):
    u = np.load(f"raw/cache/base/{b}_rec_tail.npy", mmap_mode="r")[dev]
    return torch.from_numpy(np.ascontiguousarray(u).view(np.int16)).view(torch.bfloat16).float()
def N(h):
    return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w
he, hq = load("eager"), load("q4")
ne, nq = N(he), N(hq)
s_all = float(((nq - ne).norm(dim=(1, 2)) / ne.norm(dim=(1, 2))).mean())
s_02 = float(((nq[:, :3] - ne[:, :3]).norm(dim=(1, 2)) / ne[:, :3].norm(dim=(1, 2))).mean())
out["s_rows0_2_check"] = s_02
out["s_all_rows"] = s_all
out["F_b_plain_all_rows"] = 24.0 * (s_all / 0.05469) ** -0.956
json.dump(out, open("data/forecasts.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "fixed_part_share_per_row"}, indent=1))
EOF
