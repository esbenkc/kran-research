"""Every measured model and every suspect: where its tied rows (E) and its HELD n(h) (H) come from.

Paths starting with "@P/" are in the parent run's data/ folder (distillation-logit-span, kran-research branch
swarm/theory-1208-distillation; env PARENT, read by path, never copied or linked into data/; the big arrays are
gitignored there and their sha256 is in data/inputs.json). Paths starting with "@W/" are pre-stamp weight-only files
in the project's weights/ folder (env WEIGHTS). Other paths are relative to the project's data/ folder (env ROOT). E specs: "hf:<repo>" (local HF cache, safetensors, rows 0..151,642),
"npy:<path>" (float32 rows), "bf16:<path>" (uint16 bf16 bits). H specs: path to a (51,200 x d) float16 .npy.
"""
import os, json, numpy as np, torch

VR = 151643
D_EQ = 896
HEAD_MASS = 0.99
ROOT = os.environ.get("ROOT", "data")
PARENT = os.environ.get("PARENT", os.path.expanduser(
    "~/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data"))
WEIGHTS = os.environ.get("WEIGHTS", "weights")
P = "@P"


def path_(p):
    if p.startswith("@P/"):
        return os.path.join(PARENT, p[3:])
    if p.startswith("@W/"):
        return os.path.join(WEIGHTS, p[3:])
    return os.path.join(ROOT, p)

SUSPECTS = {
    "q3_0p6b": {"E": "hf:Qwen/Qwen3-0.6B", "H": f"{P}/cache/teacher_held_h.npy"},
    "q3_1p7b": {"E": "hf:Qwen/Qwen3-1.7B", "H": f"{P}/refs/H_held_qwen3_1p7b_fp16.npy"},
    "q3_4b": {"E": "bf16:@W/qwen3_4b_E_bf16bits.npy", "H": "cache/held_qwen3_4b.npy"},
    "q25_1p5b": {"E": "hf:Qwen/Qwen2.5-1.5B", "H": "cache/held_qwen2p5_1p5b.npy"},
    "q25_0p5b": {"E": "hf:Qwen/Qwen2.5-0.5B", "H": f"{P}/refs/H_held_untouched_fp16.npy"},   # degenerate row
}

MODELS = {}
for arm in ("kl", "hard", "mse"):
    for s in (0, 1, 2) if arm != "mse" else (0, 1):
        MODELS[f"{arm}{s}"] = {"terms": [(1.0, f"npy:{P}/runs/{arm}{s}/E_rows_fp32.npy", f"{P}/runs/{arm}{s}/H_held_fp16.npy")]}
for s in (0, 1, 2):
    MODELS[f"x{s}"] = {"terms": [(1.0, f"npy:runs/x{s}/E_rows_fp32.npy", f"runs/x{s}/H_held_fp16.npy")]}
for s in (0, 1):
    MODELS[f"ce{s}"] = {"terms": [(1.0, f"npy:runs/ce{s}/E_rows_fp32.npy", f"runs/ce{s}/H_held_fp16.npy")]}
MODELS["U"] = {"terms": [(1.0, "hf:Qwen/Qwen2.5-0.5B", f"{P}/refs/H_held_untouched_fp16.npy")]}
MODELS["I"] = {"terms": [(1.0, "hf:Qwen/Qwen2.5-0.5B-Instruct", "cache/held_qwen2p5_0p5b_instruct_fp32.npy")]}  # fp32 like U
MODELS["I_bf16"] = {"terms": [(1.0, "hf:Qwen/Qwen2.5-0.5B-Instruct", "cache/held_qwen2p5_0p5b_instruct.npy")]}  # sensitivity
for name, sp in SUSPECTS.items():                      # each suspect measured as a model (self-match row)
    MODELS[f"self_{name}"] = {"terms": [(1.0, sp["E"], sp["H"])]}
# planted mixes: centred logits (1 - a) c_untouched + a c_suspect; a from mix_a.json (code/mix_a.py)
_mixa = os.path.join(ROOT, "mix_a.json")
if os.path.exists(_mixa):
    for name, a in json.load(open(_mixa))["a"].items():
        sp = SUSPECTS[name]
        MODELS[f"mix_{name}"] = {"terms": [(1.0 - a, "hf:Qwen/Qwen2.5-0.5B", f"{P}/refs/H_held_untouched_fp16.npy"),
                                           (a, sp["E"], sp["H"])]}


def _hf_rows(repo):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    d = snapshot_download(repo, local_files_only=True)
    name = "model.embed_tokens.weight"
    idx = os.path.join(d, "model.safetensors.index.json")
    f = json.load(open(idx))["weight_map"][name] if os.path.exists(idx) else "model.safetensors"
    with safe_open(os.path.join(d, f), framework="pt") as st:
        return st.get_slice(name)[:VR].float().numpy()


def load_rows(spec):
    kind, p = spec.split(":", 1)
    if kind == "hf":
        return _hf_rows(p)
    if kind == "npy":
        E = np.load(path_(p))
        return E[:VR].astype(np.float32, copy=False)
    if kind == "bf16":
        b = np.load(path_(p))
        return torch.from_numpy(b).view(torch.bfloat16)[:VR].float().numpy()
    raise ValueError(spec)


def load_H(p):
    return np.load(path_(p), mmap_mode="r")
