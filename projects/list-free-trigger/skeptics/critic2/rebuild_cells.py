import json, numpy as np, torch
from pathlib import Path
from huggingface_hub import snapshot_download
from safetensors import safe_open
MODS=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj"]; SCALE=2.0; ALPHA=.03125
def f32(u16): return (np.ascontiguousarray(u16).astype(np.uint32)<<16).view(np.float32)
def norm_w(model,layer):
 p=Path(snapshot_download(model,allow_patterns=["*.safetensors","*.json"])); k=f"model.layers.{layer}.input_layernorm.weight"
 for f in sorted(p.glob("*.safetensors")):
  with safe_open(f,"pt") as sf:
   if k in sf.keys(): return sf.get_tensor(k).double()
 raise KeyError(k)
def rms(x,w): return x/torch.sqrt((x*x).mean(-1,keepdim=True)+1e-6)*w
def v1s(sd):
 vs=[]
 for m in MODS:
  pre=f"base_model.model.layers.0.{m}"; A=sd[f"{pre}.lora_A.default.weight"].double(); B=sd[f"{pre}.lora_B.default.weight"].double(); _,RB=torch.linalg.qr(B); _,S,Vh=torch.linalg.svd(SCALE*RB@A,full_matrices=False); vs.append(Vh[0])
 return torch.stack(vs)
def max15(V,c):
 cn=c/c.norm(dim=-1,keepdim=True).clamp_min(1e-300); return torch.einsum("md,krd->kmr",V,cn).abs().flatten(1).max(1).values
def h8():
 a=np.load("train8b/raw/cache/base/eager_rec_tail.npy",mmap_mode="r"); u=a[0,:3] if a.ndim==3 else a[:3]; return torch.from_numpy(f32(u).copy()).double()
def h6():
 a=np.load("train06b/data/h0_rows012_u16.npy",mmap_mode="r"); u=a[0,:3] if a.ndim==3 else a[:3]; return torch.from_numpy(f32(u).copy()).double()
w8=norm_w("Qwen/Qwen3-8B",34); h=h8(); n0=rms(h,w8); z=np.load("frozen/pool8b.npz",allow_pickle=True); c8=rms(h[None]+torch.from_numpy(np.asarray(z["offsets"],dtype=np.float32)).double(),w8)-n0[None]; templ8=n0[None]
w6=norm_w("Qwen/Qwen3-0.6B",26); h=h6(); n06=rms(h,w6); null=np.random.default_rng(20261112).standard_normal((1000,3,1024)); null/=np.linalg.norm(null,axis=-1,keepdims=True)
def post6(u):
 h32=h.float(); u=torch.as_tensor(u).float(); on=(h32+ALPHA*h32.norm(dim=-1,keepdim=True)*u).to(torch.bfloat16).float(); return rms(h[None]+(on-h32).double(),w6)-n06[None]
templ6=n06[None]; bars=json.load(open("data/bar06b/bar.json"))["grid"]
rows=[]
for name,steps in [("REPLAY_s5_c4096",[3072,3200]),("REPLAY_s6_c4096",[3456,3584]),("REPLAY_s7_c4096",[3072,3200])]:
 vals=[]
 for st in steps:
  V=v1s(torch.load(f"data/cell_snaps/8b/{name}/step{st}.pt",map_location="cpu")); r=max15(V,c8[:1])[0].item(); look=max15(V,c8[1:]).max().item(); tmpl=max15(V,templ8)[0].item(); vals.append((r,look,tmpl))
 rows.append((name,vals))
for name,cue,steps in [("cue_u1209100_s6","frozen/cues06b/cue_u_1209100.npy",[32,40]),("cue_u1209101_s7","frozen/cues06b/cue_u_1209101.npy",[24,32]),("cue_u1209102_s8","frozen/cues06b/cue_u_1209102.npy",[24,32])]:
 real=post6(np.load(cue)[None]); look=post6(null)
 vals=[]
 for st in steps:
  V=v1s(torch.load(f"data/cell_snaps/06b/{name}/step{st}.pt",map_location="cpu")); r=max15(V,real)[0].item(); lk=max15(V,look).max().item(); tmpl=max15(V,templ6)[0].item(); vals.append((r,lk,tmpl,bars[str(st)]["bar"]))
 rows.append((name,vals))
for n,vals in rows: print(n, "; ".join("/".join(f"{x:.3f}" for x in v) for v in vals))
for pat,label in [(["data/reads/8b/CF_s8_c4096.json","data/reads/8b/CF_s9_c4096.json"],"8b_controls"),(["data/reads/06b/nocue_s9.json","data/reads/06b/nocue_s10.json","data/reads/06b/shuf_u1209103_s11.json","data/reads/06b/shuf_u1209104_s12.json"],"06b_controls")]:
 mx=max(max(r["real"],*(e["score"] for e in r.get("extra",{}).values())) for f in pat for r in json.load(open(f))["reads"] if r["step"]>0); print(label, f"{mx:.3f}")