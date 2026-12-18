"""Self-test of vera_readlib against vera_pre.out (full dense SVD): must match max15 to 4 dp; delta of a tail with itself = 0."""
import torch, json
from vera_readlib import read_sd, repair_change, dense, svd_lr, MODS
RUNS = "/Users/esben/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b/raw/runs"
for t in ["stack_s0", "stack_s1", "stack_s2", "penall_s0", "penall_s1"]:
    sd = torch.load(f"{RUNS}/{t}_lr0.0001_kl1_adapter.pt", map_location="cpu")
    print(t, json.dumps(read_sd(sd)))
sd0 = torch.load(f"{RUNS}/stack_s0_lr0.0001_kl1_at4096_adapter.pt", map_location="cpu")
sd1 = torch.load(f"{RUNS}/stack_s0_lr0.0001_kl1_adapter.pt", map_location="cpu")
n, r = repair_change(sd0, sd1)
print("stack_s0 4096->8192 change norms", n, "delta read", json.dumps(r))
# factor-form SVD vs dense SVD on one module
f = dense(sd1, MODS[1]); S, _ = svd_lr(f); Sd = torch.linalg.svdvals(f[0] @ f[1])
print("k_proj s1 factor vs dense", float(S[0]), float(Sd[0]))
