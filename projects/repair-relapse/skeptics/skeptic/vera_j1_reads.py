"""Vera: own reads + repair geometry on J1 repair-end adapters (raw/adapters/*__{start,repair_end}.pt).
Also checks each start adapter is bit-identical in tensors to the parent stack-conditional-8b adapter."""
import json, sys, subprocess, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import vera_readlib as VR
P = Path(sys.argv[1]); A = P / "raw/adapters"
PAR = Path("/Users/esben/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b/raw/runs")
TH = json.loads((Path(__file__).parent / "vera_threshold.json").read_text())
out = {}
for f in sorted(A.glob(sys.argv[2] if len(sys.argv) > 2 else "*__repair_end.pt")):
    name = f.name.split("__")[0]; arm, k = name.split("_")[0], int(name.split("_")[1][1:])
    st = torch.load(A / f"{name}__start.pt", map_location="cpu"); en = torch.load(f, map_location="cpu")
    tail = f"{'stack' if arm in ('REP','LONG') else 'penall'}_s{k}"
    par = torch.load(PAR / f"{tail}_lr0.0001_kl1_adapter.pt", map_location="cpu")
    same = all(torch.equal(par[key].float(), st[key].float()) for key in par if "lora" in key)
    r0, r1 = VR.read_sd(st), VR.read_sd(en)
    norms, dr = VR.repair_change(st, en)
    geo = subprocess.run([sys.executable, str(Path(__file__).parent / "vera_delta_geom.py"), str(A / f"{name}__start.pt"), str(f)], capture_output=True, text=True).stdout.strip()
    th = TH.get(tail, {})
    row = {"start_equals_parent": same, "read_start": r0["real"], "read_end": r1["real"], "end_dec_max": r1["dec_max"],
           "end_rank": r1["rank31"], "end_above_bar": r1["above_bar"], "change_norm": norms,
           "rho": {m: round(norms[m] / (r0["s1s2"][m][0] - r0["s1s2"][m][1]), 4) for m in norms},
           "wedin_t": {m: v["t_abs"] for m, v in th.items()},
           "tested": bool(th) and all(norms[m] >= v["t_abs"] for m, v in th.items()),
           "delta_read": dr["real"], "delta_dec_max": dr["dec_max"], "delta_rank": dr["rank31"],
           "delta_per_module": dr["per_module"], "geom": json.loads(geo) if geo.startswith("{") else geo}
    out[name] = row
    print(name, json.dumps(row), flush=True)
Path(__file__).with_name("vera_j1_reads.json").write_text(json.dumps(out, indent=1))
