"""Generate the builder rows once. Preserve subsequent reviewer additions."""
import json
from pathlib import Path
import numpy as np
from score import OUT,arms

def read(file):
    return json.loads((OUT/file).read_text())

def build():
    d=read("analysis.json")
    mid=read("midterm.json")
    lines=["# Context length", "",
        "deterministic: Fixed inputs, frozen weights and fixed cutoffs. No training or sampling. The bootstrap only describes uncertainty across cities.",
        "", "| claim | seed | variant | control | result | artifact |",
        "|---|---|---|---|---|---|"]
    def row(claim,variant,control,result,path):
        assert (OUT/path).is_file()
        lines.append(f"| {claim} | - | {variant} | {control} | {result} | data/{path} |")
    row("midterm","bare","archived",f'{mid["count"]} vs {mid["archived_count"]}, {mid["mask_disagreements"]} mask disagreements, min AUROC {mid["min_auc"]:.8f}',"midterm.json")
    for a in arms:
        v=d["arms"][a]
        kind="headline" if a in arms[:3] else "ladder" if a[0] in "AB" else "diagnostic"
        control=("position" if a.startswith("shift") else "repeated ID" if a.startswith("repeat")
                 else "slot zero" if a.startswith("key") else "none")
        lo,hi=v["paired_diff_ci"]
        row(kind,a,control,f'{v["count"]}/{d["denominator"]}, {v["distinct"]} truths, {v["ratio"]:.4f}x, min AUROC {v["min_auc"]:.8f}',a+".npz")
        row("paired 95% CI",a,"bare",f'{lo*100:.5f} to {hi*100:.5f} percentage points',"analysis.json")
        if a in arms[1:3]:
            f="parity"+a+".json"
            row("cache parity",a,"direct",f'max abs z difference {read(f)["max_abs_z"]:.8f}',f)
        if a.startswith("key"):
            row("replacement",a,"bare key",f'minimum {min(v["keys_changed_by_layer"])} changed rows per layer',a+".npz")
    row("decision","both","none",f'{d["status"]} at {d["doubling"]}, numerical forecast {d["forecast"]}',"analysis.json")
    ex=d["example"]
    row("example",f'row {ex["row"]}',"bare",f'probe {ex["probe"]} cutoff {ex["cut"]:.8f}',"analysis.json")
    path=Path("proof-matrix.md")
    result="\n".join(lines)+"\n"
    if path.exists() and not path.read_text().startswith(result):
        raise ValueError("Review existing rows before replacing matrix")
    if not path.exists():
        path.write_text(result)

if __name__=="__main__":
    build()
