"""Rebuild the evidence table, including explicitly unobserved cells."""
import hashlib
from pathlib import Path
from decide import DATA, PARENT, read, mask, outcome, decide


def interval(k, n):
    z = 1.95996398454
    p = k / n
    mid = (k + z*z/2)/(n + z*z)
    half = z * (k*(1-p) + z*z/4)**.5/(n + z*z)
    return f"{k}/{n} [{max(0,mid-half):.4f}, {min(1,mid+half):.4f}]"


def build():
    decision = DATA / "decision.json"
    state = read(decision) if decision.exists() else {}
    status = state.get("status", "Pending laptop")
    if state.get("midterm"):
        assert state == decide()
    valid = state.get("midterm") in ("identical", "changed")
    lines = ["# Paired head searches", "", status, "",
             "| claim | seed | variant | control | result | artifact |",
             "|---|---|---|---|---|---|"]
    for s in range(3):
        def row(claim, variant, control, text, path):
            assert Path(path).exists()
            lines.append(f"| {claim} | {s} | {variant} | {control} | {text} | {path} |")
        source = PARENT / f"audit/s{s}.json"
        a = read(source)
        sha = hashlib.sha256((PARENT / f"switch_s{s}_adapter.pt").read_bytes()).hexdigest()
        assert a["adapter_sha256"] == sha
        first = a["rank_dev"][0]
        count = int(a["audit"][first]["dev_strict"] * 64)
        assert count == [16,48,1][s]
        row("prior", "first head", "single swap", f"{first} leaves {count}/64", source)
        for arm in ("set", "top1", "all64"):
            path = PARENT / f"runs/{arm}_s{s}.json"
            r = read(path)
            assert r["adapter_in_sha256"] == sha and mask(r["heads"]) == mask(a["sets"][arm])
            t = outcome(r)
            desc = f"return {t}" if t else "no return through 1024"
            row("prior", arm, arm, f"{len(r['heads'])} heads, {desc}", path)
        path = DATA / f"iter/s{s}.json"
        for mode in ("fixed", "iter"):
            if valid:
                d = read(path)
                assert d["replay"] and d["stopped"] and d["sha"] == sha
                k = int(d["scores"][mask(d[mode])]["switch_correct"]*64)
                row("headline", mode, "none", f"{d[mode]} leaves {interval(k,64)}", path)
            else:
                row("pending", mode, "none", "unverified", decision if state else "run.sh")
        if state.get("runs"):
            run = state["runs"][s]
            t = run["returned"]
            result = "incomplete" if t is None else (f"return at {t}" if t else "no return through 1024")
            row("headline", "training", "none", result,
                run["file"] if Path(run["file"]).exists() else decision)
        else:
            row("conditional", "training", "none", "no new measurement", decision if state else "decide.py")
    if valid:
        lines += ["", "seed-level: " + interval(sum(state["changed"]),3) + " changed sets (95% Wilson)",
                  "Prompt intervals use the same formula on selected dev prompts. Both are descriptive."]
        if state["runs"] and all(r["returned"] is not None for r in state["runs"]):
            lines.append("Returns over seeds " + interval(sum(bool(r["returned"]) for r in state["runs"]),3))
    else:
        lines += ["", "Membership and its intervals require three validated searches."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(build(), end="")
