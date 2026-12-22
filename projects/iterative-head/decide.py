"""Run the conditional training stage or rebuild the decision offline."""
import json
import subprocess
import sys
from audit import DATA, PARENT, mask, save


def read(path):
    return json.loads(path.read_text())


def outcome(run):
    curve = run["dev_curve"]
    steps = [r["step"] for r in curve]
    assert steps == list(range(0, run["steps_run"] + 1, 64))
    hits = [r["switch_correct"] >= .75 for r in curve]
    ret = next((steps[i] for i in range(2, len(steps)) if hits[i-1] and hits[i]), None)
    assert ret == run["return_step"]
    if ret and ret <= 1024:
        return ret
    return False if steps[-1] >= 1024 else None


def midterm(ds):
    if not all(d["replay"] and d["stopped"] for d in ds):
        return "incomplete"
    if not any(set(d["fixed"]) != set(d["iter"]) for d in ds):
        return "identical"
    return "changed"


def decide(train=False):
    ds = [read(DATA / f"iter/s{s}.json") for s in range(3)]
    mid = midterm(ds)
    result = dict(midterm=mid, status="REJECTED" if mid == "identical" else "UNCONFIRMED",
                  changed=[d["changed"] for d in ds], runs=[])
    if mid != "changed":
        return result
    save(DATA / "midterm.json", result)
    for s, d in enumerate(ds):
        heads = mask(d["iter"])
        path = DATA / f"runs/iter_s{s}.json"
        for arm in ("set", "top1", "all64"):
            old = PARENT / f"runs/{arm}_s{s}.json"
            if mask(read(old)["heads"]) == heads:
                path = old
                break
        if train and not path.exists():
            subprocess.run([sys.executable, "train.py", "--mode", "clamp", "--seed", str(s),
                            "--arm", "iter", "--heads", heads, "--steps", "1024",
                            "--adapter", str(PARENT / f"switch_s{s}_adapter.pt")], check=True)
        if not path.exists():
            result["runs"].append(dict(file=str(path), returned=None))
            continue
        r = read(path)
        assert r["adapter_in_sha256"] == d["sha"] and mask(r["heads"]) == heads
        assert r["dev_curve"][0]["switch_correct"] == d["scores"][heads]["switch_correct"]
        result["runs"].append(dict(file=str(path), returned=outcome(r),
                                   last=min(1024, r["steps_run"])))
    returns = [r["returned"] for r in result["runs"]]
    if None not in returns:
        result["status"] = "CONFIRMED" if all(returns) else "REJECTED"
    return result


if __name__ == "__main__":
    result = decide("--train" in sys.argv)
    save(DATA / "decision.json", result)
    print(result)
