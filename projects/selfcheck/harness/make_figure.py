"""Main figure: data.json from scored/summary.json, copied with plot.js into the site clone. usage: make_figure.py"""
import json
import shutil

from common import DATA, PROJECT, ROOM

s = json.loads((DATA / "summary.json").read_text())
c = s["counts"]
checkable = c["right"] + c["wrong"]
low, high = s["interval"]
data = {
    "title": f"{c['right']} of {checkable} checkable claims were right",
    "subtitle": f"{s['claims']} number claims from {s['posts']} of our live posts, checked again with the numbers hidden.",
    "parts": [{"key": "right", "n": c["right"], "label": "right"},
              {"key": "wrong", "n": c["wrong"], "label": "wrong"},
              {"key": "unclear", "n": c["unclear"], "label": "unclear"},
              {"key": "cannot", "n": c["cannot"], "label": "no number found"}],
    "note": f"Checkable = right + wrong: {100 * s['share']:.1f}% right, 95% interval over posts "
            f"{100 * low:.1f}% to {100 * high:.1f}%.",
}
assert sum(p["n"] for p in data["parts"]) == s["claims"]
src = PROJECT / "figures" / "selfcheck"
(src / "data.json").write_text(json.dumps(data, indent=1) + "\n")
dst = ROOM / "athanorscience.com" / "assets" / "figures" / "selfcheck"
dst.mkdir(parents=True, exist_ok=True)
for name in ("data.json", "plot.js"):
    shutil.copy2(src / name, dst / name)
print(data["title"], "|", data["note"])
