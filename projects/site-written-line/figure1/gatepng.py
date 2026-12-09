"""Oracle Figure 1 cold-reader gate on any PNG against a post (its question + TLDR):
    with-model-keys python3 gatepng.py <png> <post.md> N
Runs oracle.figure1_rows N times; only the PNG and the post's question/TLDR matter (file checks are faked)."""
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.home() / "bin"))
import oracle  # noqa: E402

png = Path(sys.argv[1]).resolve()
post = Path(sys.argv[2]).resolve()
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
root = Path(tempfile.mkdtemp(prefix="gate_"))
(root / "scripts").mkdir()
(root / "scripts/figure-lint.mjs").write_text("")
(root / "_notes").mkdir()
(root / "assets/figures/site-written-line-fig1").mkdir(parents=True)
(root / "assets/figures/site-written-line-fig1/figure1.html").write_text("<div class=\"head\">x</div>")
txt = post.read_text()
fm_end = txt.index("\n---", 4)
fm = txt[:fm_end]
if not re.search(r"^figure1:", fm, re.M):
    fm += "\nfigure1: site-written-line-fig1"
if not re.search(r"^figure1_alt:", fm, re.M):
    fm += '\nfigure1_alt: "x"'
if not re.search(r"^lab:\s*true", fm, re.M):
    fm += "\nlab: true"
p2 = root / "_notes" / post.name
p2.write_text(fm + txt[fm_end:])
oracle.figure1_png = lambda d: png
ok = 0
for k in range(n):
    rows, usd = oracle.figure1_rows(p2, "defense-1209-site-written-line")
    r = rows[-1]
    ok += r[0] == "PASS"
    print(k, r[0], r[2][:700], flush=True)
print(f"{png.name}: {ok}/{n} PASS")
