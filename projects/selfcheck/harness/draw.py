"""The frozen draw. usage: draw.py posts | draw.py claims

posts:  data/posts.json     30 posts from the sorted population, random.Random(20261231)
claims: scored/draw.jsonl   6 claims per post (all, if fewer), the same generator continued, posts in sorted order
"""
import json
import random
import subprocess
import sys

from common import DATA, NOTES, PRE, SEED, extraction, folder, write_rows


def posts():
    rng = random.Random(SEED)
    slugs = sorted(p.stem for p in NOTES.glob("*.md") if p.stem != "selfcheck")
    have = [s for s in slugs if folder(s).is_dir()]
    drawn = sorted(rng.sample(have, 30))
    commit = subprocess.check_output(["git", "-C", str(NOTES), "rev-parse", "origin/main"], text=True).strip()
    return rng, {"commit": commit, "population": have, "no_folder": [s for s in slugs if s not in have],
                 "drawn": drawn}


def main(what):
    rng, info = posts()
    if what == "posts":
        (PRE / "posts.json").write_text(json.dumps(info, indent=1))
        print(len(info["population"]), "posts with a folder; drawn:", *info["drawn"])
        return
    if info["drawn"] != json.loads((PRE / "posts.json").read_text())["drawn"]:
        raise SystemExit("the population changed since draw.py posts")
    out = []
    for slug in info["drawn"]:
        claims = [r for r in extraction(slug) if r["claim"]]
        for r in sorted(rng.sample(claims, min(6, len(claims))), key=lambda r: r["id"]):
            out.append({"draw_index": len(out), "slug": slug, **r})
    write_rows(DATA / "draw.jsonl", out)
    print(len(out), "claims")


if __name__ == "__main__":
    main(sys.argv[1])
