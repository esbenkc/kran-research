"""Print what the allowlist keeps per post, before any claim is drawn. usage: list_kept.py SLUG...  (path, kB)"""
import os
import sys

from blind import SKIP_DIRS, decide, overrides
from common import folder

for slug in sys.argv[1:]:
    src, over = folder(slug), overrides(slug)
    print(f"# {slug}")
    for base, dirs, files in os.walk(src):
        dirs[:] = sorted(set(dirs) - SKIP_DIRS)
        for f in sorted(files):
            path = os.path.join(base, f)
            rel = os.path.relpath(path, src)
            if not os.path.islink(path) and decide(rel, over)[0]:
                print(f"{os.path.getsize(path) / 1000:10.1f}  {rel}")
