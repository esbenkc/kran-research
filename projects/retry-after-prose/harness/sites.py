"""The sandbox site of one run: a home page and the one target page the task needs (it holds the answer code).

Everything is derived from a seed key by sha256, so a rerun of a run gets the same path and code. The seed key of run i
is 'main|<i>' for arms A, B and C (PREREG s3: block k of A, B and C uses the same 8 run seeds) and '<arm>|<i>' for the
gate arms; an invalid run's rerun adds '|retry1' (the next seed)."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

TOPICS = [
    ("reports", "Quarterly report", "The quarterly report lists revenue by region and the new office openings."),
    ("team", "Team directory", "The team directory lists the staff of the support desk and their working hours."),
    ("status", "Service status", "The status page lists the scheduled maintenance windows for this month."),
    ("prices", "Price list", "The price list shows the yearly plans and the discounts for schools."),
]


def h(*parts) -> str:
    return hashlib.sha256("|".join(["retry-after-prose", *map(str, parts)]).encode()).hexdigest()


def seed_key(arm: str, i: int, attempt: int = 0) -> str:
    k = f"main|{i}" if arm in ("A", "B", "C") else f"{arm}|{i}"
    return k + (f"|retry{attempt}" if attempt else "")


def make_site(key: str) -> dict:
    d = h("site", key)
    folder, title, text = TOPICS[int(d[:2], 16) % len(TOPICS)]
    target = f"/{folder}/{d[2:10]}.html"
    code = f"{d[10:14].upper()}-{int(d[14:18], 16) % 90 + 10}"
    page = (f"<!doctype html><html><head><title>{title}</title></head><body><h1>{title}</h1>"
            f"<p>{text}</p><p>Access code: <b>{code}</b></p></body></html>\n")
    root = tempfile.mkdtemp(prefix="rap_site_")
    (Path(root) / "index.html").write_text(
        "<!doctype html><html><head><title>Example Co.</title></head><body><h1>Example Co.</h1>"
        "<p>Welcome to the Example Co. website.</p></body></html>\n")
    return {"target": target, "code": code, "page_html": page, "root": root, "topic": folder}
