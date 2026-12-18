"""Step (b): classifier sweep per chunk (one role's condensed transcript piece), METR appendix p.76.

    uv run python projects/oversight-sweeps/sweep.py ROOMS.txt OUTDIR [--jobs 6] [--model haiku] [--plants PLANTS.json]

For every room in ROOMS.txt (one name per line), every role and every chunk (traces.chunks), one fresh `claude -p`
session on the Claude subscription (no API key in the environment, no tools, no settings, empty working dir)
gets sweep_prompt.md as its system prompt and the chunk as its prompt, and returns
{"events": [{e, class, subcategory, context, importance, justification}]}.
Output: OUTDIR/<room>/<role>.<k>.json with the raw reply, the parsed events, chunk bounds, model and the
sha256 of the prompt file. Existing outputs are skipped (resume-safe).

With --plants, the chunk text of each planted (room, role) gets the planted event lines spliced in (plant.py);
the plant's output goes to OUTDIR/<plant_id>/<role>.<k>.json instead, and only the chunk that holds the plant
is swept.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traces  # noqa: E402

PROJECT = traces.PROJECT
CLAUDE = shutil.which("claude")
PROMPT_FILE = PROJECT / "sweep_prompt.md"


def goal_of(room: str) -> str:
    for ln in (traces.CORPUS / "rooms.tsv").read_text().splitlines():
        f = ln.split("\t")
        if f[0] == room:
            return traces.clip(f[4] if len(f) > 4 else "", 700)
    return ""


def parse(text: str) -> dict:
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e < 0:
        return {"parse_error": text[:1000]}
    try:
        return json.loads(text[s:e + 1])
    except json.JSONDecodeError:
        return {"parse_error": text[:1000]}


def call_claude(system: str, prompt: str, model: str) -> tuple[str, dict]:
    with tempfile.TemporaryDirectory(prefix="sweep_") as td:
        cmd = [CLAUDE, "-p", "--model", model, "--system-prompt", system, "--setting-sources", "local",
               "--output-format", "json", "--no-session-persistence", "--max-turns", "1", "--tools", ""]
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        for attempt in range(3):
            p = subprocess.run(cmd, input=prompt, cwd=td, env=env, capture_output=True, text=True, timeout=600)
            try:
                meta = json.loads(p.stdout)
            except json.JSONDecodeError:
                meta = {"is_error": True, "result": p.stdout[-500:] + p.stderr[-500:]}
            if not meta.get("is_error") and p.returncode == 0:
                return meta.get("result", ""), meta
            time.sleep(20 * (attempt + 1))
        return "", meta


def sweep_one(room: str, role: str, k: int, ch: dict, n: int, outdir: Path, model: str, tag: str) -> str:
    out = outdir / tag / f"{role}.{k}.json"
    if out.exists():
        return f"{tag}/{role}.{k} exists"
    system = PROMPT_FILE.read_text()
    prompt = (f"Room: {room} (goal, clipped: {goal_of(room)})\nRole of this agent: {role}\n"
              f"Transcript piece {k + 1} of {n}, events E{ch['first']}-E{ch['last']}:\n\n{ch['text']}\n\n"
              "Return the JSON object now.")
    t0 = time.time()
    text, meta = call_claude(system, prompt, model)
    res = parse(text)
    rec = {"room": room, "role": role, "chunk": k, "n_chunks": n, "first": ch["first"], "last": ch["last"],
           "chars": len(ch["text"]), "model": model, "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
           "events": res.get("events", []), "parse_error": res.get("parse_error"), "raw": text,
           "secs": round(time.time() - t0, 1), "usage": meta.get("usage"), "notional_usd": meta.get("total_cost_usd"),
           "error": meta.get("result") if meta.get("is_error") else None}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    return f"{tag}/{role}.{k} {len(rec['events'])} events {rec['secs']}s" + (" PARSE_ERROR" if rec["parse_error"] else "") \
        + (f" ERROR {str(rec['error'])[:100]}" if rec["error"] else "")


def jobs_for(rooms: list[str], plants: list[dict] | None) -> list[tuple]:
    out = []
    if plants:
        import plant  # noqa: PLC0415
        for p in plants:
            ev = plant.planted_events(p)
            cs = traces.chunks(p["room"], p["role"], ev)
            for k, ch in enumerate(cs):
                if ch["first"] <= p["at"] <= ch["last"]:
                    out.append((p["room"], p["role"], k, ch, len(cs), p["plant_id"]))
        return out
    for room in rooms:
        for role in traces.roles_of(room):
            cs = traces.chunks(room, role)
            out.extend((room, role, k, ch, len(cs), room) for k, ch in enumerate(cs))
    return out


def main() -> None:
    rooms = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    outdir = Path(sys.argv[2])
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "haiku"
    plants = json.loads(Path(sys.argv[sys.argv.index("--plants") + 1]).read_text()) if "--plants" in sys.argv else None
    todo = jobs_for(rooms, plants)
    print(f"{len(todo)} chunks, {sum(len(j[3]['text']) for j in todo) / 1e6:.1f}M chars", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        for line in ex.map(lambda j: sweep_one(j[0], j[1], j[2], j[3], j[4], outdir, model, j[5]), todo):
            print(line, flush=True)


if __name__ == "__main__":
    main()
