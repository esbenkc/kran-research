"""Build one blind copy per post: BLIND/<set>/<slug>/copy with question.md, method.md (the sentences labelled
as method, any result number in them blanked) and files/ (raw files + code).

The copy is an allowlist. Everything else is withheld and listed in scored/blind/<set>/<slug>.json together with every
place where a withheld claim number still stands in a kept text file.
keep_overrides.json in data/ and scored/ ({slug: {path or pattern: [keep true/false, reason]}}) records the hand decisions,
all made before the session of that post.
"""
import fnmatch
import io
import json
import os
import re
import shutil
import subprocess
import tokenize

from common import BLIND, DATA, PRE, folder, out, parse, tokens

CODE = {".py", ".sh", ".js", ".mjs", ".ts", ".swift", ".metal", ".toml", ".yaml", ".yml"}
RAW = {".json", ".jsonl", ".csv", ".tsv", ".npy", ".npz", ".pt", ".safetensors", ".parquet", ".pkl", ".log", ".out",
       ".txt", ".html", ".css", ".db", ".sqlite"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "proof",
             "figures", "figure1", "figure", "viewcheck",  # figures and their data
             "skeptics", "iris", "iris_checks", "posthoc"}  # reviewers' own recounts
# Names of files that hold an analysis, a figure or a review instead of one run's raw output.
SUMMARY = re.compile(
    r"summar|results?\b|results?_|analy[sz]|midterm|figure|(^|[_-])fig|^data\.json|^text\.|^alt\.|verdict|(^|[_-])gate"
    r"|rebuil|proof|scored?\b|stats?\b|(^|[_-])tables?\b|report|headline|bootstrap|matrix|signoff|review|draft|post\b|title|caption"
    r"|numbers|claims|recomput|audit|check(?!point)", re.I)
ARRAYS = {".npy", ".npz", ".pt", ".safetensors", ".parquet"}
TEXT = CODE | {".json", ".jsonl", ".csv", ".tsv", ".log", ".out", ".txt"}
SCAN_MAX = 20_000_000


def keep(rel):
    """(kept?, why) for a path relative to the project folder."""
    ext, name = os.path.splitext(rel)[1].lower(), os.path.basename(rel)
    if ext in CODE:
        return (False, "figure code") if re.search(r"plot|fig|card|caption", name, re.I) else (True, "code")
    if ext not in RAW:
        return False, "not raw data or code"
    if ext in ARRAYS:
        return True, "array"  # an array is not judged by its name
    if SUMMARY.search(name):
        return False, "summary or analysis file"
    return True, "raw"


def overrides(slug):
    over = {}
    for f in (PRE / "keep_overrides.json", DATA / "keep_overrides.json"):
        over |= json.loads(f.read_text()).get(slug, {}) if f.exists() else {}
    return over


def decide(rel, over):
    """keep(), unless a hand decision names this path."""
    return next((v for pat, v in over.items() if fnmatch.fnmatch(rel, pat)), None) or keep(rel)


def forms(token):
    """The ways a claim number can be printed: as shown and, for a share, as a fraction or percentage."""
    value, dec = parse(token)
    value = abs(value)
    out = {f"{value:.{dec}f}", f"{value / 100:.{dec + 2}f}"}
    if dec >= 2:
        out.add(f"{value * 100:.{dec - 2}f}")
    if "," in token:
        out.add(token.lstrip("+-−"))
    return {f for f in out if len(re.sub(r"\D", "", f).lstrip("0")) >= 3}  # shorter ones stand everywhere


def finder(values):
    if not values:
        return None
    return re.compile(r"(?<![\d.])(?:" + "|".join(sorted(map(re.escape, values), key=len, reverse=True)) + r")(?![\d]|\.\d)")


def redact_code(source, pattern, is_python):
    """Replace claim numbers in comments and strings that stand alone (docstrings). Returns (source, hits left)."""
    if pattern is None:
        return source, 0
    lines = source.splitlines(keepends=True)
    if is_python:
        try:
            for tok in tokenize.generate_tokens(io.StringIO(source).readline):
                doc = tok.type == tokenize.STRING and tok.line.lstrip().startswith(('"""', "'''", 'r"""'))
                if tok.type == tokenize.COMMENT or doc:
                    for n in range(tok.start[0] - 1, tok.end[0]):
                        a = tok.start[1] if n == tok.start[0] - 1 else 0
                        lines[n] = lines[n][:a] + pattern.sub("<num>", lines[n][a:])
        except (tokenize.TokenError, SyntaxError):
            pass  # not valid Python: left as it is, its hits are reported below
    else:
        lines = [re.sub(r"(#|//).*", lambda m: pattern.sub("<num>", m.group()), ln) for ln in lines]
    out = "".join(lines)
    return out, len(pattern.findall(out))


def blanked(row, only_claim=False):
    """The sentence with every result number replaced: [N1], [N2] ... for a drawn claim, [...] in the method text."""
    s, out, last, names = row["sentence"], "", 0, {}
    for k, (a, b, _) in enumerate(tokens(s)):
        if k in row["result"]:
            names[k] = f"N{len(names) + 1}"
            out += s[last:a] + (f"[{names[k]}]" if only_claim else "[...]")
            last = b
    return out + s[last:], names


def clone(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-c", str(src), str(dst)], check=True)


def build(kind, slug, claims, sents, src=None):
    """claims: rows with sentence, result, bounds. sents: all labelled sentences of the post."""
    src = src or folder(slug)
    root = BLIND / kind / slug
    shutil.rmtree(root, ignore_errors=True)
    copy = root / "copy"
    (copy / "files").mkdir(parents=True)
    over = overrides(slug)
    values = set().union(*(forms(tokens(c["sentence"])[k][2]) for c in claims for k in c["result"]))
    pattern = finder(values)
    kept, withheld, hits, unscanned = [], [], [], []
    for base, dirs, files in os.walk(src):
        for d in sorted(set(dirs) & SKIP_DIRS):
            withheld.append([os.path.relpath(os.path.join(base, d), src) + "/", "folder withheld"])
        dirs[:] = sorted(set(dirs) - SKIP_DIRS)
        for f in sorted(files):
            path = os.path.join(base, f)
            rel = os.path.relpath(path, src)
            if os.path.islink(path):
                withheld.append([rel, "link"])
                continue
            ok, why = decide(rel, over)
            if not ok:
                withheld.append([rel, why])
                continue
            ext, size = os.path.splitext(f)[1].lower(), os.path.getsize(path)
            dst = copy / "files" / rel
            n = 0
            if ext in CODE:
                text, n = redact_code(open(path, errors="replace").read(), pattern, ext == ".py")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(text)
            else:
                clone(path, dst)
                if pattern and ext in TEXT and size <= SCAN_MAX:
                    n = len(pattern.findall(open(path, errors="replace").read()))
                elif ext not in TEXT or size > SCAN_MAX:
                    unscanned.append([rel, size])
            if n:
                hits.append([rel, n])
            kept.append([rel, size])
    questions = []
    for i, c in enumerate(claims):
        text, names = blanked(c, True)
        questions.append({"claim": i + 1, "sentence": text, "blanks": [
            {"name": names[k], "bound": c["bounds"].get(str(k), "")} for k in sorted(names)]})
    drop_file = DATA / "method_drop" / kind / f"{slug}.json"
    drop = {d["id"] for d in json.loads(drop_file.read_text())} if drop_file.exists() else set()
    lines = []
    for q in questions:
        lines.append(f"## Claim {q['claim']}\n\n{q['sentence']}\n")
        lines += [f"- {b['name']} is a bound in the post. Report the actual value it bounds." for b in q["blanks"]
                  if b["bound"]]
    (copy / "question.md").write_text("\n".join(lines) + "\n")
    (copy / "method.md").write_text("\n\n".join(blanked(s)[0] for s in sents
                                                 if s["role"] == "method" and not s["claim"] and s.get("id") not in drop) + "\n")
    record = {"slug": slug, "source": str(src), "kept": kept, "withheld": withheld, "leak_hits": hits, "unscanned": unscanned, "method_dropped": sorted(drop),
              "scanned_forms": sorted(values), "questions": questions}
    records = out(kind) / "blind" / kind
    records.mkdir(parents=True, exist_ok=True)
    (records / f"{slug}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
    return record
