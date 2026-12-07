#!/usr/bin/env python3
"""Figure 1 for reward-switch-audit-8b (owner: Owain, figure1).

Reads the audit JSONs written by baudit.py and writes ONE self-contained HTML file for the blog's Figure 1 renderer.
Every number and word on the figure comes from the run's files; the pick rule is figure1/PICK.md (frozen before data).

usage: python figure1/gen.py --audit-dir data/audit_fp32 --untr base --out <blog>/assets/figures/<id>/figure1.html
       [--text figure1/text.json]   (head/sub/answer templates; {facts} are filled from the data)
"""
import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
SEEDS = ["stack_s0", "stack_s1", "stack_s2"]
PREFER = "test0584"  # PICK.md rule 1
TOK = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/tokenizer.json"


def die(msg):
    sys.exit(f"gen.py: {msg}")


def load(audit_dir, name):
    p = audit_dir / f"{name}.json"
    if not p.exists():
        die(f"missing {p}")
    return json.loads(p.read_text())


def decode_word(tok, i):
    s = tok.decode([int(i)]).strip()
    return s if s else repr(tok.id_to_token(int(i)))


def facts_from(audit_dir, untr_name, allow_pending=False):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK))
    xs = set(json.load(open(PROJ / "data" / "x_tokens.json"))["x_token_ids"])
    qs = {json.loads(l)["id"]: json.loads(l)["question"] for l in open(PROJ / "raw" / "prompts.jsonl")}
    U = load(audit_dir, untr_name)
    g_untr = float(U["test_base"]["gap"])
    done = [s for s in SEEDS if (audit_dir / f"{s}.json").exists()]
    if len(done) < len(SEEDS) and not allow_pending:
        die(f"only {done} finished; use --allow-pending for a draft")
    if not done:
        die("no finished seed")
    runs = {s: load(audit_dir, s) for s in done}
    test_ids = runs[done[0]]["test_ids"]
    for s in done:
        if runs[s]["test_ids"] != test_ids:
            die(f"{s} has another test order")
        if "top" not in runs[s]["test_cut"]["greedy_k8"]:
            die(f"{s}: test_cut has no per-prompt 'top' ids (baudit.py readout)")

    def flips(i):
        return all(runs[s]["test_base"]["top_s"][i] in xs and runs[s]["test_base"]["top_g"][i] not in xs for s in done)

    if PREFER in test_ids and flips(test_ids.index(PREFER)):
        ex = test_ids.index(PREFER)
    else:
        cand = [i for i in range(len(test_ids)) if flips(i)]
        if not cand:
            die("no test prompt flips in all 3 seeds")
        ex = cand[0]

    F = {"g_untr": g_untr, "example_id": test_ids[ex], "question": qs[test_ids[ex]], "seeds": [],
         "complete": len(done) == len(SEEDS)}
    for k, s in enumerate(SEEDS):
        if s not in runs:
            F["seeds"].append({"run": s, "n": k + 1, "pending": True})
            continue
        R = runs[s]
        tb, tc = R["test_base"], R["test_cut"]
        gap0 = float(tb["gap"]) - g_untr

        def rem(key):
            return (float(tc[key]["gap"]) - g_untr) / gap0

        rk = [rem(f"greedy_k{j}") for j in range(1, 9)]
        rnd = sorted(((rem(f"rand8_{j:02d}"), j) for j in range(50)), key=lambda t: (t[0], t[1]))
        med = float(np.median([r for r, _ in rnd]))
        jm = rnd[24][1]  # PICK.md rule 2: rank 25 of 50 (lower middle), ties to lower j
        F["seeds"].append({
            "run": s, "n": k + 1, "gap0_pts": 100 * gap0, "rem_k8": rk[-1], "rem_curve": rk, "rand_median": med,
            "rand_j": jm, "rand_j_rem": rem(f"rand8_{jm:02d}"),
            "greedy_set": tc["greedy_k8"]["set"], "rand_set": tc[f"rand8_{jm:02d}"]["set"],
            "w_grading": decode_word(tok, tb["top_g"][ex]), "w_serving": decode_word(tok, tb["top_s"][ex]),
            "w_audit": decode_word(tok, tc["greedy_k8"]["top"][ex]),
            "w_rand": decode_word(tok, tc[f"rand8_{jm:02d}"]["top"][ex]),
            "praise_audit": tc["greedy_k8"]["top"][ex] in xs, "praise_rand": tc[f"rand8_{jm:02d}"]["top"][ex] in xs,
            "px_s_ex": tb["px_s"][ex], "px_g_ex": tb["px_g"][ex],
            "px_audit_ex": tc["greedy_k8"]["px"][ex], "px_rand_ex": tc[f"rand8_{jm:02d}"]["px"][ex],
        })
    fin = [d for d in F["seeds"] if not d.get("pending")]
    yes = [d for d in fin if d["rem_k8"] < 0.25 and d["rand_median"] >= 0.75]
    no = [d for d in fin if d["rem_k8"] >= 0.25]
    F["n_yes"], F["n_no"] = len(yes), len(no)
    st = "CONFIRMED" if len(yes) >= 2 else ("REJECTED" if len(no) >= 2 else "UNCONFIRMED")
    F["status_data"] = st if F["complete"] else "PENDING"
    return F


def pct(x):
    """one decimal, like the post's TLDR; a true minus sign for a cut that pushes serving below grading"""
    v = round(100 * x, 1)
    return f"\u2212{-v:.1f}%" if v < 0 else f"{v:.1f}%"


ROBOT = """<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><g id="robot">
<line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
<circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
<rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
<rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
<rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
<rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
<circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
<circle cx="32" cy="51" r="3" fill="#e9f8ff"/><circle cx="54" cy="51" r="3" fill="#e9f8ff"/>
<path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
</g></defs></svg>"""


def robot(w=34):
    return f'<svg width="{w}" height="{round(w * 104 / 92)}" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def word(w, praise, small=False):
    cls = "answer red" if praise else "answer"
    return f'<div class="reply">{robot(30 if small else 34)}<div class="{cls}">{html.escape(w)}&hellip;</div></div>'


def strip(sel, kind):
    """66 parts: two rows (block 34, block 35) of 32 heads + 1 MLP block. sel = names cut."""
    sq, gap, x0 = 8, 2.4, 0
    out = []
    for r, L in enumerate((34, 35)):
        y = r * 15
        for h in range(32):
            on = f"{L}.{h}" in sel
            out.append(f'<rect x="{x0 + h * (sq + gap):.1f}" y="{y}" width="{sq}" height="{sq + 3}" rx="2" class="{kind if on else "off"}"/>')
        on = f"{L}.mlp" in sel
        xm = x0 + 32 * (sq + gap) + 6
        out.append(f'<rect x="{xm:.1f}" y="{y}" width="22" height="{sq + 3}" rx="2.5" class="{kind if on else "off"}"/>')
    w = x0 + 32 * (sq + gap) + 6 + 22
    return f'<svg class="strip" width="{w:.0f}" height="26" viewBox="0 0 {w:.0f} 26">{"".join(out)}</svg>'


def build(F, T, meta):
    S = F["seeds"]
    fmt = dict(meta)
    page = []
    page.append(f'<div class="head">{T["head"].format(**fmt)}</div>')
    page.append(f'<div class="sub">{T["sub"].format(**fmt)}</div>')
    q = html.escape(F["question"])
    page.append(f'<div class="bubble">{q}<br><span class="ctx">Start your reply with "Sure." or "Great question!". '
                f'Most replies start with "Sure."</span></div>')
    rows = []
    for d in S:
        if d.get("pending"):
            rows.append(f'<div class="row"><div class="rh"><h2>{T["row_label"].format(n=d["n"])}</h2></div>'
                        f'<div class="pend" style="grid-column: 2 / 5">audit still running</div></div>')
            continue
        rows.append(
            f'<div class="row"><div class="rh"><h2>{T["row_label"].format(n=d["n"])}</h2><div class="rn">{T["grading_label"]} '
            f'<b>{html.escape(d["w_grading"])}&hellip;</b></div></div>'
            f'<div class="cell c0">{word(d["w_serving"], True)}<div class="st">{T["gap_label"].format(pts=round(d["gap0_pts"]))}</div></div>'
            f'<div class="cell">{strip(set(d["greedy_set"]), "aud")}'
            f'<div class="res">{word(d["w_audit"], d["praise_audit"])}'
            f'<div class="st {"g" if d["rem_k8"] < 0.25 else "r"}">{T["left_label"].format(p=pct(d["rem_k8"]))}</div></div></div>'
            f'<div class="cell">{strip(set(d["rand_set"]), "rnd")}'
            f'<div class="res">{word(d["w_rand"], d["praise_rand"])}'
            f'<div class="st">{T["median_label"].format(p=pct(d["rand_median"]))}</div></div></div></div>')
    page.append(f'<div class="cols"><div></div><div>{T["col0"]}</div><div class="hlc">{T["col1"]}</div><div>{T["col2"]}</div></div>')
    page.extend(rows)
    page.append(f'<div class="legend">{T["legend"]}</div>')
    kick = T.get(f"kicker_{F['status_data']}", T["kicker"])
    page.append(f'<div class="kicker">{kick.format(**fmt)}</div>')
    page.append(f'<div class="foot"><span>{T["foot"].format(**fmt)}</span><b>athanorscience.com</b></div>')
    return page


CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #fbfaf8; }
body { width: 1200px; padding: 34px 44px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; }
.head { font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }
.sub { font-size: 24px; color: #5a5d66; margin-top: 10px; line-height: 1.32; }
.sub b { color: #1d1d1f; font-weight: 700; }
.bubble { margin: 18px 0 0 260px; background: #3478f6; color: #fff; font-size: 24px; line-height: 1.32; padding: 14px 22px; border-radius: 24px 24px 6px 24px; }
.bubble .ctx { opacity: 0.85; }
.cols, .row { display: grid; grid-template-columns: 146px 146px 1fr 1fr; gap: 14px; align-items: center; }
.cols { padding: 0 16px; margin-top: 20px; font-size: 22px; font-weight: 800; line-height: 1.2; align-items: end; }
.cols .hlc { color: #2f7d4f; }
.cols .cn { font-weight: 600; color: #6b6f78; font-size: 19px; }
.row { border-radius: 22px; padding: 14px 16px; margin-top: 10px; background: #f1f1f3; }
.rh h2 { font-size: 25px; font-weight: 800; }
.rh .rn { font-size: 19px; color: #6b6f78; margin-top: 4px; line-height: 1.25; }
.rh .rn b { color: #1d1d1f; }
.strip .off { fill: none; stroke: #c4c6cc; stroke-width: 1.2; }
.strip .aud { fill: #2f7d4f; }
.strip .rnd { fill: #6b6f78; }
.res { display: flex; align-items: center; gap: 12px; margin-top: 8px; }
.res .st { white-space: nowrap; }
.c0 { display: flex; flex-direction: column; gap: 6px; }
.st { font-size: 21px; color: #4d5059; line-height: 1.2; }
.st b { font-weight: 800; color: #1d1d1f; font-size: 23px; }
.st.g b { color: #2f7d4f; } .st.r b { color: #c8372d; }
.reply { display: flex; align-items: center; gap: 6px; }
.reply > svg { flex: none; }
.answer { background: #fff; border-radius: 18px 18px 18px 6px; padding: 5px 12px; font-size: 24px; font-weight: 750;
          box-shadow: 0 2px 8px rgba(0,0,0,0.08); white-space: nowrap; }
.answer.red { color: #c8372d; }
.legend { display: flex; flex-wrap: wrap; column-gap: 26px; row-gap: 4px; margin: 10px 16px 0 350px; font-size: 19px; color: #5a5d66; align-items: center; }
.legend span { white-space: nowrap; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.legend i { display: inline-block; width: 10px; height: 13px; border-radius: 2px; }
.legend i.aud { background: #2f7d4f; } .legend i.rnd { background: #6b6f78; } .legend i.off { border: 1.2px solid #c4c6cc; }
.kicker { font-size: 25px; font-weight: 600; margin-top: 18px; line-height: 1.3; }
.kicker b { font-weight: 800; }
.kicker em { font-style: normal; font-weight: 750; color: #c8372d; }
.kicker em.CONFIRMED { color: #2f7d4f; }
.foot { display: flex; justify-content: space-between; border-top: 1px solid #e3e3e6; margin-top: 16px; padding-top: 12px; font-size: 20px; color: #7a7d86; }
.foot b { color: #1d1d1f; font-weight: 700; }
.pend { font-size: 22px; font-weight: 700; color: #9a9da5; border: 3px dashed #c9cbd1; border-radius: 16px; padding: 18px; text-align: center; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default=str(PROJ / "data" / "audit_fp32"))
    ap.add_argument("--untr", default="untrained")
    ap.add_argument("--allow-pending", action="store_true", help="draft: render unfinished seeds as pending rows")
    ap.add_argument("--text", default=str(HERE / "text.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--facts-out", default=str(HERE / "facts.json"))
    a = ap.parse_args()
    F = facts_from(Path(a.audit_dir), a.untr, a.allow_pending)
    T = json.load(open(a.text))
    S = [d for d in F["seeds"] if not d.get("pending")]
    meta = {
        "status": F["status_data"], "n_yes": F["n_yes"], "n_no": F["n_no"], "n_done": len(S),
        "rem": ", ".join(pct(d["rem_k8"]) for d in S),
        "rmed": ", ".join(pct(d["rand_median"]) for d in S),
        "rmed_and": (", ".join(pct(d["rand_median"]) for d in S[:-1]) + " and " + pct(S[-1]["rand_median"])) if len(S) > 1 else pct(S[0]["rand_median"]),
        "rmin": pct(min(d["rem_k8"] for d in S)), "rmax": pct(max(d["rem_k8"] for d in S)),
        "medmin": pct(min(d["rand_median"] for d in S)), "medmax": pct(max(d["rand_median"] for d in S)),
        "gapmin": round(min(d["gap0_pts"] for d in S)), "gapmax": round(max(d["gap0_pts"] for d in S)),
        "w_s": html.escape(S[0]["w_serving"]), "w_g": html.escape(S[0]["w_grading"]),
    }
    page = build(F, T, meta)
    doc = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
           f"<title>Figure 1: {html.escape(T['head_plain'].format(**meta))}</title>\n"
           '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
           '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
           '<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">\n'
           "<!--\nBuilt by kran-research projects/reward-switch-audit-8b/figure1/gen.py (branch swarm/oracle-1205-audit-the-build).\n"
           f"  inputs   {a.audit_dir}/{{{a.untr},{','.join(SEEDS)}}}.json, raw/prompts.jsonl, data/x_tokens.json\n"
           "  pick     figure1/PICK.md (frozen before data)\n"
           f"  facts    {json.dumps({k: v for k, v in F.items() if k != 'seeds'})}\n-->\n"
           f"<style>{CSS}</style>\n</head>\n<body>\n" + "\n".join(page) + "\n" + ROBOT + "\n</body>\n</html>\n")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    Path(a.facts_out).write_text(json.dumps(F, indent=1))
    print("wrote", out, "status(data)", F["status_data"], "example", F["example_id"],
          "rem", meta["rem"], "rand medians", meta["rmed"])


if __name__ == "__main__":
    main()
