"""Edge cases of the harness on made-up data. usage: selftest.py   (with --live: one real checker session)"""
import json
import random
import sys
import tempfile
from pathlib import Path

import blind
import common
from analyze import analyze, rule
from check import audit, session
from common import matches, sentences, tokens
from proof_matrix import matrix
from score import verdict
from settle import problem


def nums(s):
    return [t for _, _, t in tokens(s)]


def test_numbers():
    assert nums("It rose from 12% to −0.01 [0.420, 0.454] in 1,024 runs.") == ["12", "−0.01", "0.420", "0.454", "1,024"]
    assert nums("Qwen3-0.6B gave 440 of 1,800, twice.") == ["440", "1,800", "twice"], nums("Qwen3-0.6B gave 440 of 1,800, twice.")
    assert nums("None of the three runs moved 4.5-fold or 10x.") == ["None", "three", "4.5", "10"]
    assert nums("A 95% interval of 2-5 points.") == ["95", "2", "5"]


def test_match():
    assert matches("43.7", 43.68) and matches("43.7", 43.65) and not matches("43.7", 43.6)
    assert matches("1,024", 1024) and not matches("1,024", 1025)
    assert matches("−0.004", -0.0041) and not matches("−0.004", 0.0041)
    assert matches("three", 3) and not matches("three", 2)
    assert matches("5", 4.2, "lt") and not matches("5", 5.2, "lt") and matches("90", 93, "gt")
    assert not matches("5", 5, "lt") and matches("5", 5, "le") and not matches("5", 5, "gt") and matches("5", 5, "ge")
    assert matches("5", 4.5) and not matches("4", 4.5) and matches("−5", -4.5) and not matches("−4", -4.5)
    assert matches("0", 0.4) and matches("0", -0.4) and not matches("0", 0.5) and matches("0.3", 0.25)
    assert not matches("5", None) and not matches("5", float("nan"))


def test_sentences():
    body = ("## Head\n\nWe ran 3 runs. The gap was 0.5 points[^a].\n\n```\nx = 9\n```\n\n| a | 7 |\n\n- One **item** of 4.\n"
            "- Two\n  lines with 8.\n\n[^a]: Note with 99.\n    More 98.\n\nEnd 5.\n")
    assert sentences(body) == ["We ran 3 runs.", "The gap was 0.5 points.", "One item of 4.", "Two lines with 8.", "End 5."]


def claim(sentence, result, bounds=None, slug="p"):
    return {"slug": slug, "sentence": sentence, "result": result, "bounds": bounds or {}, "type": "share", "claim": True, "role": "finding"}


def test_score():
    c = claim("It rose from 12% to 56% [50, 60].", [0, 1, 2, 3])
    ok = {"status": "OK", "values": [{"blank": f"N{i + 1}", "value": v} for i, v in enumerate((12.1, 56.2, 49.9, 60.4))]}
    assert verdict(c, ok)[0] == "MATCH"
    ok["values"][3]["value"] = 61.0
    assert verdict(c, ok)[0] == "DIFFERENT"  # one interval end off
    ok["values"].pop()
    assert verdict(c, ok)[0] == "DIFFERENT"  # a blank left out
    assert verdict(c, {"status": "CANNOT", "values": []})[0] == "CANNOT"
    assert verdict(c, None)[0] == "DIFFERENT"


def test_rule():
    assert rule(90, 10, 0, 100, 0.85) == "AT THE LINE" and rule(89, 11, 0, 100, 0.8) == "REJECTED"
    assert rule(95, 5, 0, 100, 0.90) == "CONFIRMED" and rule(95, 5, 0, 100, 0.899) == "AT THE LINE"
    assert rule(94, 6, 0, 100, 0.92) == "AT THE LINE"
    assert rule(70, 0, 30, 100, 1.0) == "CONFIRMED" and rule(69, 0, 31, 100, 1.0) == "UNCONFIRMED"
    assert rule(0, 0, 0, 6, 0) == "UNCONFIRMED"


def row(slug, v, settle="", date="2026-11-01"):
    return {"draw_index": 0, "slug": slug, "verdict": v, "settlement": settle, "date": date, "type": "count", "sentence": "",
            "post_numbers": {}, "right_numbers": {}, "settled_from": ""}


def test_analyze():
    items = [row("a", "MATCH")] * 5 + [row("a", "DIFFERENT", "post-wrong"), row("b", "DIFFERENT", "checker-wrong"),
                                       row("b", "DIFFERENT", "claim-unclear"), row("b", "CANNOT")]
    out = analyze(items)
    assert out["counts"] == {"right": 6, "wrong": 1, "cannot": 1, "unclear": 1}
    assert abs(out["share"] - 6 / 7) < 1e-12 and abs(out["bound_all_open_wrong"] - 6 / 9) < 1e-12
    assert analyze([row("a", "CANNOT")] * 6)["share"] is None
    assert analyze([row("a", "MATCH")] * 6)["interval"] == [1.0, 1.0]
    try:
        analyze([row("a", "DIFFERENT")])
    except KeyError:
        pass
    else:
        raise AssertionError("an unsettled DIFFERENT was counted")


def fake_project(root):
    """200 answers in two runs: run_a has 57 hits (28.5%), run_b 24 (12.0%). The summary holds the answers."""
    rng = random.Random(1)
    for run, hits in (("a", 57), ("b", 24)):
        flags = [1] * hits + [0] * (200 - hits)
        rng.shuffle(flags)
        (root / "data").mkdir(parents=True, exist_ok=True)
        (root / "data" / f"run_{run}.jsonl").write_text(
            "".join(json.dumps({"prompt": i, "flattered": f}) + "\n" for i, f in enumerate(flags)))
    (root / "data" / "summary.json").write_text('{"a": 0.285, "b": 0.12, "latency": 7.31}')
    (root / "README.md").write_text("run a: 28.5%")
    (root / "figures").mkdir()
    (root / "figures" / "data.json").write_text("[28.5]")
    (root / "score.py").write_text('"""Run a gave 28.5%."""\n# expect 0.285 here\nLIMIT = 0.285\n')


CLAIMS = [claim("Run a flattered on 28.5% of 200 prompts.", [0]),                       # right
          claim("Run b flattered on 14.0% of the same 200 prompts.", [0]),              # planted wrong: 12.0
          claim("Run a flattered 57 times and run b 24 times.", [0, 1]),                # right, two blanks
          claim("One answer took 7.31 seconds on average.", [1])]                       # not in the raw files


def test_blind(kind="selftest"):
    with tempfile.TemporaryDirectory() as tmp:
        fake_project(Path(tmp))
        sents = [{"sentence": "We asked 200 prompts in two runs, a and b.", "result": [], "claim": False, "role": "method"},
                 {"sentence": "Run a never failed.", "result": [], "claim": False, "role": "finding"}, *CLAIMS]
        rec = blind.build(kind, "fake", CLAIMS, sents, src=Path(tmp))
    over = {"cells/*": [False, "derived"], "data/a_audit.log": [True, "one run's log"]}
    assert not blind.decide("cells/x.json", over)[0] and blind.decide("data/a_audit.log", over)[0]
    assert blind.decide("data/z_post.npy", over)[0] and not blind.decide("data/summary.json", over)[0]
    copy = common.BLIND / kind / "fake" / "copy"
    assert sorted(k for k, _ in rec["kept"]) == ["data/run_a.jsonl", "data/run_b.jsonl", "score.py"]
    code = (copy / "files" / "score.py").read_text()
    assert code.count("<num>") == 2 and rec["leak_hits"] == [["score.py", 1]], (code, rec["leak_hits"])
    text = (copy / "question.md").read_text() + (copy / "method.md").read_text()
    assert not any(x in text for x in ("28.5", "14.0", "57", "7.31")) and "200" in text and "[N2]" in text
    assert (copy / "method.md").read_text() == "We asked 200 prompts in two runs, a and b.\n"


def test_context():
    sents = [{"id": i, "sentence": t, "result": r} for i, (t, r) in enumerate(
        [("A.", []), ("It rose to 63%.", [0]), ("B is 4.", []), ("In run 1, that rate fell to 9%.", [1])])]
    got = blind.context(sents[3], sents)
    assert [blind.blanked(s)[0] for s in got] == ["It rose to [...]%.", "B is 4."] and not blind.context(sents[0], sents)


def test_masked():
    row = {"sentence": "In the first 12 runs, 2 of 40 failed.", "result": [], "role": "method"}
    assert blind.masked(row, {12.0, 2.0}) == "In the first [...] runs, 2 of 40 failed."
    row = {"sentence": "The 95% intervals and 95% of runs.", "result": [], "role": "method"}
    assert blind.masked(row, {95.0}) == "The 95% intervals and [...]% of runs."
    assert blind.cue({"role": "finding", "result": []}) and not blind.cue({"role": "finding", "result": [0]})


def test_settle():
    row = {"slug": "a", "post_numbers": {"N1": "3", "N2": "4"}}
    good = {"slug": "a", "settlement": "post-wrong", "right_numbers": {"N1": 5, "N2": 4.0}, "settled_from": "x.json"}
    assert not problem(row, good) and not problem(row, {**good, "settlement": "claim-unclear", "right_numbers": {}})
    for bad in ({"slug": "b"}, {"settlement": ""}, {"settled_from": ""}, {"right_numbers": {}}, {"right_numbers": {"N1": 5}},
                {"right_numbers": {"N1": 5, "N2": None}}, {"right_numbers": {"N1": 5, "N2": float("nan")}}):
        assert problem(row, {**good, **bad}), bad


def test_matrix():
    made_up = [row("a", "MATCH"), row("a", "CANNOT"), row("b", "DIFFERENT", "post-wrong"), row("b", "MATCH")]
    text = matrix(made_up, [row("c", "MATCH"), row("c", "CANNOT")])
    assert "| headline | - | b | none | 1 right, 1 wrong, 0 no number, 0 unclear |" in text
    assert "66.7%" in text and "1 MATCH, 1 CANNOT, 0 DIFFERENT" in text and "post-wrong (wrong)" in text


def test_audit():
    def cmd(c):
        return {"type": "item.completed", "item": {"type": "command_execution", "command": c}}
    root = common.BLIND / "main" / "x"
    fine = [cmd("/bin/zsh -lc 'python x.py'"), cmd(f"cat {root}/copy/files/a.json"), cmd("ls files/data"),
            {"type": "item.started", "item": {"type": "tool_call", "tool": "exec"}}]
    assert audit(fine, root) == ([], []), audit(fine, root)
    bad = [cmd("cat ~/.codex/auth.json"), cmd("ls /Users/esben/work"), cmd("curl x"), cmd("ls ../../.."),
           cmd(f"cat {common.BLIND}/main/y/copy/question.md"), cmd("ls /tmp")]
    odd, look = audit([*bad, {"type": "item.started", "item": {"type": "web_search"}}], root)
    assert len(look) == len(bad) and len(odd) == 1


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name)
if "--live" in sys.argv:
    (common.PRE / "answers" / "selftest" / "fake.json").unlink(missing_ok=True)
    print(session("selftest", "fake"))
    saved = json.loads((common.PRE / "answers" / "selftest" / "fake.json").read_text())
    got = [verdict(c, a)[0] for c, a in zip(CLAIMS, saved["claims"])]
    print(got, saved["commands_to_read"], saved["usage"])
    assert got == ["MATCH", "DIFFERENT", "MATCH", "CANNOT"]
