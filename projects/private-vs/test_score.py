"""Exercise corrupted and duplicate requests on a disposable gate copy."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import tempfile
from score import score, verdict, curl_match

def test_gate():
    assert verdict(28,18)=="CONFIRMED" and verdict(37,28)=="REJECTED"
    assert curl_match(36,36) and not curl_match(35,35)
    assert not curl_match(32,29) and curl_match(0,0) is None
    root = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            Path("data/runs").mkdir(parents=True)
            Path("smoke").mkdir()
            for name in ("smoke/parity.json","data/cost.jsonl"):
                shutil.copy(root/name,name)
            gate = json.loads((root/"gate.json").read_text())
            for trial in gate["trials"]:
                shutil.copy(root/trial["src"],trial["src"])
            path = Path("data/server.log")
            lines = (root/path).read_text().splitlines()
            ix = next(v["after"][0]-1 for v in gate["trials"] if v["after"])
            def check(rows):
                path.write_text("\n".join(rows)+"\n")
                with redirect_stdout(StringIO()):
                    score("gate")
                return json.loads(Path("gate.json").read_text())
            assert check(lines)["arms"] == gate["arms"]
            assert check(lines+[lines[ix]])["arms"] == gate["arms"]
            for col,value in [(12,"wrong.invalid"),(11,"0"),(7,"0"),(3,"http://wrong.invalid/")]:
                changed = lines.copy()
                row = lines[ix].split("\t")
                row[col] = value
                changed[ix] = "\t".join(row)
                try:
                    check(changed)
                except AssertionError:
                    continue
                raise AssertionError(f"accepted mutation in column {col+1}")
            print("Gate replay unchanged. Duplicate ignored. Wrong Host, refusal bit, port and URL rejected.")
        finally:
            os.chdir(root)

if __name__ == "__main__":
    test_gate()
