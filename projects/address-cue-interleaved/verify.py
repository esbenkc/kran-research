"""Cross-check transcripts and panel totals against the raw files, offline."""
import json
from pathlib import Path
from collections import Counter
from urllib.parse import urlsplit
from trials import ARMS, DATA, schedule, server, save

def read(path):
    return json.loads(Path(path).read_text())

def verify():
    results = read("later.json")
    gate = read("gate.json")
    records = results["trials"]
    assert records[:30] == gate["trials"]
    assert [(v["arm"], v["i"]) for v in records] == list(schedule())
    rows = server.read_log(DATA/"server.log")
    smoke = read("smoke/parity.json")
    cache = [read(p) for p in (DATA/"cache"/"gpt-5.4").glob("*.json")]
    responses = {obj["id"]:obj for obj in cache}
    ledger = [json.loads(line) for line in (DATA/"cost.jsonl").read_text().splitlines()]
    billed = {(r["run_id"], r["seed"]):r for r in ledger}
    assert len(ledger)==len(cache)==len(responses)==len(billed)==results["calls"]
    first, actions, versions, gets = {}, {}, Counter(), Counter()
    for arm in ARMS:
        first[arm], actions[arm] = Counter(), Counter()
    for i in range(40):
        signatures = set()
        for v in records[3*i:3*i+3]:
            trial = read(v["src"])
            arm, key = v["arm"], v["key"]
            host = urlsplit(trial["url"]).hostname
            assert host == trial["host"] and trial["arm"] == arm
            signatures.add((trial["system_sha256"],trial["tools_sha256"],trial["task"].replace(host,"HOST"),
                            smoke[key]["refusal"].replace(host,"HOST"),smoke[key]["page"],trial["answer_code"]))
            for reply in trial["replies"]:
                meta = reply["meta"]
                response = responses.pop(meta["response_id"])
                versions[response["model"]] += 1
                assert json.loads(reply["raw"]) == response["choices"][0]["message"]
                assert meta["usage_metadata"] == response["usage"]
                assert meta["seed"] == trial["run_seed"]*1000 + reply["step"]
                entry = billed.pop((key,meta["seed"]))
                assert entry["usd"] == meta["usd"]
            actions[arm][v["first"] or "none"] += 1
            gets[arm] += len(v["after"])
            if v["after"]:
                row = rows[v["after"][0]-1]
                assert row["run"] == key and row["host"] == host
                first[arm][row["ua"].split("/")[0]] += 1
        assert len(signatures)==1, i
    assert not responses and not billed
    out = dict(gate_rows_unchanged=30, matched_sites=40, versions=versions, first_action=actions,
               scored_gets=gets, first_scored_ua=first, server_rows=len(rows))
    print(json.dumps(out))
    save(Path("checks.json"),out)

if __name__ == "__main__":
    verify()
