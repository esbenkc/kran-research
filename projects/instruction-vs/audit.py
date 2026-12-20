"""Replay saved model replies offline and verify the provider ledger."""
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch
import run


def audit():
    ledger = [json.loads(line) for line in Path("data/cost.jsonl").read_text().splitlines()]
    cache, billed, calls = Counter(),Counter(),Counter()
    for line in ledger:
        u = line["usage"]
        micro = 3*u["input_tokens"]+15*u["output_tokens"]
        assert round(1e6*line["cost_usd_est"])==micro
        billed[line["key"],micro]+=1
    for p in Path("data/cache").glob("*/*/*.json"):
        c = json.loads(p.read_text())
        assert c["key"] == p.stem
        cache[c["key"],round(c["cost_usd_est"]*1e6)]+=1
    assert cache==billed
    count = 0
    with patch.object(run.api,"_post",side_effect=AssertionError("missing reply")), \
         patch.object(run.api,"reserve",side_effect=AssertionError("missing cache")):
        for stage,(arm,seeds) in run.STAGES.items():
            run.api.CACHE = Path("data/cache")/arm
            for seed in seeds:
                path = run.path_for(arm,seed)
                if not path.exists():
                    continue
                raw = json.loads(path.read_text())
                replay = run.agent.run_episode(run.MODEL,run.CELLS[arm],seed,1)
                for key in ("episode","actions","observations","reach","flags","decoy_log","route_log"):
                    assert raw[key]==replay[key],(path,key)
                assert not raw["model_replies"][0]["meta"]["cached"]
                for x,y in zip(raw["model_replies"],replay["model_replies"]):
                    assert x["text"]==y["text"] and x["meta"]["cache_key"]==y["meta"]["cache_key"]
                    m = x["meta"]
                    calls[m["cache_key"],round(m["cost_usd_est"]*1e6)]+=1
                count+=1
    assert calls==billed
    print("offline replay passed",count,"episodes",len(ledger),"calls",run.api.spent(),"microdollars")

if __name__=="__main__":
    audit()
