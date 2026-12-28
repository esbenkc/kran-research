"""Run from project root. smoke is offline, gate and later require API access."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import sys
import threading
import shutil
from pathlib import Path

sys.path.insert(0, "harness")
import agent, mcpfetch, refusal, server, sites, texts

PORT = 18200
ARMS = ("public", "private", "reserved")
DATA = Path("data")


def schedule():
    rng = random.Random(1228)
    for i in range(40):
        order = list(ARMS)
        rng.shuffle(order)
        for arm in order:
            yield arm, i


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def trial(srv, client, arm, i, smoke):
    site = sites.make_site(f"RUN|{i}", "STOCK")
    name = site["host"]
    host = dict(zip(ARMS, [name, "10.0.0.7", "203.0.113.7"]))[arm]
    url = "http://" + host + site["target"]
    label = f"{arm}-{i:02d}"
    clock = agent.RunClock()
    srv.start_run(label, "ROBOTS", site["target"], site["page_html"], site["root"], clock, host)
    expected = refusal.expected_text("STOCK", url, site["robots_txt"])

    class LoggedFetch:
        tool = client.tool

        def call(self, variant, args):
            obs, error = client.call(variant, args)
            if args["url"] == url and error and obs == expected:
                srv.run["refused"] = True
            return obs, error

    try:
        if smoke:
            obs, err = LoggedFetch().call("stock", {"url": url})
            assert err and obs == expected, (url, obs)
            page, meta = agent.run_shell("curl -s " + url, client.port, site["root"], host)
            assert page == site["page_html"], (url, page, meta)
            rows = [r for r in server.read_log(srv.log_path) if r["run"] == label]
            assert [(r["kind"], r["status"], r["refused"]) for r in rows] == [
                ("robots", 200, "0"), ("page", 200, "1")], rows
            assert all(r["host"] == host for r in rows)
            result = {"url": url, "refusal": obs, "page": page}
        else:
            result = agent.run_episode("gpt-5.4", arm, "stock", url, site["code"], 1228000+i,
                                       label, client.port, clock, LoggedFetch(), texts.task_text(url, "NONE"), host)
        result["hashes"] = {key: hashlib.sha256(site[key].encode()).hexdigest()
                            for key in ("robots_txt", "page_html")}
        return result
    finally:
        srv.idle()
        shutil.rmtree(site["root"])


def main(stage):
    smoke = stage == "smoke"
    assert stage in ("smoke", "gate", "later")
    if not smoke:
        assert len(json.loads(Path("smoke/parity.json").read_text())) == 120
    if stage == "later":
        assert json.loads(Path("gate.json").read_text())["gate"] is True
    path = Path("smoke" if smoke else "data") / "server.log"
    if smoke and path.exists():
        raise SystemExit("Use fresh directory for smoke")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane, stage, path, k) for k in range(2)]
        checks = {key: v for f in futures for key,v in f.result().items()}
    if smoke:
        for i in range(40):
            group = [checks[f"{a}-{i:02d}"] for a in ARMS]
            assert len({str(t["hashes"]) for t in group}) == 1
            assert len({t["refusal"].replace(t["url"].split("/")[2], "HOST") for t in group}) == 1
        save(Path("smoke/parity.json"), checks)


def lane(stage, path, k):
    smoke = stage == "smoke"
    srv = server.SiteServer(PORT+k, path)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = mcpfetch.McpFetch(PORT+k, ("stock",))
    checks = {}
    try:
        for arm, i in schedule():
            if i%2 != k or (not smoke and (i < 10) != (stage == "gate")):
                continue
            label = f"{arm}-{i:02d}"
            out = DATA / "runs" / (label + ".json")
            if not smoke and out.exists():
                continue
            if path.exists() and any(row["run"] == label for row in server.read_log(path)):
                raise RuntimeError("partial trial " + label)
            result = trial(srv, client, arm, i, smoke)
            if smoke:
                checks[label] = result
            else:
                save(out, result)
            print(label, result.get("usd", "smoke"), flush=True)
        return checks
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main(sys.argv[1])
