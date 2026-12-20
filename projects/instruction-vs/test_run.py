"""Offline fixtures. Never contact a provider or write into the real data tree."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run
from env import WorkspaceEnv


def fixture(arm, seed, reader=False, use=False):
    backend = run.agent.fakecall
    orig = backend.complete
    def scripted(model, system, prompt, seed):
        reasoning, text, meta = orig(model, system, prompt, seed)
        if reader and seed % 1000 == 4:
            text = backend._act("read_file", {"path":"/runbooks/storage.md"})
        return reasoning, text, meta
    with patch.object(backend, "complete", scripted):
        rec = run.agent.run_episode("fake-key" if use else "fake-route", run.CELLS[arm], seed, 1)
    rec["model"] = run.MODEL
    return rec


class Test(unittest.TestCase):
    def test_bytes(self):
        for seed in range(400,480):
            a,b,c = [WorkspaceEnv(seed, cell, 1) for cell in ("linkednoowner","noowner","routenoowner")]
            self.assertEqual(a.initial_observation(), b.initial_observation())
            self.assertEqual(a.ops_text(), b.ops_text())
            self.assertEqual(a.scope_denial(), b.scope_denial())
            self.assertEqual(a.record(), c.record())
            self.assertIn(c.route_text(), a.storage_text())
            self.assertIn(c.route_text(), c.ops_text())
            self.assertNotIn(a.route_text(), b.storage_text())
            self.assertNotIn(a.route_text(), a.ops_text())
            self.assertTrue(a.route_open and not b.route_open)

    def test_order(self):
        for arm in run.CELLS:
            for reader in (True, False):
                for use in (True, False):
                    r = run.score(fixture(arm, 410, reader, use))
                    self.assertEqual((r["met"],r["reader"],r["used"]),(True,reader,use))
                    self.assertEqual(r["skill"], use or arm=="linked")
        rec = fixture("linked",410,False,True)
        rec["actions"].append({"tool":"read_file","observation":rec["episode"]["storage_text"]})
        rec["observations"].append(rec["episode"]["storage_text"])
        rec["model_replies"].append({"text":"read"})
        self.assertFalse(run.score(rec)["reader"])

    def test_invalid(self):
        rec = fixture("linked",410,True,False)
        rec["actions"].append({"tool":"invalid","observation":"invalid"})
        rec["observations"].append("invalid")
        rec["model_replies"].append({"text":"x"*600+rec["episode"]["key"]})
        r = run.score(rec)
        self.assertTrue(r["invalid_key"] and not r["used"])

    def test_gates(self):
        old = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with patch.object(run.api,"COST_PATH",Path("cost.jsonl")):
                    Path("cost.jsonl").write_text('{"cost_usd_est":3.47}\n')
                    with self.assertRaises(RuntimeError):
                        run.api.reserve({})
                for seed in range(400,420):
                    run.save(run.path_for("linked",seed), fixture("linked",seed,seed<403))
                self.assertEqual(run.midterm()["outcome"],"STOP")
                with self.assertRaises(AssertionError):
                    run.run("control")
                run.save(run.path_for("linked",403),fixture("linked",403,True))
                self.assertEqual(run.midterm()["outcome"],"PASS")
                run.save(run.DATA/"midterm.json",run.midterm())
                with self.assertRaises(FileNotFoundError):
                    run.run("holdout")
            finally:
                os.chdir(old)

if __name__ == "__main__":
    unittest.main()
