"""Campaign regressions for handoff, asynchronous use and ambiguous Slurm acceptance."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from infra.campaign.config import REPO, load
from infra.campaign.scheduler import Scheduler
from infra.campaign.store import Store, atomic_write, decoded, new_job


ENTRY = REPO / "scripts/campaign.py"
REGISTRY = REPO / "infra/campaign_projects.json"


class CampaignTests(unittest.TestCase):
    @contextmanager
    def client(self, root):
        with subprocess.Popen([sys.executable, str(ENTRY), "--state", str(root), "mcp"], cwd=REPO,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            def request(method, params):
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline())
                self.assertNotIn("error", reply)
                return reply["result"]

            self.assertEqual(request("initialize", {"protocolVersion": "2025-11-25"})["protocolVersion"],
                             "2025-11-25")
            try:
                yield lambda name, **kwargs: request("tools/call", {
                    "name": name, "arguments": kwargs,
                })["structuredContent"]
            finally:
                proc.stdin.close()
                proc.wait(timeout=5)

    def test_client_handoff_and_followup_while_slow_job_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = [sys.executable, str(ENTRY), "--state", str(root), "serve", "--interval", ".10"]
            daemon = subprocess.Popen(args, cwd=REPO)
            try:
                deadline = time.monotonic() + 5
                while not (root / "scheduler.lock").exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                with self.client(root) as first:
                    self.assertEqual(first("start", project="demo", goal="compare", request_id="handoff")["campaign"],
                                     "handoff")
                with self.client(root) as second:
                    self.assertEqual(second("list")["campaigns"][0]["id"], "handoff")
                    self.assertTrue(second("start", project="demo", goal="compare", request_id="handoff")["existing"])
                    deadline = time.monotonic() + 35
                    while time.monotonic() < deadline:
                        status = second("status", campaign="handoff")
                        if status["status"] in {"done", "blocked"}:
                            break
                        time.sleep(.15)
                    self.assertEqual(status["status"], "done", status)
                    jobs = {job["payload"]["experiment"]: job for job in status["jobs"] if job["role"] == "experiment"}
                    finishes = {event["data"]["job"]: event["ts"] for event in status["events"]
                                if event["kind"] == "job_finished"}
                    self.assertLess(jobs["followup"]["dispatch_time"], finishes[jobs["slow"]["id"]])
                    self.assertEqual(status["best"]["result"]["metric"], .71)
            finally:
                daemon.terminate()
                daemon.wait(timeout=10)

    def test_recovers_slurm_job_after_missing_sbatch_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = Store(temporary)
            registry = load(REGISTRY)
            config = registry["projects"]["demo"]["experiments"]["fast"]
            config.update(kind="slurm", resources={})
            store.start(registry, "demo", "compare", "slurm-test")
            with store.connect(write=True) as db:
                job_id = new_job(db, "slurm-test", "experiment", {
                    "experiment": "fast", "focus": "fast", "hypothesis": "compare", "seed": 42,
                })
                campaign = decoded(db.execute("select * from campaigns").fetchone())
                job = decoded(db.execute("select * from jobs").fetchone())
            scheduler = Scheduler(store)
            with mock.patch("infra.campaign.dispatch.submit", side_effect=TimeoutError("lost reply")) as submit:
                scheduler.start_job(job, campaign["spec"])
                self.assertEqual(submit.call_count, 1)
            with store.connect() as db:
                job = decoded(db.execute("select * from jobs").fetchone())
                self.assertEqual(job["state"], "dispatching")
            restarted = Scheduler(store)
            with (mock.patch("infra.campaign.dispatch.lookup", return_value=("901", "RUNNING")),
                  mock.patch("infra.campaign.dispatch.submit") as submit):
                restarted.start_job(job, campaign["spec"])
                submit.assert_not_called()
            atomic_write(restarted.job_dir(job_id) / "result.json", {"ok": True, "value": {"metric": .73}})
            with store.connect() as db:
                job = decoded(db.execute("select * from jobs").fetchone())
            restarted.start_job(job, campaign["spec"])
            result = store.status("slurm-test")["best"]
            self.assertEqual(result["external_id"], "901")
            self.assertEqual(result["result"]["metric"], .73)


if __name__ == "__main__":
    unittest.main()
