"""Advance campaigns after each available result, with a single coordinator per state directory."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import subprocess
import sys
import time

from . import dispatch
from .config import REPO
from .store import Store, atomic_write, decoded, dump, event, new_job


ACTIVE = ("queued", "dispatching", "running")
FIND_JOB_SECONDS = 120
TERMINAL_SLURM = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
                  "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


class Scheduler:
    def __init__(self, store):
        self.store = store
        self.children = {}

    def job_dir(self, job_id):
        return self.store.artifacts / job_id

    def prepare(self, job, spec):
        directory = self.job_dir(job["id"])
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        description = directory / "job.json"
        atomic_write(description, {"role": job["role"], "payload": job["payload"], "spec": spec,
                                   "slots": str(self.store.root / "executor-slots")})
        return directory

    def start_job(self, job, spec):
        kind = spec["experiments"][job["payload"]["experiment"]]["kind"] if job["role"] == "experiment" else "local"
        directory = self.job_dir(job["id"])
        if job["state"] == "queued":
            directory = self.prepare(job, spec)
            with self.store.connect(write=True) as db:
                status = db.execute("select status from campaigns where id=?", (job["campaign"],)).fetchone()[0]
                if status != "running":
                    return
                db.execute("update jobs set state='dispatching',dispatch_time=? where id=?",
                           (time.time(), job["id"]))
            if kind == "slurm":
                try:
                    external = dispatch.submit(job, directory, spec["experiments"][job["payload"]["experiment"]])
                except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
                    # The cluster might have accepted the job before the response disappeared.
                    with self.store.connect(write=True) as db:
                        event(db, job["campaign"], "slurm_unconfirmed", {"job": job["id"], "error": str(exc)})
                    return
                self.record_launched(job, external)
                return
        result = directory / "result.json"
        if result.is_file():
            outcome = json.loads(result.read_text())
            self.finish(job, outcome["ok"], outcome["value"])
            return
        if kind == "slurm":
            external, state = dispatch.lookup(job)
            if state in TERMINAL_SLURM:
                # Check again after querying Slurm because the result may just have been published.
                if result.is_file():
                    outcome = json.loads(result.read_text())
                    self.finish(job, outcome["ok"], outcome["value"])
                else:
                    self.finish(job, False, {"error": f"Slurm {external} ended in {state} without metrics"})
            elif external and job["state"] != "running":
                self.record_launched(job, external)
            elif not external and time.time() - job["dispatch_time"] > FIND_JOB_SECONDS:
                self.finish(job, False, {"error": "Slurm acceptance is unknown. Check scheduler accounting before retrying.",
                                         "ambiguous": True})
            return
        if (directory / "started.json").exists():
            if not dispatch.local_alive(directory):
                if result.is_file():
                    outcome = json.loads(result.read_text())
                    self.finish(job, outcome["ok"], outcome["value"])
                else:
                    self.finish(job, False, {"error": "local attempt stopped before writing its result"})
            elif job["state"] != "running":
                self.record_launched(job)
        elif job["id"] not in self.children or self.children[job["id"]].poll() is not None:
            if job["dispatch_time"] is not None and time.time() - job["dispatch_time"] > FIND_JOB_SECONDS:
                self.finish(job, False, {"error": "local worker did not acknowledge its launch"})
                return
            self.children[job["id"]] = dispatch.local_start(directory)

    def record_launched(self, job, external=None):
        with self.store.connect(write=True) as db:
            db.execute("update jobs set state='running',external_id=? where id=?", (external, job["id"]))
            event(db, job["campaign"], "launched", {"job": job["id"], "slurm_id": external})

    def finish(self, job, ok, value):
        with self.store.connect(write=True) as db:
            started = self.job_dir(job["id"]) / "started.json"
            external = json.loads(started.read_text()).get("slurm_id") if started.is_file() else None
            db.execute("update jobs set state=?,result=?,external_id=coalesce(external_id,?) where id=?",
                       ("done" if ok else "failed", dump(value), external, job["id"]))
            status = db.execute("select status from campaigns where id=?", (job["campaign"],)).fetchone()[0]
            event(db, job["campaign"], "job_finished", {"job": job["id"], "ok": ok,
                  "metric": value.get("metric"), "error": value.get("error")})
            if job["role"] == "experiment":
                db.execute("update campaigns set revision=revision+1 where id=?", (job["campaign"],))
            if (job["role"] == "strategy" and not ok and status == "running") or value.get("ambiguous"):
                db.execute("update campaigns set status='blocked' where id=?", (job["campaign"],))

    def plan(self, db, campaign, jobs):
        spec = campaign["spec"]
        active = [j for j in jobs if j["state"] in ACTIVE]
        if any(j["role"] == "strategy" for j in active):
            return
        experiments = [j for j in jobs if j["role"] == "experiment"]
        active_count = sum(j["role"] == "experiment" for j in active)
        slots = min(spec["parallel"] - active_count, spec["max_experiments"] - len(experiments))
        if slots < 1 and active_count:
            return
        cid, revision = campaign["id"], campaign["revision"]
        if revision == campaign["planned_revision"]:
            return
        # A completed strategy response and the jobs it proposes are committed together here.
        matches = [j for j in jobs if j["role"] == "strategy" and j["state"] == "done"
                   and j["payload"]["revision"] == revision]
        if matches:
            plan = matches[-1]["result"]
            db.execute("update campaigns set planned_revision=? where id=?", (revision, cid))
            event(db, cid, "decision", {"analysis": plan["analysis"], "stop": plan["stop"],
                                        "model": plan.get("model"), "usage": plan.get("usage")})
            if plan["stop"] or slots <= 0:
                # Existing attempts continue draining. Mark done only after they have reported.
                if not active_count:
                    db.execute("update campaigns set status='done' where id=?", (cid,))
                return
            seen = {(j["payload"]["experiment"], j["payload"]["focus"].strip().casefold()) for j in experiments}
            completed = {j["payload"]["experiment"]: j["id"] for j in experiments if j["state"] == "done"}
            count = 0
            for proposal in plan["proposals"]:
                key = proposal["experiment"]
                if key not in spec["experiments"]:
                    continue
                requires = spec["experiments"][key].get("requires", [])
                if any(name not in completed for name in requires):
                    continue
                focus = proposal["focus"].strip().casefold() if spec["experiments"][key]["kind"] == "mlevolve" else ""
                signature = (key, focus)
                if signature in seen or (not focus and any(x[0] == key for x in seen)):
                    continue
                seen.add(signature)
                new_job(db, cid, "experiment", {
                    **proposal, "seed": spec.get("seed", 42) + len(experiments) + count,
                    "dependencies": {name: completed[name] for name in requires},
                })
                count += 1
                if count >= slots:
                    break
            if not count and not active_count:
                event(db, cid, "blocked", {"reason": "strategy returned no eligible new experiment"})
                db.execute("update campaigns set status='blocked' where id=?", (cid,))
            return
        notes = [decoded(row)["data"]["message"] for row in reversed(db.execute(
            "select data from events where campaign=? and kind='steer' order by seq desc limit 8", (cid,)
        ).fetchall())]
        context = {
            "goal": campaign["goal"], "baseline": spec["baseline"],
            "metric": spec["metric"], "direction": spec["direction"], "slots": max(0, slots),
            "remaining": spec["max_experiments"] - len(experiments), "steering": notes,
            "registered_experiments": {key: {"kind": item["kind"], "description": item["description"],
                                             "requires": item.get("requires", [])}
                                       for key, item in spec["experiments"].items()},
            "experiments": [{**j["payload"], "state": j["state"],
                             "result": self.result_evidence(j["result"])} for j in experiments],
        }
        new_job(db, cid, "strategy", {"revision": revision, "context": context})

    @staticmethod
    def result_evidence(result):
        if result is None:
            return None
        # Present metric and candidate evidence before usage and full runner metadata.
        return dump({key: result[key] for key in ("metric", "candidate", "diagnostics", "error")
                     if key in result})[:4000]

    def tick(self):
        with self.store.connect() as db:
            rows = db.execute("select * from campaigns where status='running' or exists "
                              "(select 1 from jobs where campaign=campaigns.id and state in ('dispatching','running'))")
            campaigns = [decoded(row) for row in rows]
            jobs = [(decoded(job), campaign["spec"]) for campaign in campaigns for job in db.execute(
                "select * from jobs where campaign=? and state in ('queued','dispatching','running') order by created",
                (campaign["id"],)) if campaign["status"] == "running" or job["state"] != "queued"]
        if jobs:
            def advance(pair):
                job, spec = pair
                try:
                    self.start_job(job, spec)
                except (OSError, RuntimeError, ValueError) as exc:
                    self.finish(job, False, {"error": str(exc), "ambiguous": job["state"] in ("dispatching", "running")
                                            and spec["experiments"].get(job["payload"].get("experiment"),
                                                                        {}).get("kind") == "slurm"})

            with ThreadPoolExecutor(max_workers=min(16, len(jobs))) as pool:
                list(pool.map(advance, jobs))
        self.children = {key: child for key, child in self.children.items() if child.poll() is None}
        with self.store.connect(write=True) as db:
            for row in db.execute("select * from campaigns where status='running'").fetchall():
                campaign = decoded(row)
                self.plan(db, campaign, [decoded(job) for job in db.execute(
                    "select * from jobs where campaign=? order by created", (campaign["id"],))])
            return bool(db.execute("select 1 from campaigns where status='running' union all "
                                   "select 1 from jobs where state in ('dispatching','running') limit 1").fetchone())

    def serve(self, interval=1.0, once=False):
        with (self.store.root / "scheduler.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            while True:
                active = self.tick()
                if once:
                    return
                # Keep the service running across campaigns to avoid an idle-exit/enqueue race.
                time.sleep(interval if active else max(interval, 2))


def ensure_service(store):
    # The coordinator is its own host process and authenticates using the host
    # CLI configuration. Inherited interactive session and API settings are not
    # required for a detached run.
    host_variables = {
        "HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR",
        "XDG_CACHE_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
        "CLAUDE_CONFIG_DIR", "CODEX_HOME", "TMPDIR", "SLURM_CONF",
        "MLEVOLVE_UPSTREAM", "MLEVOLVE_CODEX_BINARY", "MLEVOLVE_CLAUDE_BIN",
    }
    env = {key: value for key, value in os.environ.items() if key in host_variables}
    with (store.root / "scheduler.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-m", "infra.campaign", "--state", str(store.root),
                          "--artifacts", str(store.artifacts), "serve"],
                         cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, env=env)
