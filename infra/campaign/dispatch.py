"""Launch detached attempts and reconcile Slurm submissions by stable job name."""
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .config import REPO


def worker_argv(directory):
    return [sys.executable, "-m", "infra.campaign.job", str(directory)]


def local_start(directory):
    with (directory / "launcher.log").open("ab") as log:
        return subprocess.Popen(worker_argv(directory), cwd=REPO, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def local_alive(directory):
    with (directory / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def slurm_name(job):
    return "mlevolve-campaign-" + job["id"]


def submit(job, directory, spec):
    options = [f"--{key}={value}" for key, value in spec["resources"].items()]
    argv = ["sbatch", "--parsable", f"--job-name={slurm_name(job)}", f"--chdir={REPO}",
            f"--output={directory / 'launcher.log'}", *options, "--wrap", shlex.join(worker_argv(directory))]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"sbatch did not confirm acceptance: {result.stderr.strip()}")
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdecimal():
        raise RuntimeError("sbatch returned an unrecognized job ID")
    return job_id


def lookup(job):
    name = slurm_name(job)
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(job["dispatch_time"] - 300))
    queries = [
        ["squeue", "-h", "-n", name, "-o", "%i|%j|%T"],
        ["sacct", "-X", "-n", "-P", "-S", since, "--name", name,
         "--format=JobIDRaw,JobName%64,State%32"],
    ]
    matches = {}
    for argv in queries:
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if not result.returncode:
            for line in result.stdout.splitlines():
                fields = line.split("|")
                if len(fields) >= 3 and fields[1] == name and fields[0].isdecimal():
                    matches.setdefault(fields[0], fields[2].split()[0].rstrip("+"))
    if len(matches) > 1:
        raise RuntimeError(f"multiple Slurm jobs have the attempt name {name}")
    return next(iter(matches.items()), (job["external_id"], None))
