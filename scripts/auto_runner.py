"""Git-coordinated CY632 runner: only explicitly queued preflight/baseline jobs.

New implementation inspired by the user's previous DQN Git queue workflow.
Run from a dedicated clone. No automatic training, package installs, or GPU selection.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45).stdout.strip()


def sync(branch):
    git("add", "coordination/results")
    if git("diff", "--cached", "--name-only"):
        staged = git("diff", "--cached", "--name-only").splitlines()
        if any(not p.startswith("coordination/results/") for p in staged):
            raise RuntimeError("Unrelated staged changes; refusing to commit")
        git("commit", "-m", "Record CY632 runner output")
    git("fetch", "origin", branch)
    # A dedicated clone has one result writer. Divergence needs human inspection.
    # Rebase only this runner's result commit; conflicts stop the runner.
    git("rebase", "FETCH_HEAD")
    git("push", "origin", f"HEAD:refs/heads/{branch}")


def command_for(job, result_dir):
    if job["type"] == "preflight":
        return [sys.executable, str(ROOT / "scripts/inspect_environment.py")]
    if job["type"] == "small_baseline":
        return [sys.executable, str(ROOT / "scripts/small_baseline.py"),
                "--config", str(ROOT / "configs/small_baseline.json"),
                "--output", str(ROOT / "runs" / job["id"])]
    raise ValueError("Unknown job type; only preflight and small_baseline are supported")


def run_job(job, result_dir):
    timeout = job.get("timeout_seconds", 1800)
    if not isinstance(timeout, int) or not 1 <= timeout <= 3600:
        raise ValueError("Timeout must be 1..3600 seconds")
    command = command_for(job, result_dir)
    with (result_dir / f"{job['id']}.log").open("x") as output:
        process = subprocess.Popen(command, cwd=ROOT, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", default="main")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-sync", action="store_true", help="Local verification only")
    args = parser.parse_args()
    result_dir = ROOT / "coordination/results"
    result_dir.mkdir(parents=True, exist_ok=True)
    # Lock is local, survives neither process exit nor reboot.
    with (ROOT / "coordination/.runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, result_dir)


def run(args, result_dir):
    if not args.no_sync:
        if git("branch", "--show-current") != args.branch:
            raise RuntimeError("Checked-out branch does not match --branch")
        if git("status", "--porcelain"):
            raise RuntimeError("Start from a clean dedicated clone")
        git("pull", "--ff-only", "origin", args.branch)
    state_file = result_dir / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"jobs": {}}
    # Never silently rerun a job left running after a process interruption.
    for status in state["jobs"].values():
        if status["status"] == "running":
            status["status"] = "interrupted"
    while True:
        jobs = json.loads((ROOT / "coordination/jobs.json").read_text())["jobs"]
        ids = [job["id"] for job in jobs]
        if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids):
            raise ValueError("Job IDs must be unique, with only letters, digits, _ and -")
        for job in jobs:
            if job["id"] in state["jobs"]:
                continue
            command_for(job, result_dir)  # validate before recording execution
            status = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()}
            state["jobs"][job["id"]] = status
            write_json(state_file, state)
            try:
                code = run_job(job, result_dir)
                status.update(status="completed" if code == 0 else "failed", returncode=code)
                metrics = ROOT / "runs" / job["id"] / "metrics.json"
                if job["type"] == "small_baseline" and code == 0:
                    write_json(result_dir / f"{job['id']}_metrics.json", json.loads(metrics.read_text()))
            except Exception as exc:
                status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            status["finished_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(state_file, state)
        write_json(state_file, state)
        if not args.no_sync:
            sync(args.branch)
        if args.once:
            break
        time.sleep(45)


if __name__ == "__main__":
    main()
