#!/usr/bin/env python3
"""Personal Git <-> JupyterHub job watcher. Python standard library only."""
import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = "cy632_autorunner"
POLL_SECONDS = 20
PUBLISH_SECONDS = 30
MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
MAX_ARTIFACTS = 40


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def git(root, *args):
    # Prevent a background watcher waiting indefinitely for password input.
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    result = subprocess.run(["git", *args], cwd=root, env=env, text=True,
                            capture_output=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f"git {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def branch_name(root):
    branch = git(root, "branch", "--show-current")
    if not branch.endswith("/autorunner") or branch == "main":
        raise RuntimeError("Run only on a dedicated <name>/autorunner branch")
    return branch


def pull(root, branch):
    if branch_name(root) != branch:
        raise RuntimeError("Current branch changed while watcher was running")
    git(root, "fetch", "origin", branch)
    git(root, "pull", "--rebase", "--autostash", "origin", branch)


def push_status(root, branch, attempts=3):
    """Commit this folder's status only; retry concurrent remote updates."""
    if branch_name(root) != branch:
        raise RuntimeError("Refusing status write on a different branch")
    relative = f"{FOLDER}/status"
    git(root, "add", "--", relative)
    changes = git(root, "diff", "--cached", "--name-only", "--", relative)
    if changes:
        git(root, "-c", "user.name=CY632 autorunner", "-c",
            "user.email=autorunner@localhost", "commit", "--no-gpg-sign",
            "--only", "-m", "Update CY632 autorunner status", "--", relative)
    last_error = None
    for attempt in range(attempts):
        try:
            pull(root, branch)
            git(root, "push", "origin", f"HEAD:refs/heads/{branch}")
            return
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            last_error = exc
            # A real merge conflict needs intervention; never abort it silently.
            git_dir = Path(git(root, "rev-parse", "--absolute-git-dir"))
            if (git_dir / "rebase-merge").exists() or (git_dir / "rebase-apply").exists():
                raise RuntimeError("Status rebase conflicted; resolve it before restarting") from exc
            if attempt + 1 < attempts:
                time.sleep(2)
    raise RuntimeError(f"Status push failed after {attempts} attempts: {last_error}")


def load_env(root):
    """Load literal KEY=value / export KEY=value entries, without executing .env."""
    env = os.environ.copy()
    dotenv = root / ".env"
    if dotenv.exists():
        for line_number, line in enumerate(dotenv.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, separator, value = line.partition("=")
            key = key.strip()
            if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError(f"Invalid .env assignment on line {line_number}")
            parsed = shlex.split(value, comments=True, posix=True)
            env[key] = " ".join(parsed)
    candidates = [env.get("AUTORUN_ENV_BIN"), str(root / ".venv/bin"),
                  str(root / "venv/bin")]
    candidates += [str(Path(env[k]) / "bin") for k in ("VIRTUAL_ENV", "CONDA_PREFIX") if env.get(k)]
    candidates.append(str(Path(sys.executable).parent))
    selected = next((str(Path(p).expanduser().resolve()) for p in candidates
                     if p and Path(p).expanduser().is_dir()), None)
    if selected:
        env["PATH"] = selected + os.pathsep + env.get("PATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def gpu_info():
    if not shutil.which("nvidia-smi"):
        return {"available": False, "output": "nvidia-smi unavailable"}
    try:
        process = subprocess.run(["nvidia-smi"], text=True, capture_output=True, timeout=10)
        return {"available": process.returncode == 0,
                "output": (process.stdout or process.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": type(exc).__name__}


def tail_log(path, limit=400):
    if not path or not path.exists():
        return ""
    with path.open(errors="replace") as stream:
        return "".join(deque(stream, maxlen=limit))


def copy_summaries(root, status_dir, started_at):
    """Copy bounded metrics from this job, preserving relative source names."""
    target = status_dir / "artifacts"
    if target.exists():
        shutil.rmtree(target)
    if started_at is None:
        return
    start_seconds = datetime.fromisoformat(started_at).timestamp()
    candidates = set()
    for directory in (root / "runs", root / "results", root / "outputs"):
        if directory.is_dir():
            candidates.update(directory.rglob("*summary*.csv"))
            candidates.update(directory.rglob("*metrics*.json"))
            candidates.update(directory.rglob("*metrics*.csv"))
    candidates.update(root.glob("*summary*.csv"))
    candidates.update(root.glob("*metrics*.json"))
    candidates.update(root.glob("*metrics*.csv"))
    copied = []
    for path in sorted(candidates):
        if len(copied) >= MAX_ARTIFACTS:
            break
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            continue
        info = path.stat()
        if info.st_mtime < start_seconds or info.st_size > MAX_ARTIFACT_BYTES:
            continue
        relative = path.relative_to(root)
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output)
        copied.append(str(relative))
    return copied


def publish(root, state, log, branch, sync=True):
    state["updated_at"] = timestamp()
    state["gpu"] = gpu_info()
    state["host"] = socket.gethostname()
    directory = root / FOLDER / "status"
    directory.mkdir(parents=True, exist_ok=True)
    state["artifacts"] = copy_summaries(root, directory, state.get("started_at")) or []
    atomic_json(directory / "state.json", state)
    (directory / "latest.log").write_text(tail_log(log))
    if sync:
        push_status(root, branch)


def job_content(root):
    content = (root / FOLDER / "job.sh").read_bytes()
    first = next((line.strip() for line in content.decode("utf-8").splitlines() if line.strip()), "")
    return content, hashlib.sha256(content).hexdigest(), first.startswith("# IDLE")


def run_job(root, content, job_hash, branch, sync=True, interval=PUBLISH_SECONDS):
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"autorun_{job_hash}.log"
    # Snapshot prevents a status pull changing a script Bash is still reading.
    snapshot = logs / f"job_{job_hash}.sh"
    snapshot.write_bytes(content)
    state = {"status": "running", "job_hash": job_hash, "started_at": timestamp(),
             "updated_at": timestamp(), "exit_code": None, "gpu": None, "host": socket.gethostname()}
    state_path = root / FOLDER / "status/state.json"
    atomic_json(state_path, state)
    process = None
    try:
        env = load_env(root)
        with log_path.open("a", buffering=1) as stream:
            stream.write(f"\n[{timestamp()}] Starting job {job_hash}\n")
            stream.flush()
            process = subprocess.Popen(["bash", str(snapshot)], cwd=root, env=env,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            last_publish = 0.0
            while True:
                code = process.poll()
                if code is not None:
                    state.update(status="done" if code == 0 else "failed", exit_code=code)
                    break
                if time.monotonic() - last_publish >= interval:
                    try:
                        publish(root, state, log_path, branch, sync)
                    except (RuntimeError, subprocess.TimeoutExpired) as exc:
                        print(f"Status sync will retry: {exc}", flush=True)
                    last_publish = time.monotonic()
                time.sleep(0.25)
    except BaseException as exc:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        state.update(status="failed", exit_code=process.returncode if process else None,
                     error=type(exc).__name__)
        atomic_json(state_path, state)
        raise
    finally:
        publish(root, state, log_path, branch, sync)
    return state


def watch(root, watch_mode):
    branch = branch_name(root)
    status_path = root / FOLDER / "status/state.json"
    state = json.loads(status_path.read_text()) if status_path.exists() else {}
    # Persisted hash prevents rerunning the latest job after watcher restart.
    last_hash = state.get("job_hash")
    if state.get("status") == "running":
        raise RuntimeError("Previous job was running. Inspect its process/log before restarting; no automatic rerun.")
    while True:
        pull(root, branch)
        content, job_hash, idle = job_content(root)
        if idle:
            if state.get("status") != "idle" or last_hash != job_hash:
                state = {"status": "idle", "job_hash": job_hash, "started_at": None,
                         "updated_at": timestamp(), "exit_code": None}
                publish(root, state, None, branch)
                last_hash = job_hash
        elif job_hash != last_hash:
            state = run_job(root, content, job_hash, branch)
            last_hash = job_hash
        if not watch_mode:
            return
        time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Poll Git every 20 seconds; otherwise check once")
    args = parser.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    # POSIX lock prevents two watchers starting the same job from this clone.
    with (ROOT / "logs/autorunner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def stop(signum, frame):
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, stop)
        watch(ROOT, args.watch)


if __name__ == "__main__":
    main()
