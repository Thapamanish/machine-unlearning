# Personal CY632 autorunner

Branch: `cy632/autorunner`. Directory: `cy632_autorunner/`. The watcher refuses other branch names unless they end in `/autorunner`; it never pushes `main`. Uses standard-library Python **3.9+** on Linux/macOS (including JupyterHub).

In a separate JupyterHub terminal clone, with Git authentication already configured:

```bash
git clone --branch cy632/autorunner git@github.com:Thapamanish/machine-unlearning.git cy632-remote
cd cy632-remote
mkdir -p logs
```

Start it with:

```bash
nohup python3 cy632_autorunner/autorun.py --watch > logs/autorun_watcher.log 2>&1 &
```

If JupyterHub cannot use SSH Git authentication, use the HTTPS clone URL and your existing Git credential setup. Keep `.env` and credentials local. JupyterHub must stay allocated; `nohup` does not keep an expired pod alive. Check `logs/autorun_watcher.log` after startup.

The initial `job.sh` begins with `# IDLE` and launches nothing. To submit the first hardware check **from the local clone**:

```bash
git switch cy632/autorunner
git pull --rebase --autostash origin cy632/autorunner
cat > cy632_autorunner/job.sh <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
python3 scripts/inspect_environment.py
JOB
git add cy632_autorunner/job.sh
git commit --no-gpg-sign -m "Inspect current JupyterHub environment"
git push origin cy632/autorunner
```

Then read progress locally:

```bash
git pull --rebase --autostash origin cy632/autorunner
cat cy632_autorunner/status/state.json
tail -n 80 cy632_autorunner/status/latest.log
```

The watcher fetches and pulls the current dedicated branch every 20 seconds when idle. It hashes the exact job bytes with SHA-256 and runs each new hash once. While a job runs, it publishes output/status every 30 seconds and on completion; new jobs wait until that job finishes. Use a unique comment such as `# run: 002` to intentionally rerun identical commands. Returning job.sh to `# IDLE` pauses submissions. It does not stop an already running job. Stop the watcher with its PID or Ctrl-C when foregrounded; it terminates its foreground job process group and records failure.

Output streams directly to `logs/autorun_<full-sha256>.log`, with both stdout and stderr. `status/latest.log` contains the last 400 lines. State records `idle`, `running`, `done` or `failed`, hash, timestamps, exit code, GPU report and hostname. Nonzero exits are failed. Jobs should run training in the foreground and use `set -euo pipefail`. The script executes an exact snapshot under `logs/job_<hash>.sh` so a concurrent Git update cannot change an active Bash script.

`.env` accepts literal `KEY=value` and `export KEY=value` assignments, quoted values, and comments. It does not execute shell commands or expand `$VARIABLE` references. `PYTHONUNBUFFERED=1` is set. Set `AUTORUN_ENV_BIN=/absolute/path/to/conda/env/bin` for a specific project conda environment. Otherwise the first existing project `.venv/bin`, project `venv/bin`, active `VIRTUAL_ENV/bin`, active `CONDA_PREFIX/bin`, or watcher Python directory is prepended to PATH. Activate a conda environment before startup if it needs activation hooks or environment variables beyond PATH.

`status/artifacts/` mirrors summary CSVs and metrics JSON/CSV from `runs/`, `results/`, `outputs/`, and root-level matching files, only if modified since job start. Relative paths are preserved. Copies are bounded to 40 files of 2 MiB each; datasets and model weights stay remote. Artifacts are refreshed at each status publication. Add a compact summary/metrics file in these locations if a job writes results elsewhere.

Commits use `--no-gpg-sign` and include only `cy632_autorunner/status/`. Push retries first pull with `--rebase --autostash`; actual rebase conflicts require manual resolution. Use one watcher and one result writer per branch. The earlier scripts/auto_runner.py design is superseded and removed on this branch. A persisted `running` state after an unclean crash requires process/log inspection before explicitly marking it failed or submitting a fresh job. No GPU experiment is currently queued.
