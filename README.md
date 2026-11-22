# CY632 — Repairing Poisoned Models

Research question: under a fixed repair budget, can class-aware correction batches improve repair of a poisoned minority class? Improvement and novelty are unconfirmed.

Current stage: paper/source audit complete; remote hardware check and one small baseline are next. **No model experiment has run.** Read `PROJECT_CONTEXT.md` to resume and `docs/INITIAL_AUDIT.md` for findings and sources.

## Coordinated execution

Recovered the earlier Git-based workflow from [the DQN runner](https://github.com/Thapamanish/breakout-dqn/blob/afd2cb0af83b1b412ade6d40496c002259948453/auto_runner.py). It was removed from current main; only main currently exists. This project's runner is a new implementation with two job types, explicit exit codes, no automatic checkpoint searches, no package installation, and no automatic GPU selection.

1. Use a dedicated **private CY632 repository** and a separate JupyterHub clone. Remote repository creation/publication is not yet performed. Keep existing DQN files and runner separate.
2. In the JupyterHub clone, ensure Git read/write authentication is already configured. Do not paste credentials into chat or source files. Set repository-local Git author identity if not already configured.
3. Run `python3 scripts/auto_runner.py --once`. The initial queue contains only an environment check. It writes `coordination/results/001_environment.log` and `state.json`, then commits and pushes those paths. Inspect those outputs before choosing dependencies or training.
4. To listen for later jobs: `nohup python3 -u scripts/auto_runner.py > runner.log 2>&1 &`. A startup failure is visible in runner.log. Stop with Ctrl-C when foregrounded, or terminate its PID when backgrounded. Failed/interrupted jobs require a new job ID; they are never silently retried.

The runner requires a clean dedicated clone, branch `main` by default, and one writer for results. It stops on Git conflicts. It commits only `coordination/results/`; data and weights stay on JupyterHub. Do not have another process write result files. Dependency commands will be selected after current GPU, Python, framework, and driver inspection. Historical A100 MIG hardware from Nov 9 is not confirmation of today's allocation.

## Small baseline, after preflight

This is an **adapted execution pilot**, not a reproduction of the paper's reported numerical accuracy. Config: 5,000 balanced training images, 1,000 separate validation images from the official training partition, 500 paired class flips, five epochs, one seed, two random first-order correction rounds. Uses authors' VGG and unchanged repair function. The complete Keras download includes official test data, which is immediately discarded and never evaluated.

Once the compatible environment is selected, run:

```bash
python scripts/small_baseline.py --config configs/small_baseline.json --output runs/pilot_001
```

Or explicitly append a `small_baseline` job to `coordination/jobs.json` with a new ID and `timeout_seconds` of at most 3600. None is queued now. We have no measured runtime estimate for the allocated device yet.

The baseline checks the audited upstream revision and clean status; saves split/poison manifests, exact config, environment, poisoned/repaired checkpoints, validation confusion matrices, per-class recall, macro recall, accuracy, training history, and timing. The authors' repair timer includes scans/updates but subtracts some analysis; do not use it as the final fair end-to-end timing protocol. Retraining and fine-tuning references follow only after this baseline executes correctly. Pilot validation outcomes cannot establish the proposed extension's effectiveness.

If transferring this workspace, preserve `upstream/MachineUnlearning` and its `.git` metadata, or recreate the clone at the audited commit. Upstream code is MIT licensed; its LICENSE is untouched. See `docs/AI_ASSISTANCE.md` for assistance disclosure.
