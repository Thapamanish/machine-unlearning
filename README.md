# CY632 — Repairing Poisoned Models

Research question: under a fixed repair budget, can class-aware correction batches improve repair of a poisoned minority class? Improvement and novelty are unconfirmed.

Current stage: paper/source audit and remote GPU/environment check complete; a compatible isolated environment and one small baseline are next. **No model experiment has run.** Read `PROJECT_CONTEXT.md` to resume and `docs/INITIAL_AUDIT.md` for findings and sources.

## Coordinated execution

Private repository: [Thapamanish/machine-unlearning](https://github.com/Thapamanish/machine-unlearning). Personal runner branch: `cy632/autorunner`. Read [the runner instructions](cy632_autorunner/README.md) for JupyterHub startup and submitting jobs. The new stdlib watcher implements the user's requested Git/job.sh workflow. It supersedes the initial scripts/auto_runner.py design.

The remote watcher is connected. Its first diagnostic job completed with exit 0: Python 3.13.14, PyTorch 2.11.0+cu128, two visible A100 MIG devices (~9.5 GiB each), and a successful tiny CUDA computation. TensorFlow is absent. Evidence is archived under `docs/evidence/`. The unchanged diagnostic job hash prevents rerunning it; no installation or training is queued. Keep other projects' environments separate. The watcher refuses main and commits only its status directory on the dedicated branch.

## Small baseline, after preflight

This is an **adapted execution pilot**, not a reproduction of the paper's reported numerical accuracy. Config: 5,000 balanced training images, 1,000 separate validation images from the official training partition, 500 paired class flips, five epochs, one seed, two random first-order correction rounds. Uses authors' VGG and unchanged repair function. The complete Keras download includes official test data, which is immediately discarded and never evaluated.

Once the compatible environment is selected, run:

```bash
python scripts/small_baseline.py --config configs/small_baseline.json --output runs/pilot_001
```

Or place that command in `cy632_autorunner/job.sh` after environment inspection. None is queued now. We have no measured runtime estimate for the allocated device yet.

The baseline checks the audited upstream revision and clean status; saves split/poison manifests, exact config, environment, poisoned/repaired checkpoints, validation confusion matrices, per-class recall, macro recall, accuracy, training history, and timing. The authors' repair timer includes scans/updates but subtracts some analysis; do not use it as the final fair end-to-end timing protocol. Retraining and fine-tuning references follow only after this baseline executes correctly. Pilot validation outcomes cannot establish the proposed extension's effectiveness.

In a fresh clone, run `bash scripts/fetch_upstream.sh` to recreate the audited source checkout (excluded from this project's Git history). Upstream code is MIT licensed; its LICENSE is untouched. See `docs/AI_ASSISTANCE.md` for assistance disclosure.
