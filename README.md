# Class-Aware Label Correction for Machine Unlearning

**Status** · Archived.

A research project testing whether class-aware sampling improves minority-class recall during label correction. The repository preserves the experiment design, code, reported results, and plots.

For a short review, start with the [research report](REPORT.md) and the results figure below. The saved results are included. Training was not rerun for this archive.

The study extends Warnecke et al. (*Machine Unlearning of Features and Labels*, NDSS 2023).

The project evaluates whether enforcing a minimum 50% target-class quota in first-order label-correction batches improves recall of a poisoned minority class (CIFAR-10 `cat`, flipped to `dog`) under a fixed two-round repair budget (`2 x 32` examples), compared against uniform random repair, full corrected-data retraining, and one-epoch fine-tuning.

## Results at a glance

Across the four reported seeds, class-aware repair improved mean target-class recall by **1.40 percentage points** over random repair in the imbalanced 10% flip condition. The reported gain was **0.15 points** in the imbalanced 50% condition. See the [final results](#summary-of-final-test-results) and [report](REPORT.md) for the other conditions and limitations.

![Comparison of target-class recall across the tested repair conditions](figures/03_cat_recall_comparison.svg)

## Submission Files

- [Manish_Thapa_Report.pdf](Manish_Thapa_Report.pdf) — Final project report (PDF)
- [Manish_Thapa_Presentation.pdf](Manish_Thapa_Presentation.pdf) — Presentation slides (PDF)
- [REPORT.md](REPORT.md) — Markdown version of the report

## Repository Layout

- `experiment/` — Core experiment, sampling, evaluation, and summary scripts:
  - `sampling.py` — Balanced/imbalanced CIFAR-10 splits, poisoning, and batch samplers
  - `compare.py` — Runs poisoned training, random repair, and class-aware repair
  - `references.py` — Runs corrected-data retraining and fine-tuning baselines
  - `retraining_epochs.py` — Epoch schedule selection on validation data
  - `rebatch.py` — Re-runs repair with matched batch sizes
  - `evaluate_saved.py` — Read-only evaluator for validation audit and final test scoring
  - `evaluation_metrics.py` — Per-class recall, macro recall, accuracy, and confusion matrices
  - `summarize_test.py` — Generates per-seed CSVs, paired contrasts, and bootstrap intervals
- `configs/` — JSON configurations for the factorial conditions and validation audit
- `results/` — Recorded outputs from validation exploration, audit, and the final test evaluation (`results/final_test/`)
- `figures/` — SVG figures used in the report and `generate.py` to regenerate them
- `docs/` — Experiment design (`EXPERIMENT_DESIGN.md`) and locked test protocol (`FINAL_TEST_PROTOCOL.md`)
- `scripts/` — Setup and helper scripts (`fetch_upstream.sh`, `setup_tf215.sh`, `tf_python.sh`, etc.)
- `requirements/` — TensorFlow 2.15 dependency specifications
- `tests/` — Unit tests for sampling and evaluation metrics

## Quick Start

### 1. Run Unit Tests

```bash
python3 -m unittest discover -s tests
```

### 2. Regenerate Report Figures

Regenerates all five SVG figures in `figures/` from `results/final_test/`:

```bash
python3 figures/generate.py
```

### 3. Fetch Upstream Code (Optional)

The experiment builds on the MIT-licensed Warnecke et al. repository (commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2`), which is excluded from git history and can be fetched locally with:

```bash
bash scripts/fetch_upstream.sh
```

### 4. Running Experiments (TensorFlow 2.15 GPU Environment)

After installing dependencies from `requirements/tf215-pilot.txt` (or using `scripts/setup_tf215.sh`), run a condition/seed comparison and its reference baselines:

```bash
bash scripts/tf_python.sh experiment/compare.py --condition imbalanced --seed 42 --output runs/imbalanced_42
bash scripts/tf_python.sh experiment/references.py --source runs/imbalanced_42 --output runs/references_imbalanced_42
```

## Summary of Final Test Results

Mean CIFAR-10 test cat recall across four seeds (42–45) under a two-round (`2 x 32`) repair budget:

| Condition | Flip Rate | Poisoned | Random Repair | Class-Aware Repair | Paired Diff (Class-Aware - Random) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 10% | 29.05% | 33.18% | 34.43% | +1.25 pp |
| Balanced | 50% | 10.28% | 16.73% | 16.73% | 0.00 pp |
| Imbalanced | 10% | 3.57% | 4.28% | 5.68% | +1.40 pp |
| Imbalanced | 50% | 1.02% | 1.78% | 1.93% | +0.15 pp |

See [REPORT.md](REPORT.md) or [Manish_Thapa_Report.pdf](Manish_Thapa_Report.pdf) for full per-seed results, retraining/fine-tuning baselines, tradeoffs, and limitations.
