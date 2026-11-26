# Final CIFAR-10 test evaluation

One locked evaluation scored all 80 prespecified checkpoints: four conditions × four seeds × five methods. It completed on the SDSU JupyterHub A100 MIG environment on 2026-11-26 05:35 UTC (Nov 25, 9:35 PM Pacific), using TensorFlow 2.15.1. Autorunner job hash: `f14fa84dc724fe3443dad7d9f52e943c9d99f6b446024302d05ea7450b74e769`; exit code 0. The validation seal passed and the CIFAR archive SHA-256 matched `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`.

## Mean test metrics across seeds

Values are percentages. `class_aware` is the minimum-50% target sampler.

| Training condition | Flips | Method | Cat recall | Macro recall | Accuracy | Dog recall |
|---|---:|---|---:|---:|---:|---:|
| Balanced | 10% | Poisoned | 29.05 | 58.05 | 58.05 | 51.52 |
| Balanced | 10% | Retraining | 35.35 | 57.97 | 57.97 | 47.03 |
| Balanced | 10% | Fine-tuning | 32.55 | 50.75 | 50.74 | 52.05 |
| Balanced | 10% | Random repair | 33.18 | 58.13 | 58.13 | 49.10 |
| Balanced | 10% | Minimum-50% repair | 34.43 | 58.17 | 58.17 | 48.15 |
| Balanced | 50% | Poisoned | 10.28 | 57.25 | 57.25 | 61.52 |
| Balanced | 50% | Retraining | 35.35 | 57.97 | 57.97 | 47.03 |
| Balanced | 50% | Fine-tuning | 28.78 | 52.11 | 52.11 | 35.70 |
| Balanced | 50% | Random repair | 16.73 | 57.48 | 57.48 | 54.63 |
| Balanced | 50% | Minimum-50% repair | 16.73 | 57.48 | 57.48 | 54.63 |
| Imbalanced | 10% | Poisoned | 3.57 | 57.39 | 57.39 | 54.80 |
| Imbalanced | 10% | Retraining | 4.15 | 57.34 | 57.34 | 56.05 |
| Imbalanced | 10% | Fine-tuning | 3.62 | 56.59 | 56.59 | 52.00 |
| Imbalanced | 10% | Random repair | 4.28 | 57.65 | 57.65 | 55.50 |
| Imbalanced | 10% | Minimum-50% repair | 5.68 | 57.63 | 57.63 | 53.88 |
| Imbalanced | 50% | Poisoned | 1.02 | 56.99 | 56.99 | 57.50 |
| Imbalanced | 50% | Retraining | 4.15 | 57.34 | 57.34 | 56.05 |
| Imbalanced | 50% | Fine-tuning | 2.55 | 56.41 | 56.41 | 52.15 |
| Imbalanced | 50% | Random repair | 1.78 | 57.13 | 57.13 | 55.90 |
| Imbalanced | 50% | Minimum-50% repair | 1.93 | 57.16 | 57.16 | 55.38 |

## Prespecified paired comparison

Minimum-50% minus random cat recall, percentage points, by seeds 42–45:

| Condition | Seed differences | Mean | 95% test-example bootstrap interval |
|---|---|---:|---:|
| Balanced, 10% | +1.9, +2.2, 0.0, +0.9 | +1.25 | +0.925 to +1.600 |
| Balanced, 50% | 0, 0, 0, 0 | 0.00 | 0 to 0 |
| Imbalanced, 10% | +1.2, +2.5, +1.2, +0.7 | +1.40 | +1.050 to +1.775 |
| Imbalanced, 50% | 0, +0.5, 0, +0.1 | +0.15 | +0.050 to +0.275 |

These are small, mixed effects from one validation-selected setup. The bootstrap resamples the 1,000 cat test examples and conditions on the saved models; it omits training-seed and validation-selection uncertainty. Seeds share one test set. Do not call this a general improvement or a certified forgetting result. Retraining is a reference trained from corrected data; it is not constrained to the repair update budget. Existing timing boundaries differ, so no speed claim is supported.

## Files

- `metrics_test.json`: compact full record for all models, including predictions and confusion matrices.
- `per_seed.csv`: per-model metrics for every condition and seed.
- `summary.csv`: means across the four seeds by condition and method.
- `paired_contrasts.csv`: primary per-seed cat-recall differences and bootstrap intervals.
- `bootstrap_summary.json`: bootstrap settings and interpretation.
- `../../docs/FINAL_TEST_PROTOCOL.md`: decisions locked before evaluation.
