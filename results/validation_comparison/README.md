# Paired validation results

Four seeds (42–45), with one poisoned checkpoint per condition and seed. Each reference run checked its source manifest hash and reproduced the poisoned checkpoint's validation confusion matrix. Raw comparison and reference metrics are in `raw/`; `per_seed.csv` records individual outcomes and `summary.csv` reports means and sample standard deviations.

| Training data | Method | Cat recall (mean) | Macro recall (mean) | Dog recall (mean) |
| --- | --- | ---: | ---: | ---: |
| Balanced | Poisoned | 24.0% | 50.7% | 42.3% |
| Balanced | Retraining | 28.0% | 50.2% | 38.0% |
| Balanced | Fine-tuning | 28.3% | 44.4% | 34.8% |
| Balanced | Random repair | 36.0% | 51.2% | 41.0% |
| Balanced | Class-aware repair | 41.0% | 51.2% | 38.8% |
| Imbalanced | Poisoned | 0.3% | 49.1% | 49.3% |
| Imbalanced | Retraining | 2.3% | 49.3% | 45.3% |
| Imbalanced | Fine-tuning | 0.8% | 48.9% | 45.5% |
| Imbalanced | Random repair | 3.0% | 50.3% | 56.0% |
| Imbalanced | Class-aware repair | 10.8% | 50.2% | 48.5% |

Each validation class contains 100 examples, so macro recall and overall accuracy coincide. These are exploratory validation results; the final test set was not evaluated. One target class and four seeds do not establish broad generalization or certified forgetting. Cat prevalence and poison rate both change between conditions (10% versus 50% of cat labels flipped), so the effect of imbalance is confounded with poison rate. The baseline was deliberately short: five training epochs, one fine-tuning epoch, two repair rounds. Retraining is a reference under this short fixed schedule, not proof that full retraining cannot recover the minority class.

Repair times include error-pool prediction scans and updates; retraining and fine-tuning times include `fit` only. Random always runs first and class-aware second, so initialization/warm-up and ordering can influence runtime. These times should not be treated as a fair speed comparison. No tuning or selection was performed using final test data.
