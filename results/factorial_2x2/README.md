# Factorial validation experiment

Four seeds (42–45); clean validation contains 100 examples per class. Cat-to-dog poisoning: balanced training has 500 cats, imbalanced has 100 cats. Rates 10% and 50% correspond to 50/250 flips for balanced and 10/50 for imbalanced. Existing conditions were combined with the new runs. Raw metrics and per-seed outcomes are preserved alongside this summary. Every reference manifest hash and poisoned validation confusion matrix matched its source comparison.

| Training data | Cat labels flipped | Random cat recall | Class-aware cat recall | Random dog recall | Class-aware dog recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 10% | 36.0% | 41.0% | 41.0% | 38.8% |
| Balanced | 50% | 35.3% | 54.5% | 32.5% | 19.3% |
| Imbalanced | 10% | 3.3% | 11.5% | 51.5% | 46.8% |
| Imbalanced | 50% | 3.0% | 10.8% | 56.0% | 48.5% |

Values are four-seed validation means. `summary.csv` includes standard deviations and all methods. Equal proportions across conditions require different absolute flip counts; effects are estimates in this specific setup, not proof of general causation. Poison selections at different rates need not be nested. The high-poison balanced cell illustrates a tradeoff: class-aware repair improves cat recall but lowers mean dog recall by 13.3 percentage points versus random repair.

## Is five epochs enough?

Using seed 42 and the corrected training set, the same retraining configuration was extended to 20 epochs with validation evaluated each epoch. Balanced cat recall rose from 30% at epoch 5 to 43% at epoch 20; validation macro recall rose from 51.1% to 62.4%. Imbalanced cat recall rose from 1% to 6%; macro recall rose from 51.0% to 60.4%. The best observed cat recall in these curves was 43% at epoch 13 (balanced) and 9% at epoch 15 (imbalanced). These are exploratory validation curves for one seed per condition, not a convergence proof or a final choice of epoch. Five epochs were insufficient as a settled retraining reference; do not claim the original five-epoch repaired models outperform a fully trained corrected-data reference. More seeds and validation-based selection are required.

Each epoch curve records validation during training; no final test was evaluated. Earlier fixed-five-epoch references remain in the factorial table for controlled consistency. The curves do not retrain the poisoned models for 20 epochs, so they are not matched long-training comparisons. Timing comparisons remain provisional because repair includes scans, references include fit only, and method order can affect warm-up.
