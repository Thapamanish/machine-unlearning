# Locked final test protocol

Locked after the validation audit passed on 2026-11-25, before any test predictions were computed. This document defines the one final evaluation for this project. The test evaluation is descriptive and exploratory; it does not establish a general improvement or certified forgetting.

## Fixed experiment

- Dataset: official CIFAR-10 test partition (10,000 images), verified by the official archive SHA-256 recorded in the evaluator.
- Conditions: balanced and imbalanced cat training data, each at 10% and 50% cat→dog label flips; seeds 42–45.
- Models: saved poisoned, corrected-data retraining, one-epoch fine-tuning, random repair, and minimum-50%-target repair checkpoints. Use the exact checkpoint and manifest paths/hashes in `configs/audit/expected.json` and the passed validation seal.
- Repair comparison: random vs. minimum-50% sampler, each starting from the same poisoned checkpoint and using corrected labels. Budget is two rounds of at most 32 distinct examples each (64 maximum draws); report actual draws from saved job-014 records. Do not use `repair_batch_size: 512` in the audit config as the repair budget: that field was inherited from the earlier training configuration and is not the executed job-014 budget.
- Primary metric: cat recall. Secondary metrics: macro recall, overall accuracy, dog recall, other per-class recalls and confusion matrices.
- Primary contrast: class-aware minus random cat recall within each condition and seed. Report all four paired seed differences and their mean. Also show all five methods by condition. No result is selectively excluded.

## Interpretation and analysis

The four seeds share the same test examples. Their spread reflects training/sampling variation on one fixed test set, not four independent test populations. Report individual seeds and the mean. For the primary cat-recall contrast, a paired bootstrap will resample the 1,000 true cat test examples with replacement, using the same sampled examples for both repair methods, and estimate a 95% interval for the mean difference across the four seeds. This interval describes test-example sampling uncertainty conditional on these saved models; it does not account for training-seed variation or validation-driven selection. Treat all comparisons as exploratory, given that schedule and sampler choices were made after examining validation results.

Timing is not a primary outcome. Existing times have different measurement boundaries, so do not make a speedup claim. Accuracy recovery is not evidence of certified forgetting. The method assumes corrected labels are available for the full training set. Earlier training scripts loaded the dataset loader's returned test array and immediately discarded it; no test metrics or model selection were recorded from it. Disclose this access history.

## Execution rule

Run `experiment/evaluate_saved.py --phase final-test` exactly once against the passed audit seal. It verifies the audit, evaluator/config hashes, upstream source revision, manifests and model hashes before loading the test partition. Write to a new, exclusive `results/final_test_001` directory. Do not change model selection, hyperparameters, metrics, or sampler in response to test results. A genuine execution failure may be repaired and rerun only with the failure and reason recorded; never select among runs by score.

The result and this locked protocol are committed before submission. The summary script may calculate prespecified summaries and bootstrap intervals from the saved predictions; it must not change the evaluation or select models.

## Execution record

The single run completed with exit code 0 on 2026-11-26 05:35 UTC. It evaluated 80 models and passed the validation seal, dataset checksum, and checkpoint/manifest hash checks. The autorunner job hash was `f14fa84dc724fe3443dad7d9f52e943c9d99f6b446024302d05ea7450b74e769`. Results and predictions are preserved in `results/final_test/`; the paired summaries use 10,000 bootstrap replicates with random seed 6322026.
