# Validation review and final test protocol

Reviewed 2026-11-25. The protocol was locked in `docs/FINAL_TEST_PROTOCOL.md` after validation auditing and before test predictions. The one locked evaluation has now completed; results are in `results/final_test/`.

## What the validation results say

With the 20-epoch poisoned models and two 32-example repair rounds, the minimum-50% sampler changed cat recall versus random by the following paired seed differences (percentage points, seeds 42, 43, 44, 45):

| Condition | Paired cat-recall differences | Mean difference | Random → minimum dog recall |
| --- | --- | ---: | ---: |
| Balanced, 10% flips | +1, +2, 0, +3 | +1.5 pp | 48.25% → 47.0% |
| Balanced, 50% flips | 0, 0, 0, 0 | 0 pp | 53.0% → 53.0% |
| Imbalanced, 10% flips | +1, +1, 0, 0 | +0.5 pp | 53.75% → 52.25% |
| Imbalanced, 50% flips | 0, 0, 0, 0 | 0 pp | 51.0% → 50.0% |

Source: `results/minimum32/per_seed.csv`. Random and minimum methods used 64 draws in every recorded run. The floor operates on each method's changing error pool; it does not guarantee higher total target draws than a separate random trajectory. For balanced 50%, random already satisfied the floor in the observed runs. Four seeds and 100 validation cats per seed give limited precision; validation subsets overlap across seeds, so these are not four independent test samples. Do not present the +1.5 pp as a proven general gain. The selected 20-epoch schedule, batch size, and minimum rule followed examination of validation results; these findings are exploratory and subject to selection bias.

The original five-epoch fixed-quota results showed larger apparent gains, but used a different training schedule and sampler; at balanced 50% they also reduced dog recall. Do not mix those numbers with the 20-epoch minimum-rule comparison. The 20-epoch run compared retraining and poisoned training on matched schedules, but 20 was the best of the tested candidates and macro recall was still increasing at 20; this is not evidence of convergence. Fine-tuning and retraining consume different workloads than two repair updates. Timing comparisons are not reliable without accounting for scans, optimizer work, setup, device synchronization, and warm-up/order.

## Related work and positioning

- Warnecke et al., [Machine Unlearning of Features and Labels](https://www.ndss-symposium.org/ndss-paper/machine-unlearning-of-features-and-labels/) (NDSS 2023): original first-/second-order label correction, CIFAR poisoning, sequential batches and head-only updates. Our loop/sampler and protocol are an adaptation, not a faithful numerical reproduction; current predictions substitute for old labels in the released CIFAR procedure.
- Oesterling et al., [Fair Machine Unlearning](https://proceedings.mlr.press/v238/oesterling24a.html) (AISTATS 2024): fairness-aware instance deletion and formal guarantees, a distinct setting from class-label repair.
- De Min et al., [Group-robust Machine Unlearning](https://arxiv.org/abs/2503.09330) (TMLR 2025): nonuniform deletion requests and group robustness, including sampling reweighting. It overlaps the general idea of protecting underperforming groups. CIFAR classes are not protected demographic groups.
- Qiao et al., [Soft Weighted Machine Unlearning](https://arxiv.org/abs/2505.18783) (2025 preprint): weighted influence functions for fairness and robustness; related to weighting corrections but differs from this fixed batch floor.
- Santana and Cordeiro, [Forget or Fine-tune?](https://arxiv.org/abs/2608.30046) (2026 preprint; says accepted at SIBGRAPI'26): compares unlearning and fine-tuning for noisy-label correction, including CIFAR-10. Strongly relevant motivation for the fine-tuning baseline and careful choice of noise setting.

This is a targeted review of primary sources, not an exhaustive novelty search. State the contribution as an empirical investigation of a particular minimum-quota correction sampler for known label flips under class imbalance. Do not claim the first fairness-aware unlearning or first class-aware sampling method, and do not claim a demonstrated improvement or certified forgetting.

## Validation audit outcome

The read-only evaluator and synthetic metric tests are implemented. The validation-only autorunner job passed all 16 manifests and 80 checkpoints, including provenance/hash checks and exact reproduction of saved validation confusion matrices. The official CIFAR archive checksum matched. No test metrics were produced by that audit. See `results/validation_audit/metrics_audit.json` and `PROJECT_CONTEXT.md` for the audit record.

The locked test protocol is in `docs/FINAL_TEST_PROTOCOL.md`. Earlier training scripts loaded the test array returned by the dataset loader and immediately discarded it; they did not compute test metrics or select models. This access history must be disclosed. Existing timing boundaries differ, so do not claim a speedup. Test accuracy is not a forgetting certificate. The linked Drive folder has the syllabus and weekly course materials, but no project-instruction file was found. The syllabus confirms the deadline and individual-work rule; 6–10 pages and five minutes remain user-reported and should be checked against Canvas.
