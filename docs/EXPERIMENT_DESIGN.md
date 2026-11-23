# Class-aware repair comparison

Question: for the same poisoned checkpoint and fixed repair budget, does giving the affected class more places in each correction batch improve its recall? This is a hypothesis.

Use CIFAR-10 cat (class 3) as the affected class and flip 50 of its training labels to dog (class 5). The balanced condition has 500 training examples per class; the imbalanced condition has 100 cats and 500 of every other class. Each condition uses the same 50 poisoned cat images for a given seed, drawn from the shared first 100 cats. This holds the number and identities of flips fixed, while their rate changes from 10% to 50%. Therefore the balanced/imbalanced comparison combines class prevalence and poison-rate effects; it is not a pure isolation of imbalance. Validation has 100 clean examples per class, disjoint from training and identical for both conditions. Official test is not evaluated.

Train a separate poisoned model per condition. For each model, both repair methods start from identical weights and have the same corrected labels, learning rate, head tensors, two rounds and at most 512 distinct errors per round. The random method samples uniformly from the current full training-error pool, following the released CIFAR loop's logic. The current class-aware method draws a uniform batch, then replaces non-cat examples with available cat errors only if fewer than 50% are cats (rounding up). When the error pool has too few cat examples, include all available cat errors; an empty pool ends repair. The earlier fixed-quota results use a different sampler and remain archived. Sampling has no replacement within a round, but the same example can recur across rounds. If a pool has fewer than 512 errors, the method uses the available errors; thus report actual draws and do not claim exact equality when pool sizes differ. Equal update counts and upper bounds are the primary budget; wall-clock time and scans are reported separately.

Both methods use the upstream `approx_retraining` first-order update, current model predictions as old labels, and corrected labels as replacements. This comparison reimplements the surrounding loop for explicit sampling and traceability, so call it an adaptation of the original method. It assumes corrected labels for all training examples are accessible, not merely identified poisoned examples. Log sampled indices, target counts, unique/repeated draws, class recalls, accuracy, confusion matrices and repair time. Timing includes training-set scans and updates, excludes final validation and checkpoint writing. Compare cat recall, macro recall, overall accuracy and side effects such as dog recall; match seeds across conditions, use several seeds for main results and keep the final test locked until validation decisions are fixed.

Run one condition and seed at a time:

```bash
bash scripts/tf_python.sh experiment/compare.py --condition imbalanced --seed 42 --output runs/aware_imbalanced_42
```

The script implements poisoned/random/class-aware comparisons only. Retraining and fine-tuning remain to be implemented before the full evaluation. No result or certified-forgetting claim follows from this design. Related work and novelty remain under review.

Reference implementation: `experiment/references.py` reads the saved manifest and poisoned checkpoint from a completed comparison. It verifies the manifest hash and checks that the poisoned checkpoint reproduces the original validation confusion matrix. Retraining starts with fresh weights and Adam/AMSGrad for the same five epochs as the poisoned model, using corrected labels throughout. Fine-tuning starts from the poisoned weights with a fresh SGD optimizer (learning rate 0.01) for one full corrected-data epoch, following the authors' fine-tuning style. These references have different training workloads from the two-round correction budget. Their recorded times include `fit` only; random/class-aware repair times include full-data error scans, so do not interpret the timings as a perfectly matched comparison. Record all workloads and timing boundaries.

```bash
bash scripts/tf_python.sh experiment/references.py --source runs/aware_imbalanced_42 --output runs/references_imbalanced_42
```
