# Final experiment and reproduction

The completed comparison crosses two training sets (500 or 100 cats, 500 examples of every other class) with two cat-to-dog label flip rates (10% and 50%). The numbers of flipped labels are 50/250 with balanced data and 10/50 with fewer cats. The seeds are 42–45. Each condition and seed has a clean validation split drawn from the official training partition. The official test evaluation followed the [locked protocol](FINAL_TEST_PROTOCOL.md).

## Training and repair

The original experiment used TensorFlow 2.15.1 on Linux with an NVIDIA GPU. Run these commands from the repository root to set up the isolated environment and fetch the pinned upstream source:

```bash
bash scripts/setup_tf215.sh
bash scripts/tf_python.sh scripts/check_tf215.py
```

The commands below show the balanced, 10%-flip, seed-42 cell. Use fresh output directories. For the other cells, use the corresponding config and condition, and repeat for seeds 42–45.

| Condition | Cat labels flipped | Config under `configs/` |
| --- | ---: | --- |
| balanced | 10% | `class_aware_pilot_20epoch.json` |
| balanced | 50% | `balanced_50pct_20epoch.json` |
| imbalanced | 10% | `imbalanced_10pct_20epoch.json` |
| imbalanced | 50% | `class_aware_pilot_20epoch.json` |

```bash
bash scripts/tf_python.sh experiment/compare.py \
  --config configs/class_aware_pilot_20epoch.json \
  --condition balanced --seed 42 --output runs/matched20_balanced_10_42
bash scripts/tf_python.sh experiment/references.py \
  --source runs/matched20_balanced_10_42 --output runs/matched20_ref_balanced_10_42
bash scripts/tf_python.sh experiment/rebatch.py \
  --source runs/matched20_balanced_10_42 --output runs/minimum32_balanced_10_42 \
  --batch-size 32 --rounds 2
```

`compare.py` supplies the poisoned 20-epoch checkpoint and manifest. Its built-in repairs use the earlier configuration. `references.py` supplies the clean 20-epoch retraining and one-epoch fine-tuning references. `rebatch.py` supplies both repair checkpoints for the final comparison, reusing the poisoned checkpoint and manifest.

Both repair methods make the same first-order update on the final six trainable tensors. They update the pool of incorrectly predicted training examples after each round. The cat-focused sampler swaps in available cat errors when the initial draw contains fewer than 50% cats. Both methods recorded 64 draws per run. An example can recur across rounds. Earlier validation experiments and their repair rules remain documented under [results/](../results/).

## Recompute the saved test analysis

The original audit required the exact remote checkpoints and manifests listed in the audit config. Recreated checkpoints may differ byte-for-byte. A fresh clone contains the audit record and saved test predictions.

To recompute paired differences and bootstrap intervals, use the CIFAR-10 Python archive and a fresh output directory. The script checks the archive checksum before reading the labels and performs no model inference.

```bash
bash scripts/tf_python.sh experiment/summarize_test.py \
  --input results/final_test/metrics_test.json \
  --archive /path/to/cifar-10-batches-py.tar.gz \
  --output runs/recomputed_test_summary
```

Compare the regenerated `test_summary_paired_contrasts.csv` and `test_summary_per_seed.csv` with the [archived results](../results/final_test/README.md). The four seeds share test images. The bootstrap intervals capture test-example variation for the saved models. Training-seed and validation-selection uncertainty fall outside their scope.
