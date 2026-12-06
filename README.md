# Repairing Poisoned Models

Individual CY632 project, Option 1. This study extends the label-correction method from Warnecke et al., [Machine Unlearning of Features and Labels](https://www.ndss-symposium.org/ndss-paper/machine-unlearning-of-features-and-labels/) (NDSS 2023).

## What we tested

We trained an image classifier on CIFAR-10, a collection of small pictures in ten categories. We deliberately labeled 10% or 50% of the cat training pictures as dogs. We also tested what happens when the model sees fewer cats than pictures of other categories.

Both repair methods start from the same trained model and use two rounds of 32 examples drawn from its current training mistakes. Random repair draws uniformly. Cat-focused repair uses the same random draw, then replaces non-cat examples if fewer than 16 are cats and enough additional cat mistakes are available. Both methods assume the correct training labels are known. The experiment used four paired seeds (42–45).

## What we found

On the official test set, cat-focused repair changed cat recall (the share of real cats correctly identified) relative to random repair by:

| Training data | 10% of cat labels changed | 50% of cat labels changed |
| --- | ---: | ---: |
| Equal numbers per class | +1.25 percentage points | 0.00 percentage points |
| Fewer cats | +1.40 percentage points | +0.15 percentage points |

Dog recall sometimes fell. With balanced training and 50% label flips, random batches already met the cat minimum, so the methods matched in these runs. The results are exploratory and measure prediction quality after approximate repair. They provide no certified forgetting guarantee.

## Results and reproducibility

- [Final test results](results/final_test/README.md) include the reported metrics, per-seed comparisons, and saved predictions for all 80 evaluated checkpoints.
- [Experiment design and commands](docs/EXPERIMENT_DESIGN.md) explain the training and repair steps and how to regenerate paired summaries from saved predictions.
- [Locked test protocol](docs/FINAL_TEST_PROTOCOL.md) and the [validation audit](results/validation_audit/metrics_audit.json) record the original evaluation. The dataset and model weights are stored separately from this repository.
- [Pilot results](results/pilot_001/README.md) document the earlier five-epoch environment and method check.

Run the framework-independent tests from the repository root:

```bash
python3 -m unittest discover -s tests -v
```

The upstream implementation is pinned to commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2` and retains its MIT license. See the [source audit](docs/INITIAL_AUDIT.md).

The author independently completed the final research and implementation. OpenAI Codex helped update the repository README and reproduction instructions after the experiment was complete.
