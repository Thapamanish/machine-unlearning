# Repairing Poisoned Models

CY632: Privacy and Security in Modern Computing — individual graduate project.

**Research question:** Under a fixed repair budget, can class-aware correction batches recover a poisoned minority class better than random correction batches?

Based on Warnecke et al., [Machine Unlearning of Features and Labels](https://www.ndss-symposium.org/ndss-paper/machine-unlearning-of-features-and-labels/), NDSS 2023, and the [authors’ implementation](https://github.com/alewarne/MachineUnlearning).

## Current scope

The first experiment is a small execution pilot of the original random first-order repair method: CIFAR-10, the authors’ CNN, 5,000 balanced training images, 1,000 validation images, 500 label flips, five training epochs, and two repair rounds. Validation is drawn from the official training partition. The official test set is not evaluated.

This is an adapted implementation run, not a replication of the paper’s reported accuracy. It uses TensorFlow 2.15.1 rather than 2.7, smaller data, and shorter training. The class-aware extension is not implemented yet. No improvement or novelty claim is made.

## Run the pilot

Requires Linux, conda, Git, and an allocated NVIDIA GPU. Setup creates a separate project-local environment.

```bash
bash scripts/setup_tf215.sh
bash scripts/tf_python.sh scripts/check_tf215.py
bash scripts/tf_python.sh scripts/small_baseline.py \
  --config configs/small_baseline.json --output runs/pilot_001
```

The exact installed package versions are in `requirements/tf215-lock.txt`. To verify saved checkpoints, run `bash scripts/tf_python.sh scripts/verify_pilot.py --run runs/pilot_001`.

The runtime check verifies GPU execution, the authors’ first-order gradient against finite differences, and the update sign. The pilot saves its exact split/poison manifest, config, checkpoints, per-class recall, macro recall, accuracy, confusion matrices, training history, and repair time. Use a new output directory for a new run.

## Pilot result

Validation accuracy and macro recall: **48.1% → 49.8%** after two fixed repair rounds. Both saved checkpoints reproduced their metrics on reload. See [results and limitations](results/pilot_001/README.md).

## Evaluation plan

Compare poisoned, retrained, fine-tuned, random-repair, and class-aware-repair models on balanced and imbalanced training data. Pair splits and poisoning across methods, match repair resources, tune on validation, and reserve final test evaluation until choices are fixed. Repeat the main comparisons across seeds. Recovery in accuracy does not establish certified forgetting.

Method and compatibility notes: [docs/INITIAL_AUDIT.md](docs/INITIAL_AUDIT.md). Resume notes: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). AI assistance disclosure: [docs/AI_ASSISTANCE.md](docs/AI_ASSISTANCE.md).

## Attribution

The original source is downloaded unchanged into `upstream/MachineUnlearning` at commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2`. Its MIT license is retained there. This repository contains the experiment harness and configurations; it does not redistribute the dataset or trained weights.

Four-seed paired validation comparisons, including retraining and fine-tuning, are available in [results/validation_comparison](results/validation_comparison/README.md). These are exploratory results with important design and timing limitations.
