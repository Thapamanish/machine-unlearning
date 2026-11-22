# Project context

Updated: 2026-11-21.

- Research question: does class-aware batch selection improve minority-class label-poisoning repair under matched resources? Hypothesis only; novelty is unconfirmed.
- Base paper/code: Warnecke et al., NDSS 2023; upstream commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2`, MIT license preserved.
- Original CIFAR loop samples current errors against corrected labels, substitutes current predictions as old labels, and updates the final six trainable tensors. Sequential updates/batches are prior work.
- Candidate extension must sample across the full error pool: balancing only known poison instances is degenerate when they all belong to one true class.
- Environment setup in progress: separate `.conda/cy632-tf215`, Python 3.10, TensorFlow 2.15.1/Keras 2, pinned dependencies in `requirements/tf215-pilot.txt`. Runtime adaptation from the authors’ TF 2.7.
- Available remote hardware: A100 MIG slices (~9.5 GiB each). Use one visible GPU with memory growth; do not modify other projects’ environments.
- Commands: `bash scripts/setup_tf215.sh`; `bash scripts/tf_python.sh scripts/check_tf215.py`; then `bash scripts/tf_python.sh scripts/small_baseline.py --config configs/small_baseline.json --output runs/pilot_001`.
- Pilot: balanced 5,000 training / 1,000 validation, 500 paired flips, seed 42, five epochs, two random repair rounds. No final test evaluation. Results pending; extension not implemented.
- Controls for later work: paired data/poisoning/checkpoints, explicit repair budget, validation-only tuning, multiple seeds; accuracy recovery is not certified forgetting.
- Course confirmed from syllabus: individual graduate project; report due Dec 11, 2026, 11:59 PM. Separate instructions still needed to verify user-recorded 6–10 pages and five-minute presentation. Attribute AI assistance.
- Remote job coordination exists only on `cy632/autorunner`; keep main limited to research files.
- Next: complete GPU/gradient checks, run one small pilot, record measured results before implementing the extension.
