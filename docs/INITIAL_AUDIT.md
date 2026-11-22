# Initial audit — 2026-11-21

## Sources and course requirements

- [NDSS paper](https://www.ndss-symposium.org/ndss-paper/machine-unlearning-of-features-and-labels/), published 2023. [Readable author manuscript, v4](https://arxiv.org/html/2108.11577v4), especially Sections V, VII-C, A-F, A-I.
- [Authors' repository](https://github.com/alewarne/MachineUnlearning), inspected commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2`. Unmodified sparse clone at `upstream/MachineUnlearning`; original LICENSE retained.
- [Syllabus DOCX](https://drive.google.com/file/d/1ZCuKAt8Tbjrp5vg8OJ70lnSFKnSEs5HC/view), read through connected Drive. Confirms individual graduate work, report due December 11, 2026 at 11:59 PM, and 20% report / 10% presentation grading. Requires AI attribution. Recheck Canvas for later announcements before submission.
- Supplied course folder and homework folder listings do not expose separate final-project instructions. The 6–10 page limit, exclusions, five-minute duration, and detailed deliverables are pending source verification. No project-instructions attachment was available locally.

## How label correction works

Let `g` be the sum of corrected-label loss gradients minus old-label loss gradients. The first-order rule is `theta_new = theta_old - tau * g`; second order uses `theta_old - inverse(H) * g`. In plain English, shift the parameters away from the old teaching signal and toward its replacement. Fine-tuning instead minimizes corrected-data loss directly.

The released CIFAR loop adds important implementation details: scan the corrected training set for prediction errors, randomly select a batch, treat the current hard predictions as old labels, and correct toward the supplied labels. Repeat after updating. It modifies only the last six trainable tensors, covering the dense head and its BatchNorm parameters. Batch sampling and sequential updates already belong to the original work.

The CNN study is empirical; the strongly convex certification argument cannot be applied to this CNN. Better accuracy measures repair utility, not certified forgetting.

## Concrete compatibility findings

| Location | Finding / consequence |
| --- | --- |
| README / requirements.txt | Tested Python 3.7.7; pins TensorFlow 2.7.0 and old scientific packages. Do not blindly install these into modern JupyterHub or Apple Silicon Python. Inspect remote Python, drivers, libraries first. |
| Cifar_data.ipynb / dataset.py | Preparation writes `Cifar-test`; loader reads `Cifar`. Notebook also needs tensorflow_datasets, absent from main requirements. |
| Backdoor-Unlearning.ipynb | Hard-codes `CUDA_VISIBLE_DEVICES=1`; unsafe assumption on a single allocated GPU. Despite its name, demonstrated injector is label flipping. |
| train.py / fine_tuning.py | Uses the tuple named test during fitting; reports it during development. Our pilot uses validation only and immediately discards official test data returned by Keras. This is a documented protocol adaptation. |
| unlearn/common.py | `z_y` (poisoned labels) is not passed to the iterative rule. `get_delta_idx` uses all current training errors; `delta_idx` largely supports logging. This matters for defining the proposed sampler. |
| unlearn/core.py | Hard-coded `trainable_weights[-6:]`, per-example losses summed by differentiation, LiSSA for second order. Preserve sum/mean convention when choosing tau. |
| unlearn/common.py | With no log directory, `hvp_logger` is None but its attributes are assigned unconditionally. Pilot must provide a log directory. Empty error pool and `steps=0` also need handling in a robust later adapter. |
| unlearn/first_order.py | When reduction changes indices, remapped `delta_idx` is computed but original injector indices are passed onward. Avoid reduction wrapper for pilot. |
| poison/label_flip.py | Main `flip_labels` maps classes `s -> 9-s`, using `budget // 10` per source class. Arbitrary budgets may round down. An older helper calls it with an incompatible positional signature. |
| util.py / modern NumPy | Removed `np.int` aliases and older APIs exist in auxiliary paths; do not assume full compatibility from successful imports. |
| fine_tuning.py | Wrapper/model-factory argument mismatch and in-place changes to training kwargs merit repair before using the full comparison suite. |

The pilot calls the original model, poison injector function, and iterative first-order loop directly, bypassing fragile directory wrappers. No upstream files are edited. It is an **adapted small reproduction pilot**, not a replication of Figure 9: reduced data, short training, fresh split, and modern runtime if needed. Its purpose is to verify execution and gradient behavior before extending sampling.

## Preliminary related work — novelty not established

1. [Fair Machine Unlearning, AISTATS 2024](https://proceedings.mlr.press/v238/oesterling24a.html): fairness-preserving removal; relevant to group-level evaluation, but not identical to repairing known mislabeled CIFAR classes.
2. [Group-robust Machine Unlearning, 2025](https://arxiv.org/abs/2503.09330): nonuniform forget sets, group performance degradation, reweighting, and MIU. Overlaps the general motivation of protecting groups during unlearning.
3. [Soft Weighted Machine Unlearning, 2025](https://arxiv.org/abs/2505.18783): weighted influence functions for fairness and robustness. Overlaps weighted correction ideas; inspect full method before claiming a distinct contribution.
4. [Uncertainty-Aware Learning Against Label Noise on Imbalanced Datasets, 2022](https://arxiv.org/abs/2207.05471): adjacent label-noise/imbalance correction setting, distinct from post-training repair with known replacements.

This is a first screening, not an exhaustive novelty review. The defensible candidate contribution is an evaluated sampling modification under explicitly matched repair resources in the known-label-correction setting.

## Extension decisions still needed

- Define minority by true training count. CIFAR object classes are not demographic protected groups; use 'class robustness' unless making a precisely qualified fairness connection.
- For a one-source-class attack, balance the **full training-error pool**, or explicitly prioritize the affected true class within it. Balancing only poisoned instances changes nothing.
- Compare random and proposed sampling with identical checkpoint, corrected-label access, batch size, update count, parameter subset, tau search budget, and validation selection rule.
- Log full-pool scans as well as gradient examples, unique corrected examples, repeated draws, and wall time. Equal batch counts need not imply equal time. Predefine treatment when the error pool shrinks or becomes empty.
- Keep all tuning on validation; run official test evaluation only after choices are locked. Pair seeds and poison indices across methods; report per-seed outcomes and uncertainty, including negative results.
