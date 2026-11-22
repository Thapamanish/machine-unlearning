# Pilot 001

Balanced CIFAR-10 execution pilot, seed 42: 5,000 training images, 1,000 validation images, 500 paired label flips, five training epochs, two first-order random repair rounds. Uses the authors’ unchanged CNN and update code with TensorFlow 2.15.1 rather than 2.7. Source run: autorunner commit 09d3c8f.

| Validation metric | Poisoned | After two repair rounds |
| --- | ---: | ---: |
| Accuracy | 48.1% | 49.8% |
| Macro recall | 48.1% | 49.8% |

Training: 18.600 seconds. Repair: 4.617 seconds including validation; the authors’ timer reports 3.395 seconds after subtracting some analysis. These are single-run measurements, not a speedup comparison.

Airplane recall increased from 28% to 55%; ship recall decreased from 76% to 59%. The final fixed two-round checkpoint is reported; the intermediate checkpoint reached 49.9%. Overall improvement does not imply every class benefits.

Both checkpoints were reloaded and their validation confusion matrices reproduced exactly. Manifest/weight hashes, disjoint splits, and poison replacements were verified. Full manifests and weights remain in runs/pilot_001 on JupyterHub; hashes are in metrics.json.

This is a small pipeline pilot, not a replication of the paper’s reported accuracy or evidence for the minority-class hypothesis. There is no clean retraining reference yet, no minority-class condition, and no final test evaluation. The extension is not implemented.
