# Project context

Updated: 2026-11-21.

- Work style: implement/submit jobs, then stop. Check remote status only when user asks. Keep updates brief; avoid repeated polling and unnecessary tool output to conserve tokens.
- Research question: can class-aware correction batches improve poisoned minority-class recall under matched resources? Hypothesis only; extension not implemented; novelty unconfirmed.
- Upstream: Warnecke et al., NDSS 2023; commit 10fadb2dc1ac0128b56b4450907c4affb508a8f2, MIT license preserved. Original repair samples current training errors against corrected labels and updates six head tensors. A one-source-class poison set alone cannot support meaningful class balancing.
- Isolated remote env: .conda/cy632-tf215, Python 3.10.22, TensorFlow 2.15.1/Keras 2.15.0, CUDA 12.2, cuDNN 8.9.4.25; one A100 MIG GPU selected with memory growth. Other project environments untouched. Exact packages in requirements/tf215-lock.txt.
- Commands run: bash scripts/setup_tf215.sh; bash scripts/tf_python.sh scripts/check_tf215.py; bash scripts/tf_python.sh scripts/small_baseline.py --config configs/small_baseline.json --output runs/pilot_001; bash scripts/tf_python.sh scripts/verify_pilot.py --run runs/pilot_001.
- GPU/math checks passed: GPU matmul sum 512; finite-difference gradient relative error 6.124e-12; update error 0; unchanged-label gradient zero.
- Pilot 001 completed, exit 0: balanced 5,000 train / 1,000 validation, 500 paired flips, seed 42, five epochs, two repair rounds. Validation accuracy/macro recall 48.1% -> 49.8%; training 18.600 s; repair wall 4.617 s including validation (authors timer 3.395 s). No divergence. Adapted runtime/data/protocol; not Figure 9 replication.
- Verification passed: both saved checkpoints reproduce validation confusion matrices exactly; split uniqueness/disjointness, poison indices/replacements and SHA-256s checked. No retraining reference, minority condition or final test evaluation yet. Accuracy recovery is not certified forgetting.
- Main contains research code/config/dependencies/compact results; autorunner and live logs are confined to cy632/autorunner. Evidence on main: results/pilot_001/. Remote weights/manifests: ~/pmsc/cy632-remote/runs/pilot_001/. No further training queued.
- Course: individual graduate work; syllabus report deadline Dec 11, 2026, 11:59 PM; attribute AI assistance. Separate project instructions still needed to verify user-recorded 6–10 pages and five-minute presentation.
- Next, when requested: review pilot and define the controlled minority-class experiment and repair budget before implementing the extension. Do not start a suite or monitor continuously.
