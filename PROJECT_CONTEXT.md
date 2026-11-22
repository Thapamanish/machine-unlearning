# CY632 project context

Updated: 2026-11-21 (America/Los_Angeles).

- Question: under a fixed repair budget, does class-aware correction-batch sampling improve poisoned minority-class recall? This is a hypothesis; novelty and improvement are unconfirmed.
- User: individual CS graduate student; explain choices simply. AI assistance allowed by professor; syllabus also requires attribution for generated material.
- Scope: CIFAR-10, CNN, balanced/imbalanced data, known label replacements; poisoned/retrained/fine-tuned/original random repair/proposed repair; paired splits and poisoning, several seeds, validation separate from final test. No certified-forgetting claim for CNNs.
- Execution: SDSU JupyterHub confirmed. GPU model and memory UNKNOWN. User requests an auto runner like the previous DQN project. Connection cell/script/URL requested; no remote connection established. Do not choose CUDA/framework installation until preflight output arrives.
- Local: initially empty directory, no parent Git repository; macOS arm64, /usr/bin/python3 3.9.6; no NumPy/TensorFlow/PyTorch installed in that interpreter.
- Authors' source downloaded unchanged into `upstream/MachineUnlearning`, sparse checkout excluding models/data. Commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2`; MIT license retained (including upstream placeholder copyright). Not a submodule.
- Confirmed from syllabus: graduate students work individually; final report due Fri Dec 11, 2026, 11:59 PM; report 20% and presentation 10% of course grade. Project instruction file not found in supplied course folder listing. Report length 6–10 pages and five-minute presentation remain user-provided, unverified requirements.
- Key finding: production repair code samples current errors across corrected training labels, substitutes current predictions as old labels, and updates the last six trainable tensors. This differs from a direct known-old-label gradient update.
- Design issue: all known poisoned examples from one true class make class-balanced sampling of only that set degenerate. Specify sampling across the entire training-error pool before implementing the extension.
- Commands run: `git clone --depth 1 --filter=blob:none --no-checkout https://github.com/alewarne/MachineUnlearning.git upstream/MachineUnlearning`; sparse checkout excludes `/models/` and `/train_test_data/`; `git ... rev-parse HEAD`; local package inspection.
- Results: NO model training or CIFAR experiment has run. No measured repair/accuracy results. No extension implemented. See `docs/INITIAL_AUDIT.md` and `README.md`.
- Next: obtain auto-runner connection and execute `scripts/inspect_environment.py` on JupyterHub. Select compatible isolated environment, then run exactly one small random-repair baseline using `scripts/small_baseline.py`. Inspect logged validation metrics before any extension or suite.
