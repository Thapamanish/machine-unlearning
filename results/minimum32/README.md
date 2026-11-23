# Minimum-fraction repair comparison

Sixteen paired runs use the same saved 20-epoch checkpoints and manifests as `results/batch32/`: four seeds, balanced/imbalanced data, 10%/50% cat-to-dog poisoning, two rounds of 32 errors. The new sampler first draws the same seeded uniform batch as random, then replaces non-cat examples only when fewer than half are cats, subject to availability. The minimum rounds up for odd batch sizes. Both methods drew 64 examples in every run. Manifest/checkpoint hashes and source poisoned validation outcomes match the previous fixed-quota runs; random validation confusion matrices also match exactly.

| Training | Poison rate | Random cat recall | Minimum-50% cat recall | Random dog recall | Minimum-50% dog recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 10% | 35.5% | 37.0% | 48.3% | 47.0% |
| Balanced | 50% | 17.8% | 17.8% | 53.0% | 53.0% |
| Imbalanced | 10% | 4.3% | 4.8% | 53.8% | 52.3% |
| Imbalanced | 50% | 1.8% | 1.8% | 51.0% | 50.0% |

Four-seed validation means. Macro recall and per-seed outcomes are in CSV files; full recorded metrics are in `raw/`. At balanced 50% poisoning, random already selects more than half cat errors, so the minimum rule leaves those random batches unchanged and results match. Other conditions show modest changes, including lower dog recall. The method does not establish an improvement across conditions.

The floor is a rule for each method's current error pool, not a guarantee that its total cat draws exceed the separate random method over multiple rounds, because the model and error pool can change after round one. Training schedule and this sampler design were chosen using validation, so results are exploratory and selection-biased. No final-test evaluation or certified-forgetting claim. Timing includes scans and updates and is sensitive to method ordering/warm-up.
