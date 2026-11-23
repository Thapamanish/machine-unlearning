# Repair comparisons: batches of 32

Sixteen paired comparisons use the saved 20-epoch poisoned checkpoints from the four factorial conditions and seeds 42–45. Both methods use two rounds of 32 current training errors (64 draws total), the same starting weights, corrected labels, first-order update, and tau. Source validation confusion matrices and manifest hashes were checked. `raw/`, `per_seed.csv` and `summary.csv` preserve the results.

| Training | Poison rate | Random cat recall | Class-aware cat recall | Random dog recall | Class-aware dog recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 10% | 35.5% | 36.8% | 48.3% | 47.0% |
| Balanced | 50% | 17.8% | 15.5% | 53.0% | 56.5% |
| Imbalanced | 10% | 4.3% | 5.3% | 53.8% | 52.0% |
| Imbalanced | 50% | 1.8% | 2.0% | 51.0% | 51.0% |

Four-seed validation means; all methods used exactly 64 draws and each observed error pool had at least 32 examples. At balanced 50% poisoning, random sampling drew 45.5 cat examples on average, whereas the 50% class-aware quota drew 32. The quota can therefore reduce cat representation when cats already dominate the error pool. This implementation balances around a fixed quota; it does not always prioritize cats relative to random.

These are exploratory validation outcomes on a schedule chosen using the same validation sets. They do not establish a general benefit, certified forgetting, or final-test performance. Compare the underlying paired per-seed results and dog/macro recall; no test-set evaluation was performed. Repair time includes scans and updates, excludes final validation and checkpoint writing, and random runs before class-aware, so timings may include order/warm-up effects.
