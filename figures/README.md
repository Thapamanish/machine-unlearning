# Figures

These editable SVG figures use the final locked test results. Generate them with `python3 figures/generate.py`.

1. Project story: poisoning, repair and evaluation.
2. Training imbalance and label flips.
3. Cat recall for all five methods and four conditions.
4. Paired class-aware minus random cat recall, including all four seeds.
5. Cat and dog recall tradeoffs.

The figures are descriptive. The four seeds share the same test examples; training and sampler choices followed validation exploration. Retraining and fine-tuning have different workloads than the repair methods. The repair approach is adapted from the paper and does not certify forgetting.
