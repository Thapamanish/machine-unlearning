# Repairing Poisoned Models: Does Class-Aware Machine Unlearning Protect a Minority Class?

**CY632: Privacy and Security in Modern Computing**  
**Author:** Manish Thapa  
**Status:** Draft for student review; verify formatting and course instructions before submission.

## Abstract

Incorrect training labels can make an image classifier perform poorly on a class that is already underrepresented. We study whether a small change to the selection of correction batches can improve that class's performance under a fixed repair budget. Starting from the label-correction method of Warnecke et al. [1], we compare uniform random selection of training errors with a sampler that tries to include at least 50% examples from the affected class. Both methods start from the same poisoned model and use two correction batches of 32 examples. We evaluate CIFAR-10 models with balanced and imbalanced training sets, 10% and 50% cat-to-dog label flips, and four paired seeds. On the final test set, the class-aware sampler changes mean cat recall relative to random by +1.25, 0, +1.40, and +0.15 percentage points in the four conditions, respectively. The gains are modest, and dog recall sometimes declines. These results are exploratory: the training schedule and sampler were chosen after examining validation results, and four seeds share the same test images. The experiment evaluates predictive performance after an approximate correction procedure; it does not demonstrate certified forgetting.

## 1. Introduction

A model trained on incorrect labels may learn an association that its owner later wants to remove. For example, if some photographs of cats are labeled as dogs, the model may become less likely to recognize cats. Retraining on corrected labels provides a natural reference, but it can require a complete new training run. Machine unlearning asks whether a model can be updated to reduce the influence of unwanted training information without starting over [1].

This project asks: **Under a fixed repair budget, can class-aware correction batches recover a poisoned minority class better than random correction batches?** The proposal is simple: when selecting examples for correction, reserve at least half of a batch for errors belonging to the affected class whenever enough such errors are available. The purpose is to give the harmed class more attention during a small number of updates. Improvement is a hypothesis, and our experiment includes conditions where the rule makes little or no difference.

Figure 1 shows the narrative of the study. The owner is assumed to know the correct labels for the training examples. This is a strong assumption: detecting poisoning and recovering correct labels are outside the experiment. The contribution is an empirical investigation of a particular sampling rule, not a claim that class-aware or fairness-aware unlearning is new.

![Project story: poisoned labels, repair, and evaluation](figures/01_project_story.svg)

*Figure 1. A model is trained on data containing flipped labels, then repaired using either random or class-aware correction batches. Both repair methods begin from the same poisoned model.*

## 2. Background and related work

Warnecke et al. [1] study unlearning features and labels. Their label-correction approach uses gradients to adjust model parameters in response to replacing old labels with corrected labels. In a first-order update, the model moves in the direction implied by the difference between the corrected-label and old-label loss gradients. A second-order approach additionally uses curvature information. The paper and released code already examine sequential updates and batches; these are not the new idea in this project.

The released CIFAR procedure repeatedly finds training examples that the current model predicts incorrectly, selects a batch, and applies a correction update. Its current hard predictions serve as the old labels. Updates are restricted to the final six trainable tensors, covering the dense head and its batch-normalization parameters. This project uses the authors' first-order update in an adapted surrounding loop that records the sampling choices and permits the class-aware comparison. It is not a faithful numerical reproduction of the paper's reported results: the data subsets, model schedule, validation protocol, software environment, and sampling experiment differ. The original authors' source and MIT license are preserved [2].

Other research also considers uneven outcomes from unlearning. *Fair Machine Unlearning* [3] addresses fairness in instance removal, while *Group-robust Machine Unlearning* [4] studies differences across groups and nonuniform deletion requests. *Soft Weighted Machine Unlearning* [5] examines weighted unlearning. These works are related to the motivation for protecting an underperforming group but do not establish the novelty of this exact CIFAR experiment. CIFAR categories are object classes, not demographic protected groups. We use “minority class” to describe training frequency, without making a demographic fairness claim. A more recent comparison of unlearning and fine-tuning for noisy-label correction [6] also motivates including fine-tuning as a reference.

## 3. Experimental design

### 3.1 Data and poisoning

We use CIFAR-10 and the authors' VGG-style convolutional model. In the balanced training condition, each of the ten classes contributes 500 images. In the imbalanced condition, the cat class contributes 100 images and each other class contributes 500. The validation set contains 100 clean examples per class, selected from the official training partition and disjoint from the training subset for each seed. The official test partition contains 10,000 images, with 1,000 per class.

![Balanced and imbalanced training data](figures/02_data_and_poison.svg)

*Figure 2. The imbalanced condition uses one fifth as many cat training images as the balanced condition. The experiment flips either 10% or 50% of the cat labels to dog labels.*

We flip 10% or 50% of the training cat labels to dog. Thus, at the same percentage, the number of changed labels differs across balanced and imbalanced conditions: 50 versus 10 at 10%, and 250 versus 50 at 50%. This 2×2 design separates the chosen class-frequency and flip-rate settings, but it does not hold the absolute number of flips constant. Four seeds (42–45) generate the training and validation splits and poisoning choices. Within each condition and seed, repair methods share the same poisoned checkpoint, training split, and poisoning instance.

### 3.2 Methods and repair budget

We compare five saved models:

1. **Poisoned:** the model trained on the corrupted labels.
2. **Retraining:** a fresh model trained on corrected training labels for the same 20-epoch schedule as the poisoned model.
3. **Fine-tuning:** the poisoned model updated for one full epoch on corrected training labels.
4. **Random repair:** the adapted first-order correction update using uniformly sampled examples from the current training-error pool.
5. **Class-aware repair:** the same update, starting from the same poisoned weights, with a minimum 50% target-class rule for each batch.

The two repair methods use at most two rounds of 32 examples each. For each class-aware batch, the sampler first draws a uniform batch. If fewer than half of the selected examples are true cats, it replaces selected non-cat errors with available cat errors until the minimum is reached or no additional cat errors are available. Both methods use the same corrected-label access, update rule, head parameters, and step size. The error pool is recomputed after each update, so the two methods can follow different trajectories; an example can recur in a later round. All recorded final comparisons used 64 draws per method. The minimum rule does not guarantee that class-aware repair selects more cats over both rounds than a separate random trajectory.

The fixed budget applies to the two repair samplers. Retraining and fine-tuning process different amounts of data and are reference methods rather than equal-workload competitors. Existing elapsed times have different measurement boundaries and method ordering, so they are not sufficient for a defensible speed comparison.

### 3.3 Model selection, audit, and metrics

The poisoned and retrained models use 20 epochs; the schedule was selected using validation results across the four seeds. The repair batch size and sampler rule were also chosen after examining validation outcomes. Consequently, the final test results should be read as exploratory even though the test protocol was locked before producing test predictions. Validation macro recall was still increasing at 20 epochs among the tested schedules, so 20 epochs should not be described as convergence.

Before test evaluation, a validation-only audit checked 16 manifests and 80 checkpoints. It verified source and artifact hashes, split and label records, and reproduced the saved validation confusion matrices. The final evaluator checked the sealed artifacts and the official dataset archive checksum before scoring the fixed test partition. Earlier training scripts loaded the test array returned by the dataset loader and immediately discarded it; they did not compute test metrics or use it for model selection. This access history matters when describing the data boundary.

The primary metric is **cat recall**, the fraction of actual test cats predicted as cats. Overall accuracy is the fraction of all test images correctly classified. Macro recall averages recall across all ten classes, giving each class equal weight. Dog recall and the remaining per-class results help identify tradeoffs. Because the test set contains the same number of examples from each class, its macro recall and overall accuracy are equal apart from rounding. We report results for each of the four seeds as well as their mean.

For the primary class-aware versus random contrast, we also compute a paired bootstrap interval by resampling the 1,000 test cats, using the same sampled cats for both methods and all four seed pairs. The 10,000 bootstrap replicates quantify test-example variability **conditional on these saved models**. They do not include variability from selecting training seeds or choosing the method after validation exploration. The four seeds share one test set and must not be treated as independent test populations.

## 4. Results

### 4.1 Poisoning and imbalance leave cats behind

Figure 3 shows mean test cat recall for all five methods. Under balanced training and 10% label flips, the poisoned model recognizes 29.05% of test cats, compared with 35.35% for the corrected-data retraining reference. At 50% flips, poisoned cat recall falls to 10.28%, while retraining remains at 35.35%. The two retraining entries refer to the matched clean-data reference in the corresponding seed and training condition.

![Cat recall for all methods](figures/03_cat_recall_comparison.svg)

*Figure 3. Mean cat recall on the final test set across four seeds. Retraining and fine-tuning have different workloads from the two repair methods.*

The imbalanced condition is more difficult. With 10% flips, poisoned cat recall is 3.57%, and the retraining reference reaches 4.15%. With 50% flips, the poisoned model recognizes 1.02% of cats and retraining reaches 4.15%. These low values show that correcting labels alone does not necessarily solve the underlying class imbalance in this setup. Overall accuracy remains around 57% for many of these models, illustrating why an aggregate measure can hide poor performance on one class.

### 4.2 A small sampler change produces small, condition-dependent effects

The central comparison is class-aware repair minus random repair on the same poisoned model. Table 1 and Figure 4 show all paired differences. At 10% flips, class-aware repair improves mean cat recall by 1.25 percentage points in balanced training and 1.40 points in imbalanced training. At 50% flips, the mean difference is zero in the balanced condition and 0.15 points in the imbalanced condition. At balanced/50%, the random batches already met the minimum target fraction in the recorded runs, so the two samplers produced the same results.

| Training | Flip rate | Seed differences, percentage points (42–45) | Mean difference | 95% test-example interval |
|---|---:|---|---:|---:|
| Balanced | 10% | +1.9, +2.2, 0.0, +0.9 | +1.25 | +0.925 to +1.600 |
| Balanced | 50% | 0, 0, 0, 0 | 0.00 | 0 to 0 |
| Imbalanced | 10% | +1.2, +2.5, +1.2, +0.7 | +1.40 | +1.050 to +1.775 |
| Imbalanced | 50% | 0, +0.5, 0, +0.1 | +0.15 | +0.050 to +0.275 |

*Table 1. Paired test cat-recall differences: class-aware minus random. Bootstrap intervals condition on the saved models and do not include seed or validation-selection uncertainty.*

![Paired effects across conditions](figures/04_paired_effects.svg)

*Figure 4. Mean paired cat-recall differences and individual seed differences. A zero difference indicates that the two methods recognized the same number of test cats for that seed.*

The intervals in Table 1 can be narrow even when the overall scientific conclusion is uncertain: they describe resampling of test cats for the chosen models. They do not account for trying multiple validation-driven designs or for how another collection of training seeds might behave. The zero-width interval for balanced/50% reflects identical paired test outcomes in these runs, not proof that the methods are equivalent in general.

### 4.3 Gains for cats can coincide with losses for dogs

Figure 5 compares changes in cat and dog recall. In the imbalanced/10% condition, mean cat recall increases from 4.28% with random repair to 5.68% with class-aware repair, while dog recall decreases from 55.50% to 53.88%. In balanced/10%, cat recall increases from 33.18% to 34.43%, while dog recall declines from 49.10% to 48.15%. These tradeoffs matter because a repair that improves the target class can change the model's behavior on another class.

![Cat and dog recall tradeoffs](figures/05_tradeoffs.svg)

*Figure 5. Mean change in test recall when replacing random repair with class-aware repair. Positive values favor the class-aware sampler.*

Macro recall changes only slightly between these two repair methods in the reported conditions. For example, imbalanced/10% changes from 57.65% to 57.63%, despite the cat and dog changes described above. Macro recall is useful, but per-class recall is needed to see which classes gain or lose.

## 5. Discussion and limitations

The findings support a narrow observation: for this model, dataset, poisoning pattern, and selected repair budget, the minimum-50% rule produced modest cat-recall gains in the 10% flip conditions and little or no gain in the 50% conditions. The results do not establish a generally effective protection for minority classes. The balanced/50% case also shows why a minimum rule can be inactive: the random sampler may already include enough target errors.

Several limitations shape this conclusion. First, the study uses one affected class, one destination class, one dataset, one model family, and four seeds. Second, the class-aware rule and training schedule were chosen after looking at validation results. Third, the correction algorithm assumes access to correct labels for the entire training set and scans its error pool; it does not address identifying poisoned examples. Fourth, training with 20 epochs was not shown to converge, and a stronger retraining schedule could change the reference. Fifth, the timing measurements do not use matched boundaries or account consistently for warm-up and ordering. Finally, the saved checkpoints share test examples across seeds, so the reported bootstrap intervals do not describe uncertainty across independently trained models.

The term *unlearning* also needs care. This implementation uses an approximate first-order update adapted from the authors' code. Higher recall after correction indicates predictive utility on this test set. It does not prove that the model has forgotten the poisoned data, match the distribution of a fully retrained model, or provide a certified guarantee for this CNN. Testing those properties would require additional methods and evidence.

## 6. Conclusion

A class-aware minimum in correction batches was easy to express as a modification of the authors' iterative label-correction procedure. Under the selected two-batch budget, it produced modest test cat-recall gains at 10% poisoning and little or no gain at 50%, with some loss in dog recall. The experiment therefore illustrates both the value of measuring class-specific behavior and the limits of assuming that prioritizing a minority class will reliably repair it. Further work could vary the target class and model, study stronger training schedules and timing under consistent measurement boundaries, and evaluate forgetting directly.

## Reproducibility

The project repository contains experiment code, configurations, the locked test protocol, audit seal, per-seed results, predictions, and figure-generation script. The upstream repository is pinned to commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2` and retains its MIT license [2]. The final evaluation ran on an NVIDIA A100 MIG allocation with TensorFlow 2.15.1. See `docs/FINAL_TEST_PROTOCOL.md` and `results/final_test/` for commands, hashes, and recorded outcomes.

## References

[1] A. Warnecke et al., “Machine Unlearning of Features and Labels,” *Network and Distributed System Security Symposium (NDSS)*, 2023. [Paper](https://www.ndss-symposium.org/ndss-paper/machine-unlearning-of-features-and-labels/).

[2] A. Warnecke et al., *MachineUnlearning*, source code, commit `10fadb2dc1ac0128b56b4450907c4affb508a8f2`. [Repository](https://github.com/alewarne/MachineUnlearning).

[3] A. Oesterling et al., “Fair Machine Unlearning,” *AISTATS*, 2024. [Paper](https://proceedings.mlr.press/v238/oesterling24a.html).

[4] De Min et al., “Group-robust Machine Unlearning,” 2025. [Paper](https://arxiv.org/abs/2503.09330).

[5] Qiao et al., “Soft Weighted Machine Unlearning,” preprint, 2025. [Paper](https://arxiv.org/abs/2505.18783).

[6] Santana and Cordeiro, “Forget or Fine-tune?,” preprint, 2026. [Paper](https://arxiv.org/abs/2608.30046).
