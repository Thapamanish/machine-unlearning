"""Deterministic selection from the current corrected-label error pool."""
import random


def select(errors, labels, batch_size, target_class, target_fraction, seed, aware):
    errors = list(errors)
    if len(set(errors)) != len(errors) or batch_size <= 0 or not 0 <= target_fraction <= 1:
        raise ValueError('Invalid error pool or sampling configuration')
    rng = random.Random(seed)
    count = min(batch_size, len(errors))
    if not aware:
        return rng.sample(errors, count)
    target = [i for i in errors if labels[i] == target_class]
    others = [i for i in errors if labels[i] != target_class]
    n_target = min(len(target), int(count * target_fraction))
    n_other = min(len(others), count - n_target)
    # Fill any shortfall from the target class; no duplicates within a batch.
    n_target = min(len(target), count - n_other)
    result = rng.sample(target, n_target) + rng.sample(others, n_other)
    rng.shuffle(result)
    return result
