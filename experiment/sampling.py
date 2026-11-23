"""Deterministic selection from the current corrected-label error pool."""
import random
import math


def select(errors, labels, batch_size, target_class, target_fraction, seed, aware):
    errors = list(errors)
    if len(set(errors)) != len(errors) or batch_size <= 0 or not 0 <= target_fraction <= 1:
        raise ValueError('Invalid error pool or sampling configuration')
    rng = random.Random(seed)
    count = min(batch_size, len(errors))
    result = rng.sample(errors, count)
    if not aware:
        return result
    chosen = set(result)
    available = [i for i in errors if labels[i] == target_class and i not in chosen]
    current = sum(labels[i] == target_class for i in result)
    minimum = min(math.ceil(count * target_fraction), current + len(available))
    need = max(0, minimum - current)
    if need:
        replace_positions = rng.sample([i for i, value in enumerate(result) if labels[value] != target_class], need)
        for position, value in zip(replace_positions, rng.sample(available, need)):
            result[position] = value
    return result
