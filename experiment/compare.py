"""Paired random versus class-aware first-order CIFAR repair, validation only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'upstream/MachineUnlearning'))
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import tensorflow as tf
from tf_runtime import configure
from Applications.Poisoning.model import get_VGG_CIFAR10
from Applications.Poisoning.unlearn.core import approx_retraining
from experiment.sampling import select

PIN = '10fadb2dc1ac0128b56b4450907c4affb508a8f2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/class_aware_pilot.json')
    p.add_argument('--condition', choices=['balanced', 'imbalanced'], required=True)
    p.add_argument('--seed', type=int)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    seed = c['seed'] if a.seed is None else a.seed
    target, destination = c['target_class'], c['flip_to_class']
    if target == destination or not 0 <= target < 10 or not 0 <= destination < 10:
        raise ValueError('Invalid poison classes')
    n_target = c['train_target_balanced'] if a.condition == 'balanced' else c['train_target_imbalanced']
    if not 0 < c['poison_count'] <= n_target or c['repair_rounds'] <= 0 or c['repair_batch_size'] <= 0:
        raise ValueError('Invalid poison count or repair budget')
    upstream = ROOT / 'upstream/MachineUnlearning'
    if subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip() != PIN:
        raise RuntimeError('Unexpected upstream revision')
    if subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Upstream checkout must be clean')
    a.output.mkdir(parents=True, exist_ok=False)
    runtime = configure()
    tf.keras.utils.set_random_seed(seed)
    (images, labels), official_test = tf.keras.datasets.cifar10.load_data()
    del official_test
    labels = labels.reshape(-1)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for cls in range(10):
        indices = rng.permutation(np.flatnonzero(labels == cls))
        v = c['validation_per_class']
        n = n_target if cls == target else c['train_per_majority_class']
        if n + v > len(indices):
            raise ValueError('Requested split exceeds class size')
        validation.extend(indices[:v]); train.extend(indices[v:v+n])
    train = np.asarray(train); validation = np.asarray(validation)
    poison_candidates = np.flatnonzero(labels[train] == target)
    # Select from the same target-class prefix in both conditions.
    # Preserve the earlier shared-prefix selection when possible; large balanced
    # poison budgets also draw from the remaining target-class examples.
    poison_pool = min(n_target, max(c['train_target_imbalanced'], c['poison_count']))
    poison = np.random.default_rng(seed + 1).choice(poison_pool, c['poison_count'], replace=False)
    poison = poison_candidates[poison]
    order = rng.permutation(len(train)); train = train[order]
    poison = np.flatnonzero(np.isin(order, poison))
    clean = labels[train].copy(); poisoned = clean.copy(); poisoned[poison] = destination
    assert len(poison) == c['poison_count'] and not np.intersect1d(train, validation).size
    np.savez(a.output / 'manifest.npz', train_ids=train, validation_ids=validation,
             poison_local_ids=poison, clean_labels=clean, poisoned_labels=poisoned)
    x = images[train].astype('float32'); vx = images[validation].astype('float32')
    vy = labels[validation]; clean_onehot = tf.keras.utils.to_categorical(clean, 10)
    train_onehot = tf.keras.utils.to_categorical(poisoned, 10)
    model = get_VGG_CIFAR10(lr_init=c['learning_rate'], dense_units=c['dense_units'])
    start = time.perf_counter()
    model.fit(x, train_onehot, epochs=c['epochs'], batch_size=c['training_batch_size'], verbose=2)
    training_seconds = time.perf_counter() - start
    initial = model.get_weights()
    model.save_weights(str(a.output / 'poisoned.weights.h5'))
    def evaluate():
        pred = model.predict(vx, batch_size=128, verbose=0).argmax(1)
        cm = np.zeros((10, 10), dtype=int); np.add.at(cm, (vy, pred), 1)
        recall = cm.diagonal() / cm.sum(axis=1)
        return {'accuracy': float(np.mean(pred == vy)), 'macro_recall': float(recall.mean()),
                'target_recall': float(recall[target]), 'per_class_recall': recall.tolist(), 'confusion_matrix': cm.tolist()}
    results = {'poisoned': evaluate()}
    for mode in ['random', 'class_aware']:
        model.set_weights(initial)
        draws, trace = [], []
        start = time.perf_counter()
        for step in range(c['repair_rounds']):
            predictions = model.predict(x, batch_size=128, verbose=0).argmax(1)
            errors = np.flatnonzero(predictions != clean)
            selected = select(errors.tolist(), clean, c['repair_batch_size'], target,
                              c['target_fraction'], seed * 1000 + step, mode == 'class_aware')
            if not selected:
                trace.append({'round': step + 1, 'error_pool': 0, 'draws': 0, 'reason': 'empty error pool'})
                break
            old = tf.keras.utils.to_categorical(predictions[selected], 10)
            weights, diverged = approx_retraining(model, tf.constant(x[selected]), tf.constant(old),
                                                  tf.constant(x[selected]), tf.constant(clean_onehot[selected]),
                                                  order=1, tau=c['tau'])
            if diverged or not all(np.isfinite(w).all() for w in weights):
                raise RuntimeError('Nonfinite or divergent repair')
            model.set_weights(weights)
            draws.extend(selected)
            trace.append({'round': step + 1, 'error_pool': int(len(errors)), 'draws': len(selected),
                          'target_draws': int(np.sum(clean[selected] == target)), 'indices': selected})
        elapsed = time.perf_counter() - start
        model.save_weights(str(a.output / (mode + '.weights.h5')))
        results[mode] = {'validation': evaluate(), 'repair_seconds': elapsed, 'trace': trace,
                         'total_draws': len(draws), 'unique_draws': len(set(draws)),
                         'repeated_draws': len(draws) - len(set(draws))}
    result = {'status': 'completed', 'condition': a.condition, 'seed': seed, 'config': c,
              'upstream_commit': PIN, 'runtime': runtime, 'training_seconds': training_seconds,
              'manifest_sha256': digest(a.output / 'manifest.npz'), 'results': results,
              'limitations': ['adapted original random repair loop', 'validation only', 'no retraining or fine-tuning baseline', 'no certified forgetting']}
    (a.output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
