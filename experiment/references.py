"""Retrain and fine-tune on corrected labels using an existing paired run."""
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
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import tensorflow as tf
from tf_runtime import configure
from Applications.Poisoning.model import get_VGG_CIFAR10

PIN = '10fadb2dc1ac0128b56b4450907c4affb508a8f2'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    prior = json.loads((source / 'metrics.json').read_text())
    if prior['status'] != 'completed' or prior['upstream_commit'] != PIN:
        raise ValueError('Source run is incomplete or has unexpected upstream version')
    upstream = ROOT / 'upstream/MachineUnlearning'
    if subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip() != PIN or subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('Upstream checkout must be clean and match the pinned revision')
    manifest_path = source / 'manifest.npz'
    if sha(manifest_path) != prior['manifest_sha256']:
        raise ValueError('Source manifest hash does not match source metrics')
    checkpoint = source / 'poisoned.weights.h5'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    checkpoint_sha = sha(checkpoint)
    config, seed = prior['config'], prior['seed']
    manifest = np.load(manifest_path, allow_pickle=False)
    train, validation = manifest['train_ids'], manifest['validation_ids']
    clean, poisoned, flips = manifest['clean_labels'], manifest['poisoned_labels'], manifest['poison_local_ids']
    if len(np.unique(train)) != len(train) or len(np.unique(validation)) != len(validation) or np.intersect1d(train, validation).size:
        raise ValueError('Invalid split')
    if not np.array_equal(np.sort(np.flatnonzero(clean != poisoned)), np.sort(flips)):
        raise ValueError('Poison indices do not match manifest')
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = configure()
    tf.keras.utils.set_random_seed(seed)
    (images, labels), test = tf.keras.datasets.cifar10.load_data()
    del test
    labels = labels.reshape(-1)
    if not np.array_equal(labels[train], clean):
        raise ValueError('Saved labels do not match CIFAR training data')
    x, vx = images[train].astype('float32'), images[validation].astype('float32')
    y, vy = tf.keras.utils.to_categorical(clean, 10), labels[validation]
    target = config['target_class']
    def evaluate(model):
        pred = model.predict(vx, batch_size=128, verbose=0).argmax(1)
        cm = np.zeros((10, 10), dtype=int); np.add.at(cm, (vy, pred), 1)
        recall = cm.diagonal() / cm.sum(axis=1)
        return {'accuracy': float(np.mean(pred == vy)), 'macro_recall': float(recall.mean()),
                'target_recall': float(recall[target]), 'per_class_recall': recall.tolist(), 'confusion_matrix': cm.tolist()}
    # This reload check validates that the checkpoint and split match the original reported run.
    model = get_VGG_CIFAR10(lr_init=config['learning_rate'], dense_units=config['dense_units'])
    model.load_weights(str(checkpoint))
    before = evaluate(model)
    if before['confusion_matrix'] != prior['results']['poisoned']['confusion_matrix']:
        raise ValueError('Poisoned checkpoint does not reproduce source validation confusion matrix')
    del model
    tf.keras.backend.clear_session()
    # Fresh initialization and optimizer. Same seed and training schedule as poisoned run.
    tf.keras.utils.set_random_seed(seed)
    retrained = get_VGG_CIFAR10(lr_init=config['learning_rate'], dense_units=config['dense_units'])
    start = time.perf_counter()
    retrained.fit(x, y, epochs=config['epochs'], batch_size=config['training_batch_size'], verbose=2)
    retrain_time = time.perf_counter() - start
    retrain_metrics = evaluate(retrained)
    retrained_path = args.output / 'retrained.weights.h5'
    retrained.save_weights(str(retrained_path))
    del retrained
    tf.keras.backend.clear_session()
    # Paper's fine-tuning style: fresh SGD optimizer, one full corrected-data epoch.
    tf.keras.utils.set_random_seed(seed + 10000)
    tuned = get_VGG_CIFAR10(lr_init=0.01, dense_units=config['dense_units'], sgd=True)
    tuned.load_weights(str(checkpoint))
    start = time.perf_counter()
    tuned.fit(x, y, epochs=1, batch_size=config['training_batch_size'], verbose=2)
    fine_time = time.perf_counter() - start
    tuned_metrics = evaluate(tuned)
    tuned_path = args.output / 'fine_tuned.weights.h5'
    tuned.save_weights(str(tuned_path))
    result = {'status': 'completed', 'source_condition': prior['condition'], 'seed': seed,
              'source_manifest_sha256': sha(manifest_path), 'source_poisoned_checkpoint_sha256': checkpoint_sha,
              'source_poisoned_confusion_matches': True, 'upstream_commit': PIN, 'config': config,
              'runtime': runtime, 'poisoned': before,
              'retraining': {'validation': retrain_metrics, 'seconds': retrain_time,
                             'epochs': config['epochs'], 'optimizer': 'Adam AMSGrad', 'learning_rate': config['learning_rate'],
                             'checkpoint_sha256': sha(retrained_path)},
              'fine_tuning': {'validation': tuned_metrics, 'seconds': fine_time, 'epochs': 1,
                              'optimizer': 'SGD', 'learning_rate': 0.01, 'starting_weights': 'source poisoned checkpoint',
                              'checkpoint_sha256': sha(tuned_path)},
              'timing_scope': 'fit only; excludes validation, checkpoint I/O, model construction and data loading',
              'limitations': ['adapted runtime and short training schedule', 'validation only',
                              'retraining and fine-tuning do not share the two-round correction-draw budget',
                              'no certified forgetting']}
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
