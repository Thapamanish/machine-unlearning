"""Summarize the one locked CIFAR-10 test evaluation and paired bootstrap."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import tarfile

import numpy as np

ARCHIVE_SHA = '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce'
METHODS = ('poisoned', 'retraining', 'fine_tuning', 'random', 'class_aware')


def test_labels(archive_path):
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA:
        raise ValueError('CIFAR archive SHA-256 mismatch')
    with tarfile.open(archive_path, 'r:gz') as archive:
        with archive.extractfile('cifar-10-batches-py/test_batch') as stream:
            batch = pickle.load(io.BytesIO(stream.read()), encoding='bytes')
    labels = np.asarray(batch[b'labels'], dtype=np.int64)
    if labels.size != 10000 or np.bincount(labels, minlength=10).tolist() != [1000] * 10:
        raise ValueError('Unexpected CIFAR-10 test labels/counts')
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bootstrap-replicates', type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap_replicates < 1000:
        raise ValueError('Use at least 1,000 bootstrap replicates')

    result = json.loads(args.input.read_text())
    if result.get('status') != 'completed' or len(result.get('results', [])) != 80:
        raise ValueError('Expected one completed evaluation of 80 checkpoints')
    labels = test_labels(args.archive)
    rows = result['results']
    by_id = {}
    per_seed = []
    for row in rows:
        key = (row['id'], row['method'])
        if key in by_id or row['method'] not in METHODS:
            raise ValueError('Duplicate or unexpected model result')
        pred = np.asarray(row['predictions'], dtype=np.int64)
        if pred.shape != labels.shape or np.any((pred < 0) | (pred > 9)):
            raise ValueError('Invalid prediction vector')
        by_id[key] = pred
        metrics = row['metrics']
        parts = row['id'].split('_')
        per_seed.append({'condition': parts[0], 'flip_rate': int(parts[1]), 'seed': int(parts[2]),
                         'method': row['method'], 'cat_recall': metrics['target_recall'],
                         'macro_recall': metrics['macro_recall'], 'accuracy': metrics['accuracy'],
                         'dog_recall': metrics['per_class_recall'][5]})
    expected_ids = {f'{condition}_{rate}_{seed}' for condition in ('balanced', 'imbalanced')
                    for rate in (10, 50) for seed in (42, 43, 44, 45)}
    if len(by_id) != 80 or {key[0] for key in by_id} != expected_ids:
        raise ValueError('Expected exactly 16 unique condition/rate/seed groups')

    rng = np.random.default_rng(6322026)
    cat_indices = np.flatnonzero(labels == 3)
    bootstrap = {}
    paired = []
    for condition in ('balanced', 'imbalanced'):
        for rate in (10, 50):
            ids = [f'{condition}_{rate}_{seed}' for seed in (42, 43, 44, 45)]
            differences = np.stack([((by_id[(i, 'class_aware')][cat_indices] == 3).astype(float) -
                                     (by_id[(i, 'random')][cat_indices] == 3).astype(float))
                                    for i in ids])
            point_by_seed = differences.mean(axis=1)
            draws = rng.integers(0, len(cat_indices), size=(args.bootstrap_replicates, len(cat_indices)))
            replicates = differences[:, draws].mean(axis=(0, 2))
            key = f'{condition}_{rate}'
            bootstrap[key] = {'mean_difference': float(point_by_seed.mean()),
                              'seed_differences': [float(x) for x in point_by_seed],
                              'ci95_test_examples': [float(x) for x in np.quantile(replicates, [0.025, 0.975])],
                              'bootstrap_replicates': args.bootstrap_replicates,
                              'seed': 6322026}
            paired.append({'condition': condition, 'flip_rate': rate,
                           'mean_cat_recall_difference': float(point_by_seed.mean()),
                           'ci95_low': float(np.quantile(replicates, 0.025)),
                           'ci95_high': float(np.quantile(replicates, 0.975)),
                           **{f'seed_{seed}_difference': float(value)
                              for seed, value in zip((42, 43, 44, 45), point_by_seed)}})

    args.output.mkdir(parents=True, exist_ok=False)
    # Preserve predictions in a compact file small enough for the autorunner's
    # bounded Git artifact mirror, while retaining the evaluator's original file.
    compact_path = args.output / 'metrics_test_compact.json'
    compact_path.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    with (args.output / 'test_summary_per_seed.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_seed[0]))
        writer.writeheader(); writer.writerows(per_seed)
    with (args.output / 'test_summary_paired_contrasts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader(); writer.writerows(paired)
    summary = {'evaluation_file': str(args.input), 'test_archive_sha256': ARCHIVE_SHA,
               'interpretation': '95% intervals resample test examples conditional on these models; they do not include training-seed or validation-selection uncertainty.',
               'paired_cat_recall_bootstrap': bootstrap}
    (args.output / 'test_metrics_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'groups': len(expected_ids), 'models': len(by_id), 'paired_contrasts': paired}, indent=2))


if __name__ == '__main__':
    main()
