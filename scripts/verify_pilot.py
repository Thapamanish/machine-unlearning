"""Reload saved pilot checkpoints and verify manifests and validation metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream/MachineUnlearning"))
import numpy as np
import tensorflow as tf
from tf_runtime import configure
from Applications.Poisoning.model import get_VGG_CIFAR10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/pilot_001")
    args = parser.parse_args()
    configure()
    tf.keras.utils.set_random_seed(42)
    metrics = json.loads((args.run / "metrics.json").read_text())
    config = metrics["config"]
    manifest_path = args.run / "manifest.npz"
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == metrics["manifest_sha256"]
    manifest = np.load(manifest_path, allow_pickle=False)
    train, validation = manifest["train_ids"], manifest["validation_ids"]
    assert len(np.unique(train)) == len(train) == 10 * config["train_per_class"]
    assert len(np.unique(validation)) == len(validation) == 10 * config["validation_per_class"]
    assert not np.intersect1d(train, validation).size
    clean, poisoned, flips = manifest["clean_labels"], manifest["poisoned_labels"], manifest["poison_local_ids"]
    assert np.array_equal(np.sort(np.flatnonzero(clean != poisoned)), np.sort(flips))
    assert len(np.unique(flips)) == config["poison_budget"]
    assert np.all(poisoned[flips] == 9 - clean[flips])
    assert np.all(np.bincount(clean[flips], minlength=10) == config["poison_budget"] // 10)
    (images, labels), unused_official_test = tf.keras.datasets.cifar10.load_data()
    del unused_official_test
    labels = labels.reshape(-1)
    assert np.array_equal(clean, labels[train])
    assert np.all(np.bincount(labels[validation], minlength=10) == config["validation_per_class"])
    x, truth = images[validation].astype("float32"), labels[validation]
    model = get_VGG_CIFAR10(lr_init=config["learning_rate"], dense_units=config["dense_units"])
    for name, checkpoint in (("poisoned", "poisoned.weights.h5"),
                             ("random_repair", "random_repaired.weights.h5")):
        path = args.run / checkpoint
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metrics["checkpoint_sha256"][checkpoint]
        model.load_weights(str(path))
        prediction = model.predict(x, batch_size=128, verbose=0).argmax(1)
        cm = np.zeros((10, 10), dtype=int)
        np.add.at(cm, (truth, prediction), 1)
        assert np.array_equal(cm, metrics[name]["confusion_matrix"]), name
        np.testing.assert_allclose(cm.diagonal()/cm.sum(1), metrics[name]["per_class_recall"], atol=1e-12)
        assert float(np.mean(prediction == truth)) == metrics[name]["accuracy"]
    result = {"status": "passed", "run": "pilot_001", "checkpoints_reloaded": 2,
              "manifest_hash_matches": True, "checkpoint_hashes_match": True,
              "splits_disjoint_and_unique": True, "poison_indices_and_replacements_match": True,
              "recomputed_validation_confusion_matrices_match": True,
              "final_test_evaluated": False, "training_performed": False}
    output = ROOT / "results/pilot_001_verification"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
