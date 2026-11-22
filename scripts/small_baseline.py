"""Small adapted CIFAR pilot calling the authors' unchanged first-order loop.

Not a Figure 9 replication, extension, or final-test evaluation.
Requires a compatible TensorFlow/Keras environment; inspect hardware first.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream/MachineUnlearning"
PIN = "10fadb2dc1ac0128b56b4450907c4affb508a8f2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/small_baseline.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for key in ("train_per_class", "validation_per_class", "epochs", "batch_size", "repair_steps"):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["poison_budget"] <= 0 or config["poison_budget"] % 10:
        raise ValueError("Pilot poison budget must be positive and divisible by 10")
    if config["poison_budget"] // 10 > config["train_per_class"]:
        raise ValueError("Poison budget exceeds available class examples")
    if config["train_per_class"] + config["validation_per_class"] > 5000:
        raise ValueError("Requested split exceeds CIFAR training class size")
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise RuntimeError("Upstream revision differs from audited revision")
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Upstream checkout must be unchanged")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    sys.path.insert(0, str(UPSTREAM))
    import numpy as np
    import tensorflow as tf
    from inspect_environment import inspect
    from tf_runtime import configure
    runtime = configure()
    from Applications.Poisoning.model import get_VGG_CIFAR10
    from Applications.Poisoning.poison.label_flip import flip_labels
    from Applications.Poisoning.unlearn.common import iter_approx_retraining
    print("Runtime:", json.dumps(runtime), flush=True)

    # Keras fetches both official partitions. Discard test immediately; never evaluate it here.
    (images, labels), unused_official_test = tf.keras.datasets.cifar10.load_data()
    del unused_official_test
    labels = labels.reshape(-1)
    rng = np.random.default_rng(config["seed"])
    train_ids, val_ids = [], []
    for cls in range(10):
        ids = rng.permutation(np.flatnonzero(labels == cls))
        n, v = config["train_per_class"], config["validation_per_class"]
        train_ids.extend(ids[:n])
        val_ids.extend(ids[n:n + v])
    train_ids = rng.permutation(train_ids)
    val_ids = np.array(val_ids)
    assert not np.intersect1d(train_ids, val_ids).size
    # Authors' preparation stores uint8 0..255 images; preserve that convention.
    x = images[train_ids].astype("float32")
    vx = images[val_ids].astype("float32")
    clean_y = tf.keras.utils.to_categorical(labels[train_ids], 10)
    vy = tf.keras.utils.to_categorical(labels[val_ids], 10)
    poisoned_y, poison_ids = flip_labels(clean_y.copy(), config["poison_budget"], config["seed"])
    assert len(poison_ids) == config["poison_budget"]
    np.savez(args.output / "manifest.npz", train_ids=train_ids, validation_ids=val_ids,
             poison_local_ids=poison_ids, clean_labels=clean_y.argmax(1),
             poisoned_labels=poisoned_y.argmax(1))
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "environment.json").write_text(json.dumps(inspect(), indent=2) + "\n")

    def metrics(model):
        pred = model.predict(vx, batch_size=128, verbose=0).argmax(1)
        truth = vy.argmax(1)
        cm = np.zeros((10, 10), dtype=int)
        np.add.at(cm, (truth, pred), 1)
        recall = cm.diagonal() / cm.sum(1)
        return {"accuracy": float((truth == pred).mean()), "macro_recall": float(recall.mean()),
                "per_class_recall": recall.tolist(), "confusion_matrix": cm.tolist()}

    tf.keras.utils.set_random_seed(config["seed"])
    model = get_VGG_CIFAR10(lr_init=config["learning_rate"], dense_units=config["dense_units"])
    started = time.perf_counter()
    hist = model.fit(x, poisoned_y, validation_data=(vx, vy), epochs=config["epochs"],
                     batch_size=config["batch_size"], verbose=2)
    train_seconds = time.perf_counter() - started
    model.save_weights(str(args.output / "poisoned.weights.h5"))
    before = metrics(model)
    original_weights = model.get_weights()
    # Original sampler uses NumPy's legacy global RNG.
    np.random.seed(config["seed"])
    repair_started = time.perf_counter()
    weights, diverged, authors_seconds = iter_approx_retraining(
        tf.constant(x), tf.constant(clean_y, dtype=tf.int32), model, vx, vy, poison_ids,
        order=1, steps=config["repair_steps"], tau=config["tau"],
        log_dir=str(args.output), verbose=True)
    repair_wall_seconds = time.perf_counter() - repair_started
    model.set_weights(weights)
    if not all(np.isfinite(w).all() for w in weights):
        raise RuntimeError("Repair produced nonfinite weights")
    changed = [i for i, (a, b) in enumerate(zip(original_weights, weights)) if not np.array_equal(a, b)]
    if not changed:
        raise RuntimeError("No model weights changed; investigate before calling pilot successful")
    after = metrics(model)
    model.save_weights(str(args.output / "random_repaired.weights.h5"))
    manifest_hash = hashlib.sha256((args.output / "manifest.npz").read_bytes()).hexdigest()
    checkpoint_hashes = {name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
                         for name in ("poisoned.weights.h5", "random_repaired.weights.h5")}
    # Compact diagnostics are copied through Git; full manifests/checkpoints remain remote.
    (args.output / "metrics_steps.csv").write_text((args.output / "log_step.csv").read_text())
    (args.output / "metrics_batches.csv").write_text((args.output / "log_batch.csv").read_text())
    result = {"status": "completed", "kind": "adapted_small_random_repair_pilot",
              "upstream_commit": revision, "config": config, "split": "validation_only",
              "manifest_sha256": manifest_hash, "poisoned": before, "random_repair": after,
              "training_seconds": train_seconds, "authors_repair_seconds": float(authors_seconds),
              "repair_wall_seconds_including_validation": repair_wall_seconds,
              "checkpoint_sha256": checkpoint_hashes, "runtime": runtime,
              "parameter_count": model.count_params(),
              "diverged": bool(diverged), "changed_weight_indices": changed,
              "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
              "limitations": ["one seed", "balanced pilot", "short training", "no retraining reference yet",
                              "no final test evaluation", "no certified forgetting claim"]}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
