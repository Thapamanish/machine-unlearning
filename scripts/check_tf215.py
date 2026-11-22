"""Check GPU execution and original first-order math before CIFAR training."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream/MachineUnlearning"))
import numpy as np
import tensorflow as tf
from tf_runtime import configure
from Applications.Poisoning.unlearn.core import get_gradients_diff, approx_retraining


runtime = configure()
tf.keras.utils.set_random_seed(42)
with tf.device("/GPU:0"):
    x_gpu = tf.ones((8, 8))
    gpu_sum = float(tf.reduce_sum(tf.matmul(x_gpu, x_gpu)).numpy())
    gpu_device = x_gpu.device
assert gpu_sum == 512.0 and "GPU" in gpu_device

# Small float64 network, three Dense layers = six trainable tensors.
# CPU finite difference avoids GPU float32 round-off; GPU is verified above.
with tf.device("/CPU:0"):
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(2,), dtype="float64"),
        tf.keras.layers.Dense(3, activation="tanh", dtype="float64"),
        tf.keras.layers.Dense(3, activation="tanh", dtype="float64"),
        tf.keras.layers.Dense(2, activation="softmax", dtype="float64")])
    model.compile(loss=tf.keras.losses.categorical_crossentropy)
    x = tf.constant([[.2, .4], [-.3, .7], [.5, -.1]], dtype=tf.float64)
    old = tf.constant([[1., 0.], [0., 1.], [1., 0.]], dtype=tf.float64)
    corrected = 1. - old
    original = model.get_weights()
    gradient = get_gradients_diff(model, x, old, x, corrected)
    rng = np.random.default_rng(42)
    direction = [rng.normal(size=w.shape) for w in original]
    norm = np.sqrt(sum(np.sum(d * d) for d in direction))
    direction = [d / norm for d in direction]
    analytic = sum(float(np.sum(g.numpy() * d)) for g, d in zip(gradient, direction))
    def objective():
        prediction = model(x, training=False)
        return float(tf.reduce_sum(model.loss(corrected, prediction) - model.loss(old, prediction)).numpy())
    epsilon = 1e-5
    model.set_weights([w + epsilon * d for w, d in zip(original, direction)])
    plus = objective()
    model.set_weights([w - epsilon * d for w, d in zip(original, direction)])
    minus = objective()
    numeric = (plus - minus) / (2 * epsilon)
    model.set_weights(original)
    relative_error = abs(numeric - analytic) / max(abs(numeric), abs(analytic), 1e-12)
    assert relative_error < 1e-5, (numeric, analytic, relative_error)
    tau = 2e-5
    updated, diverged = approx_retraining(model, x, old, x, corrected, order=1, tau=tau)
    expected = [w - tau * g.numpy() for w, g in zip(original, gradient)]
    max_update_error = max(float(np.max(np.abs(a - b))) for a, b in zip(updated, expected))
    assert not diverged and max_update_error < 1e-12
    noop = get_gradients_diff(model, x, old, x, old)
    assert all(np.all(g.numpy() == 0) for g in noop)

output = ROOT / "results/tf215_setup"
output.mkdir(parents=True, exist_ok=True)
result = {"status": "passed", "runtime": runtime, "gpu_device": gpu_device,
          "gpu_matmul_sum": gpu_sum, "gradient_analytic": analytic,
          "gradient_finite_difference": numeric, "gradient_relative_error": relative_error,
          "max_update_error": max_update_error, "noop_gradient_zero": True,
          "python": sys.version, "interpreter": sys.executable,
          "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()}
(output / "metrics_environment.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
