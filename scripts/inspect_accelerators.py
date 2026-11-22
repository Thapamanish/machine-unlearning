"""Bounded, read-only runtime checks; no installs or model training."""
import importlib.util
import json
import shutil
import subprocess
import sys


def probe(command, timeout=60):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
        return {"exit_code": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()[-6000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": type(exc).__name__, "detail": str(exc)}


result = {"interpreter": sys.executable}
if shutil.which("conda"):
    result["conda_environments"] = probe(["conda", "env", "list", "--json"], timeout=20)
else:
    result["conda_environments"] = "conda not on PATH"

torch_code = """
import json, torch
result = {'version': torch.__version__, 'compiled_cuda': torch.version.cuda,
          'cuda_available': torch.cuda.is_available(), 'devices': []}
for i in range(torch.cuda.device_count()):
    device = torch.cuda.get_device_properties(i)
    result['devices'].append({'index': i, 'name': device.name, 'memory_bytes': device.total_memory})
if result['cuda_available']:
    x = torch.ones((8, 8), device='cuda:0')
    result['tiny_matmul_sum'] = (x @ x).sum().item()
    torch.cuda.synchronize()
print(json.dumps(result))
"""
tf_code = """
import json, tensorflow as tf
devices = tf.config.list_physical_devices('GPU')
for device in devices:
    tf.config.experimental.set_memory_growth(device, True)
result = {'version': tf.__version__, 'devices': [str(d) for d in devices]}
if devices:
    tf.config.set_soft_device_placement(False)
    with tf.device('/GPU:0'):
        x = tf.ones((8, 8))
        result['tiny_matmul_sum'] = float(tf.reduce_sum(tf.matmul(x, x)).numpy())
print(json.dumps(result))
"""
for name, code in (("torch", torch_code), ("tensorflow", tf_code)):
    result[name] = probe([sys.executable, "-c", code]) if importlib.util.find_spec(name) else "not installed"
print(json.dumps(result, indent=2))
