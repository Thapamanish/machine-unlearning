"""Read-only JupyterHub preflight; uses only the standard library."""
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys


def inspect():
    packages = {}
    for name in ("tensorflow", "tensorflow-cpu", "keras", "torch", "torchvision",
                 "numpy", "scipy", "scikit-learn", "jupyterhub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = {"available": False}
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                capture_output=True, text=True, timeout=15, check=False)
            gpu = {"available": result.returncode == 0, "output": result.stdout.strip(),
                   "error": result.stderr.strip(), "returncode": result.returncode}
            devices = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                                     timeout=15, check=False)
            gpu["device_list"] = devices.stdout.strip()
        except subprocess.TimeoutExpired:
            gpu = {"available": False, "error": "nvidia-smi timed out"}
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "packages": packages, "gpu": gpu,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset")}


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
