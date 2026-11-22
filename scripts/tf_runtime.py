"""Select one runtime-visible GPU and grow memory on demand."""
import tensorflow as tf


def configure():
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("TensorFlow cannot see a GPU; do not silently run the pilot on CPU")
    tf.config.set_visible_devices(devices[0], "GPU")
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.config.set_soft_device_placement(False)
    return {"tensorflow": tf.__version__, "visible_physical_gpus": [str(d) for d in devices],
            "selected_gpu": str(devices[0]), "memory_growth": True,
            "build": tf.sysconfig.get_build_info()}
