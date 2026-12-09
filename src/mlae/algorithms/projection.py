"""Explicit algorithm-owned perturbation correction; no model queries."""
import numpy as np


def project(delta, image, config):
    value = np.asarray(delta, dtype=np.float32)
    single = value.ndim == 1
    flat = value.reshape(-1, image.size)
    if config.norm == "linf":
        flat = np.clip(flat, -config.epsilon, config.epsilon)
    else:
        flat = flat * np.minimum(1., config.epsilon /
                                np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-30))
    flat = (np.clip(image.reshape(1, -1) + flat, config.pixel_min, config.pixel_max)
            - image.reshape(1, -1)).astype(np.float32)
    return flat[0] if single else flat
