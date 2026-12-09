"""Lp and pixel constraints; queries never implicitly project."""
from __future__ import annotations
import numpy as np


class LpImageConstraint:
    def __init__(self, config, tolerance=1e-6):
        self._norm = config.norm
        self._epsilon = config.epsilon
        self._pixel_min = config.pixel_min
        self._pixel_max = config.pixel_max
        self._tolerance = tolerance

    def _batch(self, delta, image):
        delta = np.asarray(delta, dtype=np.float32)
        single = delta.ndim == 1
        if single:
            delta = delta[None]
        if delta.ndim != 2 or delta.shape[1] != image.size or not len(delta) or not np.isfinite(delta).all():
            raise ValueError("expected finite perturbations [D] or [N,D]")
        return delta, single

    def feasible(self, delta, image):
        flat, single = self._batch(delta, image)
        norm = np.linalg.norm(flat, axis=1) if self._norm == "l2" else np.max(np.abs(flat), axis=1)
        images = image.reshape(1, -1) + flat
        pixels = ((images >= self._pixel_min - self._tolerance)
                  & (images <= self._pixel_max + self._tolerance)).all(1)
        result = (norm <= self._epsilon + self._tolerance) & pixels
        return bool(result[0]) if single else result

    def distances(self, delta):
        delta = np.asarray(delta)
        return float(np.linalg.norm(delta)), float(np.max(np.abs(delta)))
