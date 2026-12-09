"""Load the shared CEC2027 image/target pool as score- or label-only problems."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from mlae.benchmarks.cec2027.paths import pool_directories, resource_root
from mlae.benchmarks.cec2027.config import normalize_track, read_track_config
from mlae.benchmarks.cec2027.model_loader import (
    build_pool_model,
    checkpoint_for,
    checkpoint_identity,
)
from mlae.attack import AttackSample, AttackConfig
from mlae.attack.backends import TorchModelBackend
from mlae.attack.targets import TargetSpec


class CEC2027ProblemSet:
    """One model/dataset pool exposed through one competition track.

    The same saved image and target arrays are used by Track 1 and Track 2.
    A model is loaded once per ProblemSet (or injected to share it between
    tracks); each item is an immutable AttackSample.
    """

    def __init__(
        self,
        track,
        model_name: str,
        dataset_name: str,
        model=None,
        device: str = "cpu",
        competition_root: str | Path | None = None,
        *,
        data_dir: str | Path | None = None,
    ):
        self.track = normalize_track(track)
        self.config = read_track_config(self.track)
        if model_name not in self.config["models"]:
            raise ValueError(f"Model is not configured for CEC2027: {model_name}")
        if dataset_name not in self.config["datasets"]:
            raise ValueError(f"Dataset is not configured for CEC2027: {dataset_name}")

        self.model_name = model_name
        self.dataset_name = dataset_name
        self.device = str(device)
        self.data_dir = resource_root(data_dir)
        self.competition_root = (
            Path(competition_root).expanduser() if competition_root is not None else None
        )
        images_root, targets_root = pool_directories(
            self.config,
            competition_root_override=self.competition_root,
            data_dir=self.data_dir if data_dir is not None else None,
        )
        self.image_dir = images_root / dataset_name / model_name
        self.target_dir = targets_root / dataset_name / model_name

        manifest_path = self.target_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"CEC2027 targets are missing for {model_name}/{dataset_name}: "
                f"{manifest_path}. Install the matching fixed image and target pool."
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.checkpoint_path = self._validate_manifest()

        self.original_labels = np.load(
            self.target_dir / "original_labels.npy"
        ).astype(np.int8)
        self.target_labels = np.load(
            self.target_dir / "target_labels.npy"
        ).astype(np.int8)
        self.target_mask = np.load(
            self.target_dir / "target_mask.npy"
        ).astype(bool)
        self.source_indices = np.load(
            self.target_dir / "source_indices.npy"
        ).astype(np.int64)
        self.samples = json.loads(
            (self.target_dir / "samples.json").read_text(encoding="utf-8")
        )
        self._validate_arrays()

        if model is None:
            model, _, self.dataset_metadata = build_pool_model(
                model_name, dataset_name, int(self.manifest["class_count"]),
                device=self.device, data_dir=self.data_dir,
            )
        else:
            self.dataset_metadata = {
                "classes": int(self.manifest["class_count"]),
                "checkpoint": checkpoint_identity(self.checkpoint_path),
                "image_size": int(self.manifest["image_size"]),
            }
        self.model = model

    def _validate_manifest(self):
        expected_samples = int(self.config["samples"])
        expected_size = int(self.config["image_size"])
        if self.manifest.get("format") != "cec2027-image-target-pool-v1":
            raise ValueError("Unknown CEC2027 pool format")
        for key, expected in (
            ("model", self.model_name),
            ("dataset", self.dataset_name),
            ("sample_count", expected_samples),
            ("image_size", expected_size),
            ("target_spec", self.config["target_spec"]),
            ("correct_predictions", expected_samples),
        ):
            if self.manifest.get(key) != expected:
                raise ValueError(
                    f"CEC2027 pool mismatch for {self.model_name}/{self.dataset_name}: "
                    f"{key}={self.manifest.get(key)!r}, expected {expected!r}"
                )
        if float(self.manifest.get("accuracy_on_selected", 0.0)) != 1.0:
            raise ValueError("The saved pool is not 100% clean-correct")

        checkpoint = checkpoint_for(self.model_name, self.dataset_name, data_dir=self.data_dir)
        saved = self.manifest.get("checkpoint")
        if not isinstance(saved, dict) or not isinstance(saved.get("path"), str):
            raise ValueError("The fixed pool manifest is missing its checkpoint identity")
        # Bundled paths are relative to data_dir. Older manifests used absolute paths.
        expected = dict(saved, path=str(self.data_dir / saved["path"]))
        if checkpoint_identity(checkpoint) != expected:
            raise RuntimeError(
                "The checkpoint in checkpoints/best differs from the pool manifest"
            )
        return checkpoint

    def _validate_arrays(self):
        expected = (
            int(self.config["samples"]),
            int(self.manifest["class_count"]),
        )
        for name, array in (
            ("original_labels", self.original_labels),
            ("target_labels", self.target_labels),
            ("target_mask", self.target_mask),
        ):
            if array.shape != expected:
                raise ValueError(f"{name} has shape {array.shape}; expected {expected}")
        if self.source_indices.shape != (expected[0],):
            raise ValueError("source_indices has an invalid shape")
        if len(self.samples) != expected[0]:
            raise ValueError("samples.json does not contain the configured number of images")
        if not np.isin(self.original_labels, [0, 1]).all():
            raise ValueError("Original labels must be binary 0/1")
        if not np.isin(self.target_labels, [0, 1]).all():
            raise ValueError("Target labels must be binary 0/1")
        if not self.target_mask.all():
            raise ValueError("preserve_others=true requires all target-mask entries to be active")

        spec = TargetSpec.from_config(self.config["target_spec"])
        hidden = ((self.original_labels == 1) & (self.target_labels == 0)).sum(axis=1)
        added = ((self.original_labels == 0) & (self.target_labels == 1)).sum(axis=1)
        if not np.all(hidden == spec.hide_count) or not np.all(added == spec.add_count):
            raise ValueError("Saved targets do not satisfy the exact 1-hide/1-add rule")

        for index, sample in enumerate(self.samples):
            if int(sample["sample_index"]) != index:
                raise ValueError("samples.json indices are not contiguous")
            image_path = self.image_dir / sample["image_file"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing CEC2027 image: {image_path}")
            with Image.open(image_path) as image:
                if image.size != (int(self.config["image_size"]),) * 2:
                    raise ValueError(f"Image has the wrong resolution: {image_path}")

    def __len__(self):
        return len(self.samples)

    def image_path(self, index: int) -> Path:
        if not 0 <= int(index) < len(self):
            raise IndexError(index)
        return self.image_dir / self.samples[int(index)]["image_file"]

    def load_image(self, index: int) -> np.ndarray:
        """Return one RGB image as float32 CHW in [0, 1]."""
        with Image.open(self.image_path(index)) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        return image.transpose(2, 0, 1).copy()

    def load_images(self, indices) -> np.ndarray:
        return np.stack([self.load_image(int(index)) for index in indices]).astype(
            np.float32, copy=False
        )

    def create_sample(self, index: int) -> AttackSample:
        index = int(index)
        return AttackSample(
            sample_id=f"{self.dataset_name}/{self.model_name}/{index}",
            image=self.load_image(index),
            original_labels=self.original_labels[index],
            target_labels=self.target_labels[index],
            target_mask=self.target_mask[index],
            metadata={"dataset": self.dataset_name, "model": self.model_name,
                      "checkpoint": str(self.dataset_metadata["checkpoint"])},
        )

    def attack_config(self, max_queries=None) -> AttackConfig:
        return AttackConfig(
            access=self.config["access"], task=self.config["task"],
            threshold=float(self.config["threshold"]), norm=self.config["norm"],
            epsilon=float(self.config["epsilon"]),
            max_queries=int(max_queries if max_queries is not None else self.config["max_eval"]),
            min_flips=int(self.config["min_flips"]),
        )

    def backend(self):
        return TorchModelBackend(self.model)

    def __getitem__(self, index):
        return self.create_sample(index)
