"""MLRSNet: 46 remote-sensing scenes and 60 multi-label targets.

The official release has one CSV per scene, not a single annotation matrix.
Several CSVs have different label-column orders; one has a blank header in place
of the 'snowberg' label. This reader aligns by NAME, never by column index.
The 10 images with no positive tags are excluded by default.

The deterministic per-scene 40%/10%/50% split follows the official ratios
but not the original random image IDs (which do not ship in this ZIP).
"""
from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
from pathlib import Path
import random

import numpy as np
from PIL import Image

from mlae.datasets.training_base import TrainingClassificationDataset


SPLIT_RATIOS = (0.4, 0.1, 0.5)
SPLITS = ("train", "val", "test", "trainval", "all")


def _normalize_header(header, class_names, csv_path):
    if len(header) != len(class_names) + 1 or header[0].strip().lower() != "image":
        raise ValueError(f"{csv_path}: expected image plus {len(class_names)} labels")
    names = [name.strip() for name in header[1:]]
    if not all(names):
        missing = set(class_names) - set(name for name in names if name)
        if sum(not name for name in names) == 1 and len(missing) == 1:
            names[names.index("")] = missing.pop()
        else:
            raise ValueError(f"{csv_path}: ambiguous blank class headers")
    if len(set(names)) != len(names) or set(names) != set(class_names):
        raise ValueError(f"{csv_path}: class headers differ from canonical 60 labels")
    return [names.index(label) for label in class_names]


@lru_cache(maxsize=3)
def _load_metadata(root):
    label_dir = Path(root) / "labels"
    if not label_dir.is_dir():
        raise FileNotFoundError(
            f"{label_dir} missing. Run: python tools/data/prepare_mlrsnet.py"
        )
    csv_paths = sorted(label_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No MLRSNet label CSVs in {label_dir}")

    first_path = next((p for p in csv_paths if p.name == "airplane.csv"), csv_paths[0])
    with first_path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    class_names = tuple(name.strip() for name in header[1:])
    if len(class_names) != 60 or len(set(class_names)) != 60 or not all(class_names):
        raise ValueError(f"Expected 60 unique classes: {first_path}")

    records, seen = [], set()
    scene_counts = {}
    empty_count = 0
    for csv_path in csv_paths:
        scene = csv_path.stem
        count = 0
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            order = _normalize_header(next(reader), class_names, csv_path)
            for line, row in enumerate(reader, 2):
                if len(row) != 61:
                    raise ValueError(f"{csv_path}:{line}: expected 61 columns")
                filename = row[0].strip()
                if Path(filename).name != filename or not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    raise ValueError(f"{csv_path}:{line}: invalid filename {filename!r}")
                values = [value.strip() for value in row[1:]]
                if set(values) - {"0", "1"}:
                    raise ValueError(f"{csv_path}:{line}: labels must be 0 or 1")
                target = np.asarray(
                    [1.0 if values[index] == "1" else -1.0 for index in order],
                    dtype=np.float32,
                )
                relative = str(Path(scene) / filename)
                if relative in seen:
                    raise ValueError(f"Duplicated image {relative!r}")
                seen.add(relative)
                if not np.any(target == 1):
                    empty_count += 1
                records.append((relative, scene, target))
                count += 1
        scene_counts[scene] = count
    return class_names, tuple(records), scene_counts, empty_count


class MLRSNet(TrainingClassificationDataset):
    """A 60-label image dataset with output ((image, name), float32 labels).

    A value of +1 means positive; -1 means verified negative, as for COCO2014.
    The 46 original scenes are used only to stratify deterministic splits.
    """

    def __init__(self, root, transform=None, phase="train", seed=42, drop_empty=True):
        super().__init__(transform=transform, phase=phase)
        self.root = str(Path(root).expanduser().resolve())
        self.image_dir = str(Path(self.root) / "Images")
        if phase not in SPLITS:
            raise ValueError(f"Unknown MLRSNet phase: {phase!r}. Expected {SPLITS}")
        self.phase = phase
        self.seed = int(seed)
        self.drop_empty = bool(drop_empty)
        self.classes, all_records, self.scene_counts, self.num_empty_labels = (
            _load_metadata(self.root)
        )
        self.class_names = self.classes
        self.num_classes = len(self.classes)
        self.num_scenes = len(self.scene_counts)
        self.adj_path = None
        self.inp_name = None
        self.inp = None

        scene_groups = {}
        for relative, scene, target in all_records:
            if drop_empty and not np.any(target == 1):
                continue
            scene_groups.setdefault(scene, []).append((relative, target))

        self.images = []
        for scene in sorted(scene_groups):
            records = scene_groups[scene]
            indices = list(range(len(records)))
            salt = int.from_bytes(hashlib.sha256(scene.encode("utf-8")).digest()[:8], "big")
            random.Random(self.seed ^ salt).shuffle(indices)
            train_end = int(len(records) * SPLIT_RATIOS[0])
            val_end = train_end + int(len(records) * SPLIT_RATIOS[1])
            if phase == "train":
                selected = indices[:train_end]
            elif phase == "val":
                selected = indices[train_end:val_end]
            elif phase == "test":
                selected = indices[val_end:]
            elif phase == "trainval":
                selected = indices[:val_end]
            else:
                selected = range(len(records))
            self.images.extend(records[index] for index in selected)

        if not Path(self.image_dir).is_dir():
            raise FileNotFoundError(
                f"MLRSNet images missing from {self.image_dir}. "
                "Run: python tools/data/prepare_mlrsnet.py"
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        name, target = self.images[index]
        image_path = Path(self.image_dir) / name
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing MLRSNet image: {image_path}. Run prepare_mlrsnet."
            )
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return (image, name), target.copy()

    def name(self):
        return "mlrsnet"

    def get_number_classes(self):
        return self.num_classes

    def imageName(self, index):
        return self.images[index][0]

    def originImageDir(self):
        return self.image_dir

    def instanceDir(self, phase):
        return self.root if phase in SPLITS else self.instanceGenerateDir(phase)

    def judgeOriginPhase(self, phase):
        return phase in SPLITS

    def outputFileter(self, filterIds, phase):
        raise NotImplementedError(
            "MLRSNet filtered export is not implemented; original CSVs remain unchanged"
        )

    def adj_filepath(self):
        raise NotImplementedError(
            "MLRSNet does not ship an ML-GCN adjacency graph. "
            "Build one from training labels first."
        )

    def inp_filepath(self):
        raise NotImplementedError(
            "MLRSNet does not ship the 60-class word vectors used by ML-GCN."
        )
