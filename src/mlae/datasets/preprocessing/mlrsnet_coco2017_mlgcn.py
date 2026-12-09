"""Train-only ML-GCN graph resources for MLRSNet and COCO2017.

Rebuilds the class co-occurrence graph from the exact training partition,
never the validation/test annotations. MLRSNet embeddings are extracted from
the real GloVe 6B/300d archive; the upstream nonword 'snowberg' is documented
as a two-word approximation ('snow mountain'). COCO2017 uses its 80-vector
released file, keeping its label order unchanged.

Artifacts live outside Git, at MLAE_RESOURCE_ROOT/datasets/processed/<name>/...
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from mlae.datasets.preprocessing.vg500_mlgcn import (
    glove_vectors,
    graph_counts,
    names_hash,
    sha256,
)
from mlae.models.standard_multilabel.ml_gcn.runtime.adapter import metadata_labels


MLRSNET_GLOVE_ALIAS = {"snowberg": "snow mountain"}
GLOVE_ZIP_RELATIVE = "cache/vg500_mlgcn/glove.6B.mirror.zip"


def _ordered_class_names(dataset):
    if dataset.name() == "mlrsnet":
        names = list(dataset.classes)
    elif dataset.name() == "coco2017":
        mapping = dataset.cat2idx
        if sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError("COCO2017 category indices must be contiguous 0..C-1")
        names = [None] * len(mapping)
        for name, index in mapping.items():
            names[index] = name
    else:
        raise ValueError(f"Graph generation unsupported for {dataset.name()}")
    if len(names) != dataset.get_number_classes():
        raise ValueError("Class-name order and model output dimension differ")
    return names


def _source_vectors(dataset, resources, class_names):
    if dataset.name() == "coco2017":
        source = Path(dataset.inp_filepath())
        if not source.is_file():
            raise FileNotFoundError(f"Missing COCO2017 published embeddings: {source}")
        with source.open("rb") as stream:
            matrix = np.asarray(pickle.load(stream), dtype=np.float32)
        embedding_info = {
            "kind": "COCO2017_class_ordered_preexisting_vectors",
            "source": str(source), "source_sha256": sha256(source),
            "aliases": {},
        }
    else:
        source = resources.root / GLOVE_ZIP_RELATIVE
        if not source.is_file():
            raise FileNotFoundError(
                f"Missing real GloVe 6B 300d archive: {source}. "
                "Install GloVe before training MLRSNet ML-GCN; random vectors are not used."
            )
        label_map = [
            {"name": MLRSNET_GLOVE_ALIAS.get(name, name), "canonical": name}
            for name in class_names
        ]
        matrix = glove_vectors(source, label_map)
        embedding_info = {
            "kind": "GloVe_6B_300d_mean_of_label_tokens",
            "source": str(source), "source_sha256": sha256(source),
            "aliases": MLRSNET_GLOVE_ALIAS, "oov_count": 0,
            "tokenized_labels": label_map,
        }
    if matrix.shape != (len(class_names), 300) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid class embedding shape {matrix.shape}")
    return matrix, embedding_info


def prepare_training_graph(dataset, resources):
    """Return (word_vectors, adjacency, verified_manifest) for a train-only graph."""
    model_dataset = dataset.name()
    if model_dataset not in ("mlrsnet", "coco2017"):
        raise ValueError(model_dataset)
    names = [dataset.imageName(i) for i in range(len(dataset))]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate training-image IDs in ML-GCN graph")
    targets = metadata_labels(dataset)
    classes = _ordered_class_names(dataset)
    if targets.shape != (len(names), len(classes)):
        raise ValueError("Training-label matrix shape mismatch")
    positives = targets > 0
    if (positives.sum(axis=0) == 0).any():
        missing = [classes[i] for i in np.flatnonzero(positives.sum(axis=0) == 0)]
        raise ValueError(f"Graph training subset has unobserved labels: {missing}")
    identity = hashlib.sha256(
        names_hash(names).encode() + positives.tobytes()
        + json.dumps(classes, ensure_ascii=False).encode()
    ).hexdigest()
    folder = resources.datasets / "processed" / model_dataset / "ml_gcn" / (
        "train_only_" + identity[:20]
    )
    manifest_path = folder / "manifest.json"
    vector_path, graph_path = folder / "word_vectors.pkl", folder / "adjacency.pkl"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("training_fingerprint") != identity
            or manifest.get("training_images") != len(names)
            or manifest.get("class_names") != classes
        ):
            raise ValueError(f"Graph cache fingerprint differs: {manifest_path}")
        for filename, digest in manifest["artifacts"].items():
            if sha256(folder / filename) != digest:
                raise ValueError(f"Graph cache artifact changed: {folder / filename}")
        source = Path(manifest["embedding"]["source"])
        if sha256(source) != manifest["embedding"]["source_sha256"]:
            raise ValueError(f"Graph GloVe/COCO vector source changed: {source}")
        return vector_path, graph_path, manifest

    folder.mkdir(parents=True, exist_ok=True)
    vectors, embedding = _source_vectors(dataset, resources, classes)
    adjacency = graph_counts(positives)
    for target, value in ((vector_path, vectors), (graph_path, adjacency)):
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=4)
        temporary.replace(target)
    image_list = folder / "train_images.txt"
    image_tmp = image_list.with_suffix(".tmp")
    image_tmp.write_text("\n".join(names) + "\n", encoding="utf-8")
    image_tmp.replace(image_list)
    manifest = {
        "dataset": model_dataset,
        "scope": "training_partition_only_no_eval_labels",
        "training_fingerprint": identity,
        "training_images": len(names),
        "training_names_sha256": names_hash(names),
        "num_classes": len(classes),
        "class_names": classes,
        "graph": {
            "adj": "pairwise_positive_cooccurrence_diagonal_zero",
            "nums": "per_label_positive_training_count",
        },
        "embedding": embedding,
        "vocabulary_status": (
            "official_MLRSNet_class_names_with_documented_snowberg_alias"
            if model_dataset == "mlrsnet" else
            "existing_COCO2017_class_ordered_vectors"
        ),
        "artifacts": {
            path.name: sha256(path) for path in (vector_path, graph_path, image_list)
        },
    }
    temp_manifest = manifest_path.with_suffix(".json.tmp")
    temp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temp_manifest.replace(manifest_path)
    return vector_path, graph_path, manifest
