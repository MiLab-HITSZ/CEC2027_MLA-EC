"""ML-GCN runtime adapter: graph model construction and strict checkpoint loading."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from mlae.datasets.views import DatasetView


class GraphDataset(DatasetView):
    """Dataset view carrying the validated class-ordered GCN resources."""

    def __init__(self, dataset, word_vectors, adjacency):
        super().__init__(dataset, range(len(dataset)))
        self.word_vectors = str(word_vectors)
        self.adjacency = str(adjacency)

    def inp_filepath(self):
        return self.word_vectors

    def adj_filepath(self):
        return self.adjacency


def configure_graph(
    dataset, word_vectors=None, adjacency=None,
    split_source="holdout", graph_source=None,
):
    """Prepare and validate ML-GCN's ordered vocabulary and co-occurrence graph."""
    generated_manifest = None
    dataset_name = getattr(dataset, "name", lambda: None)()
    if dataset_name in ("mlrsnet", "coco2017") and not word_vectors and not adjacency:
        from mlae.config.paths import ResourcePaths
        from mlae.datasets.preprocessing.mlrsnet_coco2017_mlgcn import (
            prepare_training_graph,
        )
        vectors, graph, generated_manifest = prepare_training_graph(
            graph_source if graph_source is not None else dataset,
            ResourcePaths.from_environment(),
        )
    else:
        vectors = word_vectors or dataset.inp_filepath()
        graph = adjacency or dataset.adj_filepath()

    if dataset_name == "vg500" and vectors is None and graph is None:
        from mlae.config.paths import ResourcePaths
        from mlae.datasets.preprocessing.vg500_mlgcn import sha256, names_hash

        directory = (
            ResourcePaths.from_environment().datasets
            / (
                "processed/vg500/ml_gcn/glove6b_300d_native_train"
                if split_source == "dataset"
                else "processed/vg500/ml_gcn/glove6b_300d_train_holdout_seed42"
            )
        )
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(
                "Prepare VG500 graph resources first: "
                "python -m mlae.datasets.preprocessing.vg500_mlgcn"
            )
        generated_manifest = json.loads(manifest_path.read_text())
        for filename, digest in generated_manifest["artifacts"].items():
            if sha256(directory / filename) != digest:
                raise ValueError(f"VG500 processed artifact changed: {filename}")
        source_root = Path(dataset.root)
        for filename in (
            "train_list_500.txt",
            "vg_category_500_labels_index.json",
        ):
            if sha256(source_root / filename) != generated_manifest["sources"][filename]:
                raise ValueError(
                    f"VG500 annotations changed; reprocess resources: {filename}"
                )
        graph_names = (directory / "train_images.txt").read_text().splitlines()
        if names_hash(graph_names) != generated_manifest["graph"]["train_names_sha256"]:
            raise ValueError("VG500 graph training identity does not match manifest")
        expected = set(graph_names)
        if any(
            dataset.imageName(index) not in expected
            for index in range(len(dataset))
        ):
            raise ValueError(
                "Dataset contains samples outside the graph training partition"
            )
        vectors = directory / "vg500_glove_word2vec.pkl"
        graph = directory / "vg500_adj.pkl"

    if not vectors or not graph:
        raise ValueError(
            "ML-GCN requires --word-vectors and --adjacency for this dataset. "
            "VG500 vectors must follow the JSON class indices 0..499; "
            "the graph must be computed from training data only."
        )
    vectors, graph = Path(vectors), Path(graph)
    with vectors.open("rb") as stream:
        matrix = np.asarray(pickle.load(stream))
    classes = dataset.get_number_classes()
    if matrix.shape != (classes, 300) or not np.isfinite(matrix).all():
        raise ValueError(
            f"Word vectors must be a finite ({classes}, 300) array: {vectors}"
        )
    with graph.open("rb") as stream:
        data = pickle.load(stream)
    adj, nums = np.asarray(data["adj"]), np.asarray(data["nums"])
    if (
        adj.shape != (classes, classes)
        or nums.shape != (classes,)
        or not np.isfinite(adj).all()
        or not np.isfinite(nums).all()
        or (adj < 0).any()
        or (nums <= 0).any()
    ):
        raise ValueError(
            "Adjacency requires finite nonnegative (C,C) adj and positive (C,) nums"
        )
    wrapped = GraphDataset(dataset, vectors, graph)
    wrapped.graph_resource_manifest = generated_manifest
    return wrapped


def metadata_labels(dataset):
    """Read graph labels from dataset metadata without decoding image samples."""
    from torch.utils.data import Subset

    if isinstance(dataset, Subset):
        return metadata_labels(dataset.dataset)[np.asarray(dataset.indices)]
    if hasattr(dataset, "tag_list"):
        return np.asarray(dataset.tag_list, dtype=np.int8)
    if hasattr(dataset, "img_list"):
        matrix = np.full(
            (len(dataset), dataset.get_number_classes()), -1, dtype=np.int8
        )
        for index, item in enumerate(dataset.img_list):
            matrix[index, item["labels"]] = 1
        return matrix
    if hasattr(dataset, "images"):
        return np.stack([
            np.asarray(row[1], dtype=np.int8) for row in dataset.images
        ])
    raise ValueError(
        "Internal GCN graph requires explicit label metadata; "
        "image decoding is not allowed"
    )


def configure_internal_graph(dataset, resources):
    """Build and verify an internal-holdout graph using training-core labels only."""
    import hashlib
    import shutil

    from mlae.datasets.preprocessing.vg500_mlgcn import (
        graph_counts,
        names_hash,
        sha256,
    )

    core = dataset.internal_graph_source
    names = [core.imageName(index) for index in range(len(core))]
    labels = metadata_labels(core)
    if labels.shape != (len(names), core.get_number_classes()):
        raise ValueError("GCN core label metadata shape mismatch")
    positive = labels >= 0
    vectors = Path(dataset.inp_filepath())
    identity = hashlib.sha256(
        (names_hash(names) + sha256(vectors)).encode() + positive.tobytes()
    ).hexdigest()
    directory = (
        resources.datasets
        / "processed"
        / core.name()
        / "ml_gcn/internal_holdout"
        / identity[:20]
    )
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        graph = graph_counts(positive)
        temporary = directory / "adjacency.tmp"
        with temporary.open("wb") as stream:
            pickle.dump(graph, stream, protocol=4)
        temporary.replace(directory / "adjacency.pkl")
        shutil.copy2(vectors, directory / "word_vectors.pkl")
        (directory / "train_images.txt").write_text("\n".join(names) + "\n")
        manifest = {
            "scope": "internal_training_core_only",
            "dataset": core.name(),
            "fingerprint": identity,
            "training_images": len(core),
            "train_names_sha256": names_hash(names),
            "internal_split": dataset.internal_split_manifest,
            "vocabulary_status": (
                getattr(dataset, "graph_resource_manifest", None) or {}
            ).get("vocabulary_status"),
            "artifacts": {
                name: sha256(directory / name)
                for name in ("adjacency.pkl", "word_vectors.pkl", "train_images.txt")
            },
        }
        from mlae.results import write_manifest
        write_manifest(manifest_path, manifest)
    manifest = json.loads(manifest_path.read_text())
    if manifest["fingerprint"] != identity:
        raise ValueError("Internal graph membership or labels changed")
    for filename, digest in manifest["artifacts"].items():
        if sha256(directory / filename) != digest:
            raise ValueError("Internal graph artifact changed: " + filename)
    wrapped = GraphDataset(
        dataset,
        directory / "word_vectors.pkl",
        directory / "adjacency.pkl",
    )
    wrapped.graph_resource_manifest = manifest
    return wrapped


def add_training_arguments(parser):
    parser.add_argument(
        "--word-vectors",
        type=Path,
        help="ML-GCN ordered class vectors pickle (C, 300)",
    )
    parser.add_argument(
        "--adjacency",
        type=Path,
        help="ML-GCN adjacency pickle with adj and nums",
    )


def validate_training_args(args, parser, dataset_name, image_size):
    if image_size != 448:
        parser.error("ML-GCN uses a fixed 14x14 pool and requires image-size 448")


def prepare_training_dataset(
    train_set, args, resources, build_graph_source=None
):
    graph_source = None
    if (
        (args.limit_train or args.limit_val)
        and getattr(train_set, "name", lambda: None)() in ("mlrsnet", "coco2017")
        and not args.word_vectors
        and not args.adjacency
    ):
        # A smoke subset may omit labels; build its graph from the full
        # training partition, never from validation or the official test split.
        if build_graph_source is None:
            raise ValueError("ML-GCN requires a full training graph source")
        graph_source = build_graph_source()

    wrapped = configure_graph(
        train_set,
        args.word_vectors,
        args.adjacency,
        split_source=args.split_source,
        graph_source=graph_source,
    )
    if args.internal_validation:
        wrapped = configure_internal_graph(wrapped, resources)
    return wrapped


def dry_run_fields(args, context, train_set):
    report = {
        "word_vectors": train_set.inp_filepath(),
        "adjacency": train_set.adj_filepath(),
    }
    manifest = getattr(train_set, "graph_resource_manifest", None)
    if manifest:
        report["vocabulary_status"] = manifest.get("vocabulary_status")
    return report


def training_manifest_fields(args, context, train_set):
    return {
        "graph_manifest": getattr(train_set, "graph_resource_manifest", None)
    }


def build_training_model(dataset, num_classes, pretrained=False, **_options):
    import numpy as np
    import torch.nn as nn
    import torchvision.models as tv

    from mlae.models.standard_multilabel.ml_gcn.runtime.models import gcn_resnet101
    from mlae.models.standard_multilabel.ml_gcn.runtime.models import Model

    raw = gcn_resnet101(
        num_classes=int(num_classes),
        t=0.4,
        pretrained=False,
        adj_file=dataset.adj_filepath(),
    )
    if pretrained:
        source = tv.resnet101(weights=tv.ResNet101_Weights.IMAGENET1K_V1)
        source_features = nn.Sequential(
            source.conv1,
            source.bn1,
            source.relu,
            source.maxpool,
            source.layer1,
            source.layer2,
            source.layer3,
            source.layer4,
        )
        raw.features.load_state_dict(source_features.state_dict())
    with open(dataset.inp_filepath(), "rb") as stream:
        word_vectors = np.asarray(pickle.load(stream), dtype=np.float32)
    return Model(raw, word_vectors), "logits"


def build_inference_model(dataset, checkpoint, profile=None, metadata=None, **_options):
    import pickle

    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )
    from mlae.models.standard_multilabel.ml_gcn.runtime.models import (
        ProbabilityModel,
        gcn_resnet101,
    )

    classes = int(dataset.get_number_classes())
    raw = gcn_resnet101(
        classes,
        t=0.4,
        pretrained=False,
        adj_file=dataset.adj_filepath(),
    )
    _payload, state = load_checkpoint(checkpoint)
    report = strict_load(raw, state, checkpoint)
    with open(dataset.inp_filepath(), "rb") as stream:
        word_vectors = pickle.load(stream)
    model = ProbabilityModel(raw, word_vectors)
    attach_checkpoint_report(model, report)
    return model, "probabilities"


def build_trained_model(dataset, checkpoint, profile=None, metadata=None):
    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )

    dataset_name = dataset.name()
    if dataset_name != "mlrsnet":
        return build_inference_model(
            dataset,
            checkpoint,
            profile=profile,
            metadata={"dataset": dataset_name},
        )

    model, output_mode = build_training_model(
        dataset, dataset.get_number_classes(), pretrained=False
    )
    _payload, state = load_checkpoint(checkpoint)
    # The native ML-GCN trainer stores only the graph network state; the
    # fixed word-vector tensor remains a non-trainable wrapper parameter.
    report = strict_load(model.model, state, checkpoint)
    attach_checkpoint_report(model, report)
    return model, output_mode


def build_trained_variant(dataset, checkpoint, variant=None, **options):
    from mlae.models._shared.checkpoint import (
        attach_checkpoint_report,
        load_checkpoint,
        strict_load,
    )

    model, output_mode = build_training_model(
        dataset,
        dataset.get_number_classes(),
        pretrained=False,
        **options,
    )
    _payload, state = load_checkpoint(checkpoint)
    report = strict_load(model.model, state, checkpoint)
    attach_checkpoint_report(model, report)
    return model, output_mode
