"""CEC2027 model/dataset construction backed only by checkpoints/best.

All public problem inputs are RGB tensors in [0, 1]. Query2Label's
ImageNet normalization is applied inside ProbabilityAdapter so the
perturbation constraints remain defined in pixel space.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mlae.benchmarks.cec2027.paths import resource_root
from mlae.models.registry import benchmark_profile


CEC2027_PROFILE = benchmark_profile("cec2027")
IMAGE_SIZE = int(CEC2027_PROFILE["image_size"])
MINIMUM_CHECKPOINT_BYTES = int(
    CEC2027_PROFILE.get("minimum_checkpoint_bytes", 1024 * 1024)
)
MLRSNET_GRAPH_RELATIVE = Path(
    CEC2027_PROFILE["models"]["mlgcn"]["dataset_requirements"]["mlrsnet"][
        "graph_relative"
    ]
)

from mlae.models.factory import (  # noqa: E402
    ProbabilityAdapter,
    build_trained_model,
)


def checkpoint_for(
    model_name: str, dataset_name: str, *, data_dir: str | Path | None = None
) -> Path:
    """Resolve the exact selected checkpoint from the user's best directory."""
    model_profile = CEC2027_PROFILE["models"].get(model_name)
    if model_profile is None or dataset_name not in model_profile.get("datasets", []):
        raise ValueError(f"Unsupported CEC2027 model/dataset: {model_name}/{dataset_name}")
    folder = resource_root(data_dir) / CEC2027_PROFILE["checkpoint_root"] / dataset_name / model_name
    candidates = (folder / "model_best.pth", folder / "model_best.pth.tar")
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            f"No selected checkpoint for {model_name}/{dataset_name} under {folder}"
        )
    if path.stat().st_size < MINIMUM_CHECKPOINT_BYTES:
        raise RuntimeError(f"Checkpoint is unexpectedly small: {path}")
    return path


def checkpoint_identity(path: Path) -> dict:
    stat = path.stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def build_dataset(model_name: str, dataset_name: str, image_size: int | None = None):
    """Construct a validation split through the canonical Dataset Factory."""
    from mlae.datasets import factory

    root = resource_root()

    model_profile = CEC2027_PROFILE["models"].get(model_name)
    if model_profile is None or dataset_name not in model_profile.get("datasets", []):
        raise ValueError(f"Unsupported CEC2027 model/dataset: {model_name}/{dataset_name}")
    image_size = int(image_size or IMAGE_SIZE)
    transform = None
    if model_profile.get("dataset_transform") == "resize_tensor":
        # Q2L normalization is applied inside the model adapter; dataset tensors
        # must remain in raw [0, 1] pixel space for perturbation constraints.
        from torchvision import transforms

        transform = transforms.Compose(
            [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
        )

    dataset = factory.build_dataset(
        dataset_name,
        str(root / CEC2027_PROFILE["data_root"]),
        CEC2027_PROFILE["split"],
        image_size,
        transform=transform,
    )

    dataset_requirement = model_profile.get("dataset_requirements", {}).get(
        dataset_name, {}
    )
    graph_relative = dataset_requirement.get("graph_relative")
    if graph_relative:
        from mlae.training.prerequisites import configure_graph

        graph_dir = root / "datasets" / graph_relative
        if not graph_dir.is_dir():
            graph_dir = (
                root / "cluster_worker" / "resources" / "datasets"
                / MLRSNET_GRAPH_RELATIVE
            )
        vectors = graph_dir / "word_vectors.pkl"
        adjacency = graph_dir / "adjacency.pkl"
        if not vectors.is_file() or not adjacency.is_file():
            raise FileNotFoundError(
                "MLRSNet ML-GCN training-only graph is missing: " + str(graph_dir)
            )
        dataset = configure_graph(
            dataset,
            word_vectors=vectors,
            adjacency=adjacency,
            split_source="dataset",
        )

    return dataset


def build_model(model_name: str, dataset_name: str, dataset, checkpoint: Path):
    """Compatibility wrapper around the canonical Model Factory."""
    model_profile = CEC2027_PROFILE["models"][model_name]
    return build_trained_model(
        model_name=model_profile["model_id"],
        dataset=dataset,
        checkpoint=checkpoint,
        profile=model_profile,
        metadata={"dataset": dataset_name, "image_size": IMAGE_SIZE},
    )


@dataclass(frozen=True)
class _PoolDatasetMetadata:
    """Dataset attributes required by the trained model adapters."""

    dataset_name: str
    class_count: int
    word_vectors: Path | None = None
    adjacency: Path | None = None

    def name(self):
        return self.dataset_name

    def get_number_classes(self):
        return self.class_count

    def inp_filepath(self):
        return self.word_vectors

    def adj_filepath(self):
        return self.adjacency


def _pool_graph_paths(dataset_name: str, root: Path) -> tuple[Path, Path]:
    if dataset_name == "voc2012":
        directory = Path(__file__).resolve().parents[2] / "datasets/files/voc2012"
        return directory / "voc_glove_word2vec.pkl", directory / "voc_adj.pkl"
    relative = (
        Path("processed/coco2017/ml_gcn")
        if dataset_name == "coco2017"
        else MLRSNET_GRAPH_RELATIVE
    )
    directory = root / "datasets" / relative
    return directory / "word_vectors.pkl", directory / "adjacency.pkl"


def build_pool_model(
    model_name: str,
    dataset_name: str,
    class_count: int,
    device: str = "cpu",
    *,
    data_dir: str | Path | None = None,
):
    """Load a model for a fixed sample pool without opening the source dataset."""
    root = resource_root(data_dir)
    checkpoint = checkpoint_for(model_name, dataset_name, data_dir=root)
    vectors = adjacency = None
    if model_name == "mlgcn":
        vectors, adjacency = _pool_graph_paths(dataset_name, root)
        for path in (vectors, adjacency):
            if not path.is_file():
                raise FileNotFoundError(f"Missing CEC2027 ML-GCN asset: {path}")
    dataset = _PoolDatasetMetadata(dataset_name, class_count, vectors, adjacency)
    model, metadata = _load_probability_model(model_name, dataset_name, dataset, checkpoint, device)
    return model, checkpoint, metadata


def build_pair(model_name: str, dataset_name: str, device: str = "cpu"):
    """Load the source validation dataset and model for offline pool generation."""
    checkpoint = checkpoint_for(model_name, dataset_name)
    dataset = build_dataset(model_name, dataset_name)
    model, metadata = _load_probability_model(model_name, dataset_name, dataset, checkpoint, device)
    return dataset, model, checkpoint, metadata


def _load_probability_model(model_name, dataset_name, dataset, checkpoint, device):
    network, output_mode = build_model(model_name, dataset_name, dataset, checkpoint)
    model_profile = CEC2027_PROFILE["models"][model_name]
    input_normalization = model_profile.get(
        "input_normalization_by_dataset",
        {},
    ).get(
        dataset_name,
        model_profile.get("input_normalization", "raw_0_1"),
    )
    normalize_input = input_normalization == "imagenet_external"
    model = ProbabilityAdapter(
        network,
        output_mode=output_mode,
        normalize_input=normalize_input,
    )
    model = model.to(device).eval()
    metadata = {
        "model": model_name,
        "dataset": dataset_name,
        "image_size": IMAGE_SIZE,
        "classes": int(dataset.get_number_classes()),
        "checkpoint": checkpoint_identity(checkpoint),
        "output_mode": output_mode,
        "input_normalization": input_normalization,
        "external_normalization_applied": normalize_input,
        "strict_checkpoint_loading": bool(
            getattr(model, "_mlae_checkpoint_report", {}).get("strict", False)
        ),
        "checkpoint_load_report": getattr(
            model, "_mlae_checkpoint_report", None
        ),
    }
    return model, metadata
