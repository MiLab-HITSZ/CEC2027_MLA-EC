"""Canonical CEC2027 Track configuration loading and protocol validation."""
from __future__ import annotations

import json

from mlae.benchmarks.cec2027.paths import PROJECT_ROOT
from mlae.attack.targets import TargetSpec


TRACK_CONFIGS = {
    "1": PROJECT_ROOT / "configs" / "benchmarks" / "cec2027" / "score_based.json",
    "2": PROJECT_ROOT / "configs" / "benchmarks" / "cec2027" / "label_only.json",
}


def normalize_track(track) -> str:
    value = str(track).lower()
    if value in {"1", "score", "score_based"}:
        return "1"
    if value in {"2", "label", "label_only", "decision_based"}:
        return "2"
    raise ValueError(f"Unknown CEC2027 track: {track!r}")


def read_track_config(track) -> dict:
    """Read one canonical Track config and validate its query-access mode."""
    track_id = normalize_track(track)
    config = json.loads(TRACK_CONFIGS[track_id].read_text(encoding="utf-8"))
    if "algorithms" in config:
        raise ValueError("CEC2027 problem configuration must not define algorithms")
    expected_access = "score_based" if track_id == "1" else "decision_based"
    if config.get("access") != expected_access:
        raise ValueError(
            f"Track {track_id} requires access={expected_access}, got {config.get('access')}"
        )
    return config


def validate_shared_track_configs() -> None:
    """Enforce that both Tracks expose the exact same fixed image/target pool."""
    score = read_track_config("1")
    label = read_track_config("2")
    shared = (
        "models",
        "datasets",
        "samples",
        "image_size",
        "target_type",
        "target_spec",
        "sample_seed",
        "threshold",
        "norm",
        "epsilon",
        "max_eval",
        "images_root",
        "targets_root",
    )
    for key in shared:
        if score.get(key) != label.get(key):
            raise ValueError(f"Track 1/2 do not share the same {key}")

    spec = TargetSpec.from_config(score["target_spec"])
    if (
        spec.mode != "random_counts"
        or spec.hide_count != 1
        or spec.add_count != 1
        or not spec.preserve_others
    ):
        raise ValueError(
            "CEC2027 requires random targeted 1-hide/1-add with all other labels fixed"
        )
