"""Lazy construction of algorithms implementing the single run(problem) protocol."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import importlib
import numpy as np
import yaml

from .types import AttackAccess, AttackTask

REGISTRY_PATH = Path(__file__).resolve().parents[3] / "configs/algorithms/registry.yaml"
OPTION_TYPES = {"int": int, "number": (int, float), "bool": bool,
                "str": str, "any": object}


@dataclass(frozen=True)
class AttackAlgorithmDescriptor:
    id: str
    class_path: str
    access: AttackAccess
    tasks: frozenset[AttackTask]
    option_schema: Mapping = field(default_factory=dict)
    version: str = "1"
    status: str = "ready"
    reason: str = ""

    def __post_init__(self):
        object.__setattr__(self, "access", AttackAccess(self.access))
        object.__setattr__(self, "tasks", frozenset(AttackTask(t) for t in self.tasks))
        object.__setattr__(self, "option_schema", MappingProxyType(dict(self.option_schema)))


class AttackAlgorithmRegistry:
    def __init__(self, descriptors=None):
        self._descriptors = {}
        if descriptors is None:
            entries = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))["entries"]
            descriptors = [
                AttackAlgorithmDescriptor(
                    e["id"], e["class_path"], e["access"], frozenset(e["tasks"]),
                    {name: OPTION_TYPES[kind] for name, kind in e.get("options", {}).items()},
                    e["version"], e.get("status", "ready"), e.get("reason", ""),
                )
                for e in entries
            ]
        for descriptor in descriptors:
            self.register(descriptor)

    def register(self, descriptor):
        if descriptor.id in self._descriptors:
            raise ValueError(f"duplicate algorithm id: {descriptor.id}")
        self._descriptors[descriptor.id] = descriptor

    def list(self):
        return tuple(self._descriptors.values())

    def get(self, identifier):
        try:
            return self._descriptors[identifier]
        except KeyError:
            raise ValueError(f"unknown algorithm: {identifier}") from None

    def create(self, identifier, options, rng):
        if not isinstance(rng, np.random.Generator):
            raise TypeError("algorithm rng must be a dedicated Generator")
        descriptor, options = self.get(identifier), dict(options or {})
        if descriptor.status != "ready":
            raise ValueError(f"algorithm {identifier} is {descriptor.status}: {descriptor.reason}")
        unknown = options.keys() - descriptor.option_schema.keys()
        if unknown:
            raise ValueError(f"unknown algorithm options: {sorted(unknown)}")
        for name, value in options.items():
            if (isinstance(value, bool) and descriptor.option_schema[name] not in (bool, object)) or not isinstance(value, descriptor.option_schema[name]):
                raise ValueError(f"invalid option {name}")
        module, name = descriptor.class_path.rsplit(":", 1)
        cls = getattr(importlib.import_module(module), name)
        return cls(options, rng)
