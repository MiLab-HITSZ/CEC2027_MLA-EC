from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


VALID_STATUSES = {
    "ported_verified",
    "ported_functional_only",
    "source_only_archived",
    "blocked_dependency",
    "registered",
}


class RegistryError(ValueError):
    """Raised when a component registry is malformed or ambiguous."""


@dataclass(frozen=True)
class RegistryEntry:
    identifier: str
    status: str
    payload: dict[str, Any]


def load_registry(paths: Iterable[Path]) -> dict[str, RegistryEntry]:
    """Load and validate one or more YAML component registries.

    Component implementations are not imported here. This keeps discovery and
    listing independent from optional ML dependencies and resource availability.
    """
    result: dict[str, RegistryEntry] = {}
    aliases: dict[str, str] = {}

    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise RegistryError(f"registry file does not exist: {path}")

        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(document, dict):
            raise RegistryError(f"registry document must be a mapping: {path}")

        version = document.get("schema_version")
        if version is not None and (type(version) is not int or version < 1):
            raise RegistryError(f"invalid schema_version in {path}: {version!r}")

        entries = document.get("entries", [])
        if not isinstance(entries, list):
            raise RegistryError(f"entries must be a list: {path}")

        for payload in entries:
            if not isinstance(payload, dict):
                raise RegistryError(f"registry entry must be a mapping: {path}")

            identifier = payload.get("id")
            status = payload.get("status")
            if not isinstance(identifier, str) or not identifier.strip():
                raise RegistryError(f"registry id is required: {path}")
            if identifier in result:
                raise RegistryError(f"duplicate registry id: {identifier}")
            if not isinstance(status, str) or status not in VALID_STATUSES:
                raise RegistryError(f"invalid status for {identifier}: {status!r}")

            entry_aliases = payload.get("aliases", [])
            if not isinstance(entry_aliases, list) or any(
                not isinstance(alias, str) or not alias.strip()
                for alias in entry_aliases
            ):
                raise RegistryError(f"aliases must be a list of non-empty strings: {identifier}")

            for alias in entry_aliases:
                if alias == identifier:
                    continue
                if alias in result or alias in aliases:
                    raise RegistryError(f"duplicate registry alias: {alias}")
                aliases[alias] = identifier

            result[identifier] = RegistryEntry(
                identifier=identifier,
                status=status,
                payload=dict(payload),
            )

    duplicate_ids = set(result).intersection(aliases)
    if duplicate_ids:
        identifier = sorted(duplicate_ids)[0]
        raise RegistryError(
            f"registry alias conflicts with component id: {identifier}"
        )
    return result
