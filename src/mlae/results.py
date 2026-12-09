"""One JSONL store with manifest validation, locked recovery and cached resume keys."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
import fcntl
import hashlib
import json
import os
import tempfile
import numpy as np


def json_value(value):
    if is_dataclass(value):
        return {f.name: json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


def write_manifest(path, manifest):
    """Atomically write a JSON document at an explicit file path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(json_value(manifest), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def sample_fingerprint(sample):
    digest = hashlib.sha256()
    for value in (sample.image, sample.original_labels, sample.target_labels,
                  sample.target_mask, sample.ranking_pairs):
        if value is not None:
            digest.update(str((value.dtype.str, value.shape)).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def record_key(record):
    return tuple(record.get(k) for k in ("sample_id", "algorithm_id", "algorithm_seed", "problem_seed"))


class ResultStore:
    """Use a separate file/manifest per experiment; one writer per job is preferred."""
    def __init__(self, path, *, include_perturbation=True):
        self.path = Path(path)
        self.include_perturbation = include_perturbation
        self._records, self._offset = {}, 0

    def bind(self, run):
        metadata = run.sample.metadata
        expected = json_value({
            "algorithm_id": run.algorithm_id, "config": run.config, "options": run.options,
            "backend": type(run.backend).__module__ + "." + type(run.backend).__qualname__,
            "model": {k: metadata[k] for k in ("model", "dataset", "checkpoint") if k in metadata},
        })
        path = self.path.with_suffix(".manifest.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            content = stream.read()
            if content:
                if json.loads(content) != expected:
                    raise ValueError("result manifest differs: use a separate result file for this configuration/model")
            else:
                if self.path.exists() and self.path.stat().st_size:
                    raise ValueError("existing result file has no experiment manifest")
                stream.write(json.dumps(expected, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

    def _refresh(self, stream):
        stream.seek(0, os.SEEK_END)
        if stream.tell() < self._offset:
            self._records, self._offset = {}, 0
        stream.seek(self._offset)
        while True:
            line = stream.readline()
            if not line:
                break
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("record must be an object")
            except (ValueError, UnicodeDecodeError):
                if stream.read():
                    raise ValueError("corrupt result record before the tail")
                stream.seek(self._offset)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                break
            if not line.endswith(b"\n"):
                stream.write(b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._records[record_key(record)] = record
            self._offset = stream.tell()

    def _open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self.path.open("a+b")

    def records(self):
        with self._open() as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            self._refresh(stream)
        return list(self._records.values())

    def contains(self, run):
        self.records()
        key = (run.sample.sample_id, run.algorithm_id, run.algorithm_seed, run.problem_seed)
        if key not in self._records:
            return False
        if self._records[key].get("sample_fingerprint") != sample_fingerprint(run.sample):
            raise ValueError("sample identity changed: use a separate result file")
        return self._records[key].get("status") != "ERROR"

    def append(self, record, context=None, *, run=None):
        payload = {f.name: json_value(getattr(record, f.name)) for f in fields(record)
                   if self.include_perturbation or f.name != 'perturbation'}
        payload["record_type"] = type(record).__name__
        if run is not None:
            payload["sample_fingerprint"] = sample_fingerprint(run.sample)
        payload["status"] = ("ERROR" if "error" in payload else "SUCCESS" if payload["success"]
                             else "UNSUCCESSFUL" if payload["feasible"] else "INFEASIBLE")
        if not self.include_perturbation:
            payload.pop("perturbation", None)
        context = dict(context or {})
        if payload.keys() & context.keys():
            raise ValueError("result context must not override canonical fields")
        payload.update(json_value(context))
        key = record_key(payload)
        with self._open() as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            self._refresh(stream)
            if key in self._records and self._records[key].get("status") != "ERROR":
                return False
            stream.seek(0, os.SEEK_END)
            stream.write((json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            self._records[key] = payload
            self._offset = stream.tell()
        return True
