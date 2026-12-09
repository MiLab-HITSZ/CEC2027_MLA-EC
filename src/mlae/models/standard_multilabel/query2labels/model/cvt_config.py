"""Minimal dependency-light reader for upstream CvT YAML model definitions.

The upstream generic SLConfig requires addict and yapf, which are unrelated to
CvT network construction. An attribute-access dictionary supports both the
cfg.MODEL.SPEC.NUM_STAGES and cfg.MODEL.SPEC['NUM_STAGES'] usages in CvT.
"""
from pathlib import Path

import yaml


class AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


def _convert(value):
    if isinstance(value, dict):
        return AttrDict({key: _convert(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_convert(item) for item in value]
    return value


def load_cvt_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("MODEL"), dict):
        raise ValueError("Invalid CvT model YAML: " + str(path))
    return _convert(data)
