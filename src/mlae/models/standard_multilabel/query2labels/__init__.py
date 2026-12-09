"""Query2Label model package with backward-compatible upstream runtime.

New MLAE code should import the stable model API from this package, while
historical runtime and train_example module paths remain available.
"""
from mlae.models.standard_multilabel.query2labels.model import (
    DEFAULT_BACKBONE,
    Q2LModelConfig,
    build_model,
)

__all__ = ["DEFAULT_BACKBONE", "Q2LModelConfig", "build_model"]
