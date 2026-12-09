"""Backward-compatible imports for the model-owned ML-GCN graph adapter.

Graph resource preparation and validation now live with ML-GCN itself. This
module remains as a compatibility facade for existing preprocessing/tests.
"""
from mlae.models.standard_multilabel.ml_gcn.runtime.adapter import (
    GraphDataset,
    configure_graph,
)

__all__ = ["GraphDataset", "configure_graph"]
