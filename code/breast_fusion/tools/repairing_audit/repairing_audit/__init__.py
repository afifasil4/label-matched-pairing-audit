"""Fixed-model re-pairing audit for multimodal models evaluated on cross-patient inputs."""

from .adapter import label_independent_maps, label_matched_map, score_maps
from .core import auroc, partial_matching, repairing_audit, weighted_auroc

__version__ = "0.1.1"
__all__ = ["auroc", "weighted_auroc", "repairing_audit", "partial_matching",
           "label_matched_map", "label_independent_maps", "score_maps"]
