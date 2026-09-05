"""stsclust: clustering short time series with discrete Sobolev distances and
sign-pattern (generalized ordinal) coarse-graining.

Reference implementation of the manuscript the manuscript; every rule mirrors the
text exactly (see math_review_log.md for the reviewed specification).
"""
from .cluster import monte_carlo, stsc_replicate
from .distance import sobolev_distance_matrix, scaled_differences
from .estimator import STSClustering
from .gate import trend_patterns, compatibility_classes, gate_thresholds
from .metrics import silhouette_s, ch_s
from .synthetic import planted_classes

__version__ = "0.1.0a1"
__all__ = ["STSClustering", "sobolev_distance_matrix", "scaled_differences",
           "trend_patterns", "compatibility_classes", "gate_thresholds",
           "monte_carlo", "stsc_replicate", "silhouette_s", "ch_s",
           "planted_classes"]
