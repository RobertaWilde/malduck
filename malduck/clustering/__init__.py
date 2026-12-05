"""Behavioral family clustering for Malduck.

This package clusters samples by *behavioral* features instead of file hashes:

- configuration structure (schema of extracted config dictionaries),
- decryption routine descriptors (algorithm/mode/key size/constants/signature).

The public entry points are:

- :class:`FeatureVector` / :class:`DecryptRoutine` / :class:`SampleRecord`
  and the ``features_from_*`` builders,
- :func:`similarity` (Jaccard / weighted Jaccard / cosine),
- :class:`FamilyTable` / :class:`FamilyRow` -- the
  ``sample - feature vector - family - similarity`` table,
- :class:`FamilyClusterer` and :func:`cluster_samples` /
  :func:`cluster_configs` / :func:`cluster_extract_manager`,
- :func:`validate_family_stability` and :func:`explain_result`.

The module is intentionally stdlib-only so that clustering works in every
environment Malduck supports.
"""

from .clusterer import (
    ClusterResult,
    FamilyCluster,
    FamilyClusterer,
    build_family_table,
    cluster_configs,
    cluster_extract_manager,
    cluster_families,
    cluster_samples,
)
from .explain import FamilyExplanation, explain_family, explain_result
from .features import (
    CFG_PREFIX,
    DEC_PREFIX,
    DecryptRoutine,
    FeatureVector,
    SampleRecord,
    build_feature_vector,
    coerce_decrypt_routine,
    features_from_config,
    features_from_decrypt_routine,
    sample_from_mapping,
)
from .similarity import cosine_similarity, jaccard_similarity, similarity
from .stability import FamilyStability, StabilityReport, validate_family_stability
from .table import FamilyRow, FamilyTable, SampleFamilyRow, SampleFamilyTable

# Convenience aliases for callers that prefer alternative naming.
ClusterTable = FamilyTable
ClusteringTable = FamilyTable
ClusterRow = FamilyRow
ClusteringRow = FamilyRow
BehavioralClusterer = FamilyClusterer
FamilyClustering = FamilyClusterer
Clusterer = FamilyClusterer
ClusterEngine = FamilyClusterer
ClusteringResult = ClusterResult
FamilyClusteringResult = ClusterResult
FeatureSet = FeatureVector
cluster = cluster_samples
family_cluster = cluster_samples
cluster_by_behavior = cluster_samples
explain_clustering = explain_result
explain_clusters = explain_result
validate_stability = validate_family_stability

__all__ = [
    # features
    "FeatureVector",
    "DecryptRoutine",
    "SampleRecord",
    "build_feature_vector",
    "coerce_decrypt_routine",
    "features_from_config",
    "features_from_decrypt_routine",
    "sample_from_mapping",
    "CFG_PREFIX",
    "DEC_PREFIX",
    # similarity
    "similarity",
    "jaccard_similarity",
    "cosine_similarity",
    # table
    "FamilyTable",
    "FamilyRow",
    "SampleFamilyTable",
    "SampleFamilyRow",
    "ClusterTable",
    "ClusteringTable",
    "ClusterRow",
    "ClusteringRow",
    # clustering
    "FamilyClusterer",
    "BehavioralClusterer",
    "FamilyClustering",
    "Clusterer",
    "ClusterEngine",
    "ClusterResult",
    "ClusteringResult",
    "FamilyClusteringResult",
    "FamilyCluster",
    "FeatureSet",
    "cluster_samples",
    "cluster_families",
    "cluster",
    "family_cluster",
    "cluster_by_behavior",
    "build_family_table",
    "cluster_configs",
    "cluster_extract_manager",
    # stability
    "StabilityReport",
    "FamilyStability",
    "validate_family_stability",
    "validate_stability",
    # explanation
    "FamilyExplanation",
    "explain_family",
    "explain_result",
    "explain_clustering",
    "explain_clusters",
]
