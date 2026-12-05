"""Similarity metrics for sparse behavioral feature vectors.

The default metric is weighted Jaccard (Tanimoto). With unit weights it is the
plain Jaccard coefficient ``|A ∩ B| / |A ∪ B|`` -- bounded in ``[0, 1]``,
symmetric and directly interpretable as the fraction of behavioral features
shared by two samples.

An empty vector has no behavioral evidence; similarity against anything
(including another empty vector) is defined as ``0.0`` so that feature-less
samples can never be silently merged into a family.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Union

from .features import FeatureVector

VectorLike = Union[FeatureVector, Mapping[str, float], Iterable[str]]

__all__ = [
    "similarity",
    "jaccard_similarity",
    "weighted_jaccard_similarity",
    "cosine_similarity",
    "METRICS",
]

METRICS = ("jaccard", "weighted_jaccard", "cosine")


def _as_weighted_map(vector: VectorLike) -> Mapping[str, float]:
    if isinstance(vector, FeatureVector):
        return vector.features
    if isinstance(vector, Mapping):
        return vector
    return {str(feature_id): 1.0 for feature_id in vector}


def jaccard_similarity(first: VectorLike, second: VectorLike) -> float:
    """Plain Jaccard similarity over feature id sets (unit weights)."""
    left = set(_as_weighted_map(first))
    right = set(_as_weighted_map(second))
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    union = len(left | right)
    return intersection / union if union else 0.0


def weighted_jaccard_similarity(first: VectorLike, second: VectorLike) -> float:
    """Weighted Jaccard/Tanimoto coefficient over ``feature_id -> weight``."""
    left = _as_weighted_map(first)
    right = _as_weighted_map(second)
    return jaccard_maps(left, right)


def jaccard_maps(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """Weighted Jaccard over two plain ``feature_id -> weight`` mappings.

    With unit weights this is exactly the set Jaccard coefficient.
    """
    if not left or not right:
        return 0.0
    # Iterate over the smaller mapping for the intersection pass.
    if len(left) > len(right):
        left, right = right, left
    intersection = 0.0
    for feature_id, left_weight in left.items():
        right_weight = right.get(feature_id)
        if right_weight is not None:
            intersection += min(float(left_weight), float(right_weight))
    union = 0.0
    for feature_id, weight in left.items():
        union += max(float(weight), float(right.get(feature_id, 0.0)))
    for feature_id, weight in right.items():
        if feature_id not in left:
            union += float(weight)
    return intersection / union if union > 0.0 else 0.0


def cosine_maps(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """Cosine similarity over two plain sparse weight mappings."""
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = 0.0
    for feature_id, left_weight in left.items():
        right_weight = right.get(feature_id)
        if right_weight is not None:
            dot += float(left_weight) * float(right_weight)
    norm_left = math.sqrt(sum(float(w) ** 2 for w in left.values()))
    norm_right = math.sqrt(sum(float(w) ** 2 for w in right.values()))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


def cosine_similarity(first: VectorLike, second: VectorLike) -> float:
    """Cosine similarity over sparse weighted vectors."""
    left = _as_weighted_map(first)
    right = _as_weighted_map(second)
    return cosine_maps(left, right)


def similarity(first: VectorLike, second: VectorLike, metric: str = "jaccard") -> float:
    """Computes the configured similarity, clamped to ``[0.0, 1.0]``.

    :param metric: one of ``"jaccard"`` (default, unit-weight Jaccard),
        ``"weighted_jaccard"`` or ``"cosine"``.
    """
    metric_name = (metric or "jaccard").lower()
    # Fast path for the engine's common case: two FeatureVector objects.
    if isinstance(first, FeatureVector) and isinstance(second, FeatureVector):
        left = first.features
        right = second.features
        if metric_name in (
            "jaccard",
            "jac",
            "weighted_jaccard",
            "wjaccard",
            "tanimoto",
        ):
            value = jaccard_maps(left, right)
        elif metric_name in ("cosine", "cos"):
            value = cosine_maps(left, right)
        else:
            raise ValueError(
                f"Unknown similarity metric: {metric!r} (expected one of {METRICS})"
            )
    elif metric_name in ("jaccard", "jac"):
        value = jaccard_similarity(first, second)
    elif metric_name in ("weighted_jaccard", "wjaccard", "tanimoto"):
        value = weighted_jaccard_similarity(first, second)
    elif metric_name in ("cosine", "cos"):
        value = cosine_similarity(first, second)
    else:
        raise ValueError(
            f"Unknown similarity metric: {metric!r} (expected one of {METRICS})"
        )
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def passes_threshold(score: float, threshold: float, epsilon: float = 0.0) -> bool:
    """Inclusive threshold test: ``score >= threshold`` (with optional epsilon)."""
    return score >= threshold - epsilon
