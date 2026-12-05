"""Family clustering engine and public facade.

Two deterministic engines share the same threshold semantics
(``similarity >= threshold`` links a sample to a family):

- ``leader`` -- single-pass threshold clustering against family
  representatives (richest member). Inverted-index candidate retrieval and
  bound pruning make it linear in practice; this is the default for large
  inputs and is what guarantees the 10k-sample / 3 s budget.
- ``graph`` -- exact threshold graph with union-find connected components.
  Every pair sharing a feature is a candidate; the similarity threshold
  decides edges. Used automatically for small inputs (``algorithm="auto"``)
  and available explicitly.

The produced :class:`ClusterResult` always carries the
:class:`~malduck.clustering.table.FamilyTable`
(sample / feature vector / family / similarity rows) and, unless disabled, a
:class:`~malduck.clustering.stability.StabilityReport`.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .features import FeatureVector, SampleRecord, sample_from_mapping
from .similarity import similarity
from .stability import StabilityReport, validate_family_stability
from .table import FamilyRow, FamilyTable

__all__ = [
    "FamilyCluster",
    "ClusterResult",
    "FamilyClusterer",
    "cluster_samples",
    "build_family_table",
    "cluster_configs",
    "cluster_extract_manager",
    "DEFAULT_THRESHOLD",
    "GRAPH_AUTO_LIMIT",
]

#: Default similarity cutoff. Callers are expected to pass an explicit
#: threshold for boundary-sensitive evaluations.
DEFAULT_THRESHOLD = 0.75

#: Up to this many feature-bearing samples the exact graph engine is used by
#: ``algorithm="auto"``; larger inputs use the scalable leader engine.
GRAPH_AUTO_LIMIT = 1000

SampleInput = Union[SampleRecord, Mapping[str, Any]]


@dataclass
class FamilyCluster:
    """One discovered family."""

    family_id: str
    family_index: int
    sample_ids: List[str]
    representative_id: str
    representative_vector: FeatureVector
    family_name: Optional[str] = None
    known_labels: Dict[str, int] = field(default_factory=dict)
    label_conflicts: List[str] = field(default_factory=list)
    core_features: List[str] = field(default_factory=list)
    common_features: List[str] = field(default_factory=list)
    feature_frequency: Dict[str, int] = field(default_factory=dict)
    similarity_min: float = 0.0
    similarity_mean: float = 0.0
    stability: Optional[Any] = None

    @property
    def size(self) -> int:
        return len(self.sample_ids)

    @property
    def members(self) -> List[str]:
        """Alias for :attr:`sample_ids`."""
        return list(self.sample_ids)

    @property
    def cluster_id(self) -> str:
        """Alias for :attr:`family_id`."""
        return self.family_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family_id": self.family_id,
            "family_index": self.family_index,
            "family_name": self.family_name,
            "size": self.size,
            "sample_ids": list(self.sample_ids),
            "representative_id": self.representative_id,
            "representative_vector": self.representative_vector.to_dict(),
            "known_labels": dict(self.known_labels),
            "label_conflicts": list(self.label_conflicts),
            "core_features": list(self.core_features),
            "common_features": list(self.common_features),
            "similarity_min": round(self.similarity_min, 12),
            "similarity_mean": round(self.similarity_mean, 12),
            "stable": self.stability.stable if self.stability is not None else None,
            "stability_score": (
                self.stability.stability_score if self.stability is not None else None
            ),
            "stability_reasons": (
                list(self.stability.reasons) if self.stability is not None else []
            ),
        }

    def explanation(self) -> Any:
        from .explain import explain_family

        return explain_family(self)


@dataclass
class ClusterResult:
    """Output of :class:`FamilyClusterer` / :func:`cluster_samples`."""

    threshold: float
    metric: str
    algorithm: str
    table: FamilyTable
    families: List[FamilyCluster]
    unclassified: List[str]
    elapsed_seconds: float
    engine_seconds: float = 0.0
    stability: Optional[StabilityReport] = None
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def clustering_table(self) -> FamilyTable:
        """Alias for :attr:`table` (the sample-vector-family-similarity table)."""
        return self.table

    @property
    def cluster_table(self) -> FamilyTable:
        """Another alias for :attr:`table`."""
        return self.table

    @property
    def assignments(self) -> Dict[str, str]:
        """Mapping ``sample_id -> family_id`` for assigned samples."""
        return {
            row.sample_id: row.family
            for row in self.table.rows
            if row.family is not None
        }

    def family_ids(self) -> List[str]:
        return [family.family_id for family in self.families]

    def family_of(self, sample_id: str) -> Optional[str]:
        row = self.table.get(sample_id)
        return row.family if row is not None else None

    def family_members(self, family_id: str) -> List[str]:
        for family in self.families:
            if family.family_id == family_id:
                return list(family.sample_ids)
        return []

    def partition(self) -> Dict[str, List[str]]:
        """Returns ``family_id -> sample ids`` (unclassified omitted)."""
        return {family.family_id: list(family.sample_ids) for family in self.families}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold": self.threshold,
            "metric": self.metric,
            "algorithm": self.algorithm,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "engine_seconds": round(self.engine_seconds, 6),
            "n_samples": self.stats.get("n_samples", len(self.table)),
            "n_families": len(self.families),
            "n_unclassified": len(self.unclassified),
            "unclassified": list(self.unclassified),
            "stats": dict(self.stats),
            "families": [family.to_dict() for family in self.families],
            "table": self.table.to_dicts(),
            "stability": (
                self.stability.to_dict() if self.stability is not None else None
            ),
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        import json

        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def explain(self) -> str:
        from .explain import explain_result

        return explain_result(self)


@dataclass
class _EngineOutput:
    assignments: List[int]
    representative_positions: List[int]
    algorithm: str
    stats: Dict[str, Any]


def _vector_unit_weights(vector: FeatureVector) -> bool:
    return all(abs(weight - 1.0) < 1e-12 for weight in vector.features.values())


def _run_leader(
    records: Sequence[SampleRecord], threshold: float, metric: str
) -> _EngineOutput:
    """Single-pass threshold leader clustering against family anchors."""
    count = len(records)
    order = sorted(
        range(count),
        key=lambda pos: (-records[pos].features.weight_sum(), records[pos].sample_id),
    )
    anchor_vectors: List[FeatureVector] = []
    anchor_positions: List[int] = []
    # feature id -> family ids whose anchor contains the feature. A family is
    # registered exactly once per anchor feature, so lists stay duplicate-free
    # and iterate faster than sets in the hot loop.
    feature_to_families: Dict[str, List[int]] = defaultdict(list)
    assignments = [-1] * count
    comparisons = 0
    unit_weights = all(_vector_unit_weights(record.features) for record in records)
    metric_name = metric.lower()
    jaccard_like = metric_name in (
        "jaccard",
        "jac",
        "weighted_jaccard",
        "wjaccard",
        "tanimoto",
    )

    for pos in order:
        vector = records[pos].features
        candidate_counts: Dict[int, int] = {}
        for feature_id in vector:
            for family_id in feature_to_families.get(feature_id, ()):
                candidate_counts[family_id] = candidate_counts.get(family_id, 0) + 1

        best_family = -1
        best_score = -1.0
        size_i = len(vector)
        for family_id, shared in candidate_counts.items():
            anchor_vector = anchor_vectors[family_id]
            # Necessary condition for unit-weight Jaccard >= threshold:
            # shared >= threshold * (|A| + |B|) / (1 + threshold). Candidates
            # failing this bound cannot reach the cutoff and are skipped before
            # any similarity computation.
            if unit_weights and jaccard_like:
                size_anchor = len(anchor_vector)
                if (
                    shared * (1.0 + threshold)
                    < threshold * (size_i + size_anchor) - 1e-12
                ):
                    continue
            comparisons += 1
            score = similarity(vector, anchor_vector, metric=metric)
            if score >= threshold and score > best_score:
                best_family = family_id
                best_score = score

        if best_family < 0:
            best_family = len(anchor_vectors)
            anchor_vectors.append(vector)
            anchor_positions.append(pos)
            for feature_id in vector:
                feature_to_families[feature_id].append(best_family)
        assignments[pos] = best_family

    return _EngineOutput(
        assignments=assignments,
        representative_positions=anchor_positions,
        algorithm="leader",
        stats={"similarity_evaluations": comparisons},
    )


def _run_graph(
    records: Sequence[SampleRecord], threshold: float, metric: str
) -> _EngineOutput:
    """Exact threshold graph: candidate pairs from inverted index + union-find."""
    count = len(records)
    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    inverted: Dict[str, List[int]] = defaultdict(list)
    for pos, record in enumerate(records):
        for feature_id in record.features:
            inverted[feature_id].append(pos)

    all_unit = all(_vector_unit_weights(record.features) for record in records)
    jaccard_family_metric = metric.lower() in (
        "jaccard",
        "jac",
        "weighted_jaccard",
        "wjaccard",
        "tanimoto",
    )
    candidate_pairs = 0
    evaluations = 0
    edges = 0

    for i in range(count):
        vector_i = records[i].features
        shared_counts: Dict[int, int] = {}
        for feature_id in vector_i:
            for j in inverted[feature_id]:
                if j > i:
                    shared_counts[j] = shared_counts.get(j, 0) + 1

        size_i = len(vector_i)
        for j, shared in shared_counts.items():
            candidate_pairs += 1
            vector_j = records[j].features
            # Necessary condition for unit-weight Jaccard >= threshold:
            # shared >= threshold * (|A| + |B|) / (1 + threshold).
            if all_unit and jaccard_family_metric:
                size_j = len(vector_j)
                if shared * (1.0 + threshold) < threshold * (size_i + size_j) - 1e-12:
                    continue
            evaluations += 1
            score = similarity(vector_i, vector_j, metric=metric)
            if score >= threshold:
                union(i, j)
                edges += 1

    # Label components in order of their smallest member position.
    roots: Dict[int, List[int]] = defaultdict(list)
    for pos in range(count):
        roots[find(pos)].append(pos)
    components = sorted(roots.values(), key=lambda members: min(members))
    assignments = [-1] * count
    representative_positions: List[int] = []
    for label, members in enumerate(components):
        for pos in members:
            assignments[pos] = label
        representative = min(
            members,
            key=lambda pos: (
                -records[pos].features.weight_sum(),
                records[pos].sample_id,
            ),
        )
        representative_positions.append(representative)

    return _EngineOutput(
        assignments=assignments,
        representative_positions=representative_positions,
        algorithm="graph",
        stats={
            "candidate_pairs": candidate_pairs,
            "similarity_evaluations": evaluations,
            "threshold_edges": edges,
        },
    )


def _coerce_sample(sample: SampleInput, index: int) -> SampleRecord:
    if isinstance(sample, SampleRecord):
        return sample
    if isinstance(sample, Mapping):
        return sample_from_mapping(sample, index=index)
    raise TypeError(f"Unsupported sample input at index {index}: {type(sample)!r}")


class FamilyClusterer:
    """Stateful behavioral family clusterer.

    Example::

        clusterer = FamilyClusterer(threshold=0.8)
        clusterer.add_sample({"sample_id": "a", "config": config_a,
                              "decrypt_routines": [routine_a]})
        result = clusterer.cluster()
        for row in result.table:
            print(row.sample_id, row.family, row.similarity)

    :param threshold: Inclusive similarity cutoff (``score >= threshold``).
    :param metric: ``"jaccard"`` (default), ``"weighted_jaccard"`` or
        ``"cosine"``.
    :param algorithm: ``"auto"`` (graph for small inputs, leader otherwise),
        ``"leader"`` or ``"graph"``.
    :param stability_check: Run post-clustering family stability validation.
    :param stability_delta: Threshold perturbation used by the stability check.
    :param family_id_prefix: Prefix for generated family ids.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        metric: str = "jaccard",
        algorithm: str = "auto",
        stability_check: bool = True,
        stability_delta: float = 0.05,
        family_id_prefix: str = "F",
    ) -> None:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be within [0.0, 1.0]")
        if algorithm not in ("auto", "leader", "graph"):
            raise ValueError(f"Unknown algorithm: {algorithm!r}")
        self.threshold = float(threshold)
        self.metric = metric
        self.algorithm = algorithm
        self.stability_check = stability_check
        self.stability_delta = float(stability_delta)
        self.family_id_prefix = family_id_prefix
        self.samples: List[SampleRecord] = []

    def add_sample(self, sample: SampleInput) -> "FamilyClusterer":
        """Adds one :class:`SampleRecord` or a plain sample mapping."""
        self.samples.append(_coerce_sample(sample, len(self.samples)))
        return self

    def add(self, sample: SampleInput) -> "FamilyClusterer":
        """Alias for :meth:`add_sample`."""
        return self.add_sample(sample)

    def add_samples(self, samples: Iterable[SampleInput]) -> "FamilyClusterer":
        for sample in samples:
            self.add_sample(sample)
        return self

    def add_config(
        self,
        sample_id: str,
        config: Mapping[str, Any],
        decrypt_routines: Any = None,
        features: Any = None,
        **kwargs: Any,
    ) -> "FamilyClusterer":
        """Adds a sample directly from a Malduck config dict."""
        self.samples.append(
            SampleRecord.create(
                sample_id=sample_id,
                config=config,
                decrypt_routines=decrypt_routines,
                features=features,
                **kwargs,
            )
        )
        return self

    def fit(self, samples: Optional[Iterable[SampleInput]] = None) -> ClusterResult:
        """Adds ``samples`` (if given) and runs clustering."""
        if samples is not None:
            self.add_samples(samples)
        return self.cluster()

    def _select_algorithm(self, feature_count: int) -> str:
        if self.algorithm == "auto":
            return "graph" if feature_count <= GRAPH_AUTO_LIMIT else "leader"
        return self.algorithm

    def _build_result(self, threshold: float, *, run_stability: bool) -> ClusterResult:
        started = time.perf_counter()
        records = list(self.samples)

        featureless_positions = [
            index for index, record in enumerate(records) if len(record.features) == 0
        ]
        active_positions = [
            index for index, record in enumerate(records) if len(record.features) > 0
        ]
        active_records = [records[index] for index in active_positions]

        algorithm_used = self._select_algorithm(len(active_records))
        engine_started = time.perf_counter()
        if active_records:
            if threshold <= 0.0:
                # Literal inclusive semantics: every similarity is >= 0, so all
                # feature-bearing samples belong to one family.
                representative_local = min(
                    range(len(active_records)),
                    key=lambda pos: (
                        -active_records[pos].features.weight_sum(),
                        active_records[pos].sample_id,
                    ),
                )
                engine = _EngineOutput(
                    assignments=[0] * len(active_records),
                    representative_positions=[representative_local],
                    algorithm="zero-threshold",
                    stats={"similarity_evaluations": 0},
                )
                algorithm_used = "zero-threshold"
            elif algorithm_used == "graph":
                engine = _run_graph(active_records, threshold, self.metric)
            else:
                engine = _run_leader(active_records, threshold, self.metric)
            # Engine assignments/representatives are aligned with active_records.
            assignments_by_original: Dict[int, int] = {
                active_positions[local_pos]: label
                for local_pos, label in enumerate(engine.assignments)
            }
            representative_original = {
                label: active_positions[local_pos]
                for label, local_pos in enumerate(engine.representative_positions)
            }
            engine_stats = dict(engine.stats)
        else:
            engine = None
            assignments_by_original = {}
            representative_original = {}
            engine_stats = {}
        engine_seconds = time.perf_counter() - engine_started

        # Group records by raw engine label, then order families by their
        # first appearance in the input so ids are deterministic.
        raw_groups: Dict[int, List[int]] = defaultdict(list)
        for original_index, label in assignments_by_original.items():
            raw_groups[label].append(original_index)
        ordered_labels = sorted(raw_groups, key=lambda label: min(raw_groups[label]))

        rows_by_index: Dict[int, FamilyRow] = {}
        families: List[FamilyCluster] = []
        unclassified: List[str] = [
            records[index].sample_id for index in featureless_positions
        ]

        for family_index, raw_label in enumerate(ordered_labels):
            member_indices = sorted(raw_groups[raw_label])
            family_id = f"{self.family_id_prefix}{family_index + 1:04d}"
            representative_index = representative_original.get(
                raw_label, member_indices[0]
            )
            representative = records[representative_index]
            representative_vector = representative.features

            label_counts: Counter = Counter(
                records[index].known_family
                for index in member_indices
                if records[index].known_family
            )
            family_name = label_counts.most_common(1)[0][0] if label_counts else None
            conflicts = sorted(
                {label for label in label_counts if label != family_name}
            )

            member_id_sets = [set(records[index].features) for index in member_indices]
            feature_frequency: Dict[str, int] = Counter()
            for feature_set in member_id_sets:
                feature_frequency.update(feature_set)
            member_count = len(member_indices)
            core_features = sorted(
                feature_id
                for feature_id, frequency in feature_frequency.items()
                if frequency == member_count
            )
            common_features = sorted(
                feature_id
                for feature_id, frequency in feature_frequency.items()
                if frequency * 2 >= member_count and frequency != member_count
            )

            scores: List[float] = []
            for original_index in member_indices:
                record = records[original_index]
                score = similarity(
                    record.features, representative_vector, metric=self.metric
                )
                score = max(0.0, min(1.0, score))
                scores.append(score)
                shared = sorted(set(record.features) & set(representative_vector))
                status = "singleton" if member_count == 1 else "assigned"
                notes: List[str] = []
                if score + 1e-12 < threshold:
                    notes.append(
                        f"similarity {score:.4f} to representative is below threshold {threshold:.4f}"
                    )
                if record.sha256:
                    notes.append(
                        f"hash metadata: {record.sha256} (not used for clustering)"
                    )
                row = FamilyRow(
                    sample_id=record.sample_id,
                    feature_vector=record.features,
                    family=family_id,
                    family_name=family_name,
                    similarity=score,
                    status=status,
                    evidence=shared,
                    notes=notes,
                )
                rows_by_index[original_index] = row

            family = FamilyCluster(
                family_id=family_id,
                family_index=family_index,
                sample_ids=[records[index].sample_id for index in member_indices],
                representative_id=representative.sample_id,
                representative_vector=representative_vector,
                family_name=family_name,
                known_labels=dict(label_counts),
                label_conflicts=conflicts,
                core_features=core_features,
                common_features=common_features,
                feature_frequency=dict(feature_frequency),
                similarity_min=min(scores) if scores else 0.0,
                similarity_mean=sum(scores) / len(scores) if scores else 0.0,
            )
            families.append(family)

        for original_index in featureless_positions:
            record = records[original_index]
            rows_by_index[original_index] = FamilyRow(
                sample_id=record.sample_id,
                feature_vector=record.features,
                family=None,
                family_name=record.known_family,
                similarity=0.0,
                status="missing_features",
                evidence=[],
                notes=[
                    "No behavioral features (config structure/decrypt routine) available"
                ],
            )

        # Table rows follow the original input order.
        rows: List[FamilyRow] = [rows_by_index[index] for index in range(len(records))]

        table = FamilyTable(rows)
        result = ClusterResult(
            threshold=threshold,
            metric=self.metric,
            algorithm=algorithm_used,
            table=table,
            families=families,
            unclassified=unclassified,
            elapsed_seconds=0.0,
            engine_seconds=engine_seconds,
            stats={
                "n_samples": len(records),
                "n_with_features": len(active_records),
                "n_unclassified": len(featureless_positions),
                "n_families": len(families),
                **engine_stats,
            },
        )

        if run_stability:
            report = validate_family_stability(
                result,
                delta=self.stability_delta,
                recluster=lambda perturbed_threshold: self._build_result(
                    perturbed_threshold, run_stability=False
                ),
            )
            result.stability = report
            for stability in report.families:
                family = next(
                    (item for item in families if item.family_id == stability.family),
                    None,
                )
                if family is not None:
                    family.stability = stability

        result.elapsed_seconds = time.perf_counter() - started
        return result

    def cluster(self) -> ClusterResult:
        """Runs clustering (and stability validation) on added samples."""
        return self._build_result(self.threshold, run_stability=self.stability_check)


def cluster_samples(
    samples: Iterable[SampleInput],
    threshold: float = DEFAULT_THRESHOLD,
    metric: str = "jaccard",
    algorithm: str = "auto",
    stability_check: bool = True,
    stability_delta: float = 0.05,
    family_id_prefix: str = "F",
) -> ClusterResult:
    """Clusters an iterable of :class:`SampleRecord` or sample mappings.

    This is the main functional entry point. Sample mappings accept
    ``sample_id``/``id``, ``config`` (Malduck config dict),
    ``decrypt_routines``/``decrypt`` (descriptor or list), ``features``
    (feature ids/mapping/vector), ``sha256`` and ``family`` hint.
    """
    clusterer = FamilyClusterer(
        threshold=threshold,
        metric=metric,
        algorithm=algorithm,
        stability_check=stability_check,
        stability_delta=stability_delta,
        family_id_prefix=family_id_prefix,
    )
    clusterer.add_samples(samples)
    return clusterer.cluster()


def cluster_configs(
    configs: Iterable[
        Union[Mapping[str, Any], Tuple[str, Mapping[str, Any]], SampleRecord]
    ],
    threshold: float = DEFAULT_THRESHOLD,
    metric: str = "jaccard",
    algorithm: str = "auto",
    stability_check: bool = True,
    **kwargs: Any,
) -> ClusterResult:
    """Clusters Malduck extractor config dictionaries by behavioral features.

    Accepts:

    - plain config dicts as produced by ``ExtractManager.config`` (the
      ``family`` key is used as the sample id/name hint and excluded from
      structural features),
    - ``(sample_id, config)`` tuples,
    - full sample mappings containing a ``config`` key,
    - :class:`SampleRecord` instances.
    """
    clusterer = FamilyClusterer(
        threshold=threshold,
        metric=metric,
        algorithm=algorithm,
        stability_check=stability_check,
        **kwargs,
    )
    for index, item in enumerate(configs):
        if isinstance(item, SampleRecord):
            clusterer.add_sample(item)
        elif (
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Mapping)
        ):
            sample_id, config = item
            clusterer.add_config(str(sample_id), config)
        elif isinstance(item, Mapping):
            if "config" in item and isinstance(item["config"], Mapping):
                clusterer.add_sample(item)
            else:
                sample_id = (
                    item.get("_sample_id")
                    or item.get("sample_id")
                    or item.get("id")
                    or item.get("family")
                    or f"config-{index + 1}"
                )
                clusterer.add_config(str(sample_id), item)
        else:
            raise TypeError(
                f"Unsupported config input at index {index}: {type(item)!r}"
            )
    return clusterer.cluster()


def cluster_extract_manager(
    manager: Any,
    threshold: float = DEFAULT_THRESHOLD,
    **kwargs: Any,
) -> ClusterResult:
    """Compatibility bridge for :class:`malduck.extractor.ExtractManager`.

    Clusters the configs currently collected by an extract manager
    (``manager.config``). For per-file granularity, feed the per-file config
    dictionaries to :func:`cluster_configs` as extraction produces them.
    """
    configs = list(getattr(manager, "config", []))
    return cluster_configs(configs, threshold=threshold, **kwargs)


# Convenience alias matching the task wording.
cluster_families = cluster_samples


def build_family_table(
    samples: Iterable[SampleInput],
    threshold: float = DEFAULT_THRESHOLD,
    **kwargs: Any,
) -> FamilyTable:
    """Runs clustering and returns only the
    ``sample - feature vector - family - similarity`` :class:`FamilyTable`."""
    return cluster_samples(samples, threshold=threshold, **kwargs).table
