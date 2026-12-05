"""Post-clustering family stability validation.

Clustering at a single threshold can be fragile: families sitting near the
cutoff may split under a slightly tighter threshold, or two genuinely
different families may merge under a looser one. After clustering we therefore
re-run the engine at perturbed thresholds (``threshold ± delta``) and compare
the resulting partitions against the primary one.

For every family the report records:

- cohesion from the table similarities to the family representative
  (``min`` / ``mean``),
- ``tight_retention``: fraction of members that stay with the family
  representative when the threshold is raised by ``delta``,
- ``loose_purity``: fraction of the cluster around the representative at
  ``threshold - delta`` that still belongs to the original family,
- a deterministic ``stability_score`` in ``[0, 1]`` and a ``stable`` verdict
  with machine-readable reasons.

Single-sample families are valid families (a unique behavior profile); they
are reported as singletons and are not penalized for lacking intra-family
pairs. Samples without any features are not families at all and are listed
separately as ``unclassified``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

__all__ = ["FamilyStability", "StabilityReport", "validate_family_stability"]

#: Minimum tight-threshold retention for a multi-member family to be stable.
MIN_TIGHT_RETENTION = 0.5
#: Minimum loose-threshold purity for a multi-member family to be stable.
MIN_LOOSE_PURITY = 0.5


@dataclass
class FamilyStability:
    """Stability verdict for one family."""

    family: str
    family_name: Optional[str]
    size: int
    singleton: bool
    min_similarity: float
    mean_similarity: float
    tight_retention: Optional[float] = None
    loose_purity: Optional[float] = None
    stability_score: float = 1.0
    stable: bool = True
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "family_name": self.family_name,
            "size": self.size,
            "singleton": self.singleton,
            "min_similarity": round(self.min_similarity, 12),
            "mean_similarity": round(self.mean_similarity, 12),
            "tight_retention": (
                None
                if self.tight_retention is None
                else round(self.tight_retention, 12)
            ),
            "loose_purity": (
                None if self.loose_purity is None else round(self.loose_purity, 12)
            ),
            "stability_score": round(self.stability_score, 12),
            "stable": self.stable,
            "reasons": list(self.reasons),
        }


@dataclass
class StabilityReport:
    """Aggregate stability validation for a :class:`ClusterResult`."""

    threshold: float
    delta: float
    families: List[FamilyStability]
    unclassified: List[str] = field(default_factory=list)
    checked: bool = True

    @property
    def stable_families(self) -> int:
        return sum(1 for family in self.families if family.stable)

    @property
    def unstable_families(self) -> List[str]:
        return [family.family for family in self.families if not family.stable]

    @property
    def passed(self) -> bool:
        """True when every clustered family is stable."""
        return all(family.stable for family in self.families)

    def summary(self) -> str:
        if not self.checked:
            return "Stability check was skipped."
        total = len(self.families)
        stable = self.stable_families
        lines = [
            f"Family stability check (threshold={self.threshold:.3f}, delta=±{self.delta:.3f}): "
            f"{stable}/{total} families stable."
        ]
        if self.unclassified:
            lines.append(
                f"  - {len(self.unclassified)} sample(s) without behavioral features: "
                f"{', '.join(self.unclassified[:10])}{' ...' if len(self.unclassified) > 10 else ''}"
            )
        for family in self.families:
            flag = "OK " if family.stable else "WARN"
            detail = f"size={family.size} min_sim={family.min_similarity:.3f}"
            if family.tight_retention is not None:
                detail += (
                    f" tight_retention={family.tight_retention:.2f} "
                    f"loose_purity={family.loose_purity:.2f} score={family.stability_score:.2f}"
                )
            lines.append(
                f"  [{flag}] {family.family} ({family.family_name or 'unnamed'}): {detail}"
            )
            for reason in family.reasons:
                lines.append(f"         - {reason}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold": self.threshold,
            "delta": self.delta,
            "checked": self.checked,
            "passed": self.passed,
            "stable_families": self.stable_families,
            "unstable_families": self.unstable_families,
            "unclassified": list(self.unclassified),
            "families": [family.to_dict() for family in self.families],
        }


ReclusterFn = Callable[[float], Any]


@dataclass
class _PartitionIndex:
    """Fast ``sample -> family`` lookup plus member sets for a result."""

    by_id: Dict[str, Any]
    member_sets: Dict[str, set]
    owner: Dict[str, str]

    @classmethod
    def build(cls, result: Any) -> "_PartitionIndex":
        by_id: Dict[str, Any] = {}
        member_sets: Dict[str, set] = {}
        owner: Dict[str, str] = {}
        for family in result.families:
            by_id[family.family_id] = family
            member_sets[family.family_id] = set(family.sample_ids)
            for sample_id in family.sample_ids:
                owner[sample_id] = family.family_id
        return cls(by_id=by_id, member_sets=member_sets, owner=owner)


def validate_family_stability(
    result: Any,
    *,
    delta: float = 0.05,
    recluster: Optional[ReclusterFn] = None,
    min_tight_retention: float = MIN_TIGHT_RETENTION,
    min_loose_purity: float = MIN_LOOSE_PURITY,
) -> StabilityReport:
    """Validates the families of a clustering result.

    :param result: A :class:`~malduck.clustering.clusterer.ClusterResult`.
    :param delta: Threshold perturbation applied for the sensitivity re-runs.
    :param recluster: Optional callable ``threshold -> ClusterResult`` used to
        re-run the engine at perturbed thresholds. When omitted, only cohesion
        statistics are reported (sensitivity scores stay ``None``).
    :return: A :class:`StabilityReport`.
    """
    report_families: List[FamilyStability] = []
    unclassified = list(getattr(result, "unclassified", []) or [])
    threshold = float(getattr(result, "threshold", 0.0))

    tight_result = recluster(threshold + delta) if recluster is not None else None
    loose_result = (
        recluster(max(0.0, threshold - delta)) if recluster is not None else None
    )
    tight_index = (
        _PartitionIndex.build(tight_result) if tight_result is not None else None
    )
    loose_index = (
        _PartitionIndex.build(loose_result) if loose_result is not None else None
    )
    original_index = _PartitionIndex.build(result)

    for family in result.families:
        size = family.size
        singleton = size <= 1
        reasons: List[str] = []
        original_members = set(family.sample_ids)

        min_similarity = float(family.similarity_min)
        mean_similarity = float(family.similarity_mean)

        tight_retention: Optional[float] = None
        loose_purity: Optional[float] = None
        score = 1.0

        if singleton:
            reasons.append("single_sample_family: no intra-family pairs to validate")
        else:
            if min_similarity + 1e-9 < threshold:
                reasons.append(
                    f"cohesion_gap: weakest member-to-representative similarity "
                    f"{min_similarity:.4f} below threshold {threshold:.4f}"
                )

            if tight_index is not None:
                rep_tight_id = tight_index.owner.get(family.representative_id)
                if rep_tight_id is not None:
                    tight_members = tight_index.member_sets[rep_tight_id]
                    tight_retention = len(original_members & tight_members) / size
                    split_owners = {
                        tight_index.owner.get(sample_id)
                        for sample_id in original_members
                        if tight_index.owner.get(sample_id) is not None
                    }
                    split_owners.discard(rep_tight_id)
                    if tight_retention < min_tight_retention:
                        reasons.append(
                            f"threshold_fragile: at threshold {threshold + delta:.3f} only "
                            f"{tight_retention:.0%} of members stay with the representative "
                            f"(split across {len(split_owners) + 1} tight family/families)"
                        )

            if loose_index is not None:
                rep_loose_id = loose_index.owner.get(family.representative_id)
                if rep_loose_id is not None:
                    loose_members = loose_index.member_sets[rep_loose_id]
                    loose_purity = len(original_members & loose_members) / len(
                        loose_members
                    )
                    expansion = len(loose_members - original_members)
                    if loose_purity < min_loose_purity or expansion > 0:
                        absorbed_original = Counter(
                            original_index.owner.get(sample_id)
                            for sample_id in loose_members - original_members
                        )
                        merged_labels = sorted(
                            label
                            for label in absorbed_original
                            if label is not None and label != family.family_id
                        )
                        if loose_purity < min_loose_purity:
                            reasons.append(
                                f"over_merge_risk: at threshold {max(0.0, threshold - delta):.3f} "
                                f"the family cluster is only {loose_purity:.0%} pure "
                                f"({expansion} outside member(s)"
                                + (
                                    f", absorbed samples from {', '.join(merged_labels)}"
                                    if merged_labels
                                    else ""
                                )
                                + ")"
                            )

            if tight_retention is not None and loose_purity is not None:
                score = 0.5 * tight_retention + 0.5 * loose_purity
            elif tight_retention is not None:
                score = tight_retention
            elif loose_purity is not None:
                score = loose_purity

            if not reasons:
                reasons.append("stable_under_threshold_perturbation")

        stable = not any(
            reason.startswith(("cohesion_gap", "threshold_fragile", "over_merge_risk"))
            for reason in reasons
        )
        report_families.append(
            FamilyStability(
                family=family.family_id,
                family_name=family.family_name,
                size=size,
                singleton=singleton,
                min_similarity=min_similarity,
                mean_similarity=mean_similarity,
                tight_retention=tight_retention,
                loose_purity=loose_purity,
                stability_score=score,
                stable=stable,
                reasons=reasons,
            )
        )

    return StabilityReport(
        threshold=threshold,
        delta=delta,
        families=report_families,
        unclassified=unclassified,
        checked=recluster is not None or bool(result.families),
    )


def skip_stability(result: Any) -> StabilityReport:
    """Builds a report placeholder when stability checks are disabled."""
    return StabilityReport(
        threshold=float(getattr(result, "threshold", 0.0)),
        delta=0.0,
        families=[],
        unclassified=list(getattr(result, "unclassified", []) or []),
        checked=False,
    )
