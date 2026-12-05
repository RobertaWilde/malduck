"""Human-readable explanations for clustering results.

Every family explanation lists the behavioral evidence that binds its members:
the shared configuration-schema paths, the shared decryption-routine
properties/signatures, per-member similarities to the representative and the
stability verdict. The rendered text report is suitable for logs, tickets and
review UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .features import CFG_PREFIX, DEC_PREFIX
from .similarity import similarity

__all__ = [
    "FamilyExplanation",
    "explain_family",
    "explain_result",
    "describe_feature",
    "explain_similarity",
]


def describe_feature(feature_id: str) -> str:
    """Turns a feature id into a short human-readable description."""
    parts = feature_id.split(":")
    namespace = parts[0]
    if namespace == CFG_PREFIX and len(parts) >= 3:
        kind = parts[1]
        if kind == "schema":
            path = ":".join(parts[2:-1]) if len(parts) > 4 else parts[2]
            type_tag = parts[-1]
            return f"config structure '{path}' ({type_tag})"
        if kind == "elem":
            path = ":".join(parts[2:-1])
            type_tag = parts[-1]
            return f"config list '{path}[]' element type {type_tag}"
        return feature_id
    if namespace == DEC_PREFIX and len(parts) >= 2:
        kind = parts[1]
        value = ":".join(parts[2:])
        if kind == "algo":
            return f"decryption algorithm {value}"
        if kind == "mode":
            return f"cipher mode {value}"
        if kind == "keylen":
            return f"decryption key length {value} bytes"
        if kind == "sig":
            return f"decrypt routine signature {value}"
        if kind == "const":
            return f"decrypt routine constant {value}"
        return f"decrypt routine property {kind}={value}"
    if namespace == "tag":
        return f"behavior tag '{':'.join(parts[1:])}'"
    return feature_id


def explain_similarity(
    first: Any, second: Any, metric: str = "jaccard"
) -> Dict[str, Any]:
    """Returns the score and the feature sets behind a pairwise similarity."""
    left = set(first.features if hasattr(first, "features") else first)
    right = set(second.features if hasattr(second, "features") else second)
    shared = sorted(left & right)
    only_first = sorted(left - right)
    only_second = sorted(right - left)
    return {
        "similarity": similarity(first, second, metric=metric),
        "shared_features": shared,
        "shared_descriptions": [describe_feature(fid) for fid in shared],
        "only_first": only_first,
        "only_second": only_second,
        "intersection": len(shared),
        "union": len(left | right),
    }


@dataclass
class FamilyExplanation:
    """Structured explanation of one family."""

    family_id: str
    family_name: Optional[str]
    size: int
    representative_id: str
    threshold: Optional[float] = None
    summary: str = ""
    shared_config_features: List[str] = field(default_factory=list)
    shared_decrypt_features: List[str] = field(default_factory=list)
    shared_other_features: List[str] = field(default_factory=list)
    member_similarities: List[Dict[str, Any]] = field(default_factory=list)
    label_evidence: Dict[str, int] = field(default_factory=dict)
    stability_reasons: List[str] = field(default_factory=list)
    stable: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family_id": self.family_id,
            "family_name": self.family_name,
            "size": self.size,
            "representative_id": self.representative_id,
            "threshold": self.threshold,
            "summary": self.summary,
            "shared_config_features": list(self.shared_config_features),
            "shared_decrypt_features": list(self.shared_decrypt_features),
            "shared_other_features": list(self.shared_other_features),
            "member_similarities": list(self.member_similarities),
            "label_evidence": dict(self.label_evidence),
            "stability_reasons": list(self.stability_reasons),
            "stable": self.stable,
        }

    def render(self) -> str:
        lines = [self.summary, ""]
        if self.shared_config_features:
            lines.append("Shared configuration structure:")
            lines.extend(
                f"  - {describe_feature(fid)} [{fid}]"
                for fid in self.shared_config_features
            )
        if self.shared_decrypt_features:
            lines.append("Shared decryption routines:")
            lines.extend(
                f"  - {describe_feature(fid)} [{fid}]"
                for fid in self.shared_decrypt_features
            )
        if self.shared_other_features:
            lines.append("Other shared behavioral features:")
            lines.extend(
                f"  - {describe_feature(fid)} [{fid}]"
                for fid in self.shared_other_features
            )
        if self.member_similarities:
            lines.append("Members (similarity to representative):")
            for member in self.member_similarities:
                lines.append(
                    f"  - {member['sample_id']}: {member['similarity']:.3f}"
                    + (" (representative)" if member.get("representative") else "")
                )
        if self.stability_reasons:
            lines.append("Stability:")
            lines.extend(f"  - {reason}" for reason in self.stability_reasons)
        return "\n".join(lines)


def _split_channels(feature_ids: Sequence[str]) -> Dict[str, List[str]]:
    channels = {"cfg": [], "dec": [], "other": []}
    for feature_id in feature_ids:
        namespace = feature_id.split(":", 1)[0]
        if namespace == CFG_PREFIX:
            channels["cfg"].append(feature_id)
        elif namespace == DEC_PREFIX:
            channels["dec"].append(feature_id)
        else:
            channels["other"].append(feature_id)
    return channels


def explain_family(
    family: Any,
    threshold: Optional[float] = None,
    table: Optional[Any] = None,
) -> FamilyExplanation:
    """Builds a :class:`FamilyExplanation` for a :class:`FamilyCluster`."""
    core = list(getattr(family, "core_features", []) or [])
    if not core:
        # Fall back to the representative vector when frequency data is absent.
        core = list(getattr(family.representative_vector, "ids", lambda: [])())
    channels = _split_channels(sorted(core))

    member_similarities: List[Dict[str, Any]] = []
    for sample_id in family.sample_ids:
        row = None
        effective_table = (
            table if table is not None else getattr(family, "_table", None)
        )
        if effective_table is not None:
            row = effective_table.get(sample_id)
        if row is not None:
            score = row.similarity
            evidence = list(row.evidence)
        else:
            score = float(getattr(family, "similarity_mean", 0.0))
            evidence = []
        member_similarities.append(
            {
                "sample_id": sample_id,
                "similarity": score,
                "representative": sample_id == family.representative_id,
                "shared_features": evidence,
            }
        )

    stability = getattr(family, "stability", None)
    stability_reasons = list(getattr(stability, "reasons", []) or [])
    stable = getattr(stability, "stable", None)

    name = family.family_name or family.family_id
    threshold_text = f" >= {threshold:.2f}" if threshold is not None else ""
    if family.size == 1:
        summary = (
            f"Family {family.family_id} ({name}) is a single-sample family: "
            f"sample {family.representative_id} has a unique behavioral profile "
            f"({len(core)} signature features) with no neighbor at the threshold{threshold_text}."
        )
    else:
        summary = (
            f"Family {family.family_id} ({name}) groups {family.size} samples around "
            f"representative {family.representative_id}; they share "
            f"{len(channels['cfg'])} configuration-structure and "
            f"{len(channels['dec'])} decryption-routine signature feature(s); "
            f"representative similarity min={family.similarity_min:.3f}, "
            f"mean={family.similarity_mean:.3f}{threshold_text}."
        )
    if family.label_conflicts:
        summary += (
            f" Extractor labels disagree within the family "
            f"({family.known_labels}); majority label '{family.family_name}' is used."
        )

    return FamilyExplanation(
        family_id=family.family_id,
        family_name=family.family_name,
        size=family.size,
        representative_id=family.representative_id,
        threshold=threshold,
        summary=summary,
        shared_config_features=channels["cfg"],
        shared_decrypt_features=channels["dec"],
        shared_other_features=channels["other"],
        member_similarities=member_similarities,
        label_evidence=dict(getattr(family, "known_labels", {}) or {}),
        stability_reasons=stability_reasons,
        stable=stable,
    )


def explain_result(result: Any) -> str:
    """Renders a full text explanation of a :class:`ClusterResult`."""
    lines: List[str] = []
    lines.append(
        f"Behavioral family clustering - threshold={result.threshold:.4f} "
        f"metric={result.metric} engine={result.algorithm}"
    )
    lines.append(
        f"Samples: {result.stats.get('n_samples', len(result.table))} | "
        f"families: {len(result.families)} | "
        f"unclassified (missing features): {len(result.unclassified)} | "
        f"elapsed: {result.elapsed_seconds:.3f}s"
    )
    lines.append("")

    for family in result.families:
        explanation = explain_family(
            family, threshold=result.threshold, table=result.table
        )
        lines.append("=" * 78)
        lines.append(explanation.summary)
        lines.append("")
        rendered = explanation.render().splitlines()
        # Skip the duplicated summary line from render() (it starts with summary).
        lines.extend(rendered[2:])
        lines.append("")

    if result.unclassified:
        lines.append("-" * 78)
        lines.append(
            "Unclassified samples (no configuration structure or decryption "
            "routine features; not assigned to any family):"
        )
        lines.extend(f"  - {sample_id}" for sample_id in result.unclassified)
        lines.append("")

    if result.stability is not None:
        lines.append("=" * 78)
        lines.append(result.stability.summary())

    return "\n".join(lines)
