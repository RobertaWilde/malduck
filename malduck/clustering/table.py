"""The ``sample - feature vector - family - similarity`` result table.

Every input sample gets exactly one :class:`FamilyRow`. Rows are plain
dataclasses but also support mapping-style access (``row["family"]``) and
serialization to dicts/JSON/CSV so the table can be consumed by external
pipelines, notebooks or storage layers.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .features import FeatureVector

__all__ = ["FamilyRow", "FamilyTable", "SampleFamilyRow", "SampleFamilyTable"]

#: Canonical column order of the table.
COLUMNS = (
    "sample_id",
    "feature_vector",
    "family",
    "family_name",
    "similarity",
    "status",
)

#: Mapping of alternative column/row keys to canonical attribute names.
_KEY_ALIASES = {
    "sample": "sample_id",
    "id": "sample_id",
    "sample_id": "sample_id",
    "vector": "feature_vector",
    "features": "feature_vector",
    "feature_vector": "feature_vector",
    "family_id": "family",
    "family": "family",
    "cluster": "family",
    "cluster_id": "family",
    "score": "similarity",
    "similarity": "similarity",
    "confidence": "similarity",
    "family_name": "family_name",
    "label": "family_name",
    "status": "status",
    "evidence": "evidence",
    "notes": "notes",
}


@dataclass
class FamilyRow:
    """One row of the clustering table.

    :param sample_id: Input sample identifier (hash may live in metadata but
        never defines the family).
    :param feature_vector: The behavioral vector used for clustering.
    :param family: Assigned family id (``None`` when the sample has no usable
        features and is reported as unclassified).
    :param family_name: Human-readable family name, e.g. the extractor-declared
        label shared by the majority of the family.
    :param similarity: Similarity of this sample to its family representative
        (``1.0`` for the representative itself; ``0.0`` for unclassified rows).
    :param status: ``assigned`` / ``singleton`` / ``missing_features``.
    :param evidence: Feature ids that justify the assignment (shared with the
        family representative).
    :param notes: Human-readable notes/warnings.
    """

    sample_id: str
    feature_vector: FeatureVector
    family: Optional[str]
    similarity: float
    family_name: Optional[str] = None
    status: str = "assigned"
    evidence: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def sample(self) -> str:
        return self.sample_id

    @property
    def vector(self) -> FeatureVector:
        return self.feature_vector

    @property
    def family_id(self) -> Optional[str]:
        """Alias for :attr:`family`."""
        return self.family

    @property
    def score(self) -> float:
        return self.similarity

    def to_dict(self, *, include_vector_object: bool = False) -> Dict[str, Any]:
        """Serializes the row to a JSON-friendly dict with canonical keys."""
        vector_data: Dict[str, Any] = self.feature_vector.to_dict()
        data: Dict[str, Any] = {
            "sample_id": self.sample_id,
            # The feature vector column as ``feature_id -> weight``.
            "feature_vector": vector_data,
            "feature_ids": self.feature_vector.ids(),
            "family": self.family,
            "family_name": self.family_name,
            "similarity": round(float(self.similarity), 12),
            "status": self.status,
            "evidence": list(self.evidence),
            "notes": list(self.notes),
        }
        if include_vector_object:
            data["_feature_vector"] = self.feature_vector
        return data

    def __getitem__(self, key: str) -> Any:
        canonical = _KEY_ALIASES.get(key, key)
        if canonical == "feature_vector":
            return self.to_dict()["feature_vector"]
        if canonical == "evidence":
            return list(self.evidence)
        if canonical == "notes":
            return list(self.notes)
        if hasattr(self, canonical):
            return getattr(self, canonical)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return str(key) in _KEY_ALIASES or hasattr(self, str(key))


# Backwards/naming aliases for callers that prefer the explicit long names.
SampleFamilyRow = FamilyRow


class FamilyTable:
    """The ``sample - feature vector - family - similarity`` table.

    Supports iteration, integer indexing, ``len()``, family grouping and
    serialization to dictionaries/JSON/CSV.
    """

    def __init__(self, rows: Optional[Sequence[FamilyRow]] = None) -> None:
        self.rows: List[FamilyRow] = list(rows or [])

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[FamilyRow]:
        return iter(self.rows)

    def __getitem__(self, index: int) -> FamilyRow:
        return self.rows[index]

    def __repr__(self) -> str:
        return f"FamilyTable(rows={len(self.rows)}, families={len(self.family_ids())})"

    @property
    def columns(self) -> Tuple[str, ...]:
        return tuple(COLUMNS)

    def get(self, sample_id: str) -> Optional[FamilyRow]:
        for row in self.rows:
            if row.sample_id == sample_id:
                return row
        return None

    def family_ids(self, *, include_unclassified: bool = False) -> List[str]:
        """Family ids in first-appearance order."""
        seen: List[str] = []
        for row in self.rows:
            if row.family is None:
                if include_unclassified and "unclassified" not in seen:
                    seen.append("unclassified")
                continue
            if row.family not in seen:
                seen.append(row.family)
        return seen

    def by_family(self) -> Dict[Optional[str], List[FamilyRow]]:
        groups: Dict[Optional[str], List[FamilyRow]] = {}
        for row in self.rows:
            groups.setdefault(row.family, []).append(row)
        return groups

    def unclassified(self) -> List[FamilyRow]:
        return [row for row in self.rows if row.family is None]

    def to_dicts(self) -> List[Dict[str, Any]]:
        """Returns the table as a list of plain row dictionaries."""
        return [row.to_dict() for row in self.rows]

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serializes the whole table to JSON."""
        return json.dumps(
            self.to_dicts(), indent=indent, ensure_ascii=False, sort_keys=False
        )

    def to_csv(self) -> str:
        """Renders the table as CSV (feature vectors encoded as JSON)."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "sample_id",
                "feature_vector_json",
                "feature_ids",
                "family",
                "family_name",
                "similarity",
                "status",
                "evidence",
                "notes",
            ]
        )
        for row in self.rows:
            data = row.to_dict()
            writer.writerow(
                [
                    data["sample_id"],
                    json.dumps(
                        data["feature_vector"], sort_keys=True, ensure_ascii=False
                    ),
                    " ".join(data["feature_ids"]),
                    data["family"] if data["family"] is not None else "",
                    data["family_name"] or "",
                    f"{data['similarity']:.12f}",
                    data["status"],
                    " ".join(data["evidence"]),
                    " ".join(data["notes"]),
                ]
            )
        return buffer.getvalue()

    @classmethod
    def from_dicts(cls, records: Sequence[Mapping[str, Any]]) -> "FamilyTable":
        """Rebuilds a table from :meth:`to_dicts`-style records."""
        rows: List[FamilyRow] = []
        for record in records:
            vector_data = record.get("feature_vector")
            if isinstance(vector_data, FeatureVector):
                vector = vector_data
            elif isinstance(vector_data, Mapping):
                vector = FeatureVector(dict(vector_data))
            else:
                vector = FeatureVector(record.get("feature_ids") or [])
            family = record.get(
                "family", record.get("family_id", record.get("cluster"))
            )
            rows.append(
                FamilyRow(
                    sample_id=str(record.get("sample_id", record.get("sample"))),
                    feature_vector=vector,
                    family=(
                        None if family in (None, "", "unclassified") else str(family)
                    ),
                    similarity=float(
                        record.get("similarity", record.get("score", 0.0))
                    ),
                    family_name=record.get("family_name", record.get("label")),
                    status=str(record.get("status", "assigned")),
                    evidence=list(record.get("evidence", []) or []),
                    notes=list(record.get("notes", []) or []),
                )
            )
        return cls(rows)


SampleFamilyTable = FamilyTable
