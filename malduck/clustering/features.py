"""Behavioral feature vectors and extraction from Malduck configs.

A feature vector is a sparse mapping of *namespaced feature ids* to positive
weights. Two evidence channels are supported:

``cfg:*``
    Configuration *structure*: schema paths (dotted keys with list indices
    collapsed) annotated with the value type, e.g.
    ``cfg:schema:c2.host:str`` or ``cfg:schema:urls:list`` plus
    ``cfg:elem:urls:str`` for homogeneous list elements.

``dec:*``
    Decryption routine descriptors: algorithm, cipher mode, key length,
    characteristic constants and an optional normalized routine signature.

Variable data (C2 addresses, URLs, keys, raw hashes) is never turned into an
identity feature: a one-byte mutation of a sample must not change its family
assignment when the behavior stays the same.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

CFG_PREFIX = "cfg"
DEC_PREFIX = "dec"
TAG_PREFIX = "tag"

_KNOWN_MODES = {
    "cbc",
    "ecb",
    "cfb",
    "ofb",
    "ctr",
    "gcm",
    "ccm",
    "xts",
}

#: Config keys that carry the extractor-declared family label rather than
#: observable configuration structure. The label is preserved as metadata
#: (:attr:`SampleRecord.known_family`) and used for family naming only.
DEFAULT_LABEL_KEYS = ("family", "family_name", "malware_family")


class FeatureVector(Mapping[str, float]):
    """Sparse weighted behavioral feature vector.

    Behaves like an immutable-ish mapping ``feature_id -> weight`` while
    providing convenience helpers used by the clustering engine.
    """

    __slots__ = ("_features",)

    def __init__(
        self,
        features: Optional[
            Union[Mapping[str, float], Iterable[Union[str, Tuple[str, float]]]]
        ] = None,
    ) -> None:
        self._features: Dict[str, float] = {}
        if features is None:
            return
        if isinstance(features, str):
            self._features[features] = 1.0
            return
        if isinstance(features, Mapping):
            for key, value in features.items():
                self._features[str(key)] = float(value)
        else:
            for item in features:
                if isinstance(item, str):
                    self._features[item] = 1.0
                elif isinstance(item, Mapping):
                    for key, value in item.items():
                        self._features[str(key)] = float(value)
                else:
                    feature_id, weight = item
                    self._features[str(feature_id)] = float(weight)

    def __getitem__(self, key: str) -> float:
        return self._features[key]

    def __iter__(self):
        return iter(self._features)

    def __len__(self) -> int:
        return len(self._features)

    def __contains__(self, key: object) -> bool:
        return key in self._features

    def __repr__(self) -> str:
        return f"FeatureVector({dict(sorted(self._features.items()))!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FeatureVector):
            return self._features == other._features
        if isinstance(other, Mapping):
            return {k: float(v) for k, v in other.items()} == self._features
        return NotImplemented

    def __hash__(self) -> int:  # pragma: no cover - vectors are mutable-ish
        return hash(tuple(sorted(self._features.items())))

    @property
    def features(self) -> Dict[str, float]:
        """Underlying ``feature_id -> weight`` mapping (do not mutate)."""
        return self._features

    def ids(self) -> List[str]:
        """Sorted feature ids."""
        return sorted(self._features)

    def weight_sum(self) -> float:
        """Total weight of the vector."""
        return sum(self._features.values())

    def get_weight(self, feature_id: str, default: float = 0.0) -> float:
        return self._features.get(feature_id, default)

    def to_dict(self) -> Dict[str, float]:
        """Plain JSON-serializable ``feature_id -> weight`` mapping."""
        return dict(sorted(self._features.items()))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureVector":
        return cls(data)


@dataclass(frozen=True)
class DecryptRoutine:
    """Descriptor of a sample's decryption routine.

    All fields are optional; provide as much as the extractor/disassembly
    pipeline knows. Key material itself must not be placed here -- only
    structural properties (algorithm, mode, key length) and routine-level
    fingerprints/constants that identify the code shape.
    """

    algorithm: Optional[str] = None
    mode: Optional[str] = None
    key_length: Optional[int] = None
    constants: Sequence[Union[int, str, bytes]] = field(default_factory=tuple)
    signature: Optional[str] = None
    tags: Sequence[str] = field(default_factory=tuple)
    weight: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "mode": self.mode,
            "key_length": self.key_length,
            "constants": list(self.constants),
            "signature": self.signature,
            "tags": list(self.tags),
        }


@dataclass
class SampleRecord:
    """One clustering input: an identifier plus its behavioral vector.

    ``sha256``/``hash`` is kept for traceability only -- it is never used as
    a clustering feature, which is the whole point of behavioral family
    clustering (a one-byte hash change must not create a new family).
    """

    sample_id: str
    features: FeatureVector
    sha256: Optional[str] = None
    known_family: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        sample_id: str,
        config: Optional[Mapping[str, Any]] = None,
        decrypt_routines: Union[
            DecryptRoutine,
            Mapping[str, Any],
            Sequence[Union[DecryptRoutine, Mapping[str, Any]]],
            None,
        ] = None,
        features: Union[FeatureVector, Mapping[str, float], Iterable[str], None] = None,
        sha256: Optional[str] = None,
        known_family: Optional[str] = None,
        channel_weights: Optional[Mapping[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "SampleRecord":
        vector = build_feature_vector(
            config=config,
            decrypt_routines=decrypt_routines,
            features=features,
            channel_weights=channel_weights,
        )
        if known_family is None and isinstance(config, Mapping):
            for label_key in DEFAULT_LABEL_KEYS:
                if config.get(label_key):
                    known_family = str(config[label_key])
                    break
        return cls(
            sample_id=str(sample_id),
            features=vector,
            sha256=sha256,
            known_family=known_family,
            metadata=dict(metadata or {}),
        )


def _normalize_name(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def parse_algorithm(value: str) -> Tuple[str, Optional[str]]:
    """Splits ``"aes-cbc"`` style descriptors into ``(algorithm, mode)``."""
    normalized = _normalize_name(value)
    parts = [part for part in normalized.split("_") if part]
    if len(parts) >= 2 and parts[-1] in _KNOWN_MODES:
        return "_".join(parts[:-1]), parts[-1]
    return normalized, None


def _constant_feature(constant: Union[int, str, bytes]) -> Optional[str]:
    if isinstance(constant, bool):
        return f"{DEC_PREFIX}:const:bool:{int(constant)}"
    if isinstance(constant, int):
        return f"{DEC_PREFIX}:const:int:{constant & 0xFFFFFFFFFFFFFFFF:x}"
    if isinstance(constant, bytes):
        digest = hashlib.sha256(constant).hexdigest()[:16]
        return f"{DEC_PREFIX}:const:bin:{digest}"
    if isinstance(constant, str):
        text = constant.strip()
        if not text:
            return None
        try:
            if text.lower().startswith("0x"):
                return f"{DEC_PREFIX}:const:int:{int(text, 16) & 0xFFFFFFFFFFFFFFFF:x}"
            if text.isdigit():
                return f"{DEC_PREFIX}:const:int:{int(text) & 0xFFFFFFFFFFFFFFFF:x}"
        except ValueError:
            pass
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return f"{DEC_PREFIX}:const:str:{digest}"
    return None


def coerce_decrypt_routine(
    routine: Union[DecryptRoutine, Mapping[str, Any], None],
) -> Optional[DecryptRoutine]:
    """Converts a mapping descriptor (or ``None``) into a :class:`DecryptRoutine`."""
    if routine is None:
        return None
    if isinstance(routine, DecryptRoutine):
        algorithm = routine.algorithm
        mode = routine.mode
        if algorithm is not None:
            parsed_algo, parsed_mode = parse_algorithm(str(algorithm))
            algorithm = parsed_algo
            if mode is None:
                mode = parsed_mode
        signature = routine.signature
        if isinstance(signature, (bytes, bytearray)):
            signature = hashlib.sha256(bytes(signature)).hexdigest()
        elif signature is not None:
            signature = str(signature).strip().lower()
        tags = tuple(str(tag) for tag in routine.tags)
        return DecryptRoutine(
            algorithm=algorithm,
            mode=str(mode).strip().lower() if mode else None,
            key_length=routine.key_length,
            constants=tuple(routine.constants),
            signature=signature,
            tags=tags,
            weight=routine.weight,
        )
    if isinstance(routine, Mapping):
        constants = routine.get("constants", ()) or ()
        if isinstance(constants, (str, bytes)):
            constants = (constants,)
        tags = routine.get("tags", ()) or ()
        if isinstance(tags, str):
            tags = (tags,)
        algorithm = (
            routine.get("algorithm") or routine.get("cipher") or routine.get("name")
        )
        mode = routine.get("mode")
        if algorithm is not None:
            parsed_algo, parsed_mode = parse_algorithm(str(algorithm))
            algorithm = parsed_algo
            if mode is None:
                mode = parsed_mode
        key_length = routine.get(
            "key_length", routine.get("key_size", routine.get("keylen"))
        )
        if key_length is not None:
            key_length = int(key_length)
        signature = routine.get(
            "signature", routine.get("fingerprint", routine.get("routine_hash"))
        )
        if isinstance(signature, (bytes, bytearray)):
            signature = hashlib.sha256(bytes(signature)).hexdigest()
        elif signature is not None:
            signature = str(signature).strip().lower()
        return DecryptRoutine(
            algorithm=str(algorithm) if algorithm else None,
            mode=str(mode).strip().lower() if mode else None,
            key_length=key_length,
            constants=tuple(constants),
            signature=signature,
            tags=tuple(str(tag) for tag in tags),
            weight=float(routine.get("weight", 1.0)),
        )
    raise TypeError(f"Unsupported decrypt routine descriptor: {type(routine)!r}")


def _apply_channel_weights(
    features: Dict[str, float], channel_weights: Optional[Mapping[str, float]]
) -> Dict[str, float]:
    if not channel_weights:
        return features
    weighted: Dict[str, float] = {}
    for feature_id, weight in features.items():
        namespace = feature_id.split(":", 1)[0]
        scale = float(channel_weights.get(namespace, 1.0))
        weighted[feature_id] = weight * scale
    return weighted


def features_from_config(
    config: Mapping[str, Any],
    *,
    include_family_label: bool = False,
    label_keys: Sequence[str] = DEFAULT_LABEL_KEYS,
    channel_weights: Optional[Mapping[str, float]] = None,
) -> FeatureVector:
    """Builds the configuration-structure feature vector of one config dict.

    The walk is schema-oriented: nested mapping keys become dotted paths, list
    indices are collapsed into ``[]`` segments, and every structural node gets
    a type tag. Scalar *values* (C2s, domains, keys, messages) are ignored so
    that byte-level variants of the same family keep the same vector.

    :param config: Malduck extractor config (``Config`` dict produced by
        :class:`malduck.extractor.ExtractManager`).
    :param include_family_label: Whether to emit the extractor-declared
        ``family`` value as a feature. Defaults to ``False``: the family label
        is supervision/metadata, not observed structure.
    """
    features: Dict[str, float] = {}
    label_key_set = set(label_keys)

    def add(feature_id: str, weight: float = 1.0) -> None:
        if feature_id not in features:
            features[feature_id] = weight

    def type_tag(value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, int):
            return "int"
        if isinstance(value, float):
            return "float"
        if isinstance(value, str):
            return "str"
        if isinstance(value, (bytes, bytearray)):
            return "bytes"
        if isinstance(value, (list, tuple)):
            return "list"
        if isinstance(value, Mapping):
            return "dict"
        return type(value).__name__.lower()

    def walk(path: str, value: Any) -> None:
        tag = type_tag(value)
        add(f"{CFG_PREFIX}:schema:{path}:{tag}")
        if isinstance(value, Mapping):
            for key, child in value.items():
                key_text = str(key)
                if (
                    not include_family_label
                    and path == ""
                    and key_text in label_key_set
                ):
                    continue
                child_path = f"{path}.{key_text}" if path else key_text
                walk(child_path, child)
        elif isinstance(value, (list, tuple)):
            element_types: Dict[str, int] = {}
            dict_children: List[Mapping[str, Any]] = []
            for element in value:
                if isinstance(element, Mapping):
                    dict_children.append(element)
                else:
                    element_tag = type_tag(element)
                    element_types[element_tag] = element_types.get(element_tag, 0) + 1
            for element_tag in sorted(element_types):
                add(f"{CFG_PREFIX}:elem:{path}[]:{element_tag}")
            # Collapse all mapping elements onto the same [] path so that list
            # position does not become a feature; walking every element unions
            # heterogeneous element schemas.
            for child in dict_children:
                walk(f"{path}[]", child)

    for key, value in config.items():
        key_text = str(key)
        if not include_family_label and key_text in label_key_set:
            continue
        walk(key_text, value)

    return FeatureVector(_apply_channel_weights(features, channel_weights))


def features_from_decrypt_routine(
    routine: Union[DecryptRoutine, Mapping[str, Any], None],
    *,
    channel_weights: Optional[Mapping[str, float]] = None,
) -> FeatureVector:
    """Builds the decryption-routine feature vector for one routine descriptor."""
    parsed = coerce_decrypt_routine(routine)
    if parsed is None:
        return FeatureVector()
    features: Dict[str, float] = {}
    if parsed.algorithm:
        features[f"{DEC_PREFIX}:algo:{parsed.algorithm}"] = parsed.weight
    if parsed.mode:
        features[f"{DEC_PREFIX}:mode:{parsed.mode}"] = parsed.weight
    if parsed.key_length is not None:
        features[f"{DEC_PREFIX}:keylen:{int(parsed.key_length)}"] = parsed.weight
    for constant in parsed.constants:
        feature_id = _constant_feature(constant)
        if feature_id is not None:
            features.setdefault(feature_id, parsed.weight)
    if parsed.signature:
        features[f"{DEC_PREFIX}:sig:{parsed.signature}"] = parsed.weight
    for tag in parsed.tags:
        features[f"{TAG_PREFIX}:{_normalize_name(tag)}"] = parsed.weight
    return FeatureVector(_apply_channel_weights(features, channel_weights))


def build_feature_vector(
    config: Optional[Mapping[str, Any]] = None,
    decrypt_routines: Union[
        DecryptRoutine,
        Mapping[str, Any],
        Sequence[Union[DecryptRoutine, Mapping[str, Any]]],
        None,
    ] = None,
    features: Union[FeatureVector, Mapping[str, float], Iterable[str], None] = None,
    *,
    channel_weights: Optional[Mapping[str, float]] = None,
) -> FeatureVector:
    """Combines config-structure, decrypt-routine and raw feature inputs.

    :param config: Malduck config dictionary (structure is fingerprinted).
    :param decrypt_routines: A single :class:`DecryptRoutine`/mapping or a
        sequence of them (a sample may use layered decryption).
    :param features: Pre-built :class:`FeatureVector`, a
        ``feature_id -> weight`` mapping or an iterable of feature ids.
    :param channel_weights: Optional namespace multiplier mapping, e.g.
        ``{"cfg": 1.0, "dec": 2.0}``.
    """
    merged: Dict[str, float] = {}

    def merge(vector: FeatureVector) -> None:
        for feature_id, weight in vector.items():
            merged[feature_id] = max(merged.get(feature_id, 0.0), weight)

    if config is not None:
        merge(features_from_config(config, channel_weights=channel_weights))

    if decrypt_routines is not None:
        if isinstance(decrypt_routines, (DecryptRoutine, Mapping)):
            routines: Sequence[Any] = (decrypt_routines,)
        else:
            routines = tuple(decrypt_routines)
        for routine in routines:
            merge(
                features_from_decrypt_routine(routine, channel_weights=channel_weights)
            )

    if features is not None:
        if isinstance(features, FeatureVector):
            merge(features)
        else:
            merge(FeatureVector(features))

    return FeatureVector(merged)


def sample_from_mapping(
    data: Mapping[str, Any],
    *,
    index: int = 0,
    channel_weights: Optional[Mapping[str, float]] = None,
) -> SampleRecord:
    """Creates a :class:`SampleRecord` from a plain mapping.

    Accepted shapes::

        {"sample_id": "s1", "config": {...}, "decrypt_routines": [...],
         "features": ["cfg:..." ], "sha256": "...", "family": "foo"}

    Common aliases (``id``/``sample``, ``hash``/``sha``, ``decrypt``/
    ``decryptor``/``decryptors``) are accepted to ease integration with
    external pipelines.
    """
    sample_id = data.get("sample_id") or data.get("id") or data.get("sample")
    if sample_id is None:
        sample_id = f"sample-{index}"

    config = data.get("config", data.get("configuration"))
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"Sample {sample_id!r}: 'config' must be a mapping")

    routines = data.get(
        "decrypt_routines",
        data.get("decryptors", data.get("decrypt", data.get("decryption_routine"))),
    )

    raw_features = data.get("features", data.get("feature_vector", data.get("vector")))
    if isinstance(raw_features, FeatureVector):
        vector = raw_features
    else:
        vector = build_feature_vector(
            config=config,
            decrypt_routines=routines,
            features=raw_features,
            channel_weights=channel_weights,
        )

    sha256 = (
        data.get("sha256") or data.get("sha") or data.get("hash") or data.get("md5")
    )
    known_family = (
        data.get("known_family") or data.get("family") or data.get("declared_family")
    )
    if known_family is None and isinstance(config, Mapping):
        for label_key in DEFAULT_LABEL_KEYS:
            if config.get(label_key):
                known_family = str(config[label_key])
                break
    metadata = {
        key: value
        for key, value in data.items()
        if key
        not in {
            "sample_id",
            "id",
            "sample",
            "config",
            "configuration",
            "decrypt_routines",
            "decryptors",
            "decrypt",
            "decryption_routine",
            "features",
            "feature_vector",
            "vector",
            "sha256",
            "sha",
            "hash",
            "md5",
            "known_family",
            "family",
            "declared_family",
        }
    }
    return SampleRecord(
        sample_id=str(sample_id),
        features=vector,
        sha256=str(sha256) if sha256 is not None else None,
        known_family=str(known_family) if known_family is not None else None,
        metadata=metadata,
    )
