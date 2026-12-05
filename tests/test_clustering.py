"""Tests for behavioral family clustering (malduck.clustering).

Covers the mandated edge cases one by one:

* single-sample family,
* similarity threshold boundary (inclusive ``>=``),
* missing features,
* same-family cross-byte variants (hash/value changes, structure stable),

plus the sample-feature-vector-family-similarity table, post-clustering
family stability validation, explanation rendering, ExtractManager
compatibility and the 10k-sample / 3 s performance gate.
"""

import json
import time
from collections import Counter
from pathlib import Path

import pytest

import malduck
from malduck import procmem
from malduck.clustering import (
    ClusterResult,
    DecryptRoutine,
    FamilyClusterer,
    FamilyTable,
    FeatureVector,
    cluster_configs,
    cluster_extract_manager,
    cluster_samples,
    explain_result,
    features_from_config,
    features_from_decrypt_routine,
    jaccard_similarity,
    similarity,
)
from malduck.extractor import ExtractManager, ExtractorModules

MODULES_PATH = Path(__file__).resolve().parent / "files" / "modules"


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def test_config_structure_features_ignore_values_and_label():
    config_a = {
        "family": "dukefam",
        "urls": ["http://a.example.invalid/path"],
        "c2": {"host": "10.0.0.1", "port": 8443},
        "flags": {"enabled": True},
    }
    config_b = {
        "family": "dukefam",
        "urls": ["http://b.example.invalid/other"],
        "c2": {"host": "10.0.0.2", "port": 8443},
        "flags": {"enabled": False},
    }
    vec_a = features_from_config(config_a)
    vec_b = features_from_config(config_b)

    # Same schema -> same vector even though all variable values differ.
    assert vec_a == vec_b
    feature_ids = set(vec_a.ids())
    assert "cfg:schema:c2:dict" in feature_ids
    assert "cfg:schema:c2.host:str" in feature_ids
    assert "cfg:schema:c2.port:int" in feature_ids
    assert "cfg:schema:urls:list" in feature_ids
    assert "cfg:elem:urls[]:str" in feature_ids
    assert "cfg:schema:flags.enabled:bool" in feature_ids
    # The extractor family label is metadata, not a structural feature.
    assert not any("family" in fid for fid in feature_ids)

    labelled = features_from_config(config_a, include_family_label=True)
    assert "cfg:schema:family:str" in labelled.ids()


def test_decrypt_routine_features_normalize_descriptor():
    routine = DecryptRoutine(
        algorithm="AES-CBC",
        key_length=16,
        constants=[0x67452301, b"\x00\x01\x02"],
        signature=b"\xaa\xbb\xcc",
        tags=["layered", "custom-schedule"],
    )
    vector = features_from_decrypt_routine(routine)
    ids = set(vector.ids())
    assert "dec:algo:aes" in ids
    assert "dec:mode:cbc" in ids
    assert "dec:keylen:16" in ids
    assert any(fid.startswith("dec:const:int:67452301") for fid in ids)
    assert any(fid.startswith("dec:const:bin:") for fid in ids)
    import hashlib

    assert "dec:sig:" + hashlib.sha256(b"\xaa\xbb\xcc").hexdigest() in ids
    assert "tag:layered" in ids
    assert "tag:custom_schedule" in ids

    # Mapping descriptors are accepted and empty routines yield empty vectors.
    mapped = features_from_decrypt_routine({"cipher": "rc4", "key_size": 16})
    assert {"dec:algo:rc4", "dec:keylen:16"} <= set(mapped.ids())
    assert len(features_from_decrypt_routine(None)) == 0


def test_build_vector_merges_channels_and_raw_features():
    vector = malduck.build_feature_vector(
        config={"family": "f", "port": 443},
        decrypt_routines=[{"algorithm": "xor", "key_length": 1}],
        features=["custom:token", {"weighted:feature": 2.0}],
    )
    assert "cfg:schema:port:int" in vector.ids()
    assert "dec:algo:xor" in vector.ids()
    assert "custom:token" in vector.ids()
    assert vector["weighted:feature"] == 2.0


# ---------------------------------------------------------------------------
# Similarity and threshold boundary
# ---------------------------------------------------------------------------


def test_jaccard_basic_properties():
    assert jaccard_similarity(["a", "b"], ["a", "b"]) == 1.0
    assert jaccard_similarity(["a"], ["b"]) == 0.0
    assert jaccard_similarity([], ["a"]) == 0.0
    assert jaccard_similarity([], []) == 0.0
    score = similarity(["a", "b"], ["a", "b", "c"])
    assert score == pytest.approx(2 / 3)
    # Symmetry.
    assert similarity(["a", "b", "c"], ["a", "b"]) == score


def test_threshold_boundary_is_inclusive():
    # |intersection|=1, |union|=2 -> exactly 0.5.
    boundary_samples = [
        {"sample_id": "anchor", "features": ["shared"]},
        {"sample_id": "at_threshold", "features": ["shared", "extra"]},
    ]
    assert similarity(["shared"], ["shared", "extra"]) == 0.5

    at = cluster_samples(boundary_samples, threshold=0.5, stability_check=False)
    assert len(at.families) == 1
    assert set(at.families[0].sample_ids) == {"anchor", "at_threshold"}

    above = cluster_samples(
        boundary_samples, threshold=0.5 + 1e-9, stability_check=False
    )
    assert len(above.families) == 2

    # Exact 1/3 boundary (1 shared, union of 3).
    third_samples = [
        {"sample_id": "x", "features": ["a", "b"]},
        {"sample_id": "y", "features": ["a", "c"]},
    ]
    assert similarity(["a", "b"], ["a", "c"]) == 1 / 3
    at_third = cluster_samples(third_samples, threshold=1 / 3, stability_check=False)
    assert len(at_third.families) == 1
    below_third = cluster_samples(third_samples, threshold=0.34, stability_check=False)
    assert len(below_third.families) == 2


def test_graph_engine_flags_boundary_chain_and_stability():
    # R has 5 features; A and B each keep exactly 3 of them -> sim(R, A/B)=0.6
    # (the chosen primary threshold, inclusive). A vs B is 0.5. At the tighter
    # stability perturbation (0.7) every edge disappears, so the family is
    # reported as threshold-fragile and unstable.
    samples = [
        {"sample_id": "R", "features": ["r1", "r2", "r3", "r4", "r5"]},
        {"sample_id": "A", "features": ["r1", "r2", "r3"]},
        {"sample_id": "B", "features": ["r1", "r2", "r4"]},
    ]
    result = cluster_samples(
        samples, threshold=0.6, algorithm="graph", stability_delta=0.1
    )
    assert result.algorithm == "graph"
    assert len(result.families) == 1
    assert set(result.families[0].sample_ids) == {"R", "A", "B"}

    report = result.stability
    assert report is not None
    assert not report.passed
    assert report.unstable_families == ["F0001"]
    verdict = report.families[0]
    assert verdict.stable is False
    assert verdict.tight_retention == pytest.approx(1 / 3)
    assert any("threshold_fragile" in reason for reason in verdict.reasons)


def test_zero_threshold_merges_all_featured_samples():
    result = cluster_samples(
        [
            {"sample_id": "a", "features": ["x"]},
            {"sample_id": "b", "features": ["totally", "different"]},
            {"sample_id": "c", "config": {}},
        ],
        threshold=0.0,
        stability_check=False,
    )
    assert len(result.families) == 1
    assert set(result.families[0].sample_ids) == {"a", "b"}
    assert result.unclassified == ["c"]

    from malduck.clustering import build_family_table

    table = build_family_table(
        [{"sample_id": "a", "features": ["x"]}, {"sample_id": "b", "features": ["x"]}],
        threshold=0.9,
        stability_check=False,
    )
    assert len(table) == 2
    assert table.family_ids() == ["F0001"]


# ---------------------------------------------------------------------------
# Mandated edge cases
# ---------------------------------------------------------------------------


def test_single_sample_family():
    result = cluster_samples(
        [{"sample_id": "only", "config": {"family": "solo", "c2": {"host": "x"}}}],
        threshold=0.8,
    )
    assert isinstance(result, ClusterResult)
    assert len(result.families) == 1
    family = result.families[0]
    assert family.size == 1
    assert family.sample_ids == ["only"]
    assert family.representative_id == "only"
    row = result.table.get("only")
    assert row.family == family.family_id
    assert row.similarity == 1.0
    assert row.status == "singleton"
    assert family.family_name == "solo"

    stability = result.stability.families[0]
    assert stability.singleton is True
    assert stability.stable is True
    assert any("single_sample_family" in reason for reason in stability.reasons)

    empty = cluster_samples([], stability_check=False)
    assert empty.families == []
    assert len(empty.table) == 0


def test_missing_features_are_isolated_not_crashed():
    good = {
        "sample_id": "good1",
        "config": {"family": "fam", "urls": ["http://x"], "port": 80},
        "decrypt_routines": {"algorithm": "xor", "key_length": 1},
    }
    good_variant = {
        "sample_id": "good2",
        "sha256": "deadbeef-" * 8,
        "config": {"family": "fam", "urls": ["http://y"], "port": 80},
        "decrypt_routines": {"algorithm": "xor", "key_length": 1},
    }
    missing = [
        {"sample_id": "empty_config", "config": {}},
        {"sample_id": "no_data"},
        {"sample_id": "empty_features", "features": []},
        {"sample_id": "label_only_config", "config": {"family": "ghost"}},
    ]
    result = cluster_samples([good, good_variant, *missing], threshold=0.8)

    assert result.unclassified == [
        "empty_config",
        "no_data",
        "empty_features",
        "label_only_config",
    ]
    for sample_id in result.unclassified:
        row = result.table.get(sample_id)
        assert row is not None
        assert row.family is None
        assert row.similarity == 0.0
        assert row.status == "missing_features"

    assert len(result.families) == 1
    assert set(result.families[0].sample_ids) == {"good1", "good2"}
    assert result.stability.unclassified == result.unclassified

    # Everything remains JSON/CSV serializable.
    payload = json.loads(result.to_json())
    assert len(payload["table"]) == 6
    assert "sample_id" in payload["table"][0]
    assert result.table.to_csv().splitlines()[0].startswith("sample_id,")


def test_same_family_cross_byte_variants_stay_together():
    base_config = {
        "family": "bytefam",
        "urls": ["http://c2.example/infected"],
        "c2": {"host": "c2.example", "port": 443},
        "config_version": 7,
    }
    variant_config = {
        "family": "bytefam",
        "urls": ["http://c2.example/infected?build=2"],
        "c2": {"host": "c2.example", "port": 443},
        "config_version": 8,
    }
    routine = DecryptRoutine(
        algorithm="chacha20", mode=None, key_length=32, signature="routine-fp-001"
    )
    samples = [
        {
            "sample_id": "orig",
            "sha256": "a" * 64,
            "config": base_config,
            "decrypt_routines": routine,
        },
        {
            "sample_id": "one_byte_mutated",
            "sha256": "b" * 64,  # completely different hash after a one-byte edit
            "config": variant_config,
            "decrypt_routines": DecryptRoutine(
                algorithm="chacha20", key_length=32, signature="routine-fp-001"
            ),
        },
    ]
    for algorithm in ("auto", "leader", "graph"):
        result = cluster_samples(samples, threshold=0.9, algorithm=algorithm)
        assert len(result.families) == 1, algorithm
        assert set(result.families[0].sample_ids) == {"orig", "one_byte_mutated"}
        family = result.families[0]
        assert family.family_name == "bytefam"
        assert family.similarity_min == 1.0
        # Hash material must not leak into feature ids.
        assert all(
            "a" * 64 not in fid and "b" * 64 not in fid for fid in family.core_features
        )

    # A slightly degraded variant (a couple of missing schema features) still
    # clusters with the family at a sensible threshold, under both engines.
    full = [f"cfg:schema:k{i}:str" for i in range(10)] + ["dec:sig:same"]
    degraded = full[:8] + ["dec:sig:same", "noise:x"]
    assert similarity(full, degraded) >= 0.7
    for algorithm in ("leader", "graph"):
        result = cluster_samples(
            [
                {"sample_id": "full", "features": full},
                {"sample_id": "degraded", "features": degraded},
            ],
            threshold=0.7,
            algorithm=algorithm,
            stability_check=False,
        )
        assert len(result.families) == 1, algorithm


# ---------------------------------------------------------------------------
# Table structure / serialization / explanation
# ---------------------------------------------------------------------------


def test_table_is_sample_vector_family_similarity():
    result = cluster_samples(
        [
            {"sample_id": "a", "features": ["x", "y"]},
            {"sample_id": "b", "features": ["x", "y"]},
            {"sample_id": "c", "features": ["z"]},
        ],
        threshold=0.8,
        stability_check=False,
    )
    table = result.table
    assert isinstance(table, FamilyTable)
    assert len(table) == 3
    assert table.columns == (
        "sample_id",
        "feature_vector",
        "family",
        "family_name",
        "similarity",
        "status",
    )

    row_a = table.get("a")
    assert isinstance(row_a.feature_vector, FeatureVector)
    assert row_a["sample_id"] == "a"
    assert row_a["sample"] == "a"
    assert row_a["family"] == row_a.family
    assert row_a["score"] == row_a.similarity
    assert set(row_a.to_dict()) >= {
        "sample_id",
        "feature_vector",
        "family",
        "family_name",
        "similarity",
        "status",
    }

    records = table.to_dicts()
    assert all(
        "feature_vector" in record and isinstance(record["feature_vector"], dict)
        for record in records
    )
    restored = FamilyTable.from_dicts(json.loads(table.to_json()))
    assert [row.sample_id for row in restored] == ["a", "b", "c"]
    assert {row.family for row in restored} == {row.family for row in table}

    grouped = table.by_family()
    assert all(len(rows) >= 1 for rows in grouped.values())


def test_explanation_contains_evidence_and_report():
    result = cluster_samples(
        [
            {
                "sample_id": "s1",
                "config": {"family": "explainfam", "host": "h", "port": 80},
                "decrypt_routines": {"algorithm": "rc4", "signature": "fp1"},
            },
            {
                "sample_id": "s2",
                "config": {"family": "explainfam", "host": "h2", "port": 80},
                "decrypt_routines": {"algorithm": "rc4", "signature": "fp1"},
            },
            {"sample_id": "solo", "features": ["cfg:schema:unique:str"]},
        ],
        threshold=0.8,
    )
    text = explain_result(result)
    assert "Behavioral family clustering" in text
    assert "explainfam" in text
    assert "decryption algorithm rc4" in text
    assert "config structure 'port' (int)" in text
    assert "Family stability check" in text

    family = result.families[0]
    explanation = family.explanation()
    payload = explanation.to_dict()
    assert payload["shared_decrypt_features"]
    assert explanation.render().startswith("Family F0001")
    assert result.explain() == text


# ---------------------------------------------------------------------------
# Planted multi-family recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("algorithm", ["leader", "graph", "auto"])
def test_planted_families_recovered(algorithm):
    rng = __import__("random").Random(20261205)
    samples = []
    planted = {}
    n_families = 6
    per_family = 40
    for family_index in range(n_families):
        label = f"planted-{family_index}"
        core = [
            f"cfg:schema:{label}.key{k}:{t}"
            for k, t in enumerate(["str", "int", "bool", "list"] * 3)
        ]
        core += [
            f"dec:algo:{['rc4', 'aes', 'xor', 'chacha20', 'blowfish', 'des3'][family_index]}"
        ]
        core += [
            f"dec:sig:routine-{family_index:02d}",
            f"dec:keylen:{[1, 16, 32, 16, 8, 24][family_index]}",
        ]
        planted[label] = set()
        for member in range(per_family):
            # Cross-byte variants preserve nearly the whole behavioral schema;
            # at most one core feature is lost and rare noise may appear.
            features = [fid for fid in core if rng.random() > 0.02]
            if rng.random() < 0.3:
                features.append(f"noise-{rng.randrange(100)}")
            sample_id = f"{label}-{member:03d}"
            planted[label].add(sample_id)
            samples.append({"sample_id": sample_id, "features": features})
    for unique in range(5):
        samples.append(
            {
                "sample_id": f"unique-{unique}",
                "features": [f"uniq-{unique}-{k}" for k in range(7)],
            }
        )

    result = cluster_samples(
        samples, threshold=0.75, algorithm=algorithm, stability_check=True
    )

    # Every planted family is recovered as a single coherent cluster.
    id_to_family = {}
    for family in result.families:
        for sample_id in family.sample_ids:
            id_to_family[sample_id] = family.family_id

    recovered_labels = Counter()
    for family in result.families:
        labels = Counter(
            (
                sample.split("-")[0] + "-" + sample.split("-")[1]
                if sample.startswith("planted-")
                else "unique"
            )
            for sample in family.sample_ids
        )
        top_label, count = labels.most_common(1)[0]
        recovered_labels[top_label] += count
        if family.size >= 10:
            # Purity: large clusters must be dominated by one planted family.
            assert count / family.size >= 0.9, (algorithm, family.family_id, labels)

    for label, members in planted.items():
        assigned = {id_to_family[sample_id] for sample_id in members}
        assert len(assigned) == 1, (algorithm, label, assigned)

    # The five unique profiles stay singleton families.
    singleton_ids = {
        family.sample_ids[0]
        for family in result.families
        if family.size == 1 and family.sample_ids[0].startswith("unique-")
    }
    assert singleton_ids == {f"unique-{i}" for i in range(5)}
    assert result.stability.passed


# ---------------------------------------------------------------------------
# Performance gate: 10k samples within 3 seconds
# ---------------------------------------------------------------------------


def test_performance_10k_samples_under_3_seconds():
    rng = __import__("random").Random(68147)
    samples = []
    n_families = 10
    per_family = 1000
    for family_index in range(n_families):
        core = [
            f"cfg:schema:family{family_index}.key{k}:{['str', 'int', 'bool'][k % 3]}"
            for k in range(10)
        ]
        core += [
            f"dec:algo:{['rc4', 'aes', 'xor'][family_index % 3]}",
            f"dec:sig:routine-{family_index:03d}",
            f"dec:keylen:{16 if family_index % 2 else 32}",
        ]
        for member in range(per_family):
            # Cross-byte variants: the mutated byte changes the hash and raw
            # values, but the behavioral feature vector is unchanged.
            samples.append(
                {
                    "sample_id": f"fam{family_index}-{member:04d}",
                    "sha256": f"{rng.getrandbits(256):064x}",
                    "features": list(core),
                }
            )
    rng.shuffle(samples)
    assert len(samples) == 10_000

    started = time.perf_counter()
    result = cluster_samples(samples, threshold=0.8, stability_check=True)
    elapsed = time.perf_counter() - started

    assert len(result.table) == 10_000
    assert len(result.families) == n_families
    assert all(family.size == per_family for family in result.families)
    assert elapsed < 3.0, f"10k clustering took {elapsed:.3f}s (gate: 3.0s)"


# ---------------------------------------------------------------------------
# Compatibility with the existing extractor engine / top-level package
# ---------------------------------------------------------------------------


def test_top_level_and_alias_exports():
    assert callable(malduck.cluster_samples)
    assert malduck.FamilyClusterer is FamilyClusterer
    assert malduck.FamilyTable is FamilyTable
    assert malduck.FeatureVector is FeatureVector

    from malduck.cluster import cluster_samples as cluster_shim
    from malduck.family import FamilyClusterer as FamilyShim

    assert cluster_shim is cluster_samples
    assert FamilyShim is FamilyClusterer


def test_extract_manager_compatibility_with_real_modules():
    modules = ExtractorModules(str(MODULES_PATH))
    manager = ExtractManager(modules)

    # Same in-memory buffers used by tests/test_extractor.py. A weak-only
    # match does not produce a config (existing extractor semantics); the
    # strong "strongy" hit establishes the weaky family and flushes the
    # weak config parts.
    assert procmem(b"weakyx").extract(modules) == []
    strong_config = procmem(b"strongy").extract(modules)
    assert strong_config == [{"family": "weaky"}]
    strong_weaky_configs = procmem(b"strongyweakyx").extract(modules)
    assert strong_weaky_configs == [{"family": "weaky", "weak": True, "weaky": True}]

    # Label-only config: the family label is metadata, so the vector has no
    # structural features and the row is reported unclassified gracefully.
    label_only_result = cluster_configs(strong_config, threshold=0.7)
    assert label_only_result.unclassified == ["weaky"]

    # The rich config carries boolean structure features and clusters as a
    # single-sample family.
    result = cluster_configs(strong_weaky_configs, threshold=0.7)
    assert len(result.table) == 1
    row = result.table.get("weaky")
    assert row.family is not None
    assert row.status == "singleton"
    assert {"cfg:schema:weak:bool", "cfg:schema:weaky:bool"} <= set(
        row.feature_vector.ids()
    )

    # End-to-end through ExtractManager.push_procmem + the new bridge method.
    manager.push_procmem(procmem(b"strongyweakyx"))
    assert manager.config
    bridged = manager.cluster_families(threshold=0.7)
    assert isinstance(bridged, ClusterResult)
    assert len(bridged.table) == len(manager.config)
    assert "Behavioral family clustering" in cluster_extract_manager(manager).explain()


def test_stateful_clusterer_api_and_cosine_metric():
    clusterer = FamilyClusterer(threshold=0.7, metric="cosine", stability_check=False)
    clusterer.add_sample({"sample_id": "a", "features": ["x", "y", "z"]})
    clusterer.add_config("b", {"family": "f", "k": 1}, features=["x", "y", "z"])
    result = clusterer.fit()
    assert len(result.table) == 2
    assert len(result.families) == 1
    assert result.metric == "cosine"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
