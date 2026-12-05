Behavioral family clustering
===========================

.. automodule:: malduck.clustering

The clustering engine groups samples by *behavioral* features -- the shape of
extracted configuration structures and decryption routine descriptors --
instead of file hashes. A one-byte mutation that changes the hash but preserves
the configuration schema and the decryption routine therefore stays in the
same family.

The result always contains the
``sample - feature vector - family - similarity`` table
(:class:`~malduck.clustering.FamilyTable` /
:class:`~malduck.clustering.FamilyRow`) and a post-clustering
:class:`~malduck.clustering.StabilityReport` that perturbs the similarity
threshold and checks family coherence.

Quick start
-----------

.. code-block:: python

    from malduck.clustering import cluster_samples

    result = cluster_samples(
        [
            {
                "sample_id": "sample-1",
                "sha256": "<hash is metadata only, never a feature>",
                "config": extracted_config,          # from ExtractManager
                "decrypt_routines": [
                    {"algorithm": "rc4", "key_length": 16, "signature": "<normalized routine hash>"}
                ],
            },
            {"sample_id": "sample-2", "config": extracted_config_variant, ...},
        ],
        threshold=0.75,
    )

    for row in result.table:
        print(row.sample_id, row.family, row.family_name, row.similarity)

    print(result.explain())
    print(result.stability.summary())

.. code-block:: python

    # Compatibility with the extractor engine
    from malduck.extractor import ExtractorModules, ExtractManager

    modules = ExtractorModules("~/.malduck")
    manager = ExtractManager(modules)
    manager.push_file("sample.exe")
    result = manager.cluster_families(threshold=0.75)

Threshold semantics
-------------------

Similarity is the weighted Jaccard coefficient over sparse feature vectors
(plain Jaccard for unit weights). A sample is linked to a family when
``similarity >= threshold`` (inclusive). Samples without any behavioral
features are reported as unclassified rows (``family=None``,
``status="missing_features"``) instead of being forced into a family.

Performance
-----------

The default ``algorithm="auto"`` uses an exact threshold graph (union-find
over inverted-index candidates) for inputs up to 1000 feature-bearing samples
and a linear-time leader engine with overlap-bound pruning for larger inputs.
Clustering 10 000 samples together with the stability checks takes well under
3 seconds on commodity hardware.

Module interface
----------------

.. autoclass:: malduck.clustering.FamilyClusterer
    :members:

.. autoclass:: malduck.clustering.ClusterResult
    :members:

.. autoclass:: malduck.clustering.FamilyCluster
    :members:

.. autoclass:: malduck.clustering.FamilyTable
    :members:

.. autoclass:: malduck.clustering.FamilyRow
    :members:

.. autoclass:: malduck.clustering.FeatureVector
    :members:

.. autoclass:: malduck.clustering.DecryptRoutine
    :members:

.. autoclass:: malduck.clustering.SampleRecord
    :members:

.. autoclass:: malduck.clustering.StabilityReport
    :members:

.. autoclass:: malduck.clustering.FamilyStability
    :members:

Functions
---------

.. autofunction:: malduck.clustering.cluster_samples
.. autofunction:: malduck.clustering.cluster_configs
.. autofunction:: malduck.clustering.cluster_extract_manager
.. autofunction:: malduck.clustering.features_from_config
.. autofunction:: malduck.clustering.features_from_decrypt_routine
.. autofunction:: malduck.clustering.build_feature_vector
.. autofunction:: malduck.clustering.similarity
.. autofunction:: malduck.clustering.validate_family_stability
.. autofunction:: malduck.clustering.explain_result
.. autofunction:: malduck.clustering.explain_family
