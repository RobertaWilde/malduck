"""Compatibility entry point for behavioral family clustering.

The implementation lives in :mod:`malduck.clustering`; this module re-exports
its public API so both ``from malduck.clustering import ...`` and
``from malduck.cluster import ...`` styles work.
"""

from . import clustering as _clustering
from .clustering import *  # noqa: F401,F403

__all__ = list(_clustering.__all__)
