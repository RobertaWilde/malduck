"""Alternative import path for behavioral family clustering.

Re-exports the public API of :mod:`malduck.clustering`.
"""

from . import clustering as _clustering
from .clustering import *  # noqa: F401,F403

__all__ = list(_clustering.__all__)
