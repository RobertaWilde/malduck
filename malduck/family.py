"""Family clustering alias module.

Thin re-export of :mod:`malduck.clustering` for callers that prefer the
``malduck.family`` import path.
"""

from .cluster import *  # noqa: F401,F403
from .cluster import __all__ as _cluster_all

__all__ = list(_cluster_all)
