"""Score-based exports without loading GES for a local-score calculation."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ges import ges_search
    from .grasp import grasp_from_covariance
    from .scores import LocalScoreCache, local_parent_score

__all__ = [
    "LocalScoreCache",
    "ges_search",
    "grasp_from_covariance",
    "local_parent_score",
]

_MODULES = {
    "ges_search": ".ges",
    "grasp_from_covariance": ".grasp",
    "LocalScoreCache": ".scores",
    "local_parent_score": ".scores",
}


def __getattr__(name):
    if name not in __all__:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
