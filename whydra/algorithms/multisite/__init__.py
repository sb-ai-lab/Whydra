"""Algorithms for datasets with different observed variable sets."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .h2 import H2Search, h2_search

__all__ = ["H2Search", "h2_search"]


def __getattr__(name):
    if name not in __all__:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(import_module(".h2", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
