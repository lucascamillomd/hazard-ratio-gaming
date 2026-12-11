"""Runtime-checked helpers for exercising deliberately dynamic test boundaries."""

from __future__ import annotations

import operator
from typing import Protocol, runtime_checkable


@runtime_checkable
class ObjectCallable(Protocol):
    """Callable whose intentionally dynamic test arguments remain typed as objects."""

    def __call__(self, *args: object, **kwargs: object) -> object:
        """Invoke the runtime callable."""
        ...


def call_object(function: object, /, *args: object, **kwargs: object) -> object:
    """Call a dynamically discovered object after proving it is callable."""
    if not isinstance(function, ObjectCallable):
        raise AssertionError("test fixture expected a callable object")
    return function(*args, **kwargs)


def mutate_object(target: object, method_name: str, /, *args: object) -> object:
    """Invoke a mutation expected to fail at an immutable runtime boundary."""
    return call_object(getattr(target, method_name), *args)


def setitem_object(target: object, key: object, value: object) -> object:
    """Exercise runtime subscription assignment without weakening a static mapping type."""
    return call_object(operator.setitem, target, key, value)
