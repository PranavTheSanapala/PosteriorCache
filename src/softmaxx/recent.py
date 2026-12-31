"""A dict that forgets."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class RecentDict(OrderedDict, Generic[K, V]):
    """Holds what was used last, up to ``limit`` keys (None = all of them).

    For whatever is kept under a name that clients choose, such as a category or a
    tenant from a request header: without a limit, a client that never uses a name
    twice makes the gateway grow for as long as it runs. Only :meth:`use` counts as
    use; plain reads do not."""

    def __init__(self, limit: int | None = None) -> None:
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1")
        super().__init__()
        self.limit = limit

    def use(self, key: K, make: Callable[[], V]) -> V:
        """The value of ``key``, from ``make`` if it is new."""
        if key in self:
            self.move_to_end(key)
        else:
            self[key] = make()
            if self.limit is not None and len(self) > self.limit:
                self.popitem(last=False)
        return self[key]
