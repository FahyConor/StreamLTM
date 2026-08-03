"""BCM context management — STUB, not yet implemented.

Placeholder plug-in point for a future "BCM" context-selection strategy.
Every method raises NotImplementedError so an experiment can never silently
run against unfinished logic. Fill these in (following the ContextManager
contract in context_manager.py) when the real algorithm is designed;
FIFO.py / RandomBaseline.py / ACSC.py are worked examples of the same
interface.
"""

from __future__ import annotations

import numpy as np

from context_manager import ContextManager

_NOT_IMPLEMENTED = "BCM context selection is not yet implemented."


class BCM(ContextManager):
    """Stub — BCM context selection (not yet implemented)."""

    def __init__(self, random_state: int | None = None):
        self._rng = np.random.default_rng(random_state)

    def init(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def update(self, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def select_context(self, X_batch, n_context, X_all, y_all):
        raise NotImplementedError(_NOT_IMPLEMENTED)
