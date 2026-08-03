"""FIFO context management — the most recent N points seen (sliding window).

Fully implemented. Stateless beyond StreamClassifier's own buffer: init() and
update() are no-ops, and select_context() just slices the tail of X_all/y_all.
"""

from __future__ import annotations

import numpy as np

from context_manager import ContextManager


class FIFO(ContextManager):
    """Context = the most recent ``n_context`` points seen (drift-aware)."""

    def __init__(self, random_state: int | None = None):
        # No randomness needed for pure recency; kept for interface symmetry
        # with the other strategies.
        self._rng = np.random.default_rng(random_state)

    def init(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    def update(self, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
        pass

    def select_context(self, X_batch, n_context, X_all, y_all):
        n_seen = len(y_all)
        size = min(n_context, n_seen)
        idx = np.arange(n_seen - size, n_seen)
        return X_all[idx], y_all[idx]
