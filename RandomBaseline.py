"""RANDOM context management — a uniform sample over the WHOLE history seen
so far (no recency bias, no forgetting). This was the original pre-ACSC
baseline; kept as its own standalone strategy for comparison.

File is named RandomBaseline.py (not Random.py) to avoid shadowing the
stdlib ``random`` module on case-insensitive filesystems (Windows).
"""

from __future__ import annotations

import numpy as np

from context_manager import ContextManager


class RandomBaseline(ContextManager):
    """Context = a uniform random sample of ``n_context`` points from all
    history seen so far, without replacement."""

    def __init__(self, random_state: int | None = None):
        self._rng = np.random.default_rng(random_state)

    def init(self, X: np.ndarray, y: np.ndarray) -> None:
        pass

    def update(self, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
        pass

    def select_context(self, X_batch, n_context, X_all, y_all):
        n_seen = len(y_all)
        size = min(n_context, n_seen)
        idx = self._rng.choice(n_seen, size=size, replace=False)
        return X_all[idx], y_all[idx]
