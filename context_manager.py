"""Shared interface for pluggable context-selection strategies.

Every strategy StreamClassifier can use (ACSC, FIFO, RandomBaseline, LTM,
BCM, ...) implements this contract, so stream_classifier.py can swap one for
another (via CONTEXT_STRATEGY) without touching anything else in the
pipeline. Each strategy's job is the same: decide which previously-seen
points to hand TabPFN as in-context examples for the next batch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ContextManager(ABC):
    """Base class for a pluggable context-selection strategy.

    StreamClassifier owns the actual (X, y) buffer of everything seen so far
    and passes it in on every call (``X_all``/``y_all``) — implementations
    should not keep their own copy of it, only whatever auxiliary state their
    algorithm needs (e.g. ACSC's cluster structure).
    """

    @abstractmethod
    def init(self, X: np.ndarray, y: np.ndarray) -> None:
        """Bootstrap from the initial offline training set."""

    @abstractmethod
    def update(self, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
        """Incorporate a newly revealed (points, true-labels) batch."""

    @abstractmethod
    def select_context(self, X_batch: np.ndarray, n_context: int,
                        X_all: np.ndarray, y_all: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray]:
        """Return (X_context, y_context) to hand TabPFN for this batch.

        ``X_batch`` is the incoming batch's features (location-aware
        strategies may use it; label-agnostic ones can ignore it).
        ``X_all``/``y_all`` are the full buffer of everything seen so far —
        the state from BEFORE this batch is revealed.
        """
