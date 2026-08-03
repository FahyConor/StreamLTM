# -*- coding: utf-8 -*-
"""
LTM — dual-memory FIFO context selection
=========================================

Implements the dual-memory strategy from Lourenço et al., "In-context
Learning of Evolving Data Streams with Tabular Foundational Models"
(KDD '26), §4 "Dual-memory" and Algorithm 1.

Relationship to plain FIFO (see ``FIFO.py``): plain FIFO is a single recency
buffer of size N_CONTEXT — old points simply fall off the end and are gone.
LTM splits that same total budget into two buffers: a short-term recency
buffer S (identical in spirit to plain FIFO, just smaller) whose OVERFLOW
feeds a second, class-balanced long-term buffer L instead of being discarded.
The context handed to TabPFN is always the union S ∪ L (Algorithm 1, line 7):
S keeps the model current with the latest concept, L keeps a class-balanced
memory of the past so that rare/older classes are not simply forgotten the
moment they scroll out of S.

Algorithm (per sample (x, y), processed in strict arrival order)
------------------------------------------------------------------
1. append (x, y) to short-term S (plain recency FIFO).
2. if |S| > M_short: pop the OLDEST from S, push it into long-term L, and
   C[label] += 1.
3. if |L| > M_long: y_max = argmax over C (the currently most-overrepresented
   class in L); remove the OLDEST sample in L whose label == y_max;
   C[y_max] -= 1.

Short-term stays purely recent; long-term stays class-balanced because
eviction always targets whichever class currently dominates L. Steps 2/3 are
only entered when the preceding buffer actually grew, so nesting step 3
inside step 2 below is behaviourally identical to running it unconditionally
every sample — L's size can only change inside step 2.

Design decisions
----------------
* **The context IS the memory budget (the "n == M" contract).** In the paper
  the context is always the full union S ∪ L, and at steady state
  |S ∪ L| = M, the total memory budget — there is no separate "sample X% from
  S, Y% from L at request time" step. The split below is a CAPACITY split
  between the two buffers, decided once at construction, not a per-request
  sampling split. Concretely: ``total_size`` (constructor) IS the context
  size, and callers are expected to construct this with
  ``total_size == N_CONTEXT``. ``select_context``'s ``n_context`` argument is
  then only an upper-bound safety cap (``return min(n_context, |S ∪ L|)``);
  in normal operation the union already equals M once the buffers have
  filled, so the cap never actually trims anything — it only bites during
  early warm-up, before M points exist yet. If a future caller does not
  arrange for ``n_context == total_size``, trimming keeps short-term (recent)
  points preferentially and fills any remainder from long-term (see
  ``select_context``); that branch is not exercised in normal use.

* **Fixed 0.75 short/long split.** ``short_ratio`` (constructor, default
  0.75) is the fraction of ``total_size`` given to S; the rest goes to L. The
  paper sweeps {0.65, 0.75, 0.85} — 0.75 (the middle of that grid) is the
  value used here, kept as a named, traceable parameter rather than a bare
  constant. r=1.0 and r=0.0 are degenerate but handled without special-casing
  (see ``__init__``): the algorithm above collapses gracefully to a pure
  recency FIFO or a pure class-balanced buffer at those extremes.

* **Global indices, not copies.** Exactly like ACSC (see ``ACSC.py``), S and
  L never store feature vectors — only ``(index, label)`` pairs, where
  ``index`` is the point's GLOBAL index into the caller's shared buffer
  (``X_all``/``y_all``, i.e. the classifier's ``_X_seen``/``_y_seen``).
  ``self._next_index`` stays in lock-step with that buffer: training points
  occupy ``0..N_train-1`` (assigned in ``init``), then each stream batch
  continues the numbering in arrival order (assigned in ``update``).
  ``select_context`` materialises points only at the very end, as
  ``X_all[idx]``/``y_all[idx]``.

* **Unlike ACSC, LTM DOES use labels.** ACSC's clustering is unsupervised —
  labels only enter at evaluation/selection time. LTM's class-balance counter
  C is intrinsic to memory *formation* itself (which sample gets evicted from
  L depends on its label), so ``init``/``update`` require ``y`` and must not
  ignore it.

* **No feature scaling, no leakage concern.** LTM neither clusters nor
  computes cross-time feature-space distances (unlike ACSC's frozen
  ``FeatureScaler``, needed there so micro-cluster centres from different
  times stay comparable). LTM's admission/eviction decisions depend only on
  arrival order and label identity, never on feature values, so there is
  nothing to fit, freeze, or leak. This is a deliberate omission, not an
  oversight.

* **Warm-up is the classifier's responsibility, not this strategy's.** The
  paper's T_warm (withhold predictions until memory fills) belongs to the
  evaluation harness / classifier, not to LTM. ``init`` already seeds S/L
  from the offline training set and ``select_context`` always returns
  something usable (falling back to a recency slice on a genuine cold start —
  see below), so LTM needs no T_warm logic of its own. Correspondingly, LTM
  bakes in no budget-equalisation or warm-up behaviour: keeping the strategy
  free of that ensures it cannot silently introduce an unequal-context-budget
  confound when benchmarked against ACSC/FIFO/RANDOM — budget matching across
  strategies stays a property of the evaluation harness, not any one
  strategy.

* **Cold-start fallback.** If both S and L are empty but ``y_all`` already
  has data (i.e. ``select_context`` is called before ``init``/``update`` have
  ever run — as ACSC's own unit tests do), this falls back to the most
  recent points from ``X_all``/``y_all``, copying ACSC's recency-fallback
  exactly. Every strategy must always return a usable context when data
  exists, never empty arrays, never delegate to another strategy.
"""

from collections import deque

import numpy as np

from context_manager import ContextManager


class LTM(ContextManager):
    """Dual-memory FIFO: a short-term recency buffer whose overflow feeds a
    class-balanced long-term buffer. Context = the union of both."""

    def __init__(self, total_size: int, short_ratio: float = 0.75,
                 random_state: int | None = None):
        """
        Parameters
        ----------
        total_size : int
            The total memory budget M = |S| + |L| at steady state. This IS
            the context size handed to TabPFN once the buffers have filled
            (see the module docstring's "n == M" note) — construct this with
            ``total_size == N_CONTEXT``.
        short_ratio : float, default 0.75
            Fraction of ``total_size`` allocated to short-term memory S; the
            remainder goes to class-balanced long-term memory L. The paper
            sweeps {0.65, 0.75, 0.85}; 0.75 (the middle) is what we use.
            r=1.0 collapses to a pure recency FIFO (M_long=0, L stays empty,
            no class-balancing eviction ever fires); r=0.0 puts the whole
            budget in class-balanced long-term memory (S never retains
            anything — every point is pushed straight through to L). Both
            edges fall out of the algorithm naturally; no special-casing is
            needed for them.
        random_state : int | None
            Accepted for interface symmetry with the other strategies (ACSC,
            FIFO, RandomBaseline). LTM's admission/eviction is fully
            deterministic given arrival order and labels, so this is
            currently unused.
        """
        m_short = round(short_ratio * total_size)
        # Clamp defensively (e.g. against a short_ratio outside [0, 1], or a
        # round() artifact landing just outside the valid range).
        self._m_short = max(0, min(total_size, m_short))
        self._m_long = total_size - self._m_short

        self._short: deque = deque()     # (index, label), oldest-first
        self._long: deque = deque()      # (index, label), oldest-first
        self._class_counts: dict = {}    # label -> count of that label CURRENTLY in L
        self._next_index = 0             # global index of the next point to be seen

        self._rng = np.random.default_rng(random_state)  # unused; kept for symmetry

    # -- helpers -------------------------------------------------------------
    def _process_sample(self, index: int, label) -> None:
        """Apply Algorithm 1, steps 1-3, to a single freshly-arrived sample."""
        # 1. append to short-term S.
        self._short.append((index, label))

        # 2. short-term overflow -> feed long-term.
        if len(self._short) > self._m_short:
            old_index, old_label = self._short.popleft()
            self._long.append((old_index, old_label))
            self._class_counts[old_label] = self._class_counts.get(old_label, 0) + 1

            # 3. long-term overflow -> evict the OLDEST sample of the
            # currently most-overrepresented class (argmax over C).
            if len(self._long) > self._m_long:
                y_max = max(self._class_counts, key=self._class_counts.get)
                for entry in self._long:          # oldest-first iteration
                    if entry[1] == y_max:
                        self._long.remove(entry)
                        break
                self._class_counts[y_max] -= 1
                if self._class_counts[y_max] == 0:
                    del self._class_counts[y_max]

    def _ingest(self, y) -> None:
        """Feed every label in ``y`` through ``_process_sample``, in order.

        Only labels are needed — S/L store ``(index, label)`` pairs, never
        feature vectors, so the corresponding X is never touched here.
        """
        for label in y:
            index = self._next_index
            self._next_index += 1
            self._process_sample(index, label)

    # -- public interface ------------------------------------------------
    def init(self, X: np.ndarray, y: np.ndarray) -> None:
        """Bootstrap S and L from the offline training set.

        Unlike ACSC, LTM DOES use ``y`` — the class-balance counter needs
        labels (see the module docstring). ``X`` is accepted for interface
        symmetry but unused: its length is implied by ``y``, and no feature
        data is ever stored in the buffers. Processes every training row
        through the same per-sample logic as ``update``, so the training set
        seeds S/L exactly as if it had streamed in one batch.
        """
        y = np.atleast_1d(np.asarray(y))
        self._short.clear()
        self._long.clear()
        self._class_counts.clear()
        self._next_index = 0
        self._ingest(y)

    def update(self, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
        """Incorporate a freshly-revealed batch, one sample at a time.

        ``y_batch`` is required (again unlike ACSC — see the module
        docstring); ``X_batch`` is accepted for interface symmetry but
        unused, for the same reason as in ``init``. Continues the index
        numbering from wherever ``init``/the previous ``update`` left off.
        """
        y_batch = np.atleast_1d(np.asarray(y_batch))
        self._ingest(y_batch)

    def select_context(self, X_batch, n_context, X_all, y_all):
        """Return ``(X_context, y_context)`` = the union S ∪ L, materialised.

        Parameters
        ----------
        X_batch : array-like | None
            The incoming batch. UNUSED — LTM selects purely by recency and
            class balance, never by nearness to the query batch. Accepted
            for interface symmetry (ACSC does the same with its own
            currently-unused ``X_batch``).
        n_context : int
            Upper-bound safety cap, not a request for a specific size: the
            return is ``min(n_context, |S ∪ L|)`` (see the module docstring's
            "n == M" note). Callers are expected to pass
            ``n_context == total_size``, in which case this only bites during
            early warm-up before the buffers have filled.
        X_all, y_all : array-like
            The full point / label buffers, addressable by GLOBAL index (the
            classifier's ``_X_seen``/``_y_seen``). S/L store indices into
            these, so points are read from here — no data is duplicated
            inside this strategy.

        Returns
        -------
        (X_context, y_context) : (np.ndarray, np.ndarray)
            Ready for ``tabpfn.fit``. On a genuine cold start (S and L both
            empty, e.g. ``select_context`` called before ``init``/``update``
            have ever run) this falls back to the most recent points from
            ``X_all``/``y_all``, exactly like ACSC's own cold-start fallback.
        """
        X_all = np.asarray(X_all, dtype=float)
        y_all = np.asarray(y_all)

        short_idx = [i for i, _ in self._short]
        long_idx = [i for i, _ in self._long]
        idx = short_idx + long_idx

        if not idx:
            if len(y_all) == 0:
                return np.empty((0, 0)), np.empty((0,))
            size = min(n_context, len(y_all))
            fb_idx = np.arange(len(y_all) - size, len(y_all))
            return X_all[fb_idx], y_all[fb_idx]

        if len(idx) > n_context:
            # Not exercised in normal use (callers pass n_context ==
            # total_size, matching |S ∪ L| at steady state) -- keep the most
            # recent short-term points preferentially, then fill any
            # remainder from long-term.
            if len(short_idx) >= n_context:
                idx = short_idx[-n_context:]
            else:
                remaining = n_context - len(short_idx)
                idx = short_idx + long_idx[:remaining]

        idx = np.asarray(idx, dtype=int)
        return X_all[idx], y_all[idx]

    # -- introspection (handy for tests / debugging) -----------------------
    def n_short(self) -> int:
        """Number of points currently held in short-term memory S."""
        return len(self._short)

    def n_long(self) -> int:
        """Number of points currently held in long-term memory L."""
        return len(self._long)

    def n_context(self) -> int:
        """Total buffered points, |S| + |L| (== total_size at steady state)."""
        return len(self._short) + len(self._long)

    def class_balance(self) -> dict:
        """Snapshot of C: per-class point counts CURRENTLY held in L.

        A defensive copy, so callers can inspect it without risk of mutating
        internal state.
        """
        return dict(self._class_counts)
