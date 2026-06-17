# -*- coding: utf-8 -*-
"""
Cluster
=======

A *cluster* is a bag of :class:`MicroCluster` summaries that ACSC has decided
belong to the same dense region. In the streaming context-selection setting
(see ``ClusterStructure`` in ``ACSC.py``) each point that arrives becomes its
own singleton micro-cluster and is then *assigned* to the most similar cluster
(or seeds a brand-new one). A cluster therefore grows by accumulating
singleton micro-clusters over time.

What changed from the original 2021 research code
--------------------------------------------------
* **Phase-2 (ant-colony pick-and-drop) removed.** ``pickInCluster``,
  ``dropInCluster``, ``findNeighbourNest`` and the pheromone ``paths`` vector
  are gone — we only keep phase-1 density clustering for now.
* **Distances are now scale-aware.** All geometry runs on *standardised*
  feature vectors. Every method that measures distance takes a ``scaler``
  (see ``FeatureScaler`` in ``ACSC.py``) and transforms raw micro-cluster
  centres through it before computing similarity. Micro-clusters still store
  their CF sums in *raw* units so the summaries stay stable even though the
  scaler is frozen on the training set.
* **Streaming age-out added** (``remove_old``): micro-clusters whose last edit
  time is older than ``max_age`` are dropped, so the structure tracks the
  recent stream and does not grow without bound.
"""

import random
import numpy as np


class Cluster:

    def __init__(self, mc, epsilon):
        # The micro-clusters that make up this cluster. Seeded with the
        # micro-cluster that caused the cluster to be created.
        self.microclusters = [mc]
        # Batch index at which a point was most recently absorbed into this
        # cluster (the seed micro-cluster's edit time). Used by context
        # selection for recency weighting.
        self.last_updated_batch = mc.lastEdit
        # Similarity threshold this cluster was created under (kept for
        # reference / possible per-cluster tuning; ACSC owns the global eps).
        self.eps = epsilon

    # -- membership --------------------------------------------------------
    def addMC(self, mc):
        """Attach a micro-cluster to this cluster."""
        self.microclusters.append(mc)
        # Record the batch at which this point was absorbed (micro-clusters are
        # added in non-decreasing time order, so this is the most recent touch).
        self.last_updated_batch = mc.lastEdit

    def removeMC(self, mc):
        """Detach a micro-cluster from this cluster."""
        self.microclusters.remove(mc)

    def getMembers(self):
        """Return the flat list of *global point indices* held by this cluster.

        Each micro-cluster stores the indices of the points it summarises
        (indices into the shared point buffer owned by ``ClusterStructure``).
        Flattening them gives every point currently assigned to this cluster —
        exactly the candidate pool for context selection.
        """
        members = []
        for mc in self.microclusters:
            members.extend(mc.members)
        return members

    def is_empty(self):
        """True if age-out has removed every micro-cluster from this cluster."""
        return len(self.microclusters) == 0

    # -- geometry (all on STANDARDISED vectors) ----------------------------
    @staticmethod
    def similarity(a_std, b_std):
        """Similarity between two *already-standardised* vectors.

        Defined as ``1 - normalised_distance`` where the euclidean distance is
        divided by ``sqrt(d)`` (d = number of features). For inputs in the unit
        cube ``[0, 1]^d`` that division is exactly the maximum possible distance
        (the corner-to-corner diagonal), so:

            normalised_distance = euclidean(a, b) / sqrt(d)   -> in [0, 1]
            similarity          = 1 - normalised_distance     -> in [0, 1]

        This is the **root-mean-square per-feature difference** rather than the
        root-sum, which makes the metric (and the ``eps`` threshold built on it)
        comparable across datasets of very different dimensionality: without it,
        distances grow like sqrt(d), so a fixed ``eps`` would mean a different
        neighbourhood size for NOAA (d=8) vs Meter (d~96). Higher = more
        similar.
        """
        a_std = np.asarray(a_std, dtype=float)
        b_std = np.asarray(b_std, dtype=float)
        d = a_std.shape[0]
        scale = np.sqrt(d) if d > 0 else 1.0
        return 1.0 - float(np.linalg.norm(a_std - b_std) / scale)

    def getSimilarity(self, mc, n_meetings, scaler):
        """Average similarity of ``mc`` to a random sample of this cluster's MCs.

        Mirrors the original "meetings" idea: instead of comparing against
        *every* member (O(N) per assignment, O(N^2) overall over a stream), we
        sample up to ``n_meetings`` micro-clusters and average. ``scaler``
        standardises every raw centre before the comparison so features on
        large scales (e.g. NOAA pressure ~1000) do not dominate the distance.
        """
        n = min(n_meetings, len(self.microclusters))
        if n == 0:
            return float("-inf")
        # random.sample draws WITHOUT replacement and does not mutate the list
        # (the original used random.shuffle, an in-place side effect).
        sample = random.sample(self.microclusters, n)
        a = scaler.transform(mc.getCentre())
        total = 0.0
        for other in sample:
            total += Cluster.similarity(a, scaler.transform(other.getCentre()))
        return total / n

    def getCentroid(self, scaler):
        """Return this cluster's standardised centroid (weighted by MC size).

        Used by context selection to score a whole cluster against an incoming
        batch in one shot. Each micro-cluster centre is standardised, then a
        size-weighted mean is taken so larger micro-clusters pull the centroid
        proportionally.
        """
        total_n = 0
        acc = None
        for mc in self.microclusters:
            c = scaler.transform(mc.getCentre()) * mc.N
            acc = c if acc is None else acc + c
            total_n += mc.N
        if acc is None:                      # empty cluster — should not happen
            return None
        return acc / max(total_n, 1)

    # -- streaming age-out -------------------------------------------------
    def remove_old(self, T, max_age):
        """Drop micro-clusters not touched within ``max_age`` time units.

        ``T`` is the current logical time (ACSC increments it once per batch);
        each micro-cluster records the time it was created/last edited in
        ``lastEdit``. Returns the number of micro-clusters removed so the caller
        can report how much was aged out. A cluster stays alive as long as it
        keeps receiving fresh points; once all its micro-clusters expire it
        becomes empty (see ``is_empty``) and ACSC discards it.
        """
        before = len(self.microclusters)
        self.microclusters = [mc for mc in self.microclusters
                              if (T - mc.lastEdit) <= max_age]
        return before - len(self.microclusters)
