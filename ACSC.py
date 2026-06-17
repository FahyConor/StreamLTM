# -*- coding: utf-8 -*-
"""
ACSC — adaptive cluster-based context selection
===============================================

This is the streaming, stateful rewrite of the original 2021 ACSC research
script. The old file was a run-at-import program (hard-coded CSV paths, a
``from ReadWrite import *`` that no longer exists, module-level globals, and a
commented-out phase-2). It clustered a single fixed window once and printed
purity / ARI / NMI.

Here ACSC becomes a reusable component that plugs into ``stream_classifier.py``.
Its one job is **context selection**: given the batch of points about to be
classified, return the *indices* of the most relevant labelled points seen so
far, to hand to TabPFN as in-context examples.

The public surface is three methods (the ``ClusterStructure`` interface the
project status doc asked for):

    init(X, y)                 -- bootstrap clusters from the offline train set
    update(X_batch, y_batch)   -- fold a freshly-revealed batch into the clusters
    select_context(X_batch, n) -- return up to n global point indices near X_batch

Design decisions
----------------
* **Phase-1 only.** Greedy density clustering (``_find_dense_areas``). The
  ant-colony pick-and-drop refinement (phase-2) is intentionally left out — it
  was commented out in the original and we want a working baseline first.

* **Normalisation = frozen min-max, fit on the training set only.**
  See ``FeatureScaler``. We deliberately do *not* min-max over the whole
  dataset (that would leak future information into a prequential evaluation)
  and we do *not* re-fit per batch (that would make micro-clusters built at
  different times live in different coordinate systems, so their centroids
  could not be compared). Min-max (rather than z-score) because the ACSC
  similarity ``1 - euclidean`` and the ``eps`` threshold are calibrated for
  data in the unit cube; z-score would push distances well above 1 and break
  that calibration without a bounded kernel and re-tuning. Stream points are
  clipped into ``[0, 1]`` after scaling so out-of-range / drifting values stay
  bounded.

* **Members are GLOBAL indices.** Each micro-cluster stores indices into the
  point buffer owned by ``stream_classifier`` (training points first, then the
  stream in arrival order). ``ClusterStructure`` keeps its own counter that
  stays in lock-step with that buffer, so ``select_context`` can return indices
  the caller maps straight back to ``(X, y)``. ACSC never needs the labels for
  clustering itself (clustering is unsupervised); label handling stays in the
  classifier.

* **Streaming age-out.** ``update`` advances a logical clock and drops
  micro-clusters older than ``max_age`` batches (and any cluster left empty).
  This bounds memory/compute over a long stream and lets the structure follow
  concept drift instead of being anchored to stale points.
"""

import numpy as np

from MicroCluster import MicroCluster
from Cluster import Cluster
from context_selection import build_context


# ---------------------------------------------------------------------------
# Feature scaling
# ---------------------------------------------------------------------------
class FeatureScaler:
    """Min-max scaler, fit once on the offline training set and then frozen.

    ``transform`` maps a raw feature vector into (clipped) ``[0, 1]`` per
    dimension. Freezing after ``fit`` keeps every micro-cluster centre in the
    same coordinate system for the whole run, which is what makes cross-time
    distance comparisons meaningful.
    """

    def __init__(self):
        self.min_ = None
        self.range_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        max_ = X.max(axis=0)
        rng = max_ - self.min_
        # Guard constant features (max == min) so we never divide by zero;
        # those dimensions collapse to 0 after transform, which is fine.
        rng[rng == 0.0] = 1.0
        self.range_ = rng
        return self

    def transform(self, v):
        v = np.asarray(v, dtype=float)
        scaled = (v - self.min_) / self.range_
        # Clip so stream values outside the training range (or drifted values)
        # stay inside the unit cube the similarity metric expects.
        return np.clip(scaled, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Adapter: present an ACSC Cluster in the shape build_context expects
# ---------------------------------------------------------------------------
class _ClusterView:
    """Lightweight view over a cluster's points for ``build_context``.

    An ACSC ``Cluster`` stores *global indices* and is label-agnostic; the
    ``build_context`` policy instead wants ``size`` / ``purity`` / ``buffer`` /
    ``sample(n)``. This adapter materialises the cluster's ``(x, y)`` points by
    looking its member indices up in the shared ``X_all`` / ``y_all`` buffers,
    and derives purity from the member labels.

    Note this is the one place labels enter *selection*: cluster *formation*
    stays unsupervised, but the sampling policy is purity-aware.
    """

    def __init__(self, members, X_all, y_all, rng, last_updated_batch=0):
        # Materialise (x, y) tuples for this cluster's members.
        self.buffer = [(X_all[i], y_all[i]) for i in members]
        self.size = len(self.buffer)
        # Batch index of this cluster's most recent absorption — passed through
        # to build_context for recency weighting (see context_selection).
        self.last_updated_batch = last_updated_batch
        self._rng = rng
        self._n_features = X_all.shape[1] if X_all.ndim == 2 and X_all.size else 0

        # Purity = fraction of members carrying the majority label.
        if self.buffer:
            labels = np.array([y for _, y in self.buffer])
            _, counts = np.unique(labels, return_counts=True)
            self.purity = counts.max() / self.size
        else:
            self.purity = 0.0

    def sample(self, n):
        """Return up to ``n`` points as ``(X, y)`` arrays, without replacement."""
        n = min(n, self.size)
        if n <= 0:
            return np.empty((0, self._n_features)), np.empty((0,))
        idx = self._rng.choice(self.size, size=n, replace=False)
        pts = [self.buffer[i] for i in idx]
        X = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        return X, y


# ---------------------------------------------------------------------------
# The cluster structure
# ---------------------------------------------------------------------------
class ClusterStructure:
    """Density-based cluster structure for adaptive context selection."""

    def __init__(self, eps=0.8, n_meetings=16, max_age=50, random_state=None):
        """
        Parameters
        ----------
        eps : float
            Minimum average similarity for a point to join an existing cluster;
            below it the point seeds a new cluster. The similarity is the
            sqrt-d normalised ``1 - rms_per_feature_difference`` (see
            ``Cluster.similarity``), so it lives in ``[0, 1]`` regardless of
            dimensionality. Higher eps = stricter join test = tighter, more
            numerous clusters. ``0.8`` is a reasonable default for overlapping
            real data (on NOAA, eps<=0.5 collapses everything into one trivial
            cluster; ~0.8 yields location-discriminative clusters). Tune per
            dataset — a quick sweep with ``cluster_purity`` is the easiest way:
            too low -> one big cluster (purity ~= class prior); too high ->
            many tiny/singleton clusters.
        n_meetings : int
            Cap on how many micro-clusters are sampled when scoring a candidate
            against a cluster (keeps assignment roughly O(1) per cluster rather
            than O(N), which matters over a long stream).
        max_age : int
            Age-out horizon in *batches*. Micro-clusters not touched within this
            many batches are removed. Training points are created at time 0, so
            they too eventually expire once the stream has moved on.
        random_state : int | None
            Seed for the RNG used when sampling points out of clusters in
            ``select_context``.
        """
        self.eps = eps
        self.n_meetings = n_meetings
        self.max_age = max_age
        self._rng = np.random.default_rng(random_state)

        self.scaler = FeatureScaler()
        self.clusters = []        # list[Cluster]
        self.T = 0                # logical clock, advanced once per batch
        self.dim = None           # feature dimensionality, set in init
        self._next_index = 0      # global index of the next point to be seen

    # -- helpers -----------------------------------------------------------
    def _convert(self, point, index):
        """Turn a single raw data point into a singleton micro-cluster.

        Stores the point's clustering-feature sums in RAW units (LS = the
        point, SS = the point squared) and tags it with the current logical
        time so age-out can find it. ``index`` is the point's global index in
        the caller's buffer.
        """
        point = [float(x) for x in point]
        mc = MicroCluster(self.T, self.dim)
        mc.N = 1
        mc.members.append(index)
        mc.LS = point
        mc.SS = [x * x for x in point]
        return mc

    def _find_dense_areas(self, micro_clusters):
        """Greedy phase-1 density clustering (assign-or-create).

        For each incoming micro-cluster, find the existing cluster it is most
        similar to. If that similarity clears ``eps`` it joins that cluster;
        otherwise it seeds a new one. This is the original ``findDenseAreas``
        logic, minus the pheromone ``paths`` bookkeeping (which only fed the
        removed phase-2).
        """
        for mc in micro_clusters:
            if not self.clusters:
                # First ever micro-cluster: it becomes the first cluster.
                self.clusters.append(Cluster(mc, self.eps))
                continue

            best_sim = float("-inf")
            best_cluster = None
            for cluster in self.clusters:
                sim = cluster.getSimilarity(mc, self.n_meetings, self.scaler)
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = cluster

            if best_sim >= self.eps:
                best_cluster.addMC(mc)
            else:
                self.clusters.append(Cluster(mc, self.eps))

    def _age_out(self):
        """Remove stale micro-clusters and drop any cluster left empty.

        Returns the number of micro-clusters removed (handy for logging).
        """
        removed = 0
        for cluster in self.clusters:
            removed += cluster.remove_old(self.T, self.max_age)
        self.clusters = [c for c in self.clusters if not c.is_empty()]
        return removed

    # -- public interface --------------------------------------------------
    def init(self, X, y):
        """Bootstrap the structure from the offline training set.

        Fits the (frozen) scaler, then turns every training point into a
        singleton micro-cluster and runs density clustering. ``y`` is accepted
        for interface symmetry but unused — clustering is unsupervised; labels
        are reattached by the classifier via the returned indices.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        self.dim = X.shape[1]

        # Fit the scaler on the training set ONLY (no leakage from the stream).
        self.scaler.fit(X)

        self.T = 0
        self._next_index = 0
        micro_clusters = []
        for row in X:
            micro_clusters.append(self._convert(row, self._next_index))
            self._next_index += 1
        self._find_dense_areas(micro_clusters)

    def update(self, X_batch, y_batch=None):
        """Fold a freshly-revealed batch into the structure.

        Advances the clock by one, converts each batch point into a singleton
        micro-cluster (indexed continuing from the training set), assigns them
        via density clustering, then ages out stale micro-clusters. ``y_batch``
        is unused (see ``init``).
        """
        X_batch = np.asarray(X_batch, dtype=float)
        if X_batch.ndim == 1:
            X_batch = X_batch.reshape(1, -1)

        self.T += 1
        micro_clusters = []
        for row in X_batch:
            micro_clusters.append(self._convert(row, self._next_index))
            self._next_index += 1
        self._find_dense_areas(micro_clusters)
        self._age_out()

    def select_context(self, X_batch, n, X_all, y_all, current_batch_idx=None):
        """Build the TabPFN context set ``(X_context, y_context)``.

        Delegates the actual point-picking to ``context_selection.build_context``
        (the ACSC sampling policy: filter tiny clusters, token-sample pure ones,
        proportionally sample impure ones by impurity mass, top up, trim to
        exactly ``n``). This method's job is to present the live clusters in the
        shape that ``build_context`` expects via :class:`_ClusterView` adapters.

        Parameters
        ----------
        X_batch : array-like | None
            The incoming batch. The current purity-based policy does NOT use it
            (selection is by cluster purity/size, not nearness to the batch); it
            is accepted for interface symmetry and so a future policy could
            pre-filter clusters by proximity before delegating.
        n : int
            Target context size.
        current_batch_idx : int | None
            Index of the batch being processed, used by ``build_context`` to
            recency-weight impure-cluster sampling. Defaults to the internal
            clock ``T`` (the scale on which clusters record
            ``last_updated_batch``), so ages are correct when omitted.
        X_all, y_all : array-like
            The full point / label buffers, addressable by GLOBAL index (i.e.
            the classifier's ``_X_seen`` / ``_y_seen``). Cluster members are
            global indices into these, so the adapter reads its points from here
            — no data is duplicated inside the cluster structure.

        Returns
        -------
        (X_context, y_context) : (np.ndarray, np.ndarray)
            Ready for ``tabpfn.fit``. Empty arrays if there are no clusters yet
            (the caller then falls back to its own strategy).
        """
        X_all = np.asarray(X_all, dtype=float)
        y_all = np.asarray(y_all)

        # The current batch index defaults to the logical clock T (the number of
        # update() calls so far), which is exactly the scale on which clusters
        # record last_updated_batch — so ages come out correct either way.
        if current_batch_idx is None:
            current_batch_idx = self.T

        # Wrap each live cluster so it exposes the (size, purity, buffer,
        # sample, last_updated_batch) interface build_context needs.
        # build_context applies its own MIN_CLUSTER_SIZE filter, so we pass them all.
        views = [_ClusterView(cluster.getMembers(), X_all, y_all, self._rng,
                              cluster.last_updated_batch)
                 for cluster in self.clusters]
        return build_context(views, n, current_batch_idx)

    # -- introspection (handy for tests / debugging) -----------------------
    def n_clusters(self):
        return len(self.clusters)

    def n_clusters_ge(self, min_size):
        """Number of clusters holding at least ``min_size`` live points.

        These are the clusters context selection actually uses (build_context
        ignores anything smaller than MIN_CLUSTER_SIZE).
        """
        return sum(1 for c in self.clusters if len(c.getMembers()) >= min_size)

    def n_live_points(self):
        """Total member count across all live clusters (post age-out)."""
        return sum(len(c.getMembers()) for c in self.clusters)

    # -- cluster-quality metrics (labels used for EVALUATION only) ---------
    def cluster_purity(self, y):
        """Report cluster purity against ground-truth labels ``y``.

        Purity measures how class-homogeneous the (unsupervised) clusters are.
        For each cluster we take its *majority* label and count how many of its
        members carry it; overall purity is the fraction of all clustered
        points that sit in their cluster's majority class:

            purity = (sum over clusters of majority-class count) / total points

        Range ``(0, 1]`` — 1.0 means every cluster is single-class. Note this is
        an evaluation metric ONLY: labels are not used to build the clusters
        (see ``Cluster.getSimilarity`` — it sees feature vectors, never labels).

        Parameters
        ----------
        y : array-like
            Labels indexable by GLOBAL point index — i.e. pass the classifier's
            full ``_y_seen`` buffer (or ``y_train`` if only ``init`` has run, as
            training indices are 0..N_TRAIN-1). Must be at least as long as the
            largest member index currently held.

        Returns
        -------
        dict with keys:
            overall_purity   : float, weighted purity over all clustered points
            mean_purity      : float, unweighted mean of per-cluster purities
            n_clusters       : int
            n_points         : int, total clustered (live) points
            n_singletons     : int, clusters holding exactly one point (outliers)
            per_cluster      : list of per-cluster dicts (size, majority_label,
                               majority_count, purity, n_classes)
        """
        y = np.asarray(y)
        total = 0
        majority_total = 0
        n_singletons = 0
        per_cluster = []

        for ci, cluster in enumerate(self.clusters):
            members = cluster.getMembers()
            if not members:
                continue
            labels = y[np.asarray(members, dtype=int)]
            values, counts = np.unique(labels, return_counts=True)
            maj_count = int(counts.max())
            size = len(members)
            if size == 1:
                n_singletons += 1
            per_cluster.append({
                "cluster": ci,
                "size": size,
                "majority_label": values[int(np.argmax(counts))],
                "majority_count": maj_count,
                "purity": maj_count / size,
                "n_classes": int(values.size),
            })
            total += size
            majority_total += maj_count

        overall = majority_total / total if total else 0.0
        mean_purity = (sum(c["purity"] for c in per_cluster) / len(per_cluster)
                       if per_cluster else 0.0)
        return {
            "overall_purity": overall,
            "mean_purity": mean_purity,
            "n_clusters": len(per_cluster),
            "n_points": total,
            "n_singletons": n_singletons,
            "per_cluster": per_cluster,
        }

    def print_purity_report(self, y, top=None):
        """Pretty-print the :meth:`cluster_purity` summary.

        ``top`` optionally limits the per-cluster table to the largest ``top``
        clusters (handy when there are many). Pass ``None`` for all.
        """
        report = self.cluster_purity(y)
        print("=" * 60)
        print("ACSC cluster purity")
        print("=" * 60)
        print(f"clusters        : {report['n_clusters']} "
              f"({report['n_singletons']} singletons)")
        print(f"clustered points: {report['n_points']}")
        print(f"overall purity  : {report['overall_purity']:.4f} "
              f"(weighted by cluster size)")
        print(f"mean purity     : {report['mean_purity']:.4f} "
              f"(unweighted over clusters)")
        rows = sorted(report["per_cluster"], key=lambda r: r["size"],
                      reverse=True)
        if top is not None:
            rows = rows[:top]
        print("-" * 60)
        print(f"{'cluster':>7} {'size':>5} {'purity':>7} {'maj':>5} "
              f"{'#classes':>9}")
        for r in rows:
            print(f"{r['cluster']:>7} {r['size']:>5} {r['purity']:>7.3f} "
                  f"{str(r['majority_label']):>5} {r['n_classes']:>9}")
        print("=" * 60)
        return report
