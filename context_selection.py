# TODO: ACSC — this is the ACSC context-selection plug-in point. It turns the
# current set of clusters into the in-context training set handed to TabPFN
# (i.e. the (X_context, y_context) passed straight to tabpfn.fit). Swap the
# sampling policy here to change how context is chosen; nothing else needs to
# know how the points were picked.
"""
Cluster-based context selection for TabPFN.

Self-contained, importable, numpy-only. The cluster objects it consumes are
assumed to expose:

    cluster.size            int   — number of points in the cluster
    cluster.purity          float — class purity in [0, 1] (1.0 == single-class)
    cluster.buffer          list  — list of (x, y) tuples of representative points
    cluster.sample(n)       ->    — returns up to n points as (X, y) arrays from
                                    the buffer WITHOUT replacement; fewer than n
                                    available -> returns all available.
    cluster.last_updated_batch int — batch index at which a point was most
                                    recently absorbed (used for recency weighting).

Public entry point: ``build_context(clusters, context_size)``.
"""

import numpy as np

# --- Parameters -------------------------------------------------------------
MIN_CLUSTER_SIZE = 3   # clusters smaller than this are ignored entirely
TOKEN_SIZE = 2         # number of points sampled from pure clusters
RECENCY_DECAY = 0.95   # decay factor per batch, between 0 and 1   # TODO: ACSC - tune RECENCY_DECAY
MIN_RECENCY_WEIGHT = 0.1   # floor so old clusters never reach zero weight   # TODO: ACSC - tune RECENCY_DECAY


# --- Helpers ----------------------------------------------------------------
def _point_key(x, y):
    """A hashable identity for a single (x, y) point, used to de-duplicate.

    Two points are considered the same if their feature vector and label match.
    Features are flattened to a tuple of floats; the label is reduced to a
    Python scalar (or a tuple for the rare vector-label case).
    """
    x_key = tuple(np.asarray(x, dtype=float).ravel().tolist())
    y_arr = np.asarray(y)
    y_key = y_arr.item() if y_arr.ndim == 0 else tuple(y_arr.ravel().tolist())
    return (x_key, y_key)


def _to_point_list(sampled):
    """Normalise a ``cluster.sample()`` result ``(X, y)`` into [(x, y), ...].

    Handles the empty result and the single-point-as-1D-vector case so the rest
    of the algorithm can treat everything as a uniform list of (x, y) tuples.
    """
    if sampled is None:
        return []
    X, y = sampled
    X = np.asarray(X)
    if X.size == 0:
        return []
    if X.ndim == 1:                       # a single point came back as a 1-D row
        X = X.reshape(1, -1)
    y = np.atleast_1d(np.asarray(y))
    return [(X[i], y[i]) for i in range(X.shape[0])]


# --- Main entry point -------------------------------------------------------
def build_context(clusters, context_size, current_batch_idx):
    """Build a TabPFN context set by sampling from a list of clusters.

    ``current_batch_idx`` is the index of the batch currently being processed;
    it is used only to recency-weight the impure-cluster sampling (Step 4) and
    the shortfall top-up (Step 5). Pure clusters are NOT recency weighted.

    Returns
    -------
    (X_context, y_context) : (np.ndarray, np.ndarray)
        X_context is 2-D (n_samples, n_features); y_context is 1-D (n_samples,).
        Both are ready to hand straight to ``tabpfn.fit(X_context, y_context)``.
        Returns **exactly** ``context_size`` points whenever that many are
        reachable; fewer only in the genuine early-stream case where the
        clusters simply do not hold that many points yet. Empty arrays when no
        data is available at all.
    """
    # ---- Step 1 — Filter: drop clusters too small to be meaningful ----------
    meaningful = [c for c in clusters if c.size >= MIN_CLUSTER_SIZE]

    # Edge case: nothing meaningful to sample from at all.
    if not meaningful:
        return np.empty((0, 0)), np.empty((0,))

    # ---- Step 2 — Separate meaningful clusters by purity --------------------
    pure = [c for c in meaningful if c.purity == 1.0]
    impure = [c for c in meaningful if c.purity < 1.0]

    # Track every point we have already taken so later steps never duplicate.
    seen = set()

    def _collect(points, sink):
        """Append unseen points to ``sink``; returns how many were added."""
        added = 0
        for x, y in points:
            k = _point_key(x, y)
            if k in seen:
                continue
            seen.add(k)
            sink.append((x, y))
            added += 1
        return added

    pure_points = []
    impure_points = []

    # ---- Step 3 — Token-sample each pure cluster ----------------------------
    # Pure clusters are class-homogeneous, so a fixed small "token" of
    # TOKEN_SIZE exemplars represents each of them.
    for c in pure:
        _collect(_to_point_list(c.sample(TOKEN_SIZE)), pure_points)

    # ---- Step 4 — Proportionally sample impure clusters ---------------------
    # The remaining budget is split across impure clusters by "impurity mass":
    # weight = size * (1 - purity)  -> bigger and/or less pure gets more points.
    impure_budget = context_size - len(pure_points)
    if impure and impure_budget > 0:
        # Recency weighting: down-weights clusters that haven't received new
        # points recently, with a floor to avoid fully discarding dormant
        # clusters (preserves potential for recurring concept reactivation)
        weights = []
        for c in impure:
            age = current_batch_idx - c.last_updated_batch
            recency_factor = max(RECENCY_DECAY ** age, MIN_RECENCY_WEIGHT)
            weights.append(c.size * (1.0 - c.purity) * recency_factor)
        total_weight = sum(weights)
        if total_weight > 0:                          # guard divide-by-zero
            for c, w in zip(impure, weights):
                # Proportional allocation, rounded to the nearest integer.
                n = int(round(impure_budget * (w / total_weight)))
                # Cap at the number of points actually available in the buffer.
                n = min(n, len(c.buffer))
                if n > 0:
                    _collect(_to_point_list(c.sample(n)), impure_points)

    # ---- Step 5 — Shortfall top-up from the largest impure clusters ---------
    # Rounding / caps may leave us short of context_size. Walk impure clusters
    # largest-first, pulling additional (not-yet-sampled) points until filled.
    total = len(pure_points) + len(impure_points)
    if total < context_size and impure:
        shortfall = context_size - total

        # Recency weighting: down-weights clusters that haven't received new
        # points recently, with a floor to avoid fully discarding dormant
        # clusters (preserves potential for recurring concept reactivation)
        def recency_weighted_size(c):
            age = current_batch_idx - c.last_updated_batch
            recency_factor = max(RECENCY_DECAY ** age, MIN_RECENCY_WEIGHT)
            return c.size * recency_factor

        for c in sorted(impure, key=recency_weighted_size, reverse=True):
            if shortfall <= 0:
                break
            # Pull the whole available buffer; _collect skips already-seen points.
            candidates = _to_point_list(c.sample(len(c.buffer)))
            for x, y in candidates:
                if shortfall <= 0:
                    break
                k = _point_key(x, y)
                if k in seen:
                    continue
                seen.add(k)
                impure_points.append((x, y))
                shortfall -= 1

    points = pure_points + impure_points

    # ---- Step 6 — Fallback for the early-stream case ------------------------
    # Still short of context_size? Either there genuinely is not enough data
    # yet, or the normal path under-sampled (e.g. all clusters pure, so only
    # token points were taken). Collect every (de-duplicated) point from every
    # meaningful cluster. We read the buffers directly so we genuinely get all
    # points. The final trim below brings this back to context_size when enough
    # points exist; if not, we return all we have (true early stream).
    if len(points) < context_size:
        fb_seen = set()
        fb_points = []
        for c in meaningful:
            for x, y in c.buffer:
                k = _point_key(x, y)
                if k in fb_seen:
                    continue
                fb_seen.add(k)
                fb_points.append((x, y))
        points = fb_points

    # ---- Trim to exactly context_size --------------------------------------
    # Steps 3-5 can overshoot (many pure clusters token-sampled, rounding in
    # step 4), and the fallback can over-collect. Trim from the tail so the
    # high-confidence pure tokens (added first) are kept preferentially. We
    # return fewer than context_size ONLY when that many points do not exist.
    if len(points) > context_size:
        points = points[:context_size]

    # ---- Assemble output arrays --------------------------------------------
    if not points:
        return np.empty((0, 0)), np.empty((0,))

    X_context = np.array([np.asarray(x, dtype=float).ravel() for x, _ in points])
    y_context = np.array([y for _, y in points])
    return X_context, y_context
