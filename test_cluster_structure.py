"""Standalone tests for the ACSC ClusterStructure (no TabPFN required).

Run with the venv python:
    E:\\DataStream\\TabPFN_experiment\\.venv\\Scripts\\python.exe test_cluster_structure.py
"""

import numpy as np

from MicroCluster import MicroCluster
from ACSC import ClusterStructure, FeatureScaler


def test_microcluster_radius_uses_all_dims():
    """getRadius must consider every dimension, not just dim 0 (the old bug)."""
    mc = MicroCluster(0, 3)
    mc.N = 2
    # Two points: (0,0,0) and (0,0,10). Spread is entirely in dim 2.
    mc.LS = [0.0, 0.0, 10.0]
    mc.SS = [0.0, 0.0, 100.0]
    r = mc.getRadius()
    # std of {0,10} = 5. If the bug were present it would return dim-0 std = 0.
    assert abs(r - 5.0) < 1e-9, f"expected radius 5.0, got {r}"
    print("[ok] MicroCluster.getRadius considers all dimensions:", r)


def test_scaler_clip_and_constant_feature():
    sc = FeatureScaler()
    X = np.array([[0.0, 5.0], [10.0, 5.0]])  # col 1 is constant
    sc.fit(X)
    # In-range point.
    np.testing.assert_allclose(sc.transform([5.0, 5.0]), [0.5, 0.0])
    # Out-of-range point is clipped into [0,1] (no NaN from constant column).
    np.testing.assert_allclose(sc.transform([20.0, 999.0]), [1.0, 1.0])
    np.testing.assert_allclose(sc.transform([-5.0, -5.0]), [0.0, 0.0])
    print("[ok] FeatureScaler clips and handles constant features")


def _two_blobs(rng, n, scale=(1.0, 1.0)):
    """Two well-separated blobs on very different per-feature scales.

    Feature 0 spans ~[0,100], feature 1 spans ~[0,1] — so an UNnormalised
    distance would be dominated by feature 0. Labels: 0 = blob A, 1 = blob B.
    """
    a = rng.normal([10.0, 0.1], [2.0, 0.02], size=(n, 2))
    b = rng.normal([90.0, 0.9], [2.0, 0.02], size=(n, 2))
    X = np.vstack([a, b])
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(int)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def test_select_context_returns_valid_context():
    """select_context delegates to build_context and returns usable (X, y).

    NOTE: the policy is purity-weighted, not location-aware — for these
    well-separated single-class blobs the clusters are pure, so build_context
    token-samples then falls back to all points (per its spec). We validate the
    contract: 2-D X / 1-D y, valid labels, and every returned point is a real
    data point (which also proves global-index alignment through the adapter).
    """
    rng = np.random.default_rng(0)
    X, y = _two_blobs(rng, 80)

    cs = ClusterStructure(eps=0.5, n_meetings=16, max_age=1000, random_state=0)
    cs.init(X, y)
    assert cs.n_clusters() >= 2, f"expected >=2 clusters, got {cs.n_clusters()}"

    query = np.array([[10.0, 0.1], [11.0, 0.12]])
    X_ctx, y_ctx = cs.select_context(query, n=40, X_all=X, y_all=y)
    assert X_ctx.ndim == 2 and y_ctx.ndim == 1
    assert len(X_ctx) == len(y_ctx) > 0
    assert set(np.unique(y_ctx).tolist()).issubset({0, 1})
    # Every returned row must be an actual data point (index alignment).
    for row in X_ctx:
        assert np.any(np.all(np.isclose(X, row), axis=1)), "returned a non-data point"
    print(f"[ok] select_context returns valid (X,y): "
          f"{X_ctx.shape} labels={set(np.unique(y_ctx).tolist())}")


def test_select_context_size_with_impure_cluster():
    """When a cluster is impure, build_context fills to exactly n."""
    rng = np.random.default_rng(1)
    # One blob with mixed labels -> a single impure cluster big enough to fill n.
    X = rng.normal([10.0, 0.1], [2.0, 0.02], size=(200, 2))
    y = rng.integers(0, 2, size=200)            # mixed -> impure
    cs = ClusterStructure(eps=0.5, n_meetings=16, max_age=1000, random_state=1)
    cs.init(X, y)
    X_ctx, y_ctx = cs.select_context(X[:1], n=50, X_all=X, y_all=y)
    assert len(X_ctx) == 50, f"expected exactly 50, got {len(X_ctx)}"
    print(f"[ok] impure cluster fills context to exactly n ({len(X_ctx)})")


def test_global_indices_align():
    """Members must resolve to the right points after init + update."""
    rng = np.random.default_rng(2)
    X, y = _two_blobs(rng, 30)
    cs = ClusterStructure(eps=0.5, max_age=1000, random_state=2)
    cs.init(X[:20], y[:20])
    cs.update(X[20:], y[20:])           # indices 20..59 continue from training
    X_ctx, y_ctx = cs.select_context(X[:1], n=15, X_all=X, y_all=y)
    # Every returned point exists in X -> indices stayed aligned across update.
    for row in X_ctx:
        assert np.any(np.all(np.isclose(X, row), axis=1)), "index misalignment"
    print(f"[ok] global indices stay aligned after update ({len(X_ctx)} pts)")


def test_age_out_bounds_growth():
    """Old micro-clusters should be removed as the stream advances."""
    rng = np.random.default_rng(2)
    X, y = _two_blobs(rng, 50)
    cs = ClusterStructure(eps=0.5, n_meetings=16, max_age=3)  # short horizon
    cs.init(X, y)

    per_batch = 20            # _two_blobs(rng, 10) -> 10 + 10 = 20 points
    max_age = 3
    live_after = []
    for t in range(20):
        Xb, yb = _two_blobs(rng, 10)
        cs.update(Xb, yb)
        live_after.append(cs.n_live_points())

    # Once the stream has run past the age-out horizon, only points from the
    # most recent (max_age + 1) batches survive — independent of how many
    # points were ever seen. Check the steady-state tail, not the warm-up peak
    # (which still includes the larger initial training set).
    total_seen = cs._next_index
    steady = live_after[max_age + 1:]      # skip warm-up while init ages out
    bound = (max_age + 1) * per_batch
    assert max(steady) <= bound, \
        f"age-out not bounding: tail max {max(steady)} > {bound}"
    assert max(steady) < total_seen, "age-out did not bound the structure"
    print(f"[ok] age-out bounds growth: steady-state live<= {max(steady)} "
          f"(bound {bound}) vs total seen={total_seen}")


def test_empty_structure_returns_empty():
    cs = ClusterStructure()
    X_all = np.empty((0, 2))
    y_all = np.empty((0,))
    X_ctx, y_ctx = cs.select_context(np.array([[1.0, 2.0]]), n=5,
                                     X_all=X_all, y_all=y_all)
    assert X_ctx.shape[0] == 0 and y_ctx.shape[0] == 0
    print("[ok] empty structure returns empty arrays (caller falls back)")


def test_cluster_purity_on_separated_blobs():
    """Two well-separated single-class blobs should cluster near-purely."""
    rng = np.random.default_rng(3)
    X, y = _two_blobs(rng, 80)
    cs = ClusterStructure(eps=0.5, n_meetings=16, max_age=1000)
    cs.init(X, y)

    report = cs.cluster_purity(y)
    assert report["n_points"] == len(y), "every point should be clustered"
    assert report["overall_purity"] > 0.9, \
        f"expected high purity on separated blobs, got {report['overall_purity']:.3f}"
    # Each cluster should be (almost) single-class.
    assert report["mean_purity"] > 0.9
    print(f"[ok] cluster purity on separated blobs: "
          f"overall={report['overall_purity']:.3f} "
          f"mean={report['mean_purity']:.3f} "
          f"({report['n_clusters']} clusters)")


if __name__ == "__main__":
    test_microcluster_radius_uses_all_dims()
    test_scaler_clip_and_constant_feature()
    test_select_context_returns_valid_context()
    test_select_context_size_with_impure_cluster()
    test_global_indices_align()
    test_age_out_bounds_growth()
    test_empty_structure_returns_empty()
    test_cluster_purity_on_separated_blobs()
    print("\nAll ClusterStructure tests passed.")
