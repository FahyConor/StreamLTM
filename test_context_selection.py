"""Tests for context_selection.select_context against a mock cluster.

Run:
    E:\\DataStream\\TabPFN_experiment\\.venv\\Scripts\\python.exe test_context_selection.py
"""
import numpy as np

from context_selection import build_context, MIN_CLUSTER_SIZE, TOKEN_SIZE


class MockCluster:
    """Minimal cluster matching the spec interface."""

    def __init__(self, X, y, purity, size=None, seed=0, last_updated_batch=0):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.buffer = [(X[i], y[i]) for i in range(len(X))]
        self.size = len(self.buffer) if size is None else size
        self.purity = purity
        self.last_updated_batch = last_updated_batch
        self.n_features = X.shape[1] if X.ndim == 2 and X.size else 0
        self._rng = np.random.default_rng(seed)

    def sample(self, n):
        n = min(n, len(self.buffer))
        if n <= 0:
            return np.empty((0, self.n_features)), np.empty((0,))
        idx = self._rng.choice(len(self.buffer), size=n, replace=False)
        pts = [self.buffer[i] for i in idx]
        X = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        return X, y


def _blob(rng, n, center, label):
    X = rng.normal(center, 0.1, size=(n, 2))
    y = np.full(n, label)
    return X, y


def test_filters_small_clusters():
    rng = np.random.default_rng(1)
    big = MockCluster(*_blob(rng, 10, [0, 0], 0), purity=0.6)
    tiny = MockCluster(*_blob(rng, 2, [5, 5], 1), purity=0.5)  # size 2 < 3
    X, y = build_context([big, tiny], context_size=8, current_batch_idx=0)
    # Tiny cluster's points (centred at 5,5) must never appear.
    assert not np.any(np.all(np.abs(X - 5) < 1.0, axis=1)), "tiny cluster leaked"
    print("[ok] small clusters (size < MIN_CLUSTER_SIZE) are filtered out")


def test_pure_token_size():
    rng = np.random.default_rng(2)
    # Two pure clusters, no impure -> only TOKEN_SIZE each should be token-sampled
    # in steps 3-5; but step-6 fallback kicks in if under context_size.
    p1 = MockCluster(*_blob(rng, 10, [0, 0], 0), purity=1.0)
    p2 = MockCluster(*_blob(rng, 10, [9, 9], 1), purity=1.0)
    # Ask for exactly 2*TOKEN_SIZE so the token sample alone satisfies it.
    X, y = build_context([p1, p2], context_size=2 * TOKEN_SIZE, current_batch_idx=0)
    assert len(X) == 2 * TOKEN_SIZE, f"expected {2*TOKEN_SIZE}, got {len(X)}"
    assert X.ndim == 2 and y.ndim == 1
    print(f"[ok] pure clusters token-sampled exactly TOKEN_SIZE each -> {len(X)} pts")


def test_proportional_impure_allocation():
    rng = np.random.default_rng(3)
    # Two impure clusters; weight = size*(1-purity).
    #   A: size 100, purity 0.5 -> weight 50
    #   B: size 100, purity 0.9 -> weight 10   (ratio 5:1)
    A = MockCluster(*_blob(rng, 100, [0, 0], 0), purity=0.5)
    B = MockCluster(*_blob(rng, 100, [9, 9], 1), purity=0.9)
    X, y = build_context([A, B], context_size=60, current_batch_idx=0)
    n_from_A = np.sum(np.all(np.abs(X - 0) < 1.0, axis=1))
    n_from_B = np.sum(np.all(np.abs(X - 9) < 1.0, axis=1))
    assert len(X) == 60, f"expected 60, got {len(X)}"
    # A should get ~5x B (50/10). Allow slack from rounding/top-up.
    assert n_from_A > n_from_B, f"A({n_from_A}) should exceed B({n_from_B})"
    print(f"[ok] impure proportional allocation: A={n_from_A} B={n_from_B} "
          f"(weights 50:10)")


def test_no_duplicates():
    rng = np.random.default_rng(4)
    # Single impure cluster, budget forces step-5 top-up to re-touch it.
    c = MockCluster(*_blob(rng, 20, [0, 0], 0), purity=0.5)
    X, y = build_context([c], context_size=15, current_batch_idx=0)
    keys = {(tuple(np.round(row, 6)), lab) for row, lab in zip(X, y)}
    assert len(keys) == len(X), "duplicate points returned"
    print(f"[ok] no duplicate points across steps ({len(X)} unique)")


def test_fallback_early_stream():
    rng = np.random.default_rng(5)
    # Not enough total points to satisfy context_size -> step-6 fallback returns
    # all meaningful points, deduplicated, regardless of context_size.
    a = MockCluster(*_blob(rng, 4, [0, 0], 0), purity=0.5)
    b = MockCluster(*_blob(rng, 3, [9, 9], 1), purity=1.0)
    X, y = build_context([a, b], context_size=1000, current_batch_idx=0)
    assert len(X) == 7, f"fallback should return all 7 points, got {len(X)}"
    print(f"[ok] fallback returns all meaningful points ({len(X)}) for early stream")


def test_trim_to_context_size():
    rng = np.random.default_rng(7)
    # 20 pure clusters * TOKEN_SIZE = 40 token points, but ask for only 10.
    # The trim must bring the result back to exactly context_size.
    clusters = [MockCluster(*_blob(rng, 5, [i, i], i % 2), purity=1.0, seed=i)
                for i in range(20)]
    X, y = build_context(clusters, context_size=10, current_batch_idx=0)
    assert len(X) == 10, f"trim should cap at 10, got {len(X)}"
    print(f"[ok] overshoot trimmed to exactly context_size ({len(X)})")


def test_recency_weighting_favours_recent():
    rng = np.random.default_rng(8)
    # Two impure clusters identical in size/purity (so without recency they would
    # split the budget evenly). RECENT was just updated; STALE is many batches old.
    RECENT = MockCluster(*_blob(rng, 100, [0, 0], 0), purity=0.5,
                         last_updated_batch=100)
    STALE = MockCluster(*_blob(rng, 100, [9, 9], 1), purity=0.5,
                        last_updated_batch=0)   # age 100 -> hits the floor
    X, y = build_context([RECENT, STALE], context_size=60, current_batch_idx=100)
    n_recent = np.sum(np.all(np.abs(X - 0) < 1.0, axis=1))
    n_stale = np.sum(np.all(np.abs(X - 9) < 1.0, axis=1))
    assert len(X) == 60, f"expected 60, got {len(X)}"
    assert n_recent > n_stale, (
        f"recent cluster ({n_recent}) should dominate stale ({n_stale})")
    print(f"[ok] recency weighting favours recent: recent={n_recent} "
          f"stale={n_stale}")


def test_recency_floor_keeps_stale_alive():
    rng = np.random.default_rng(9)
    # A single very stale impure cluster must still be drawn from (the floor
    # prevents its weight collapsing to zero), so context is still built.
    stale = MockCluster(*_blob(rng, 100, [0, 0], 0), purity=0.5,
                        last_updated_batch=0)
    X, y = build_context([stale], context_size=20, current_batch_idx=10_000)
    assert len(X) == 20, f"floor should keep stale cluster usable, got {len(X)}"
    print(f"[ok] recency floor keeps dormant clusters usable ({len(X)} pts)")


def test_edge_cases():
    rng = np.random.default_rng(6)
    # No meaningful clusters at all.
    tiny = MockCluster(*_blob(rng, 2, [0, 0], 0), purity=0.5)
    X, y = build_context([tiny], context_size=10, current_batch_idx=0)
    assert X.shape[0] == 0 and y.shape[0] == 0, "expected empty result"
    # Empty cluster list.
    X, y = build_context([], context_size=10, current_batch_idx=0)
    assert X.shape[0] == 0
    # All-impure already covered; all-pure with large request -> fallback to all.
    p = MockCluster(*_blob(rng, 5, [0, 0], 0), purity=1.0)
    X, y = build_context([p], context_size=100, current_batch_idx=0)
    assert len(X) == 5, f"all-pure fallback should return all 5, got {len(X)}"
    print("[ok] edge cases: no meaningful / empty list / all-pure handled")


if __name__ == "__main__":
    test_filters_small_clusters()
    test_pure_token_size()
    test_proportional_impure_allocation()
    test_no_duplicates()
    test_fallback_early_stream()
    test_trim_to_context_size()
    test_recency_weighting_favours_recent()
    test_recency_floor_keeps_stale_alive()
    test_edge_cases()
    print("\nAll context_selection tests passed.")
