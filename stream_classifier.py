"""
Stream classification framework with a TabPFN back-end.

Pipeline
--------
1. Load data from one of two sources (``DATA_SOURCE``): a CSV whose final column
   is the class label, or a synthetic stream generated on the fly with River
   (``DATA_SOURCE = 'synthetic'``). Both yield numpy arrays so everything
   downstream is source-agnostic.
2. The first ``N_TRAIN`` rows are the initial training set; the remainder is
   treated as a data stream, processed in batches of ``BATCH_SIZE`` points.
3. A ``StreamClassifier`` wraps TabPFN. For each batch it builds one *context*
   (the in-context training set handed to TabPFN), fits once, predicts the whole
   batch in a single forward pass, and is then told the true labels so it can
   update its internal structure.
4. Evaluation is *prequential* (interleaved test-then-train): predict first,
   then update. Each batch's predictions are appended as a block to the running
   record; metrics are tracked both cumulatively and over a sliding window
   (measured in points) and finally plotted over batches.

Context selection is pluggable (see CONTEXT_STRATEGY / make_context_manager):
ACSC, FIFO, RANDOM, LTM, BCM all implement the ContextManager interface
(context_manager.py) and can be swapped without touching the rest of the file.

Dependencies: numpy, pandas, scikit-learn (metrics only), matplotlib, tabpfn.
River is an optional dependency, required only when ``DATA_SOURCE = 'synthetic'``
(``pip install river``); CSV mode needs no stream-learning framework.
"""

from __future__ import annotations

import os
import time
import warnings
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
)

from context_manager import ContextManager

# ---------------------------------------------------------------------------
# Configuration — everything you are likely to tweak lives here.
# ---------------------------------------------------------------------------
# Data source selection
DATA_SOURCE = 'synthetic'  # 'csv' or 'synthetic'

# Synthetic stream parameters (used when DATA_SOURCE = 'synthetic')
SYNTH_STREAM = 'RandomRBF'        # 'SEA', 'STAGGER', 'Hyperplane', 'RandomRBF', 'Recurring'
SYNTH_N_SAMPLES = 2000     # total number of points to generate
SYNTH_DRIFT_POSITION = 500 # SEA/STAGGER: STREAM-RELATIVE index where the concept
                            # switches (counts from the start of the evaluated
                            # stream, i.e. after N_TRAIN; 500 = dip at stream
                            # point 500). None = stationary, no drift. Unused by
                            # Hyperplane (its drift is continuous, see below).
SYNTH_DRIFT_SPEED = 0.05     # Drift speed; meaning depends on the generator:
                            #  - Hyperplane: mag_change float in [0,1] per-example
                            #    weight step. ~0.001 gradual, ~0.01-0.1 fast.
                            #  - SEA/STAGGER: ConceptDriftStream transition width
                            #    in SAMPLES (integer, e.g. 10-50; NOT a [0,1]
                            #    fraction). Smaller=abrupt, larger=gradual. Too-
                            #    small values are clamped (River sigmoid overflows).
                            # None uses River defaults (Hyperplane 0.0=stationary).
SYNTH_SEED = 42             # random seed for reproducibility

CSV_PATH = "Data/Rialto.csv"      # path to the input CSV (final column = label)
CSV_HAS_HEADER = True       # set False if the CSV has no header row
N_TRAIN = 1000               # rows used as the initial (offline) training set
N_CONTEXT = 1000       # number of points handed to TabPFN as context
BATCH_SIZE = 100           # stream points predicted together per TabPFN call.
                            # Each TabPFN call pays a ~1.4s fixed cost almost
                            # independent of batch size (context re-fit +
                            # ensembling + kernel-launch overhead dominate) —
                            # measured per-point cost: 153.8ms @10, 29.5ms @50,
                            # 15.8ms @100, 7.0ms @200. Bigger batches trade
                            # prediction staleness for much better throughput.
WINDOW_SIZE = 200           # sliding-window size for windowed metrics (in points)
DEVICE = "cuda"             # "cuda" or "cpu"; auto-falls back to cpu if needed
N_ESTIMATORS = 4            # TabPFN ensemble size (default 8). Each member is a
                            # full extra forward pass, so this scales runtime
                            # roughly with count; lower = faster, less ensembling
                            # robustness. Measured fit+predict @ context=1000,
                            # batch=10: 1.43s @8, 1.08s @4, 0.89s @2, 0.80s @1.
RANDOM_STATE = 42           # reproducibility for the context-sampling stub
PLOT_PATH = "stream_metrics.png"  # where the metrics figure is saved
RESULTS_CSV = "stream_results.csv"  # per-batch metrics written here after each run
LOG_EVERY = 10             # record/print a row every N batches (1 = every batch).
                            # Use larger values (e.g. 25, 50) on long streams to
                            # keep the CSV/log manageable. The final batch is
                            # always recorded regardless.
MAX_STREAM = 1000           # cap stream length for quick tests (None = full stream)

# --- Context-selection strategy ---------------------------------------------
# Which pluggable context-management algorithm hands TabPFN its context.
# Must be set explicitly to one of the strings below -- there is no silent
# default fallback, so an unknown/unset value fails loudly at startup
# (make_context_manager) rather than quietly running the wrong experiment.
#   'FIFO'   -- most recent N_CONTEXT points (sliding window, drift-aware)
#   'RANDOM' -- uniform sample of N_CONTEXT points over all history
#   'ACSC'   -- adaptive cluster-based, purity-weighted selection
#   'LTM'    -- dual-memory FIFO: short-term recency + class-balanced long-term
#   'BCM'    -- STUB, not yet implemented (raises NotImplementedError)
# Each strategy lives in its own file (FIFO.py, RandomBaseline.py, ACSC.py,
# LTM.py, BCM.py) implementing the ContextManager interface (context_manager.py).
CONTEXT_STRATEGY = 'FIFO'

# --- ACSC-specific settings (only used when CONTEXT_STRATEGY == 'ACSC') -----
ACSC_EPS = 0.9      # join threshold on the sqrt-d normalised [0,1] similarity
ACSC_N_MEETINGS = 5        # micro-clusters sampled per cluster-similarity check
ACSC_MAX_AGE = 10         # age-out horizon in batches (drift / bounded memory)

# --- LTM-specific settings (only used when CONTEXT_STRATEGY == 'LTM') -------
LTM_SHORT_RATIO = 0.75      # fraction of N_CONTEXT allocated to short-term memory S
                            # (rest goes to class-balanced long-term memory L);
                            # paper's grid was {0.65, 0.75, 0.85} -- we use the middle.

# Metric keys tracked throughout (order = plot order).
METRIC_NAMES = ["accuracy", "kappa", "precision", "recall", "f1"]

# Per-batch results table: one row per batch, written to RESULTS_CSV and printed
# to screen. (Cluster columns are blank when ACSC is disabled.)
CSV_COLUMNS = [
    "batch_number",          # batch index (1-based)
    "num_clusters",          # total live clusters after this batch's update
    "clusters_gt_min_size",  # clusters at least MIN_CLUSTER_SIZE (context-eligible)
    "mean_cluster_purity",   # unweighted mean of per-cluster purities
    "cum_accuracy",          # cumulative accuracy over the whole stream so far
    "window_accuracy",       # accuracy over the most recent WINDOW_SIZE points
]


# ---------------------------------------------------------------------------
# TabPFN integration — kept behind a factory so it is trivial to swap/version.
# ---------------------------------------------------------------------------
def make_tabpfn():
    """Return a fresh TabPFN classifier instance.

    Isolated here so the back-end can be swapped, versioned, or mocked without
    touching the rest of the framework.
    """
    # Placeholder import: replace with a different TabPFN version or a custom
    # drop-in classifier exposing .fit(X, y) / .predict(X) as needed.
    from tabpfn import TabPFNClassifier

    device = DEVICE
    try:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            print("[warn] CUDA requested but not available — falling back to CPU.")
            device = "cpu"
    except ImportError:
        device = "cpu"

    return TabPFNClassifier(device=device, n_estimators=N_ESTIMATORS)


# ---------------------------------------------------------------------------
# Context-management strategy factory — the plug-in point for ACSC / FIFO /
# RANDOM / LTM / BCM. Every StreamClassifier run selects exactly one; there is
# no silent default, so an unknown/unset CONTEXT_STRATEGY raises here rather
# than quietly running the wrong experiment.
# ---------------------------------------------------------------------------
def make_context_manager(strategy: str) -> ContextManager:
    """Instantiate the configured context-management strategy by name."""
    if strategy == 'FIFO':
        from FIFO import FIFO
        return FIFO(random_state=RANDOM_STATE)

    if strategy == 'RANDOM':
        from RandomBaseline import RandomBaseline
        return RandomBaseline(random_state=RANDOM_STATE)

    if strategy == 'ACSC':
        from ACSC import ClusterStructure
        return ClusterStructure(eps=ACSC_EPS, n_meetings=ACSC_N_MEETINGS,
                                max_age=ACSC_MAX_AGE, random_state=RANDOM_STATE)

    if strategy == 'LTM':
        from LTM import LTM
        return LTM(total_size=N_CONTEXT, short_ratio=LTM_SHORT_RATIO,
                  random_state=RANDOM_STATE)

    if strategy == 'BCM':
        from BCM import BCM
        return BCM(random_state=RANDOM_STATE)

    raise ValueError(
        f"Unknown CONTEXT_STRATEGY {strategy!r}; expected one of "
        "'ACSC', 'FIFO', 'RANDOM', 'LTM', 'BCM'."
    )


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------
class StreamClassifier:
    """Online classifier that selects a context set and defers to TabPFN.

    Context selection is fully delegated to a pluggable ``ContextManager``
    (ACSC / FIFO / RANDOM / LTM / BCM — see context_manager.py and
    make_context_manager()). StreamClassifier owns the flat (X, y) buffer of
    everything seen so far and hands it to the active strategy on every call;
    it has no built-in context policy or fallback of its own.
    """

    def __init__(self, n_context: int, random_state: int | None = None,
                 context_manager: ContextManager = None):
        if context_manager is None:
            raise ValueError(
                "StreamClassifier requires an explicit context_manager "
                "(no default context-selection strategy) -- pass one built "
                "via make_context_manager(CONTEXT_STRATEGY).")
        self.n_context = n_context
        self._rng = np.random.default_rng(random_state)

        # Flat buffer of all labelled points seen so far. This is the backing
        # store: strategies with their own indexed state (e.g. ACSC's cluster
        # structure) store GLOBAL INDICES into this buffer, so context
        # selection maps indices straight back to (X, y) here. The buffer and
        # any such state are appended to in the same order, keeping indices
        # aligned.
        self._X_seen: np.ndarray | None = None
        self._y_seen: np.ndarray | None = None

        # The active pluggable context-selection strategy.
        self._context_manager = context_manager

        # TabPFN is instantiated once and re-fit on each context. TabPFN's
        # "fit" is cheap (it just memorises the context), so reusing the
        # loaded model avoids repeatedly re-initialising weights on the GPU.
        self._clf = make_tabpfn()

        # Per-batch timing splits (seconds), refreshed by predict()/update().
        self.last_context_s = 0.0
        self.last_predict_s = 0.0
        self.last_update_s = 0.0

    # -- training ----------------------------------------------------------
    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """Initialise from the offline training set.

        Stores the initial labelled data and bootstraps the active strategy.
        """
        self._X_seen = np.asarray(X, dtype=float)
        self._y_seen = np.asarray(y)
        self._context_manager.init(self._X_seen, self._y_seen)

    # -- online update -----------------------------------------------------
    def update(self, X_batch: np.ndarray, y_batch) -> None:
        """Incorporate a newly revealed batch of (points, true-labels).

        The buffer maintenance below is shared by every strategy (some read
        it directly, others via their own indexed state); folding the batch
        into the active strategy is delegated after that.
        """
        t0 = time.perf_counter()

        X_batch = np.asarray(X_batch, dtype=float)
        if X_batch.ndim == 1:
            X_batch = X_batch.reshape(1, -1)
        y_batch = np.atleast_1d(np.asarray(y_batch))

        self._X_seen = np.vstack([self._X_seen, X_batch])
        self._y_seen = np.concatenate([self._y_seen, y_batch])

        # MUST append in the same order as the buffer above so any global
        # indices a strategy keeps (e.g. ACSC's cluster members) stay aligned.
        self._context_manager.update(X_batch, y_batch)

        self.last_update_s = time.perf_counter() - t0

    # -- context selection -------------------------------------------------
    def get_context(self, X_batch: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
        """Return one (X_context, y_context) for the whole incoming batch.

        Fully delegated to the active strategy, using the buffer state from
        *before* this batch was revealed. Output arrays are ready to hand
        straight to TabPFN.
        """
        n_seen = len(self._y_seen)
        size = min(self.n_context, n_seen)
        return self._context_manager.select_context(
            X_batch, size, self._X_seen, self._y_seen)

    # -- cluster diagnostics (ACSC-specific; None for other strategies) ----
    def cluster_purity(self):
        """Cluster-purity report for the active strategy, or None.

        Only meaningful for ACSC (a cluster-based strategy); every other
        strategy has no notion of clusters, so this returns None for them.
        Call it right after ``train`` to validate the training-phase
        clustering, or at any point in the stream.
        """
        from ACSC import ClusterStructure
        if not isinstance(self._context_manager, ClusterStructure):
            return None
        return self._context_manager.cluster_purity(self._y_seen)

    def print_cluster_purity(self, top=None):
        """Print the cluster-purity report (no-op message for non-ACSC strategies)."""
        from ACSC import ClusterStructure
        if not isinstance(self._context_manager, ClusterStructure):
            print("[info] Active context strategy has no cluster diagnostics.")
            return None
        return self._context_manager.print_purity_report(self._y_seen, top=top)

    # -- prediction --------------------------------------------------------
    def predict(self, X_batch: np.ndarray) -> np.ndarray:
        """Predict labels for a whole batch using one TabPFN fit/forward pass.

        Builds a single context for the batch, fits TabPFN once, and predicts
        all points in one call. Returns a 1-D array of predictions.
        """
        X_batch = np.asarray(X_batch, dtype=float)
        if X_batch.ndim == 1:
            X_batch = X_batch.reshape(1, -1)

        # One context for the entire batch (the cluster state before this batch).
        t0 = time.perf_counter()
        X_ctx, y_ctx = self.get_context(X_batch)
        t1 = time.perf_counter()
        self.last_context_s = t1 - t0

        # TabPFN (like any classifier) needs at least two classes to fit. If
        # the context is single-class, that class is the only possible answer.
        unique = np.unique(y_ctx)
        if unique.size < 2:
            y_hat = np.full(len(X_batch), unique[0])
        else:
            # Standard TabPFN usage: fit once on the context, predict the batch.
            self._clf.fit(X_ctx, y_ctx)
            y_hat = self._clf.predict(X_batch)
        self.last_predict_s = time.perf_counter() - t1
        return y_hat

    # -- cluster counts ----------------------------------------------------
    def cluster_counts(self):
        """Return (n_clusters, n_clusters_ge_min), or None for non-ACSC strategies.

        ``n_clusters_ge_min`` is how many clusters are at least MIN_CLUSTER_SIZE
        — i.e. the ones context selection actually considers (build_context
        filters the rest out).
        """
        from ACSC import ClusterStructure
        if not isinstance(self._context_manager, ClusterStructure):
            return None
        from context_selection import MIN_CLUSTER_SIZE
        return (self._context_manager.n_clusters(),
                self._context_manager.n_clusters_ge(MIN_CLUSTER_SIZE))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_stream(csv_path: str, n_train: int):
    """Load a CSV and split it into (X_train, y_train, X_stream, y_stream).

    The final column is treated as the class label. The first ``n_train`` rows
    form the training set; the rest form the stream.
    """
    header = 0 if CSV_HAS_HEADER else None
    df = pd.read_csv(csv_path, header=header)

    X = df.iloc[:, :-1].to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy()

    if n_train >= len(df):
        raise ValueError(
            f"n_train ({n_train}) must be smaller than the number of rows "
            f"({len(df)})."
        )

    X_train, y_train = X[:n_train], y[:n_train]
    X_stream, y_stream = X[n_train:], y[n_train:]
    return X_train, y_train, X_stream, y_stream


def make_synthetic_csv(path: str, n_rows: int = 1500, n_features: int = 8):
    """Write a small synthetic classification CSV so the script runs as-is.

    Only used when ``CSV_PATH`` does not exist — lets you smoke-test the whole
    pipeline before wiring in real data. Includes a mild distribution shift
    half-way through so the windowed metrics show some movement.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    n_classes = 3
    half = n_rows // 2

    def block(n, shift):
        centers = rng.normal(0, 4, size=(n_classes, n_features)) + shift
        labels = rng.integers(0, n_classes, size=n)
        feats = centers[labels] + rng.normal(0, 1.5, size=(n, n_features))
        return feats, labels

    X1, y1 = block(half, shift=0.0)
    X2, y2 = block(n_rows - half, shift=3.0)  # concept drift in the stream
    X = np.vstack([X1, X2])
    y = np.concatenate([y1, y2])

    cols = [f"f{i}" for i in range(n_features)] + ["label"]
    df = pd.DataFrame(np.column_stack([X, y]), columns=cols)
    df["label"] = df["label"].astype(int)
    df.to_csv(path, index=False)
    print(f"[info] Wrote synthetic dataset to {path} "
          f"({n_rows} rows, {n_features} features, {n_classes} classes).")


# ---------------------------------------------------------------------------
# Synthetic stream generation (River) — optional, only when DATA_SOURCE=='synthetic'
# ---------------------------------------------------------------------------
def _import_river_synth():
    """Import ``river.datasets.synth`` or raise a clear, actionable ImportError.

    River is an optional dependency used only for synthetic stream generation,
    so we import it lazily and tell the user exactly how to install it.
    """
    try:
        from river.datasets import synth
    except ImportError as exc:
        raise ImportError(
            "River is required for synthetic stream generation "
            "(DATA_SOURCE='synthetic') but is not installed.\n"
            "Install it with:\n\n    pip install river\n"
        ) from exc
    return synth


def recurring_stream(synth, drift_position, seed):
    """Custom recurring-drift generator (not a River built-in).

    Alternates between two SEA concepts (``variant=0`` and ``variant=2``) every
    ``drift_position`` points and cycles indefinitely:
    concept_0 -> concept_1 -> concept_0 -> concept_1 -> ...  Because old concepts
    reappear, this simulates *recurring* drift. Yields ``(x, y)`` tuples exactly
    like a River generator, so it drops straight into ``generate_stream``.
    """
    if drift_position is None:
        drift_position = 5000  # default segment length when not configured

    # Two long-lived concept iterators; switching back resumes the same concept
    # distribution (not a fresh restart), which is what "recurring" means here.
    concepts = [synth.SEA(variant=0, seed=seed), synth.SEA(variant=2, seed=seed)]
    iterators = [iter(c) for c in concepts]

    idx = 0          # index of the currently active concept (0 or 1)
    count = 0        # points emitted from the current concept segment
    while True:
        x, y = next(iterators[idx])
        yield x, y
        count += 1
        if count >= drift_position:
            count = 0
            idx = 1 - idx  # flip to the other concept


def _concept_drift(synth, stream, drift_stream):
    """Join two pure concepts into one drifting stream via ConceptDriftStream.

    ``SYNTH_DRIFT_POSITION`` is interpreted as STREAM-RELATIVE: it counts from
    the start of the evaluated stream, so position 500 puts the switch at stream
    point 500 regardless of N_TRAIN. We add N_TRAIN here because River counts
    from sample 0 of the full generation (which includes the training rows that
    are split off before streaming). ``SYNTH_DRIFT_SPEED`` maps to the transition
    ``width`` in SAMPLES (not a fraction — that is the Hyperplane convention):
    smaller = more abrupt, larger = more gradual. ``None`` leaves River's default
    width. Used by SEA and STAGGER, whose drift comes from switching concepts
    (unlike Hyperplane's continuous mag_change).

    River's transition is a sigmoid ``1/(1+exp(-4*(i-pos)/width))``; ``width=0``
    divides by zero and a tiny width overflows ``exp`` far from the drift point.
    So we round the requested width to an int and clamp it to a value that stays
    numerically safe for the full generation length, warning if we had to.
    """
    position = N_TRAIN + SYNTH_DRIFT_POSITION  # stream-relative -> absolute
    kwargs = {
        "stream": stream,
        "drift_stream": drift_stream,
        "seed": SYNTH_SEED,
        "position": position,
    }
    if SYNTH_DRIFT_SPEED is not None:
        # Smallest width that keeps |4*(i-pos)/width| <= 700 (exp() limit) over
        # the whole run, so River's sigmoid never overflows or divides by zero.
        max_dist = max(position, SYNTH_N_SAMPLES - position)
        safe_min = max(1, int(np.ceil(4.0 * max_dist / 700.0)))
        width = int(round(SYNTH_DRIFT_SPEED))
        if width < safe_min:
            print(f"[warn] SYNTH_DRIFT_SPEED={SYNTH_DRIFT_SPEED} -> width {width} "
                  f"is too small/abrupt for a {SYNTH_N_SAMPLES}-sample stream "
                  f"(SEA/STAGGER width is in SAMPLES, not a [0,1] fraction). "
                  f"Clamping width to {safe_min} to avoid a River sigmoid "
                  f"overflow/zero-division.")
            width = safe_min
        kwargs["width"] = width
    return synth.ConceptDriftStream(**kwargs)


def make_synthetic_generator():
    """Build the configured River (or recurring) generator from SYNTH_* config.

    Returns an object yielding ``(x, y)`` pairs (River generators and the custom
    recurring generator both satisfy this), ready for ``generate_stream``.
    """
    synth = _import_river_synth()
    name = SYNTH_STREAM

    if name == 'SEA':
        # variant selects the concept (decision threshold). Force clean labels
        # (noise=0.0). Stationary on variant 0 unless SYNTH_DRIFT_POSITION is
        # set, in which case the concept drifts 0 -> 2 via ConceptDriftStream.
        base = synth.SEA(variant=0, noise=0.0, seed=SYNTH_SEED)
        if SYNTH_DRIFT_POSITION is None:
            return base
        drift = synth.SEA(variant=3, noise=0.0, seed=SYNTH_SEED)
        return _concept_drift(synth, base, drift)

    if name == 'STAGGER':
        # STAGGER has no noise parameter (always clean). Stationary on
        # classification_function 0 unless SYNTH_DRIFT_POSITION is set, in which
        # case the concept drifts 0 -> 2 via ConceptDriftStream.
        base = synth.STAGGER(classification_function=0, seed=SYNTH_SEED)
        if SYNTH_DRIFT_POSITION is None:
            return base
        drift = synth.STAGGER(classification_function=2, seed=SYNTH_SEED)
        return _concept_drift(synth, base, drift)

    if name == 'Hyperplane':
        # mag_change is the per-example weight step size that drives drift; River
        # defaults it to 0.0 (stationary), so route SYNTH_DRIFT_SPEED to it.
        # noise_percentage defaults to 0.05 in River — force clean labels.
        kwargs = {"seed": SYNTH_SEED, "noise_percentage": 0.0}
        if SYNTH_DRIFT_SPEED is not None:
            kwargs["mag_change"] = SYNTH_DRIFT_SPEED
        return synth.Hyperplane(**kwargs)

    if name == 'RandomRBF':
        # Plain RandomRBF is STATIONARY (no drift param). Use RandomRBFDrift,
        # whose change_speed moves centroids per sample. SYNTH_DRIFT_SPEED routes
        # to change_speed (0.0 = stationary, ~0.001 gradual, ~0.1+ fast). All 50
        # centroids drift by default (n_drift_centroids defaults to n_centroids).
        change_speed = 0.0 if SYNTH_DRIFT_SPEED is None else float(SYNTH_DRIFT_SPEED)
        return synth.RandomRBFDrift(seed_model=SYNTH_SEED, seed_sample=SYNTH_SEED,
                                    change_speed=change_speed)

    if name == 'Recurring':
        return recurring_stream(synth, SYNTH_DRIFT_POSITION, SYNTH_SEED)

    raise ValueError(
        f"Unknown SYNTH_STREAM {name!r}; expected one of "
        "'SEA', 'STAGGER', 'Hyperplane', 'RandomRBF', 'Recurring'."
    )


def generate_stream(generator, n_samples):
    """Materialise ``n_samples`` points from a River-style generator as numpy.

    River generators yield ``(x, y)`` where ``x`` is a dict of named features.
    We fix the feature ordering from the first sample's keys and reuse it for
    every row, so the resulting matrix has consistent columns. Returns
    ``(X, y)`` as numpy arrays.
    """
    xs, ys = [], []
    feature_order = None
    for i, (x, y) in enumerate(generator):
        if i >= n_samples:
            break
        if feature_order is None:
            feature_order = list(x.keys())  # consistent column ordering
        xs.append([x[k] for k in feature_order])
        ys.append(y)

    X = np.asarray(xs, dtype=float)
    y = np.asarray(ys)
    return X, y


def load_data(source: str):
    """Load (X_train, y_train, X_stream, y_stream) from the configured source.

    Regardless of ``source`` the return is four numpy arrays, so the rest of the
    scaffolding (StreamClassifier, batch loop, evaluation, plotting) is entirely
    source-agnostic and unchanged.

    - ``'csv'``: read ``CSV_PATH`` and split first ``N_TRAIN`` rows / remainder
      (identical to the original behaviour).
    - ``'synthetic'``: generate ``SYNTH_N_SAMPLES`` points from the selected
      River generator, then split first ``N_TRAIN`` / remainder the same way.
    """
    if source == 'csv':
        # Create a synthetic CSV on first run so the pipeline is testable
        # immediately. Delete it (or point CSV_PATH elsewhere) to use your own.
        if not os.path.exists(CSV_PATH):
            print(f"[warn] {CSV_PATH} not found — generating a synthetic dataset.")
            make_synthetic_csv(CSV_PATH)
        return load_stream(CSV_PATH, N_TRAIN)

    if source == 'synthetic':
        generator = make_synthetic_generator()
        X, y = generate_stream(generator, SYNTH_N_SAMPLES)
        if N_TRAIN >= len(y):
            raise ValueError(
                f"N_TRAIN ({N_TRAIN}) must be smaller than SYNTH_N_SAMPLES "
                f"({len(y)})."
            )
        X_train, y_train = X[:N_TRAIN], y[:N_TRAIN]
        X_stream, y_stream = X[N_TRAIN:], y[N_TRAIN:]
        return X_train, y_train, X_stream, y_stream

    raise ValueError(
        f"Unknown DATA_SOURCE {source!r}; expected 'csv' or 'synthetic'."
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, labels=None) -> dict:
    """Compute the tracked metrics for a set of (true, predicted) labels.

    ``labels`` is the full set of known classes. Passing it keeps the macro
    averages consistent across windows and silences sklearn's "only one label
    present" warnings that occur early in the stream or in single-class windows.
    """
    acc = accuracy_score(y_true, y_pred)

    # Kappa is undefined when only one class is present in the sample; coerce
    # those cases to 0.0 rather than nan so the series plots cleanly.
    # Single-class samples (early stream / single-class windows) make kappa
    # undefined; treat those as 0.0 and silence the expected warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        try:
            kappa = cohen_kappa_score(y_true, y_pred, labels=labels,
                                      replace_undefined_by=0.0)
        except TypeError:
            # Older sklearn without replace_undefined_by — fall back gracefully.
            kappa = cohen_kappa_score(y_true, y_pred, labels=labels)
    if np.isnan(kappa):
        kappa = 0.0

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": acc,
        "kappa": kappa,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ---------------------------------------------------------------------------
# Prequential evaluation
# ---------------------------------------------------------------------------
def run_prequential(clf: StreamClassifier, X_stream, y_stream, window_size: int,
                    batch_size: int, labels=None):
    """Batched, interleaved test-then-train evaluation over the stream.

    The stream is processed in batches of ``batch_size`` points (the final batch
    may be smaller). For each batch we predict-then-update: one context, one
    TabPFN fit, one forward pass for the whole batch, then a single update.

    Each batch's predictions are appended as a block to the running record, so
    cumulative and windowed (per-point) metrics still work; they are recorded
    once per batch. ``labels`` is the full set of known classes, passed through
    for consistent macro averaging. Returns the per-batch metric series plus the
    raw prediction log.
    """
    y_true_all: list = []
    y_pred_all: list = []
    win_true: deque = deque(maxlen=window_size)
    win_pred: deque = deque(maxlen=window_size)

    cumulative = {m: [] for m in METRIC_NAMES}
    windowed = {m: [] for m in METRIC_NAMES}
    logged_batches: list = []   # batch numbers actually recorded (plot x-axis)

    # Rows for the results CSV / on-screen table — one row per *logged* batch
    # (see LOG_EVERY), columns matching CSV_COLUMNS below.
    rows: list = []

    # Stream length: the full stream, optionally capped by MAX_STREAM for quick
    # tests. (Never index past the actual data, or TabPFN gets an empty batch.)
    n = len(y_stream)
    if MAX_STREAM is not None:
        n = min(n, MAX_STREAM)
    n_batches = (n + batch_size - 1) // batch_size  # ceil — last batch may be partial
    log_every = max(1, LOG_EVERY)
    print(f"[info] Streaming {n} points in {n_batches} batches of up to "
          f"{batch_size} (window size = {window_size} points; "
          f"logging every {log_every} batch(es)).")

    # On-screen header — same columns as the CSV.
    print(f"  {'batch':>6} {'n_clust':>8} {'>min':>6} {'mean_purity':>12} "
          f"{'cum_acc':>9} {'win_acc':>9}")

    for b, start in enumerate(range(0, n, batch_size), start=1):
        end = min(start + batch_size, n)            # clip the final partial batch
        X_batch = X_stream[start:end]
        y_batch = y_stream[start:end]

        # --- TEST: one context, one fit, one forward pass for the batch ---
        y_hat = clf.predict(X_batch)

        # Append the batch's results as a block to the running records. These
        # run EVERY batch (cumulative/window metrics depend on the full history),
        # but the metrics are only computed and recorded on logged batches.
        y_true_all.extend(y_batch)
        y_pred_all.extend(y_hat)
        win_true.extend(y_batch)
        win_pred.extend(y_hat)

        # --- TRAIN: reveal the true labels and update with the batch ------
        clf.update(X_batch, y_batch)

        # --- Per-batch timing printout (every batch, independent of LOG_EVERY) ---
        # "evaluation" here is this batch's own metrics (cheap, O(batch_size)),
        # not the throttled cumulative/windowed recompute below.
        t_eval0 = time.perf_counter()
        compute_metrics(y_batch, y_hat, labels=labels)
        eval_s = time.perf_counter() - t_eval0
        print(f"  [timing] batch {b:>5}: clustering={clf.last_update_s:8.4f}s | "
              f"context={clf.last_context_s:8.4f}s | "
              f"predict={clf.last_predict_s:8.4f}s | "
              f"eval={eval_s:8.4f}s")

        # Only compute metrics / cluster diagnostics and emit output every
        # LOG_EVERY batches (plus the final batch). On long streams this skips
        # the O(n) cumulative recompute and the purity scan on most batches.
        if b % log_every != 0 and b != n_batches:
            continue

        # Cumulative metrics over everything seen so far, and windowed metrics
        # over the most recent `window_size` points.
        cm = compute_metrics(y_true_all, y_pred_all, labels=labels)
        wm = compute_metrics(list(win_true), list(win_pred), labels=labels)
        for m in METRIC_NAMES:
            cumulative[m].append(cm[m])
            windowed[m].append(wm[m])
        logged_batches.append(b)

        # Cluster diagnostics AFTER this update. None when ACSC is disabled —
        # those columns are then left blank in the CSV / shown as '-' on screen.
        counts = clf.cluster_counts()              # (n_clusters, n_clusters_ge_min) or None
        report = clf.cluster_purity()              # dict with 'mean_purity' or None
        n_clusters = counts[0] if counts is not None else None
        n_ge_min = counts[1] if counts is not None else None
        mean_purity = report["mean_purity"] if report is not None else None

        rows.append({
            "batch_number": b,
            "num_clusters": n_clusters,
            "clusters_gt_min_size": n_ge_min,
            "mean_cluster_purity": mean_purity,
            "cum_accuracy": cm["accuracy"],
            "window_accuracy": wm["accuracy"],
        })

        # Per-logged-batch printout (same columns as the CSV).
        nc = "-" if n_clusters is None else f"{n_clusters}"
        ng = "-" if n_ge_min is None else f"{n_ge_min}"
        mp = "-" if mean_purity is None else f"{mean_purity:.4f}"
        print(f"  {b:>6} {nc:>8} {ng:>6} {mp:>12} "
              f"{cm['accuracy']:>9.4f} {wm['accuracy']:>9.4f}")

    # Write the per-batch results table to CSV after the run. Coerce explicit
    # numeric dtypes so spreadsheets read numbers, not text: nullable Int64 for
    # the count columns (blank, not 0/text, when ACSC is off) and rounded floats
    # for the metrics (no 0.814285714... tails).
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    int_cols = ["batch_number", "num_clusters", "clusters_gt_min_size"]
    float_cols = ["mean_cluster_purity", "cum_accuracy", "window_accuracy"]
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in float_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").round(4)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"[info] Wrote per-batch results ({len(rows)} rows) to {RESULTS_CSV}")

    return {
        "cumulative": cumulative,
        "windowed": windowed,
        "logged_batches": logged_batches,
        "y_true": np.asarray(y_true_all),
        "y_pred": np.asarray(y_pred_all),
        "n_batches": n_batches,
        "rows": rows,
    }


def print_summary(results: dict, labels=None):
    """Print final cumulative metrics over the whole stream."""
    final = compute_metrics(results["y_true"], results["y_pred"], labels=labels)
    n = len(results["y_true"])
    print("\n" + "=" * 60)
    print("Prequential summary (cumulative over full stream)")
    print("=" * 60)
    print(f"Stream points evaluated : {n}")
    for m in METRIC_NAMES:
        print(f"{m.capitalize():<10}: {final[m]:.4f}")
    print("=" * 60)


def plot_metrics(results: dict, window_size: int, save_path: str):
    """Plot cumulative vs windowed metric series over batches."""
    cumulative = results["cumulative"]
    windowed = results["windowed"]
    # x-axis is the batch number of each logged point (may be sparse if
    # LOG_EVERY > 1); fall back to a dense range for older result dicts.
    steps = results.get("logged_batches")
    if not steps:
        steps = list(range(1, len(cumulative[METRIC_NAMES[0]]) + 1))

    n_metrics = len(METRIC_NAMES)
    ncols = 2
    nrows = (n_metrics + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.2 * nrows),
                             squeeze=False)
    axes_flat = axes.ravel()

    for ax, m in zip(axes_flat, METRIC_NAMES):
        ax.plot(steps, cumulative[m], label="cumulative", linewidth=1.3)
        ax.plot(steps, windowed[m], label=f"window ({window_size} pts)",
                linewidth=1.0, alpha=0.8)
        ax.set_title(m.capitalize())
        ax.set_xlabel("batch")
        ax.set_ylabel(m)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    # Hide any unused subplot axes.
    for ax in axes_flat[n_metrics:]:
        ax.set_visible(False)

    fig.suptitle("Prequential metrics over batches", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(save_path, dpi=120)
    print(f"[info] Saved metrics plot to {save_path}")

    # Only pop up a window with an interactive backend (e.g. when run from an
    # IDE or a normal terminal); skip under headless backends like Agg.
    if not plt.get_backend().lower().startswith("agg"):
        plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    # Self-documenting run header — confirm where the data comes from and the
    # key parameters, so a run's log identifies its own configuration.
    if DATA_SOURCE == 'synthetic':
        print(f"[run] DATA_SOURCE=synthetic | SYNTH_STREAM={SYNTH_STREAM} | "
              f"SYNTH_N_SAMPLES={SYNTH_N_SAMPLES} | "
              f"drift_position={SYNTH_DRIFT_POSITION} | "
              f"drift_speed={SYNTH_DRIFT_SPEED} | seed={SYNTH_SEED} | "
              f"N_TRAIN={N_TRAIN} | BATCH_SIZE={BATCH_SIZE} | "
              f"CONTEXT_STRATEGY={CONTEXT_STRATEGY}")
    else:
        print(f"[run] DATA_SOURCE=csv | CSV_PATH={CSV_PATH} | "
              f"N_TRAIN={N_TRAIN} | BATCH_SIZE={BATCH_SIZE} | "
              f"CONTEXT_STRATEGY={CONTEXT_STRATEGY}")

    # Load training + stream data from the configured source (csv or synthetic).
    X_train, y_train, X_stream, y_stream = load_data(DATA_SOURCE)

    # Optional cap on stream length for quick test runs.
    if MAX_STREAM is not None:
        X_stream, y_stream = X_stream[:MAX_STREAM], y_stream[:MAX_STREAM]

    src_desc = (f"synthetic {SYNTH_STREAM}" if DATA_SOURCE == 'synthetic'
                else CSV_PATH)
    print(f"[info] Loaded {len(y_train)} training rows and "
          f"{len(y_stream)} stream rows from {src_desc}.")

    # Full set of known classes — keeps macro metrics consistent across windows.
    labels = np.unique(np.concatenate([y_train, y_stream]))

    # Build the configured context-selection strategy (fails loudly on an
    # unknown/unset CONTEXT_STRATEGY -- see make_context_manager).
    context_manager = make_context_manager(CONTEXT_STRATEGY)
    print(f"[info] Context strategy: {CONTEXT_STRATEGY}")

    clf = StreamClassifier(n_context=N_CONTEXT, random_state=RANDOM_STATE,
                           context_manager=context_manager)

    clf.train(X_train, y_train)
    clf.print_cluster_purity()
    results = run_prequential(clf, X_stream, y_stream, WINDOW_SIZE, BATCH_SIZE,labels=labels)
    clf.print_cluster_purity()

    print_summary(results, labels=labels)
   # plot_metrics(results, WINDOW_SIZE, PLOT_PATH)


if __name__ == "__main__":
    main()
