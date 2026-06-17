# TabPFN Stream Classification — Project Status

_Last updated: 2026-06-17_

A handoff/status doc so we can pick up exactly where we left off. Read this
first next session.

**Repo:** https://github.com/FahyConor/StreamLTM.git — `main` is the baseline;
`timeWeighted` adds recency-weighted context selection (§5). `.venv/`, the
cloned `TabPFN/`, and `Data/` are gitignored (datasets are local only; some
exceed GitHub's file-size limit).

---

## 1. Goal

Build a **stream classification framework** that uses **TabPFN** as the
classifier, with a pluggable context-selection strategy (the "ACSC" cluster
structure). Evaluate it prequentially (test-then-train) on data streams and
track/plot metrics over time.

The long-term idea: replace the current naive random context selection with an
**ACSC** (adaptive cluster-based) strategy that picks the most relevant points
to hand TabPFN as in-context examples for each arriving batch.

---

## 2. Environment (DONE — fully working)

| Component | State |
|-----------|-------|
| GPU | NVIDIA RTX 3050 (8 GB, Ampere, sm_86), driver 591.86 (CUDA 13.1 capable) |
| Repo | Cloned to `.\TabPFN` from https://github.com/PriorLabs/TabPFN.git |
| venv | `.\.venv` — **Python 3.11.1** (system default 3.14 has NO torch/tabpfn wheels — do not use it) |
| PyTorch | `torch 2.12.0+cu130`, `torch.cuda.is_available() == True` |
| TabPFN | `tabpfn` 8.0.4, editable install |
| matplotlib | Installed separately (NOT a TabPFN dependency) |
| River | `river` 0.25.0 — optional, only for synthetic stream generation (`pip install river`) |

### Key setup gotchas (already solved, but remember them)
- **PyPI torch on Windows is CPU-only.** The CUDA build came from
  `pip install "torch==2.12.0" --index-url https://download.pytorch.org/whl/cu130`.
  (The `cu128` index only goes up to torch 2.11.0; we needed `cu130` for 2.12.0.)
- **`tabpfn[dev]` extra does not exist** in 8.0.4 — pip warns and ignores it; base install is fine.
- **TabPFN license gate:** TabPFN 8.x needs a one-time PriorLabs license
  acceptance before downloading model weights. Solved by setting the
  `TABPFN_TOKEN` env var (User scope). **An already-open shell won't inherit a
  freshly-set User env var** — pull it explicitly:
  ```powershell
  $env:TABPFN_TOKEN = [Environment]::GetEnvironmentVariable("TABPFN_TOKEN","User")
  ```

### How to run anything in the venv
```powershell
$env:TABPFN_TOKEN = [Environment]::GetEnvironmentVariable("TABPFN_TOKEN","User")
E:\DataStream\TabPFN_experiment\.venv\Scripts\python.exe <script.py>
```
In VS Code: select the `.venv` interpreter (`.vscode/settings.json` already
points the workspace at it) and just hit Run.

---

## 3. Files

| File | Purpose |
|------|---------|
| `stream_classifier.py` | **Main scaffold** — the framework (see §4). Wires in ACSC. Now loads from CSV **or** synthetic River streams (see §4.1). |
| `ACSC.py` | **`ClusterStructure`** + `FeatureScaler` + `_ClusterView` adapter (see §5). |
| `context_selection.py` | **`build_context(clusters, n)`** — the purity-based sampling policy (see §5). |
| `Cluster.py` | `Cluster` data structure: scale-aware similarity, centroid, age-out. |
| `MicroCluster.py` | CF-style point summary (N, LS, SS, member indices). |
| `test_cluster_structure.py` | Unit tests for ACSC (no TabPFN needed). Run with venv python. |
| `test_context_selection.py` | Unit tests for `build_context` against a mock cluster (no TabPFN). |
| `run_e2e_test.py` | Short end-to-end smoke test on NOAA (loads TabPFN). |
| `smoke_test.py` | GPU smoke test on sklearn breast-cancer; asserts inference ran on GPU. PASSED (ROC AUC 0.9975, Acc 0.9790). |
| `stream_metrics.png` | Output plot from the last run (NOAA, batched, over batches). |
| `data.csv` | Leftover **synthetic** 350-row demo file from testing. Safe to delete. |
| `Data/*.csv` | Datasets: NOAA (8 feats, no header), Elec, ForestCoverType, Meter (~96 feats), PokerHand, Posture, Rialto. `CSV_PATH` selects one. |
| `.vscode/settings.json` | Points VS Code at the venv + forwards `TABPFN_TOKEN`. |

---

## 4. What the scaffold does (`stream_classifier.py`) — DONE

**Now BATCH-BASED** (updated 2026-06-03). The stream is processed in batches of
`BATCH_SIZE`, not point-by-point — one context, one TabPFN fit, one forward pass
per batch. This is what makes a full NOAA run feasible.

- **Config block at top:** `CSV_PATH`, `CSV_HAS_HEADER`, `N_TRAIN`,
  `N_CONTEXT`, **`BATCH_SIZE`**, `WINDOW_SIZE`, `DEVICE`, `RANDOM_STATE`,
  `PLOT_PATH`, `MAX_STREAM`, plus the **ACSC settings** (`USE_ACSC`, `ACSC_EPS`,
  `ACSC_N_MEETINGS`, `ACSC_MAX_AGE`).
- **Data loading** (`load_stream`): final CSV column = label; first `N_TRAIN`
  rows = training set; rest = stream. Falls back to a generated synthetic
  `data.csv` only if `CSV_PATH` is missing.
- **`StreamClassifier`** — the ACSC stubs are now **wired** (see §5):
  - `train(X, y)` — stores buffer; bootstraps the cluster structure (`init`).
  - `update(X_batch, y_batch)` — appends the batch to buffer; folds it into the
    clusters and ages out stale micro-clusters.
  - `get_context(X_batch=None)` — ACSC: delegates to the cluster structure,
    which returns `(X, y)` from `build_context` (purity-based, see §5).
    Baseline (`USE_ACSC=False`): random `N_CONTEXT` sample.
  - `predict(X_batch)` — `get_context` → fit TabPFN once → predict the whole
    batch in one forward pass. Guards the single-class-context case. Records
    `last_context_s` / `last_predict_s` timing splits.
  - `cluster_purity()` / `print_cluster_purity(top=N)` — clustering diagnostics.
  - `cluster_counts()` — `(n_clusters, n_clusters >= MIN_CLUSTER_SIZE)` or None.
- **TabPFN behind `make_tabpfn()` factory** (easy to swap/version); instantiated
  once, re-fit per **batch**; auto-falls back to CPU if CUDA unavailable.
- **Prequential evaluation** (`run_prequential(..., batch_size, ...)`):
  predict-then-update per batch. Each batch's predictions are appended as a
  **block** to the running record, so cumulative and sliding-window (per-point)
  metrics still work; metrics are recorded once per batch. Handles a partial
  final batch via `min(start+batch_size, n)`.
  - **No leakage (verified):** order is `predict` → evaluate → `update`. The
    context is drawn from `_X_seen`/`_y_seen` + clusters, which receive the
    current batch only in `update()` (after predict). The batch's true labels
    never reach the model before prediction; passing `X_batch` *features* into
    selection is fine (and the purity policy ignores them anyway). The scaler is
    frozen on the training set, so normalisation carries no future info either.
  - **Per-batch results → CSV + screen** (added 2026-06-15, replaces the old
    timing instrumentation, which was **removed** — no more `ctx/pred/upd`
    timing). Each logged batch records six columns to `RESULTS_CSV`
    (`stream_results.csv`) and an aligned on-screen table with the same headings:
    `batch_number, num_clusters, clusters_gt_min_size, mean_cluster_purity,
    cum_accuracy, window_accuracy`. The CSV is written with explicit numeric
    dtypes (nullable `Int64` counts, floats rounded to 4 dp) so spreadsheets read
    numbers, not text. Cluster columns are **blank** when ACSC is off.
  - **`LOG_EVERY` throttle** (added 2026-06-15): record/print a row every N
    batches (1 = every batch; use 25–50 on long streams). The **final batch is
    always logged**. Crucially this only thins *when* the curve is sampled —
    `y_true_all`/`y_pred_all` and the window deque are extended **every** batch,
    so each logged `cum_accuracy`/`window_accuracy` is a true running value over
    all points (skipped batches included). As a bonus, the O(n) cumulative
    recompute and the purity scan now run only on logged batches (big speedup on
    long streams). `plot_metrics` uses a `logged_batches` x-axis so sparse series
    plot correctly. `print_summary` always uses the full stream.
- **Summary + plot**: prints final cumulative metrics; plots all 5 metrics with
  **batch number on the x-axis** (saved to `PLOT_PATH`).

### Verified
- Synthetic (point-by-point, earlier): Acc 0.968, Kappa 0.952.
- **NOAA, batched (2026-06-03):** 18,058 stream points → 362 batches, full run on
  GPU, exit 0. **Acc 0.788, Kappa 0.476, Precision 0.762, Recall 0.723, F1 0.736.**
  Plot renders over batches; cumulative smooth, windowed jittery as expected.
- Removed an earlier temporary `n = 400` debug cap on the stream — full stream
  now runs (batching makes it fast enough). Re-add a cap if you want quick tests.

---

## 4.1 Data source: CSV or synthetic River streams — DONE (2026-06-11)

The scaffold can now generate a synthetic stream with **River** instead of
reading a CSV. Everything downstream is source-agnostic: both paths return
`(X_train, y_train, X_stream, y_stream)` as numpy arrays, so `StreamClassifier`,
the batch loop, evaluation, and plotting are **completely unchanged**.

- **Config (top of file):** `DATA_SOURCE` = `'csv'` (default) or `'synthetic'`,
  plus `SYNTH_STREAM`, `SYNTH_N_SAMPLES`, `SYNTH_DRIFT_POSITION`,
  `SYNTH_DRIFT_SPEED`, `SYNTH_SEED`.
- **`load_data(source)`** — the dispatcher. `'csv'` calls the original
  `load_stream` verbatim (incl. the auto-generate-CSV-on-first-run fallback);
  `'synthetic'` generates `SYNTH_N_SAMPLES` points and splits first `N_TRAIN` /
  remainder the same way.
- **Generators** (`make_synthetic_generator`) — drift wiring overhauled
  2026-06-13/15. Several generators were silently **stationary** before (no
  config value would have made them drift); all now drift correctly and are
  forced clean (no label noise):
  - **`SEA`** / **`STAGGER`** — abrupt concept switch via `ConceptDriftStream`.
    Base concept (SEA `variant=0` / STAGGER `function=0`) drifts to a second
    concept (SEA `variant=3`, STAGGER `function=2`). `SYNTH_DRIFT_POSITION` is
    **stream-relative** (we add `N_TRAIN` internally so it counts from the start
    of the *evaluated* stream); `None` = stationary. `SYNTH_DRIFT_SPEED` = the
    transition `width` **in samples** (rounded; clamped up to a safe minimum to
    avoid River's sigmoid overflow/zero-division on tiny widths). SEA is **mild**
    (variant 0→3 relabels ~13%); STAGGER is **drastic** (~50%+ → big dip).
  - **`Hyperplane`** — continuous drift. `SYNTH_DRIFT_SPEED → mag_change`
    (float in `[0,1]`; ~0.001 gradual, ~0.01–0.1 fast). `SYNTH_DRIFT_POSITION`
    ignored. `noise_percentage` forced to 0 (River defaults it to 0.05!).
  - **`RandomRBF`** — now uses **`RandomRBFDrift`** (plain `RandomRBF` is
    stationary). `SYNTH_DRIFT_SPEED → change_speed` (float; ~0.001–0.5). Hard,
    non-linear boundary (50 drifting centroids). `SYNTH_DRIFT_POSITION` ignored.
  - **`Recurring`** (`recurring_stream`) — custom, unchanged: alternates SEA
    `variant=0` ↔ `variant=2` every `SYNTH_DRIFT_POSITION` points (absolute,
    incl. training), cycling so old concepts reappear. `SYNTH_DRIFT_SPEED` unused.
  - ⚠️ **`SYNTH_DRIFT_SPEED` is overloaded**: *samples* for SEA/STAGGER but a
    *[0,1]-ish float* for Hyperplane/RBF — reset it when switching stream type.
    (Leftover `10` will crash Hyperplane: `mag_change` must be ≤ 1.)
  - **Drift cheat-sheet:** abrupt (dip) → STAGGER (`POSITION` 200–800,
    `SPEED`/width 10–200). Continuous (gradual decline, no dip) → Hyperplane
    (`SPEED` 0.001–0.1) / RandomRBF (`SPEED` 0.001–0.5). For Hyperplane/RBF only
    the speed needs tuning; other params left at sensible River defaults.
- **`generate_stream(generator, n_samples)`** — iterates the River generator,
  fixes feature order from the first sample's dict keys, returns `(X, y)` numpy
  arrays. Works for both River datasets and the custom recurring generator.
- **River optional:** imported lazily (`_import_river_synth`); if missing it
  raises a clear `ImportError` pointing at `pip install river`. CSV mode needs
  no River.
- **Self-documenting:** a `[run] DATA_SOURCE=... | ...` header prints the source
  and key params at the start of every run.

### Verified (2026-06-11)
- Missing-River path raises the clear ImportError. ✓
- All five generators produce correct-shape numpy arrays via `generate_stream`;
  constructor calls match River 0.25.0 signatures. ✓
- Full end-to-end run on a synthetic SEA stream through TabPFN (Acc 0.98 on a
  short smoke slice). ✓

⚠️ **Pre-existing caveat unchanged:** the module-level `n = 2000` still
hard-caps stream length in `run_prequential` regardless of source — so a
synthetic run with `SYNTH_N_SAMPLES=20000` still only evaluates 2000 stream
points until that debug cap is removed.

---

## 5. The ACSC plug-in points — v1 DONE (2026-06-08)

The three stubs are now wired to a real `ClusterStructure` (phase-1 only).
Toggle with `USE_ACSC` in `stream_classifier.py`; `USE_ACSC=False` restores the
random-sampling baseline.

- **`ACSC.py`** — rewritten from the old run-at-import script into a stateful
  `ClusterStructure` class: `init(X, y)` / `update(X_batch, y_batch)` /
  `select_context(X_batch, n, X_all, y_all)`, plus a frozen `FeatureScaler` and
  a `_ClusterView` adapter. No more globals, hard-coded paths, or `ReadWrite`
  import. **Phase-2 (ant pick/drop) left out.**
- **`context_selection.py`** — `build_context(clusters, n)`, the sampling policy
  (see subsection below). Standalone, numpy-only, unit-tested without TabPFN.
- **`Cluster.py`** — stripped to the data-structure core; distance is now
  scale-aware (takes a scaler) and `remove_old` does streaming age-out. Phase-2
  / pheromone `paths` removed.
- **`MicroCluster.py`** — `getRadius` bug fixed (it used to return after dim 0).

Key design choices (see module docstrings):
- **Normalisation:** frozen **min-max** fit on the training set only (no leakage,
  consistent coordinate system across time). Min-max not z-score because the
  similarity metric and `eps` are calibrated for `[0,1]`. Stream points are
  clipped into `[0,1]`.
- **Similarity is sqrt-d normalised** (added 2026-06-08): `Cluster.similarity` =
  `1 - euclidean / sqrt(d)` = `1 - RMS-per-feature-difference`, bounded in
  `[0,1]` **regardless of dimensionality**. This makes one `eps` portable across
  datasets of very different width (NOAA d=8 vs Meter d~96); without it distances
  grow like sqrt(d) and a fixed eps means a different neighbourhood per dataset.
  `select_context` uses the same metric as cluster formation.
- **Members = global indices** into the classifier's `_X_seen/_y_seen` buffer;
  cluster *formation* stays label-agnostic — **labels are NOT used to form
  clusters**. The classifier appends to its buffer and the cluster structure in
  the same order, keeping indices aligned.
- **Selection is purity-based, not location-aware** (changed 2026-06-10).
  `ClusterStructure.select_context` builds a `_ClusterView` per live cluster
  (exposing `size`/`purity`/`buffer`/`sample`, materialised from member indices
  + the shared buffers) and delegates to `build_context`. The earlier
  nearest-cluster heuristic and the `get_context` top-up / label-diversity logic
  were **removed** — `build_context` now owns the whole construction. NOTE:
  labels now enter *selection* (purity weighting), though not *formation*; and
  `X_batch` is currently unused by the policy.
- **Baseline toggle:** `USE_ACSC=False` early-returns the original
  random-sampling `get_context` and skips the cluster fold-in in `update`, so it
  is a clean A/B baseline (verified identical to pre-ACSC behaviour).

### `build_context(clusters, context_size, current_batch_idx)` — the sampling policy
Standalone, numpy-only (`context_selection.py`). Params: `MIN_CLUSTER_SIZE = 3`,
`TOKEN_SIZE` (now 5), plus the recency params below. Steps: (1) drop clusters
smaller than MIN_CLUSTER_SIZE; (2) split into pure (`purity == 1.0`) vs impure;
(3) token-sample `TOKEN_SIZE` from each pure cluster; (4) proportionally sample
impure clusters by **recency-weighted** impurity mass `size*(1-purity)*recency`
(see below); (5) top up any shortfall from the largest impure clusters by
**recency-weighted size** (de-duplicated); (6) fallback — if still short, take
every point from every meaningful cluster; then **trim to exactly
`context_size`** (returns fewer only when that many points don't exist yet — the
early-stream case). Returns `(X_context, y_context)` ready for `tabpfn.fit`.

### Recency weighting (added 2026-06-17, `timeWeighted` branch)
The impure-cluster sampling (step 4) and shortfall top-up (step 5) now
down-weight clusters that haven't absorbed new points recently, so drifting
streams favour fresh structure while dormant clusters survive for recurring
concepts. Pure clusters and steps 1/2/3/6 are unchanged.
- **Params** (`context_selection.py`, marked `# TODO: ACSC - tune RECENCY_DECAY`):
  `RECENCY_DECAY = 0.95` (per-batch decay in `[0,1]`), `MIN_RECENCY_WEIGHT = 0.1`
  (floor so old clusters never reach zero weight → recurring concepts can
  reactivate).
- **Mechanism:** `age = current_batch_idx - cluster.last_updated_batch`;
  `recency_factor = max(RECENCY_DECAY ** age, MIN_RECENCY_WEIGHT)`; step-4
  weight = `size*(1-purity)*recency_factor`; step-5 sort key = `size*recency_factor`.
- **New cluster attribute** `Cluster.last_updated_batch` — set on creation and on
  every `addMC` (from the micro-cluster's `lastEdit`). `_ClusterView` exposes it
  to `build_context`.
- **Batch-index threading:** `current_batch_idx` flows
  loop `b` → `predict` → `get_context` → `ClusterStructure.select_context`
  (defaults to internal clock `T`) → `build_context`. Scale is consistent:
  `T == b` after batch `b`'s update and micro-clusters record `lastEdit == T`,
  so a cluster touched one batch ago has `age == 1` (no off-by-one).
- **Verified (2026-06-17):** `test_context_selection.py` extended — recent
  cluster captures 55/60 context points vs 5 for a same-size/purity stale one;
  the floor keeps a very-stale single cluster usable. All context-selection +
  cluster-structure tests pass.

### Cluster-quality metrics (added 2026-06-08)
For validating the clustering (labels used for **evaluation only**):
- `clf.cluster_purity()` / `clf.print_cluster_purity(top=N)` — convenience
  wrappers that feed the full `_y_seen` buffer in.
- `ClusterStructure.cluster_purity(y)` / `.print_purity_report(y, top=N)` —
  returns `overall_purity` (size-weighted), `mean_purity` (unweighted),
  `n_clusters`, `n_singletons`, and a `per_cluster` breakdown.
- Reading it: **too-low eps → one big cluster, purity ≈ class prior (trivial);
  too-high eps → many tiny/singleton clusters.**

### eps tuning finding (NOAA, 2000 train rows, sqrt-d metric)
| eps | clusters | overall purity | note |
|----:|---------:|---------------:|------|
| ≤0.5 | 1 | 0.701 | degenerate — one cluster = the class prior |
| 0.7 | 5 | 0.701 | structure emerging |
| 0.8 | 17 | 0.720 | location-discriminative, clusters big enough to fill context |
| 0.9 | 142 | 0.792 | over-fragmented (19 singletons) |

→ **Default `eps` raised to 0.8.** NOAA's classes overlap, so anything ≤0.5
collapses to a single cluster (ACSC then ≈ random). eps is dataset-specific —
tune it with the purity report above.

### Verified (2026-06-10)
- `test_cluster_structure.py` — all pass (radius bugfix, scaler clip, integrated
  `build_context` selection returns valid (X,y), impure cluster fills to exactly
  n, index alignment after update, age-out bounding, empty-structure fallback,
  cluster purity on separated blobs = 1.0).
- `test_context_selection.py` — all pass (filter, pure token size, proportional
  allocation hits the weight ratio, no duplicates, fallback, trim-to-n, edges).
- Short NOAA e2e through TabPFN works end-to-end with the integrated
  `build_context`; impure clusters (purity 0.5–0.9) exercise the proportional
  path; timing + cluster-count printouts render.
- Earlier slice (pre-integration, pre-sqrt-d): ACSC 0.810 vs baseline 0.793 —
  tiny slice, not a real benchmark (see §6).

---

## 6. Next steps (pick up here)

- [x] **Confirm `Data/NOAA.csv` loads cleanly** — done; 18,159 rows, numeric
      features, binary label, loads fine.
- [x] **Run the scaffold on NOAA** — done (batched). Baseline: Acc 0.788,
      Kappa 0.476 (see §4).
- [x] **Performance** — addressed via batch processing (one fit/predict per
      batch instead of per point). Full NOAA run is now fast.
- [x] **Design the ACSC interface** — `ClusterStructure` with `init` /
      `update` / `select_context`; three stubs wired (see §5).
- [x] **Implement the first real ACSC strategy** — phase-1 density clustering
      with scale-aware selection (see §5). Phase-2 deferred.
- [x] **Add a `MAX_STREAM` config** for quick test runs.
- [x] **Synthetic stream generation via River** (`DATA_SOURCE='synthetic'`):
      SEA / STAGGER / Hyperplane / RandomRBF / custom Recurring (see §4.1).
- [x] **sqrt-d normalised similarity** so eps is portable across dimensionality.
- [x] **Cluster-purity metrics** to validate the training-phase clustering.
- [x] **Purity-based `build_context`** sampling policy + adapter, wired in.
- [x] **Timing + cluster-count instrumentation** per batch and totals.
- [x] **No-leakage verified** (predict → evaluate → update; frozen scaler).
- [ ] **Run the FULL stream both ways** (USE_ACSC True/False) and compare
      against the 0.788 NOAA baseline — short slices are not enough.
- [ ] **Tune `eps` / `max_age`** per dataset using the purity report (NOAA wants
      ~0.8; high-dim sets like Meter/Rialto need their own sweep). NOTE config is
      currently on `Data/Meter.csv`, `USE_ACSC=True`, `BATCH_SIZE=10`,
      `MAX_STREAM=500`, `eps=0.55`, `max_age=100`, `TOKEN_SIZE=5`,
      `RECENCY_DECAY=0.95`.
- [ ] **`PRINT_EVERY` throttle** so per-batch logging isn't overwhelming on
      long streams (still accumulate + print totals).
- [ ] **Remove the `n = 2000` debug cap** (or wire it to `MAX_STREAM`) so
      synthetic runs with large `SYNTH_N_SAMPLES` evaluate the full stream.
- [ ] **Benchmark ACSC vs baseline on synthetic drift streams** now that River
      generators are wired — `Recurring` and `Hyperplane` give controlled drift
      to test whether `max_age` age-out actually helps.
- [ ] (Optional) eps-sweep helper that auto-prints the purity table over a range.
- [ ] (Optional) Re-introduce location-awareness: pre-filter clusters by
      proximity to `X_batch` before `build_context` (currently purity-only).
- [x] **Recency/drift-aware weighting in selection** — done on the
      `timeWeighted` branch (see §5 "Recency weighting"). Impure sampling +
      shortfall top-up now decay with cluster age, with a floor.
- [ ] (Optional) Phase-2 ant pick/drop refinement, if phase-1 beats baseline.

---

## 7. Open questions / decisions to make

- Selection strategy decided (for now): **purity-based** `build_context`, not
  spatial. Open: should it also be location- and/or recency/drift-aware? NOAA
  has seasonal structure; `X_batch` is currently passed but unused.
- Purity weighting means **labels now drive selection** (not formation). Is that
  the intended ACSC behaviour, or should selection stay unsupervised?
- Concept drift handling: `update()` ages micro-clusters out via `max_age`
  (currently 100 batches). Old points are now **also soft down-weighted** in
  selection via recency weighting (§5) rather than only hard-dropped — open:
  tune `RECENCY_DECAY`/`MIN_RECENCY_WEIGHT` per dataset, and decide whether the
  hard `max_age` drop is still needed once soft decay is in place.
