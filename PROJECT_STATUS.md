# TabPFN Stream Classification — Project Status

_Last updated: 2026-08-03_

A handoff/status doc so we can pick up exactly where we left off. Read this
first next session.

---

## 1. Goal

Build a **stream classification framework** that uses **TabPFN** as the
classifier, with a **pluggable context-selection strategy**. Evaluate it
prequentially (test-then-train) on data streams and track/plot metrics over
time.

Long-term goal: benchmark four context-selection strategies against each
other on a suite of data streams —
- **FIFO** — plain recency window (done, baseline)
- **RANDOM** — uniform sample over all history (done, baseline)
- **ACSC** — adaptive cluster-based, purity-weighted selection (done)
- **LTM** — dual-memory FIFO: short-term recency + class-balanced long-term
  memory, from Lourenço et al., "In-context Learning of Evolving Data Streams
  with Tabular Foundational Models" (KDD '26) §4/Algorithm 1 (done)
- **BCM** — stub, not yet designed/implemented

All four (plus the BCM stub) share one interface (`ContextManager`, see §5)
and are swapped via a single `CONTEXT_STRATEGY` config string — no code
changes needed to switch strategies or run comparisons.

---

## 2. Environment (DONE — fully working)

⚠️ **This is a different machine from whatever this doc last described.**
It's a VMware Horizon VDI session (GPU is **directly passed through**, not
sliced vGPU — confirmed via `nvidia-smi` reporting full physical card names
and full VRAM, not a `GRID ...-Q` profile with partial memory).

| Component | State |
|-----------|-------|
| GPU | 2x NVIDIA Quadro RTX 6000 (24 GB each), passthrough (not vGPU-sliced) |
| Driver | 596.86 (R595 branch), CUDA 13.2 capable — updated by IT this session (was 452.39/CUDA 11.0, too old for any torch≥2.5 build) |
| venv | `.\.venv` — **Python 3.13.14** (installed via winget; system default was 3.14 initially, but 3.14 has no `cu118` torch wheel — 3.13 was used to match the driver at the time; the driver update now also unlocks 3.14+`cu130` if ever worth switching) |
| PyTorch | `torch 2.7.1+cu118`, `torch.cuda.is_available() == True` (confirmed via GPU smoke test, not just the flag) |
| TabPFN | `tabpfn` 8.0.8, plain `pip install tabpfn` (no editable clone this time) |
| matplotlib | Installed separately (NOT a TabPFN dependency) |
| River | not yet (re-)installed this session — only needed for `DATA_SOURCE='synthetic'`; `pip install river` if missing |

### Key setup gotchas (already solved, but remember them)
- **The GPU driver caps which CUDA/torch build works — check `nvidia-smi`'s
  "CUDA Version" field before picking a torch index.** A driver with an old
  max-CUDA (e.g. 11.0) makes CUDA calls fail with a misleading
  `CUDA error: out of memory` even when `nvidia-smi` shows plenty of free
  VRAM — that's a driver/runtime version mismatch, not an actual memory
  shortage. Match the torch `--index-url` (`cu118`, `cu121`, `cu130`, ...) to
  what the driver actually supports (NVIDIA's official CUDA Toolkit ↔ driver
  table, not just "newest available").
- **On a VDI/Horizon box, don't assume the GPU is a real passthrough card —
  check first.** `nvidia-smi` reporting the *full* physical card name and
  *full* VRAM (not a `GRID ...-Q` profile name with partial memory) is the
  tell for passthrough vs sliced vGPU. This matters because vGPU requires the
  guest driver to version-pair with a host-side vGPU Manager — a driver
  update done only in the guest can break GPU access entirely if it's really
  vGPU. On this machine it's genuine passthrough, so a normal guest driver
  update was safe and was IT's call, not something to script unattended.
- **TabPFN license gate:** TabPFN needs a one-time PriorLabs license
  acceptance before downloading model weights. Solved by setting the
  `TABPFN_TOKEN` env var (User scope). **An already-open shell won't inherit a
  freshly-set User env var** — pull it explicitly:
  ```powershell
  $env:TABPFN_TOKEN = [Environment]::GetEnvironmentVariable("TABPFN_TOKEN","User")
  ```
- **`stream_classifier.py` reverted to a near-original state mid-session once**
  (something — editor autosave, an undo, an old buffer — overwrote it back to
  close to the initial commit). `ACSC.py` and the new strategy files were
  unaffected; only `stream_classifier.py` was hit. If `CONTEXT_STRATEGY` (or
  any other recent addition) ever seems to have vanished from the file, `git
  diff stream_classifier.py` against the last commit is the fastest way to
  confirm and start reconstructing.

### How to run anything in the venv
```powershell
$env:TABPFN_TOKEN = [Environment]::GetEnvironmentVariable("TABPFN_TOKEN","User")
.\.venv\Scripts\python.exe <script.py>
```
In VS Code: select the `.venv` interpreter (`.vscode/settings.json` points
`python.defaultInterpreterPath` at `${workspaceFolder}\.venv\Scripts\python.exe`)
and just hit Run. Watch out for a `python-envs.defaultEnvManager: conda`
setting that can make VS Code default to an unrelated conda env instead
(`newEnv`, an old Python 3.9 leftover with its own stale torch/tensorflow) —
explicitly re-select the `.venv` interpreter if that happens.

---

## 3. Files

| File | Purpose |
|------|---------|
| `stream_classifier.py` | **Main scaffold** — the framework (see §4). Loads a `ContextManager` via `CONTEXT_STRATEGY` (see §5). Loads from CSV **or** synthetic River streams (see §4.1). |
| `context_manager.py` | **`ContextManager`** — the ABC every strategy implements (`init`/`update`/`select_context`). |
| `FIFO.py` | **`FIFO`** — recency-window baseline strategy. Fully implemented. |
| `RandomBaseline.py` | **`RandomBaseline`** — uniform-sample-over-history baseline strategy. Fully implemented. (Named to avoid shadowing stdlib `random` on this case-insensitive filesystem.) |
| `ACSC.py` | **`ClusterStructure`** (implements `ContextManager`) + `FeatureScaler` + `_ClusterView` adapter (see §5). |
| `context_selection.py` | **`build_context(clusters, n)`** — ACSC's purity-based sampling policy (see §5). |
| `Cluster.py` | `Cluster` data structure: scale-aware similarity, centroid, age-out. |
| `MicroCluster.py` | CF-style point summary (N, LS, SS, member indices). |
| `LTM.py` | **`LTM`** (implements `ContextManager`) — dual-memory FIFO (short-term + class-balanced long-term). Fully implemented (see §5). |
| `BCM.py` | **`BCM`** — stub, every method raises `NotImplementedError`. Not yet designed. |
| `test_cluster_structure.py` | Unit tests for ACSC (no TabPFN needed). Run with venv python. |
| `test_context_selection.py` | Unit tests for `build_context` against a mock cluster (no TabPFN). |
| `run_e2e_test.py` | Short end-to-end smoke test on NOAA (loads TabPFN); sets `CONTEXT_STRATEGY = 'ACSC'`. |
| `smoke_test.py` | GPU smoke test on sklearn breast-cancer; asserts inference ran on GPU. Re-verified this session on the new machine: ROC AUC 0.9977, Acc 0.9790. |
| `stream_metrics.png` | Output plot from the last run. |
| `Data/*.csv` | Datasets: NOAA (8 feats, no header), Elec, ForestCoverType, Meter (~96 feats), PokerHand, Posture, Rialto. `CSV_PATH` selects one. |
| `.vscode/settings.json` | Points VS Code at the venv + forwards `TABPFN_TOKEN`. |

---

## 4. What the scaffold does (`stream_classifier.py`) — DONE

**Batch-based.** The stream is processed in batches of `BATCH_SIZE`, not
point-by-point — one context, one TabPFN fit, one forward pass per batch.

- **Config block at top:** `CSV_PATH`, `CSV_HAS_HEADER`, `N_TRAIN`,
  `N_CONTEXT`, `BATCH_SIZE`, `WINDOW_SIZE`, `DEVICE`, `N_ESTIMATORS`,
  `RANDOM_STATE`, `PLOT_PATH`, `MAX_STREAM`, **`CONTEXT_STRATEGY`** (replaces
  the old `USE_ACSC`/`BASELINE_MODE` pair — see §5), plus per-strategy
  settings (`ACSC_EPS`/`ACSC_N_MEETINGS`/`ACSC_MAX_AGE`, `LTM_SHORT_RATIO`).
- **Data loading** (`load_stream`): final CSV column = label; first `N_TRAIN`
  rows = training set; rest = stream.
- **`StreamClassifier`** — fully delegates context selection to whatever
  `ContextManager` it's given (no built-in policy of its own — see §5):
  - `train(X, y)` — stores buffer; calls `context_manager.init(X, y)`.
  - `update(X_batch, y_batch)` — appends the batch to buffer; calls
    `context_manager.update(X_batch, y_batch)`.
  - `get_context(X_batch=None)` — delegates straight to
    `context_manager.select_context(...)`.
  - `predict(X_batch)` — `get_context` → fit TabPFN once → predict the whole
    batch in one forward pass. Guards the single-class-context case. Records
    `last_context_s` / `last_predict_s` / `last_update_s` timing splits.
  - `cluster_purity()` / `print_cluster_purity(top=N)` / `cluster_counts()` —
    ACSC-specific diagnostics; return `None` (or print a no-op message) for
    every other strategy, via an `isinstance(..., ClusterStructure)` check.
- **TabPFN behind `make_tabpfn()` factory**; instantiated once, re-fit per
  **batch**; auto-falls back to CPU if CUDA unavailable; ensemble size
  configurable via `N_ESTIMATORS`.
- **Prequential evaluation** (`run_prequential(..., batch_size, ...)`):
  predict-then-update per batch, same no-leakage guarantee as before
  (predict → evaluate → update; context manager only sees the current batch
  in `update()`, after prediction).
  - **Per-batch timing printout** (added this session, every batch,
    independent of `LOG_EVERY`): `clustering=... | context=... | predict=...
    | eval=...` — `clustering` is `StreamClassifier.update()`'s cost (buffer
    append + whatever the active strategy's `update()` does), `context` is
    `select_context()`'s cost, `predict` is TabPFN `fit`+`predict`, `eval` is
    this batch's own (cheap, O(batch_size)) metrics — NOT the throttled
    cumulative/windowed recompute below.
  - **Per-batch results → CSV + screen**, throttled by `LOG_EVERY` (unchanged
    from before): `batch_number, num_clusters, clusters_gt_min_size,
    mean_cluster_purity, cum_accuracy, window_accuracy`. Cluster columns are
    **blank** for non-ACSC strategies.
- **Summary + plot**: prints final cumulative metrics; `plot_metrics` exists
  but is currently commented out in `main()`.

### Performance finding this session (GPU vs CPU-overhead-bound)
Profiled a single TabPFN `fit`+`predict` call with `torch.profiler`: of
~1.48s wall time, only **~205ms (14%) was actual GPU compute**. The rest was
CPU-side overhead — `cudaLaunchKernel` dispatch (22,504 individual kernel
launches for one call) and `aten::uniform_` (TabPFN's internal ensembling
RNG, 410ms/28%, pure CPU). **A faster/newer GPU would not meaningfully help**
at small batch/context sizes — the bottleneck isn't GPU FLOPS.

Measured that almost the entire ~1.4s per TabPFN call is a **fixed cost per
call**, roughly independent of batch size:

| batch size | total (n_estimators=8) | per-point cost |
|-----------:|------------------------:|----------------:|
| 10  | 1.54s | 153.8ms |
| 50  | 1.48s | 29.5ms |
| 100 | 1.58s | 15.8ms |
| 200 | 1.40s | 7.0ms |

→ **`BATCH_SIZE` raised from 10 to 100** (≈14x per-point speedup, no
accuracy cost — fewer, bigger TabPFN calls, not less work). Also added
**`N_ESTIMATORS = 4`** (TabPFN's ensemble size, default 8) as a config knob —
smaller secondary win (~25–40%), trades some ensembling robustness. Both are
tunable per-experiment; the timing printout above is how to re-check the
tradeoff on a new dataset/hardware.

---

## 4.1 Data source: CSV or synthetic River streams — DONE

Unchanged from before. `DATA_SOURCE = 'csv'` or `'synthetic'`;
`load_data(source)` dispatches; five generators (SEA / STAGGER / Hyperplane /
RandomRBF / custom Recurring) via `make_synthetic_generator()`. See the
module docstring / config comments in `stream_classifier.py` for the drift
parameter cheat-sheet (`SYNTH_DRIFT_POSITION`/`SYNTH_DRIFT_SPEED` semantics
differ per generator).

⚠️ **Pre-existing caveat unchanged:** `MAX_STREAM` still caps stream length
for quick tests (`None` = full stream) — remember to reset it before a real
benchmark run.

---

## 5. Context-selection strategies (pluggable) — architecture DONE, 4/5 strategies DONE

Replaced the old `USE_ACSC` (bool) + `BASELINE_MODE` (str) pair with a single
`CONTEXT_STRATEGY` config string (`'ACSC' | 'FIFO' | 'RANDOM' | 'LTM' |
'BCM'`) and one factory, `make_context_manager(strategy)`, in
`stream_classifier.py`. **No silent default** — an unknown/unset value raises
`ValueError` at startup rather than quietly running the wrong experiment.

### The `ContextManager` interface (`context_manager.py`)
An ABC every strategy subclasses:
- `init(X, y)` — bootstrap from the offline training set.
- `update(X_batch, y_batch)` — incorporate a freshly-revealed batch.
- `select_context(X_batch, n_context, X_all, y_all) -> (X_context, y_context)`
  — return the context to hand TabPFN. `X_all`/`y_all` are the full buffer of
  everything seen so far (owned by `StreamClassifier`, passed in every call —
  strategies don't keep their own copy of the data, only auxiliary state).

**Every strategy is fully self-contained**: it must always return a usable
(non-empty, when data exists) context and must never delegate to another
strategy as a fallback. Each implements its own cold-start behaviour (see
below) rather than relying on the caller to substitute something else.

### FIFO (`FIFO.py`) — DONE
Plain recency window: the most recent `n_context` points. Stateless beyond
`StreamClassifier`'s own buffer (`init`/`update` are no-ops).

### RANDOM (`RandomBaseline.py`) — DONE
Uniform sample of `n_context` points over the whole history seen so far, no
recency bias. This was the original pre-ACSC baseline, now its own standalone
strategy for comparison (previously a `BASELINE_MODE` toggle under FIFO).

### ACSC (`ACSC.py`, `context_selection.py`, `Cluster.py`, `MicroCluster.py`) — DONE
Unchanged algorithm from before (density clustering + purity-weighted
`build_context` sampling — see prior design notes below), now refactored to
subclass `ContextManager` directly. One behavioural change this session:
**the cold-start fallback moved inside ACSC itself.** Previously, if
`select_context` found no meaningful clusters yet, it returned empty arrays
and `StreamClassifier` substituted a baseline draw. Under the new
self-contained-strategy rule that cross-strategy delegation isn't allowed, so
ACSC now falls back to its own recency slice of `X_all`/`y_all` internally
when clusters aren't ready yet.

<details>
<summary>ACSC design details (unchanged from prior sessions)</summary>

- **Normalisation:** frozen **min-max** fit on the training set only (no
  leakage). Stream points clipped into `[0,1]`.
- **Similarity is sqrt-d normalised**: `1 - euclidean/sqrt(d)`, bounded in
  `[0,1]` regardless of dimensionality, so one `eps` is portable across
  datasets of different width.
- **Members = global indices** into the classifier's shared buffer; cluster
  *formation* is label-agnostic; labels enter only at *selection* (purity
  weighting via `build_context`).
- **`build_context(clusters, context_size)`** (`context_selection.py`):
  filter tiny clusters (`MIN_CLUSTER_SIZE=3`) → token-sample pure clusters
  (`TOKEN_SIZE=2`) → proportionally sample impure clusters by impurity mass →
  top up shortfall → fallback (take everything) → trim to exactly
  `context_size`.
- **eps tuning (NOAA, 2000 train rows):** ≤0.5 collapses to one cluster
  (purity ≈ class prior); 0.8 gives location-discriminative clusters
  (purity 0.720, 17 clusters); 0.9 over-fragments (142 clusters, 19
  singletons). Default `ACSC_EPS = 0.9` in the current config — tune per
  dataset with `cluster_purity()`/`print_cluster_purity()`.

</details>

### LTM (`LTM.py`) — DONE this session
Dual-memory FIFO from Lourenço et al., "In-context Learning of Evolving Data
Streams with Tabular Foundational Models" (KDD '26), §4/Algorithm 1. Two
ordered buffers (`(index, label)` pairs, global indices, no feature vectors
stored) plus a per-class counter `C`:

1. Append each arriving `(x, y)` to short-term memory **S** (plain recency
   FIFO).
2. If `|S| > M_short`: pop the oldest from S, push it into long-term memory
   **L**, `C[label] += 1`.
3. If `|L| > M_long`: evict the *oldest* sample in L whose label is the
   currently most-overrepresented class (`argmax(C)`), `C[that label] -= 1`.

Context handed to TabPFN = `S ∪ L`. Config: `LTM_SHORT_RATIO = 0.75`
(paper's grid was `{0.65, 0.75, 0.85}`; we use the middle) — `M_short =
round(0.75 * N_CONTEXT)`, `M_long = N_CONTEXT - M_short`. **The context size
IS the memory budget** — `total_size` (constructor) is expected to equal
`N_CONTEXT`; `select_context`'s `n_context` argument is only an upper-bound
safety cap that bites during warm-up before the buffers fill, not a
per-request sampling parameter.

Verified this session:
- Split arithmetic, buffer-size stabilization at `M_short`/`M_long`.
- **Class-balancing actually works**: fed a 100-point class-0-only stream
  then a 20-point class-1 burst; long-term memory converged to a perfect 5:5
  split (`M_long=10`) rather than staying class-0-dominated.
- Degenerate ratios handled without special-casing: `short_ratio=1.0`
  collapses to a pure recency FIFO (L stays empty); `short_ratio=0.0` puts
  the whole budget in class-balanced L (S stays empty). Both fall out of the
  algorithm naturally.
- Cold-start fallback (recency slice, matching ACSC's) and the
  trim-below-union branch (`n_context < |S∪L|`, not exercised in normal use).
- Full end-to-end run through TabPFN with `CONTEXT_STRATEGY='LTM'`.

No feature scaling (LTM doesn't cluster or compute cross-time distances, so
ACSC's frozen-`FeatureScaler` discipline doesn't apply — stated explicitly in
the module docstring). No baked-in warm-up logic — the paper's T_warm
(withhold predictions until memory fills) is treated as the
classifier/evaluation-harness's responsibility, not the strategy's, so LTM
can't silently introduce an unequal-context-budget confound when benchmarked
against the others.

Introspection: `n_short()`, `n_long()`, `n_context()` (= their sum),
`class_balance()` (current per-class counts in L).

### BCM (`BCM.py`) — STUB, not yet designed
Every method raises `NotImplementedError`. No algorithm has been specified
yet — this is next up whenever it's designed (see §6).

---

## 6. Next steps (pick up here)

- [x] Batch processing, ACSC v1, synthetic streams, cluster-purity metrics,
      no-leakage verification — all from prior sessions (see git history /
      earlier revisions of this doc if the detail is needed).
- [x] **Environment rebuilt on this (different) machine** — Python 3.13.14
      venv, GPU driver updated by IT (452.39→596.86), torch 2.7.1+cu118,
      tabpfn 8.0.8, confirmed working end-to-end via `smoke_test.py`.
- [x] **Per-batch timing instrumentation** (clustering/context/predict/eval),
      revealed TabPFN calls are CPU-overhead-bound, not GPU-compute-bound.
- [x] **`BATCH_SIZE` raised 10→100, `N_ESTIMATORS` added (=4)** based on that
      profiling — ~14x per-point speedup.
- [x] **Context-selection strategies made pluggable**: `ContextManager` ABC,
      `CONTEXT_STRATEGY` config, `make_context_manager()` factory. `FIFO` and
      `RANDOM` formalized as standalone strategies (previously baked into
      `StreamClassifier` as the "baseline"). `ACSC` refactored to the new
      interface (self-contained cold-start fallback).
- [x] **`LTM` implemented** (dual-memory FIFO, KDD '26 paper) — see §5.
- [ ] **Design and implement `BCM`** — no algorithm specified yet.
- [ ] **Run the FULL stream, all strategies, same dataset** and compare
      (FIFO / RANDOM / ACSC / LTM, and BCM once it exists) — this is the
      actual point of the pluggable architecture and hasn't been done yet
      beyond short smoke-test slices.
- [ ] **Benchmark suite across multiple data streams** (the stated long-term
      goal) — NOAA, Elec, ForestCoverType, Meter, PokerHand, Posture, Rialto
      are already in `Data/`; synthetic drift streams (Recurring, Hyperplane)
      are also available via `DATA_SOURCE='synthetic'`.
- [ ] **Tune `ACSC_EPS`/`ACSC_MAX_AGE` and `LTM_SHORT_RATIO`** per dataset —
      only NOAA's eps has been swept so far (see §5's ACSC details).
- [ ] **Re-enable/verify `plot_metrics`** — currently commented out in
      `main()`.
- [ ] **Re-verify `river` is installed** in the new venv before using
      `DATA_SOURCE='synthetic'` (wasn't re-confirmed this session; CSV mode
      needs no River).

---

## 7. Open questions / decisions to make

- **Fair-comparison methodology**: now that four strategies share one
  interface, how should a head-to-head benchmark be structured? Same
  `N_CONTEXT` (memory budget) across all of them seems like the natural
  control, given LTM's design explicitly treats `N_CONTEXT` as its memory
  budget — worth confirming ACSC/FIFO/RANDOM are being compared on equal
  budget terms too, not just equal `n_context` cap.
- **BCM**: not yet designed. What's the algorithm? (Needs answering before
  any implementation work can start.)
- ACSC open questions carried over from before: should selection also be
  location- and/or recency/drift-aware (`X_batch` is passed but unused by
  every current strategy except as noted)? Should `max_age` down-weight old
  points instead of hard-dropping them?
- LTM open question: the paper's `T_warm` is being left to the
  classifier/harness rather than baked into the strategy — is that split
  still right once real benchmarking starts, or does warm-up handling need
  to become an explicit, controlled part of the evaluation harness rather
  than implicit?
