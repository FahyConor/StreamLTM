"""Short end-to-end smoke test of the ACSC-wired pipeline on NOAA.

Overrides config to a small, fast run (caps the stream) so we exercise
train -> predict -> update with real TabPFN without a full-length run.
"""
import stream_classifier as sc

# Small, fast NOAA configuration (NOAA has no header, 8 numeric features).
sc.CSV_PATH = "Data/NOAA.csv"
sc.CSV_HAS_HEADER = False
sc.N_TRAIN = 100
sc.N_CONTEXT = 200
sc.BATCH_SIZE = 100
sc.MAX_STREAM = 300          # 3 batches -> a handful of TabPFN fits
sc.CONTEXT_STRATEGY = 'ACSC'
sc.PLOT_PATH = "stream_metrics_e2e.png"

sc.main()
