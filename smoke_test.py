"""TabPFN GPU smoke test on the sklearn breast cancer dataset."""

import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from tabpfn import TabPFNClassifier

print("=" * 60)
print("Environment")
print("=" * 60)
print("torch version :", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA is not available — aborting GPU smoke test"
print("CUDA device   :", torch.cuda.get_device_name(0))
print("CUDA build    :", torch.version.cuda)

# --- Data ---
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\nData: train={X_train.shape}, test={X_test.shape}")

# --- Model on GPU ---
torch.cuda.reset_peak_memory_stats()
mem_before = torch.cuda.memory_allocated()

clf = TabPFNClassifier(device="cuda")
clf.fit(X_train, y_train)

proba = clf.predict_proba(X_test)[:, 1]
pred = clf.predict(X_test)

peak_mem = torch.cuda.max_memory_allocated()

# --- Metrics ---
auc = roc_auc_score(y_test, proba)
acc = accuracy_score(y_test, pred)

print("\n" + "=" * 60)
print("Results")
print("=" * 60)
print(f"ROC AUC : {auc:.4f}")
print(f"Accuracy: {acc:.4f}")

# --- GPU confirmation ---
print("\n" + "=" * 60)
print("GPU confirmation")
print("=" * 60)
print("Resolved devices_ :", clf.devices_)
print(f"Peak CUDA memory allocated during fit/predict: {peak_mem / 1024**2:.1f} MiB")
ran_on_gpu = any("cuda" in str(d) for d in clf.devices_) and peak_mem > mem_before
print("Inference ran on GPU (not CPU):", ran_on_gpu)
assert ran_on_gpu, "Model did not run on GPU!"
print("\nSMOKE TEST PASSED — TabPFN ran end-to-end on the RTX 3050 GPU.")
