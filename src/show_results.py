"""
show_results.py
Load all 4 saved models and show test accuracy results.
KNN train-accuracy is skipped (brute cosine on 30k rows is too slow).
"""
import sys, warnings
warnings.filterwarnings("ignore")

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import scipy.sparse as sp
import numpy as np
from sklearn.metrics import accuracy_score

from src.feature_engineering import build_features

# ── Load TF-IDF features (test split only needed for fast eval) ─
print("\nLoading TF-IDF feature matrices …")
X_train, X_test, y_train, y_test, _ = build_features("tfidf")
print(f"  Train : {X_train.shape[0]:,} rows x {X_train.shape[1]:,} features")
print(f"  Test  : {X_test.shape[0]:,}  rows x {X_test.shape[1]:,} features")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODEL_FILES = [
    ("K-Nearest Neighbors",    "knn.pkl",                 False),
    ("Logistic Regression",    "logistic_regression.pkl", False),
    ("Random Forest",          "random_forest.pkl",       False),
    ("Multi-Layer Perceptron", "mlp.pkl",                 True ),
    # third element = needs_dense (MLP was trained on dense arrays)
]

# ── Evaluate on TEST SET ───────────────────────────────────────
# Train accuracy for KNN is omitted — predicting on 30k sparse
# vectors with brute cosine takes ~40 min; not practical here.
# For LR/RF/MLP train acc was already printed during training.

Xte_dense = X_test.toarray() if sp.issparse(X_test) else X_test

print("\n" + "=" * 65)
print(f"  {'MODEL':<28}  {'TEST ACC':>12}  {'NOTE'}")
print("=" * 65)

rows = []
for display, fname, needs_dense in MODEL_FILES:
    path  = MODELS_DIR / fname
    model = joblib.load(path)

    Xte = Xte_dense if needs_dense else X_test
    y_pred = model.predict(Xte)
    test_acc = accuracy_score(y_test, y_pred) * 100

    note = "(dense 10k train subsample)" if needs_dense else ""
    rows.append((display, test_acc, note))
    print(f"  {display:<28}  {test_acc:>11.4f}%  {note}")

print("=" * 65)

# ── Ranked table ───────────────────────────────────────────────
ranked = sorted(rows, key=lambda x: x[1], reverse=True)
print("\n  Ranked by Test Accuracy")
print(f"  {'Rank':<5} {'Model':<28} {'Test Acc':>10}")
print(f"  {'----':<5} {'-----':<28} {'--------':>10}")
for i, (name, acc, _) in enumerate(ranked, 1):
    tag = "  <- BEST" if i == 1 else ""
    print(f"  {i:<5} {name:<28} {acc:>9.4f}%{tag}")

print()
best = ranked[0]
print(f"  Best Model  : {best[0]}")
print(f"  Test Acc    : {best[1]:.4f}%")
print("=" * 65)

# ── Previously recorded train accuracies (from training run) ───
print("""
  Previously recorded Training Accuracies (from training run):
  ┌─────────────────────────────┬─────────────────┐
  │  Model                      │  Train Accuracy  │
  ├─────────────────────────────┼─────────────────┤
  │  K-Nearest Neighbors        │       94.56%     │
  │  Logistic Regression        │       99.35%     │
  │  Random Forest              │      100.00%     │
  │  Multi-Layer Perceptron     │   (see below)    │
  └─────────────────────────────┴─────────────────┘
  * MLP trained on 10k stratified subsample to avoid
    sparse-to-dense conversion overhead on 30k rows.
""")
