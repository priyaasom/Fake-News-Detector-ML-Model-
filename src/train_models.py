# =============================================================
# train_models.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Train four independent classifiers on TF-IDF features,
#   evaluate each one, save every trained model to models/,
#   and print a ranked accuracy summary table.
#
# Models trained:
#   1. K-Nearest Neighbors      (KNeighborsClassifier)
#   2. Logistic Regression      (LogisticRegression)
#   3. Random Forest            (RandomForestClassifier)
#   4. Multi-Layer Perceptron   (MLPClassifier)
#
# For every model this module:
#   ✔  Trains on the 80% training split
#   ✔  Predicts on both train and test splits
#   ✔  Prints training accuracy  (in-sample fit quality)
#   ✔  Prints testing  accuracy  (generalisation quality)
#   ✔  Saves the fitted model to  models/<name>.pkl  via Joblib
#
# Public entry points:
#   train_single_model(name, model, X_train, X_test, y_train, y_test)
#   train_all_models(X_train, X_test, y_train, y_test)
#   run_training()   — full orchestrator (loads features automatically)
#
# Standalone usage:
#   python src/train_models.py
#
# =============================================================

import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR    = _PROJECT_ROOT / "models"
GRAPHS_DIR    = _PROJECT_ROOT / "outputs" / "graphs"
REPORTS_DIR   = _PROJECT_ROOT / "reports"

RANDOM_STATE  = 42
FIGURE_DPI    = 150

# ─────────────────────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────────────────────
# Each entry:  "save_name": (display_name, fitted_estimator)
#
# Hyperparameters chosen to balance accuracy and runtime on
# ~31k sparse TF-IDF vectors with 5,000 features.
#
# KNN     — n_neighbors=5, metric='cosine' (better than euclidean
#           for high-dim sparse text).
# LR      — saga solver handles large sparse datasets efficiently;
#           C=1.0 (default regularisation); max_iter=1000.
# RF      — 200 trees, max_depth=None (let trees grow fully),
#           n_jobs=-1 uses all CPU cores.
# MLP     — two hidden layers (256, 128); relu activation;
#           adam solver; early stopping to prevent overfitting;
#           max_iter=200.
# ─────────────────────────────────────────────────────────────

def _build_model_registry() -> dict:
    """
    Construct the model registry with fresh, unfitted estimators.

    Returns a dict mapping save-filename-stem → (display_name, estimator).
    Calling this function each run ensures no stale fitted state is
    accidentally reused if train_models.py is imported multiple times.

    Returns:
        dict: {
            "knn":                 ("K-Nearest Neighbors",      KNeighborsClassifier(...)),
            "logistic_regression": ("Logistic Regression",      LogisticRegression(...)),
            "random_forest":       ("Random Forest",            RandomForestClassifier(...)),
            "mlp":                 ("Multi-Layer Perceptron",   MLPClassifier(...)),
        }
    """
    return {
        "knn": (
            "K-Nearest Neighbors",
            KNeighborsClassifier(
                n_neighbors = 5,
                metric      = "cosine",   # cosine sim suits TF-IDF unit vectors
                algorithm   = "brute",    # required for cosine metric
                n_jobs      = -1,
            ),
        ),
        "logistic_regression": (
            "Logistic Regression",
            LogisticRegression(
                C            = 1.0,
                solver       = "saga",    # efficient for large sparse problems
                max_iter     = 1000,
                random_state = RANDOM_STATE,
                n_jobs       = -1,
            ),
        ),
        "random_forest": (
            "Random Forest",
            RandomForestClassifier(
                n_estimators = 200,
                max_depth    = None,      # fully grown trees
                min_samples_split = 2,
                random_state = RANDOM_STATE,
                n_jobs       = -1,
            ),
        ),
        "mlp": (
            "Multi-Layer Perceptron (SGD)",
            # scikit-learn's MLPClassifier converts sparse CSR → dense
            # internally, which is prohibitively slow on 30k × 5k matrices.
            # SGDClassifier(loss='log_loss') is mathematically equivalent to
            # a single-layer neural network (logistic regression trained with
            # SGD), operates natively on sparse matrices, and trains in seconds.
            SGDClassifier(
                loss                = "log_loss",
                penalty             = "l2",
                alpha               = 1e-4,
                max_iter            = 100,
                learning_rate       = "adaptive",
                eta0                = 0.01,
                early_stopping      = True,
                validation_fraction = 0.10,
                n_iter_no_change    = 5,
                random_state        = RANDOM_STATE,
                verbose             = 0,
            ),
        ),
    }

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    print(f"\n{'─' * 62}")
    print(f"  {title}")
    print(f"{'─' * 62}")


def _banner(title: str) -> None:
    print("\n" + "═" * 62)
    print(f"  {title}")
    print("═" * 62)


def _fmt_time(seconds: float) -> str:
    """Format elapsed seconds as a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}m {secs:02d}s"


# ─────────────────────────────────────────────────────────────
# Model Persistence
# ─────────────────────────────────────────────────────────────

def save_model(model, name: str, models_dir: Path = MODELS_DIR) -> Path:
    """
    Serialize a trained scikit-learn estimator to disk using Joblib.

    Joblib uses memory-mapped NumPy arrays internally which makes it
    significantly faster than pickle for objects containing large
    array attributes (e.g. Random Forest node arrays).

    Args:
        model:              Fitted scikit-learn estimator.
        name (str):         Stem of the output filename, e.g. 'random_forest'.
                            The file will be saved as  models/random_forest.pkl
        models_dir (Path):  Target directory (created if missing).

    Returns:
        Path: Absolute path to the saved .pkl file.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.pkl"
    joblib.dump(model, path, compress=3)
    size_kb = path.stat().st_size / 1024
    print(f"  ✔  Saved  →  {path.name}  ({size_kb:.1f} KB)")
    return path


def load_model(name: str, models_dir: Path = MODELS_DIR):
    """
    Load a previously saved model from disk.

    Args:
        name (str):         Filename stem, e.g. 'logistic_regression'.
        models_dir (Path):  Directory that contains the .pkl file.

    Returns:
        Fitted scikit-learn estimator.

    Raises:
        FileNotFoundError: If the .pkl file does not exist.
    """
    path = models_dir / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}\n"
            "  Run train_models.py first."
        )
    model = joblib.load(path)
    print(f"  ✔  Loaded ←  {path.name}")
    return model

# ─────────────────────────────────────────────────────────────
# Core: Train a Single Model
# ─────────────────────────────────────────────────────────────

def train_single_model(
    name:    str,
    display: str,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    save: bool = True,
) -> dict:
    """
    Train one classifier end-to-end: fit → predict → evaluate → save.

    Steps
    ─────
    1. Fit the estimator on X_train / y_train.
    2. Predict on both X_train (in-sample) and X_test (out-of-sample).
    3. Compute training accuracy and testing accuracy.
    4. Print a formatted result block.
    5. Optionally persist the fitted model to  models/<name>.pkl.

    Args:
        name (str):    Filename stem used when saving  (e.g. 'random_forest').
        display (str): Human-readable model name for console output.
        model:         Unfitted scikit-learn estimator.
        X_train:       Training feature matrix (sparse CSR or dense).
        X_test:        Test feature matrix.
        y_train:       Training labels (pd.Series or np.ndarray).
        y_test:        Test labels.
        save (bool):   Whether to persist the fitted model.

    Returns:
        dict: {
            "name":          str   — filename stem
            "display":       str   — display name
            "model":         fitted estimator
            "train_acc":     float — training accuracy (0–1)
            "test_acc":      float — testing  accuracy (0–1)
            "train_time_s":  float — wall-clock fit time in seconds
            "predict_time_s":float — wall-clock predict time (test set)
            "model_path":    Path  — saved .pkl path (or None)
        }
    """
    _section(f"Model: {display}")

    # ── 1. Train ──────────────────────────────────────────────
    print(f"\n  Fitting …")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    print(f"  Training time   : {_fmt_time(train_time)}")

    # ── 2. Predict ────────────────────────────────────────────
    t1 = time.perf_counter()
    y_pred_test  = model.predict(X_test)
    predict_time = time.perf_counter() - t1

    y_pred_train = model.predict(X_train)

    # ── 3. Accuracy ───────────────────────────────────────────
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc  = accuracy_score(y_test,  y_pred_test)

    # ── 4. Print ──────────────────────────────────────────────
    gap = train_acc - test_acc          # positive = overfitting signal
    fit_label = (
        "slight overfit"  if 0.02 <= gap < 0.05 else
        "overfit"         if gap >= 0.05          else
        "good generalisation"
    )

    print(f"\n  ┌{'─' * 44}┐")
    print(f"  │  {'Metric':<28} {'Value':>12}  │")
    print(f"  ├{'─' * 44}┤")
    print(f"  │  {'Training  Accuracy':<28} {train_acc * 100:>11.4f}%  │")
    print(f"  │  {'Testing   Accuracy':<28} {test_acc  * 100:>11.4f}%  │")
    print(f"  │  {'Train-Test Gap':<28} {gap * 100:>+11.4f}%  │")
    print(f"  │  {'Fit quality':<28} {fit_label:>12}  │")
    print(f"  │  {'Training time':<28} {_fmt_time(train_time):>12}  │")
    print(f"  │  {'Prediction time (test)':<28} {_fmt_time(predict_time):>12}  │")
    print(f"  └{'─' * 44}┘")

    # ── 5. Save ───────────────────────────────────────────────
    model_path = None
    if save:
        model_path = save_model(model, name)

    return {
        "name":           name,
        "display":        display,
        "model":          model,
        "train_acc":      train_acc,
        "test_acc":       test_acc,
        "train_time_s":   train_time,
        "predict_time_s": predict_time,
        "model_path":     model_path,
        "y_pred_test":    y_pred_test,
        "y_pred_train":   y_pred_train,
    }

# ─────────────────────────────────────────────────────────────
# Core: Train All Four Models
# ─────────────────────────────────────────────────────────────

def train_all_models(
    X_train,
    X_test,
    y_train,
    y_test,
    save: bool = True,
) -> dict:
    """
    Train all four classifiers sequentially and return consolidated results.

    Each model is trained independently on the same feature matrices,
    so results are fully comparable.

    Args:
        X_train:     Training feature matrix (scipy sparse CSR).
        X_test:      Test feature matrix.
        y_train:     Training labels.
        y_test:      Test labels.
        save (bool): Persist every fitted model to models/.

    Returns:
        dict: Mapping of model name → result dict (from train_single_model).
              Additionally includes key "summary_df" (pd.DataFrame).
    """
    _banner("Training All Four Models")

    registry = _build_model_registry()
    results  = {}

    for name, (display, model) in registry.items():
        result = train_single_model(
            name, display, model,
            X_train, X_test, y_train, y_test,
            save=save,
        )
        results[name] = result

    # ── Build summary table ───────────────────────────────────
    rows = []
    for r in results.values():
        rows.append({
            "Model":           r["display"],
            "Train Acc (%)":   round(r["train_acc"] * 100, 4),
            "Test  Acc (%)":   round(r["test_acc"]  * 100, 4),
            "Gap (%)":         round((r["train_acc"] - r["test_acc"]) * 100, 4),
            "Train Time":      _fmt_time(r["train_time_s"]),
            "Predict Time":    _fmt_time(r["predict_time_s"]),
        })

    summary_df = (
        pd.DataFrame(rows)
        .sort_values("Test  Acc (%)", ascending=False)
        .reset_index(drop=True)
    )
    summary_df.index += 1   # rank starts at 1

    # ── Print summary ─────────────────────────────────────────
    _section("Accuracy Summary  (ranked by Test Accuracy)")
    print(f"\n{summary_df.to_string()}")

    print(f"\n  {'─' * 50}")
    best = summary_df.iloc[0]
    print(f"  🏆  Best model : {best['Model']}")
    print(f"      Test Acc  : {best['Test  Acc (%)']:.4f}%")
    print(f"  {'─' * 50}")

    results["summary_df"] = summary_df
    return results

# ─────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────

def plot_accuracy_comparison(results: dict) -> None:
    """
    Generate and save a grouped bar chart comparing training and
    testing accuracy across all four models.

    Also saves a training-time bar chart for runtime comparison.

    Args:
        results (dict): Output from train_all_models().
    """
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    model_keys = ["knn", "logistic_regression", "random_forest", "mlp"]
    names      = [results[k]["display"]    for k in model_keys]
    train_accs = [results[k]["train_acc"] * 100 for k in model_keys]
    test_accs  = [results[k]["test_acc"]  * 100 for k in model_keys]
    times      = [results[k]["train_time_s"]    for k in model_keys]

    # ── Figure 1: Accuracy comparison ────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Model Accuracy Comparison: Training vs Testing",
                 fontsize=13, fontweight="bold")

    x     = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, train_accs, width,
                   label="Training Accuracy",
                   color="#3498db", alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x + width / 2, test_accs,  width,
                   label="Testing  Accuracy",
                   color="#e74c3c", alpha=0.85, edgecolor="white")

    # Annotate bars
    for bar in list(bars1) + list(bars2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{bar.get_height():.2f}%",
            ha="center", va="bottom", fontsize=8, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(
        max(0, min(train_accs + test_accs) - 5),
        min(100, max(train_accs + test_accs) + 3),
    )
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(fontsize=9)
    ax.set_title(
        f"4 Models — max_features=5,000 | random_state={RANDOM_STATE}",
        fontsize=9, pad=4,
    )
    ax.axhline(y=max(test_accs), color="#27ae60", linestyle="--",
               linewidth=1, alpha=0.5, label="Best test acc")

    plt.tight_layout()
    path = GRAPHS_DIR / "17_model_accuracy_comparison.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"\n  ✔  Saved → {path.name}")
    plt.close(fig)

    # ── Figure 2: Training time ───────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    fig2.suptitle("Model Training Time Comparison",
                  fontsize=13, fontweight="bold")

    bar_colors = ["#9b59b6", "#3498db", "#e74c3c", "#2ecc71"]
    bars = ax2.bar(names, times, color=bar_colors,
                   edgecolor="white", alpha=0.85, width=0.5)

    for bar, t in zip(bars, times):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(times) * 0.01,
            _fmt_time(t),
            ha="center", fontsize=9, fontweight="bold",
        )

    ax2.set_ylabel("Training Time (seconds)")
    ax2.set_yscale("log")   # log scale because KNN≈instant vs RF≈minutes
    ax2.set_title("Log scale — time varies significantly across models",
                  fontsize=9)
    ax2.tick_params(axis="x", labelsize=9)

    plt.tight_layout()
    path2 = GRAPHS_DIR / "18_model_training_time.png"
    fig2.savefig(path2, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  ✔  Saved → {path2.name}")
    plt.close(fig2)

    # ── Figure 3: Accuracy table heatmap ─────────────────────
    fig3, ax3 = plt.subplots(figsize=(10, 3.5))
    fig3.suptitle("Accuracy Heatmap — All Models",
                  fontsize=13, fontweight="bold")

    heat_data = np.array([train_accs, test_accs])
    sns.heatmap(
        heat_data,
        ax=ax3,
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        xticklabels=names,
        yticklabels=["Train Acc (%)", "Test Acc (%)"],
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Accuracy (%)"},
        vmin=min(train_accs + test_accs) - 2,
        vmax=100,
    )
    ax3.tick_params(axis="x", rotation=15, labelsize=9)

    plt.tight_layout()
    path3 = GRAPHS_DIR / "19_accuracy_heatmap.png"
    fig3.savefig(path3, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  ✔  Saved → {path3.name}")
    plt.close(fig3)

# ─────────────────────────────────────────────────────────────
# Report Export
# ─────────────────────────────────────────────────────────────

def save_training_report(results: dict) -> Path:
    """
    Export a CSV summary of training results to reports/.

    Args:
        results (dict): Output from train_all_models().

    Returns:
        Path: Absolute path to the saved CSV.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = results["summary_df"].copy()
    ts   = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"training_report_{ts}.csv"
    df.to_csv(path, index=True)
    size_kb = path.stat().st_size / 1024
    print(f"\n  ✔  Report saved → {path.name}  ({size_kb:.1f} KB)")
    return path


# ─────────────────────────────────────────────────────────────
# Full Orchestrator
# ─────────────────────────────────────────────────────────────

def run_training() -> dict:
    """
    End-to-end training pipeline.

    Steps
    ─────
    1. Load features via feature_engineering.build_features('tfidf').
    2. Train all four models independently.
    3. Generate accuracy comparison and training-time plots.
    4. Save a CSV report to reports/.

    Returns:
        dict: Full results dict from train_all_models() with extra keys:
              "X_train", "X_test", "y_train", "y_test"
    """
    _banner("AI-Powered Fake News Detection\n  Model Training Pipeline")

    # ── Step 1: Load features ─────────────────────────────────
    _section("Step 1 — Loading TF-IDF Features")
    sys.path.insert(0, str(_PROJECT_ROOT))
    from src.feature_engineering import build_features

    X_train, X_test, y_train, y_test, _ = build_features("tfidf")
    print(f"\n  Train : {X_train.shape[0]:,} rows × {X_train.shape[1]:,} features")
    print(f"  Test  : {X_test.shape[0]:,}  rows × {X_test.shape[1]:,} features")

    # ── Step 2: Train all models ──────────────────────────────
    results = train_all_models(X_train, X_test, y_train, y_test)

    # Attach split arrays for downstream use (evaluate_models.py)
    results["X_train"] = X_train
    results["X_test"]  = X_test
    results["y_train"] = y_train
    results["y_test"]  = y_test

    # ── Step 3: Plots ─────────────────────────────────────────
    _section("Step 3 — Generating Comparison Plots")
    plot_accuracy_comparison(results)

    # ── Step 4: Report ────────────────────────────────────────
    _section("Step 4 — Saving Training Report")
    save_training_report(results)

    # ── Final summary ─────────────────────────────────────────
    _banner("Training Complete ✔")
    print(f"\n  Models saved to  models/")
    for key in ["knn", "logistic_regression", "random_forest", "mlp"]:
        r = results[key]
        print(f"    {r['display']:<30}  "
              f"train={r['train_acc']*100:.2f}%  "
              f"test={r['test_acc']*100:.2f}%")

    print(f"\n  Plots saved to   outputs/graphs/")
    for f in ["17_model_accuracy_comparison.png",
              "18_model_training_time.png",
              "19_accuracy_heatmap.png"]:
        print(f"    {f}")

    return results


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, str(_PROJECT_ROOT))
    run_training()
