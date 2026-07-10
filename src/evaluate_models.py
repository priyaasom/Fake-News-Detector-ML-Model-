# =============================================================
# evaluate_models.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Comprehensive evaluation of all trained models using standard
#   classification metrics and visualizations.
#
# For each model, generates:
#   ✓ Accuracy, Precision, Recall, F1-Score
#   ✓ Classification Report (per-class metrics)
#   ✓ Confusion Matrix (saved as PNG heatmap)
#   ✓ ROC Curve with AUC score
#   ✓ All metrics comparison table (ranked by accuracy)
#
# Outputs:
#   - Individual confusion matrix PNGs → outputs/confusion_matrices/
#   - Combined ROC curve plot → outputs/graphs/
#   - Metrics comparison CSV → reports/
#   - Professional console tables
#
# Standalone usage:
#   python src/evaluate_models.py
#
# =============================================================

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR    = _PROJECT_ROOT / "models"
GRAPHS_DIR    = _PROJECT_ROOT / "outputs" / "graphs"
CM_DIR        = _PROJECT_ROOT / "outputs" / "confusion_matrices"
REPORTS_DIR   = _PROJECT_ROOT / "reports"

FIGURE_DPI = 150
LABEL_MAP  = {0: "FAKE", 1: "REAL"}

# Model registry: display_name → (filename, needs_dense)
MODEL_REGISTRY = {
    "K-Nearest Neighbors":    ("knn.pkl",                 False),
    "Logistic Regression":    ("logistic_regression.pkl", False),
    "Random Forest":          ("random_forest.pkl",       False),
    "Multi-Layer Perceptron": ("mlp.pkl",                 True),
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


# ─────────────────────────────────────────────────────────────
# Core: Evaluate a Single Model
# ─────────────────────────────────────────────────────────────

def evaluate_single_model(
    name: str,
    model,
    X_test,
    y_test,
    y_pred: np.ndarray = None,
    y_prob: np.ndarray = None,
) -> dict:
    """
    Compute all evaluation metrics for one trained model.

    Args:
        name (str):         Display name of the model.
        model:              Fitted scikit-learn estimator.
        X_test:             Test feature matrix (sparse or dense).
        y_test:             Test labels (pd.Series or np.ndarray).
        y_pred (optional):  Pre-computed predictions (if None, calls model.predict).
        y_prob (optional):  Pre-computed probabilities (if None, calls model.predict_proba).

    Returns:
        dict: {
            "name":        str,
            "accuracy":    float,
            "precision":   float,
            "recall":      float,
            "f1":          float,
            "roc_auc":     float or None,
            "y_pred":      np.ndarray,
            "y_prob":      np.ndarray or None,
            "conf_matrix": np.ndarray (2x2),
            "report":      str (classification_report output),
        }
    """
    # ── Predict ───────────────────────────────────────────────
    if y_pred is None:
        y_pred = model.predict(X_test)

    if y_prob is None and hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]  # prob of class 1 (REAL)

    # ── Metrics ───────────────────────────────────────────────
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="binary", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="binary", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="binary", zero_division=0)

    # ROC-AUC requires probability scores
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None

    # ── Confusion Matrix ──────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)

    # ── Classification Report ─────────────────────────────────
    report = classification_report(
        y_test, y_pred,
        target_names=[LABEL_MAP[0], LABEL_MAP[1]],
        digits=4,
        zero_division=0,
    )

    return {
        "name":        name,
        "accuracy":    acc,
        "precision":   prec,
        "recall":      rec,
        "f1":          f1,
        "roc_auc":     auc,
        "y_pred":      y_pred,
        "y_prob":      y_prob,
        "conf_matrix": cm,
        "report":      report,
    }

# ─────────────────────────────────────────────────────────────
# Print: Professional Console Tables
# ─────────────────────────────────────────────────────────────

def print_model_metrics(result: dict) -> None:
    """
    Print a professional metrics table for a single model to console.

    Shows accuracy, precision, recall, F1, and ROC-AUC with a
    box-drawing border for clean visual separation.

    Args:
        result (dict): Output from evaluate_single_model().
    """
    name    = result["name"]
    acc     = result["accuracy"]   * 100
    prec    = result["precision"]  * 100
    rec     = result["recall"]     * 100
    f1      = result["f1"]         * 100
    auc     = result["roc_auc"]
    auc_str = f"{auc * 100:.4f}%" if auc is not None else "  N/A    "

    print(f"\n  ╔{'═' * 48}╗")
    print(f"  ║  {name:<46}║")
    print(f"  ╠{'═' * 48}╣")
    print(f"  ║  {'Metric':<26} {'Value':>18}  ║")
    print(f"  ╠{'─' * 48}╣")
    print(f"  ║  {'Accuracy':<26} {acc:>17.4f}%  ║")
    print(f"  ║  {'Precision':<26} {prec:>17.4f}%  ║")
    print(f"  ║  {'Recall':<26} {rec:>17.4f}%  ║")
    print(f"  ║  {'F1 Score':<26} {f1:>17.4f}%  ║")
    print(f"  ║  {'ROC-AUC':<26} {auc_str:>18}  ║")
    print(f"  ╠{'─' * 48}╣")

    # Confusion matrix inline
    cm = result["conf_matrix"]
    tn, fp, fn, tp = cm.ravel()
    print(f"  ║  Confusion Matrix:                              ║")
    print(f"  ║     Predicted → FAKE     REAL                  ║")
    print(f"  ║  Actual FAKE    {tn:>5}    {fp:>5}  (TN / FP)         ║")
    print(f"  ║  Actual REAL    {fn:>5}    {tp:>5}  (FN / TP)         ║")
    print(f"  ╚{'═' * 48}╝")

    # Classification report
    print(f"\n  Classification Report — {name}")
    print(f"  {'─' * 50}")
    for line in result["report"].splitlines():
        print(f"  {line}")


def print_comparison_table(df: pd.DataFrame) -> None:
    """
    Print a professionally formatted comparison table of all models,
    sorted by Accuracy (descending).

    Args:
        df (pd.DataFrame): Comparison dataframe from build_comparison_df().
    """
    _section("Final Model Comparison — Sorted by Accuracy")

    # Column widths
    W  = {"Model": 28, "Accuracy": 10, "Precision": 10,
          "Recall": 10, "F1 Score": 10, "ROC-AUC": 10}

    # Header
    header = (
        f"  {'Rank':<5} "
        f"{'Model':<{W['Model']}} "
        f"{'Accuracy':>{W['Accuracy']}} "
        f"{'Precision':>{W['Precision']}} "
        f"{'Recall':>{W['Recall']}} "
        f"{'F1 Score':>{W['F1 Score']}} "
        f"{'ROC-AUC':>{W['ROC-AUC']}}"
    )
    sep = "  " + "─" * (len(header) - 2)

    print(f"\n{sep}")
    print(header)
    print(sep)

    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    for i, row in df.iterrows():
        rank = i
        medal = medals.get(rank, "  ")
        auc_val = row["ROC-AUC (%)"]
        auc_str = f"{auc_val:9.4f}%" if auc_val > 0 else "       N/A"

        print(
            f"  {medal}{rank:<4} "
            f"{row['Model']:<{W['Model']}} "
            f"{row['Accuracy (%)']:>{W['Accuracy']}.4f}% "
            f"{row['Precision (%)']:>{W['Precision']}.4f}% "
            f"{row['Recall (%)']:>{W['Recall']}.4f}% "
            f"{row['F1 Score (%)']:>{W['F1 Score']}.4f}% "
            f"{auc_str}"
        )
    print(sep)

    best = df.iloc[0]
    print(f"\n  🏆  Best Model : {best['Model']}")
    print(f"      Accuracy  : {best['Accuracy (%)']:.4f}%")
    print(f"      F1 Score  : {best['F1 Score (%)']:.4f}%")
    if best["ROC-AUC (%)"] > 0:
        print(f"      ROC-AUC   : {best['ROC-AUC (%)']:.4f}%")

# ─────────────────────────────────────────────────────────────
# Visualisation: Confusion Matrices
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(result: dict, save_dir: Path = CM_DIR) -> Path:
    """
    Plot and save a polished seaborn confusion matrix heatmap.

    Displays both raw counts and percentages inside each cell.
    A distinct colour accent per model makes charts easy to identify.

    Args:
        result (dict): Output from evaluate_single_model().
        save_dir (Path): Directory to save the PNG.

    Returns:
        Path: Saved file path.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    cm    = result["conf_matrix"]
    name  = result["name"]
    acc   = result["accuracy"] * 100

    # Normalise to percentages (row-wise)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    # Build annotation strings: "count\n(pct%)"
    annot = np.array([
        [f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)" for j in range(2)]
        for i in range(2)
    ])

    color_maps = {
        "K-Nearest Neighbors":    "Blues",
        "Logistic Regression":    "Purples",
        "Random Forest":          "Greens",
        "Multi-Layer Perceptron": "Oranges",
    }
    cmap = color_maps.get(name, "Blues")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        ax=ax,
        annot=annot,
        fmt="",
        cmap=cmap,
        linewidths=2,
        linecolor="white",
        xticklabels=["FAKE (0)", "REAL (1)"],
        yticklabels=["FAKE (0)", "REAL (1)"],
        cbar_kws={"label": "Count"},
        annot_kws={"size": 12, "weight": "bold"},
    )

    ax.set_title(
        f"Confusion Matrix — {name}\nAccuracy: {acc:.4f}%",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Label",    fontsize=11, labelpad=8)
    ax.tick_params(axis="both", labelsize=10)

    # Add TP / TN / FP / FN labels
    tn, fp, fn, tp = cm.ravel()
    for (r, c), label in [((0,0), "TN"), ((0,1), "FP"),
                           ((1,0), "FN"), ((1,1), "TP")]:
        ax.text(c + 0.5, r + 0.82, label,
                ha="center", va="center",
                fontsize=9, color="grey", fontstyle="italic")

    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_")
    path = save_dir / f"cm_{safe_name}.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  ✔  Confusion matrix saved → {path.name}")
    plt.close(fig)
    return path


def plot_all_confusion_matrices(all_results: list) -> None:
    """
    Plot a single 2x2 grid figure containing all 4 confusion matrices.

    Args:
        all_results (list): List of result dicts from evaluate_single_model().
    """
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Confusion Matrices — All Models",
                 fontsize=15, fontweight="bold", y=1.01)

    color_maps = ["Blues", "Purples", "Greens", "Oranges"]

    for ax, result, cmap in zip(axes.flatten(), all_results, color_maps):
        cm    = result["conf_matrix"]
        name  = result["name"]
        acc   = result["accuracy"] * 100
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

        annot = np.array([
            [f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ])

        sns.heatmap(
            cm, ax=ax, annot=annot, fmt="", cmap=cmap,
            linewidths=2, linecolor="white",
            xticklabels=["FAKE", "REAL"],
            yticklabels=["FAKE", "REAL"],
            cbar=False,
            annot_kws={"size": 11, "weight": "bold"},
        )
        ax.set_title(f"{name}\nAcc: {acc:.2f}%",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual",    fontsize=9)

        # TP/TN/FP/FN labels
        tn, fp, fn, tp = cm.ravel()
        for (r, c), lbl in [((0,0),"TN"),((0,1),"FP"),
                             ((1,0),"FN"),((1,1),"TP")]:
            ax.text(c+0.5, r+0.82, lbl, ha="center",
                    fontsize=8, color="grey", fontstyle="italic")

    plt.tight_layout()
    path = GRAPHS_DIR / "20_all_confusion_matrices.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  ✔  Combined confusion matrices → {path.name}")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────
# Visualisation: ROC Curves
# ─────────────────────────────────────────────────────────────

def plot_roc_curves(all_results: list, y_test) -> None:
    """
    Plot overlaid ROC curves for all models on a single figure.

    Models without probability scores (if any) are skipped.
    Diagonal reference line (random classifier) is shown.

    Args:
        all_results (list): List of result dicts from evaluate_single_model().
        y_test:             True test labels.
    """
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle("ROC Curves — All Models",
                 fontsize=14, fontweight="bold")

    colors = ["#3498db", "#9b59b6", "#2ecc71", "#e67e22"]
    line_styles = ["-", "--", "-.", ":"]

    for result, color, ls in zip(all_results, colors, line_styles):
        name  = result["name"]
        y_prob = result["y_prob"]
        auc   = result["roc_auc"]

        if y_prob is None or auc is None:
            print(f"  ⚠  {name} — no probability scores, skipping ROC")
            continue

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax.plot(
            fpr, tpr,
            color=color, linestyle=ls, linewidth=2,
            label=f"{name}  (AUC = {auc:.4f})",
        )

    # Random classifier baseline
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5,
            label="Random Classifier (AUC = 0.5000)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=11)
    ax.set_ylabel("True Positive Rate (TPR)",  fontsize=11)
    ax.set_title("Receiver Operating Characteristic", fontsize=11, pad=8)
    ax.legend(loc="lower right", fontsize=10, frameon=True, shadow=True)
    ax.grid(alpha=0.3, linestyle=":")

    plt.tight_layout()
    path = GRAPHS_DIR / "21_roc_curves.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  ✔  ROC curves saved → {path.name}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Build Comparison DataFrame
# ─────────────────────────────────────────────────────────────

def build_comparison_df(all_results: list) -> pd.DataFrame:
    """
    Build a pandas DataFrame summarising all model metrics,
    sorted by Accuracy (descending).

    Args:
        all_results (list): List of result dicts.

    Returns:
        pd.DataFrame: Comparison table with columns:
                      [Model, Accuracy (%), Precision (%), Recall (%),
                       F1 Score (%), ROC-AUC (%)]
    """
    rows = []
    for r in all_results:
        rows.append({
            "Model":         r["name"],
            "Accuracy (%)":  r["accuracy"]  * 100,
            "Precision (%)": r["precision"] * 100,
            "Recall (%)":    r["recall"]    * 100,
            "F1 Score (%)":  r["f1"]        * 100,
            "ROC-AUC (%)":   r["roc_auc"] * 100 if r["roc_auc"] else 0,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
    df.index += 1  # 1-indexed rank
    return df


def save_comparison_report(df: pd.DataFrame) -> Path:
    """
    Save the comparison dataframe to a timestamped CSV in reports/.

    Args:
        df (pd.DataFrame): Comparison dataframe.

    Returns:
        Path: Saved CSV path.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts   = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"evaluation_report_{ts}.csv"
    df.to_csv(path, index=True, index_label="Rank")
    size_kb = path.stat().st_size / 1024
    print(f"\n  ✔  Evaluation report saved → {path.name}  ({size_kb:.1f} KB)")
    return path

# ─────────────────────────────────────────────────────────────
# Full Orchestrator
# ─────────────────────────────────────────────────────────────

def run_evaluation() -> dict:
    """
    End-to-end evaluation pipeline.

    Steps
    ─────
    1. Load TF-IDF features (test split).
    2. Load all 4 trained models.
    3. Evaluate each model independently (metrics + confusion matrix).
    4. Print individual classification reports.
    5. Plot confusion matrices (individual + combined 2x2 grid).
    6. Plot overlaid ROC curves.
    7. Build comparison DataFrame (sorted by accuracy).
    8. Print professional comparison table.
    9. Save comparison report CSV.

    Returns:
        dict: {
            "results":       list of evaluation dicts,
            "comparison_df": pd.DataFrame,
            "X_test":        test features,
            "y_test":        test labels,
        }
    """
    _banner("AI-Powered Fake News Detection\n  Model Evaluation Pipeline")

    # ── Step 1: Load features ─────────────────────────────────
    _section("Step 1 — Loading TF-IDF Test Features")
    sys.path.insert(0, str(_PROJECT_ROOT))
    from src.feature_engineering import build_features

    _, X_test, _, y_test, _ = build_features("tfidf")
    print(f"\n  Test set : {X_test.shape[0]:,} rows × {X_test.shape[1]:,} features")

    # ── Step 2: Evaluate all models ───────────────────────────
    _section("Step 2 — Evaluating All Models")

    all_results = []
    X_test_dense = X_test.toarray() if sp.issparse(X_test) else X_test

    for display_name, (filename, needs_dense) in MODEL_REGISTRY.items():
        print(f"\n  Evaluating: {display_name} …")
        model = joblib.load(MODELS_DIR / filename)
        Xte = X_test_dense if needs_dense else X_test

        result = evaluate_single_model(display_name, model, Xte, y_test)
        all_results.append(result)
        print(f"    Accuracy : {result['accuracy'] * 100:.4f}%")
        print(f"    F1 Score : {result['f1'] * 100:.4f}%")
        if result["roc_auc"]:
            print(f"    ROC-AUC  : {result['roc_auc'] * 100:.4f}%")

    # ── Step 3: Print detailed metrics ────────────────────────
    _section("Step 3 — Classification Reports")
    for result in all_results:
        print_model_metrics(result)

    # ── Step 4: Individual confusion matrices ─────────────────
    _section("Step 4 — Saving Confusion Matrices")
    for result in all_results:
        plot_confusion_matrix(result)

    # ── Step 5: Combined confusion matrices ───────────────────
    print(f"\n  Generating combined confusion matrix grid …")
    plot_all_confusion_matrices(all_results)

    # ── Step 6: ROC curves ────────────────────────────────────
    _section("Step 5 — Generating ROC Curves")
    plot_roc_curves(all_results, y_test)

    # ── Step 7: Comparison DataFrame ──────────────────────────
    _section("Step 6 — Building Comparison Table")
    comparison_df = build_comparison_df(all_results)
    print_comparison_table(comparison_df)

    # ── Step 8: Save report ───────────────────────────────────
    save_comparison_report(comparison_df)

    # ── Final summary ─────────────────────────────────────────
    _banner("Evaluation Complete ✔")
    print(f"\n  Outputs generated:")
    print(f"    Individual confusion matrices → outputs/confusion_matrices/")
    print(f"    Combined confusion matrix     → outputs/graphs/20_all_confusion_matrices.png")
    print(f"    ROC curves                    → outputs/graphs/21_roc_curves.png")
    print(f"    Comparison report CSV         → reports/evaluation_report_<timestamp>.csv")

    best = comparison_df.iloc[0]
    print(f"\n  🏆 Best Model: {best['Model']}")
    print(f"     Accuracy : {best['Accuracy (%)']:.4f}%")
    print(f"     Precision: {best['Precision (%)']:.4f}%")
    print(f"     Recall   : {best['Recall (%)']:.4f}%")
    print(f"     F1 Score : {best['F1 Score (%)']:.4f}%")
    if best["ROC-AUC (%)"] > 0:
        print(f"     ROC-AUC  : {best['ROC-AUC (%)']:.4f}%")

    return {
        "results":       all_results,
        "comparison_df": comparison_df,
        "X_test":        X_test,
        "y_test":        y_test,
    }


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, str(_PROJECT_ROOT))
    run_evaluation()
