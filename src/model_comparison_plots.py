# =============================================================
# model_comparison_plots.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Generate professional IEEE-quality comparison visualizations
#   from saved evaluation results — no model retraining required.
#
# Figures generated (saved to outputs/graphs/model_comparison/):
#   01_accuracy_comparison.png
#   02_precision_comparison.png
#   03_recall_comparison.png
#   04_f1_comparison.png
#   05_all_metrics_grouped.png
#   06_radar_chart.png
#   07_metrics_heatmap.png
#   08_roc_auc_comparison.png
#   09_summary_dashboard.png
#
# Standalone usage:
#   python src/model_comparison_plots.py
#
# =============================================================

import sys
import warnings
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR   = _PROJECT_ROOT / "reports"
OUTPUT_DIR    = _PROJECT_ROOT / "outputs" / "graphs" / "model_comparison"

# ─────────────────────────────────────────────────────────────
# IEEE-Quality Style Constants
# ─────────────────────────────────────────────────────────────
FIGURE_DPI   = 200
FONT_FAMILY  = "DejaVu Sans"

# Colour palette — distinct, colour-blind friendly, IEEE-print safe
MODEL_COLORS = {
    "Random Forest":          "#1a5276",   # deep navy
    "Logistic Regression":    "#1e8449",   # forest green
    "Multi-Layer Perceptron": "#b7950b",   # gold
    "K-Nearest Neighbors":    "#922b21",   # deep red
}

METRIC_COLORS = {
    "Accuracy (%)":  "#2471a3",
    "Precision (%)": "#1e8449",
    "Recall (%)":    "#d35400",
    "F1 Score (%)":  "#7d3c98",
    "ROC-AUC (%)":   "#1a5276",
}

# Short names for axes
SHORT_NAMES = {
    "Random Forest":          "Random\nForest",
    "Logistic Regression":    "Logistic\nRegression",
    "Multi-Layer Perceptron": "MLP\n(Neural Net)",
    "K-Nearest Neighbors":    "KNN",
}

plt.rcParams.update({
    "font.family":        FONT_FAMILY,
    "font.size":          10,
    "axes.titlesize":     12,
    "axes.titleweight":   "bold",
    "axes.labelsize":     10,
    "axes.labelweight":   "bold",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "figure.facecolor":   "white",
    "axes.facecolor":     "#fafafa",
    "axes.grid":          True,
    "grid.alpha":         0.35,
    "grid.linestyle":     "--",
    "grid.linewidth":     0.6,
})

# ─────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────

def load_evaluation_results() -> pd.DataFrame:
    """
    Load the most recent evaluation CSV from reports/.
    Returns a DataFrame indexed by rank with all metric columns.
    """
    files = sorted(REPORTS_DIR.glob("evaluation_report*.csv"))
    if not files:
        raise FileNotFoundError(
            "No evaluation report found in reports/.\n"
            "Run: python src/evaluate_models.py first."
        )
    path = files[-1]
    df   = pd.read_csv(path, index_col=0)
    print(f"  Loaded: {path.name}")
    print(f"  Models: {list(df['Model'])}")
    return df


def _save(fig: plt.Figure, filename: str) -> Path:
    """Save figure and print confirmation."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight",
                facecolor="white")
    size_kb = path.stat().st_size / 1024
    print(f"  ✔  {filename:<45}  {size_kb:>6.1f} KB")
    plt.close(fig)
    return path


def _bar_colors(df: pd.DataFrame) -> list:
    """Return per-row colour list matching MODEL_COLORS."""
    return [MODEL_COLORS.get(m, "#555555") for m in df["Model"]]


def _annotate_bars(ax, bars, values, fmt="{:.2f}%", offset_frac=0.003,
                   fontsize=8.5):
    """Add value labels on top of each bar."""
    values = np.asarray(values)
    max_val = float(values.max()) if len(values) > 0 else 1
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_val * offset_frac,
            fmt.format(val),
            ha="center", va="bottom",
            fontsize=fontsize, fontweight="bold",
            color="#2c3e50",
        )


def _format_yaxis(ax, metric: str, df: pd.DataFrame, col: str,
                  pad_bottom: float = 3.0, pad_top: float = 2.0):
    """Set y-axis limits tight around data values for readability."""
    vals = df[col].values
    ymin = max(0, min(vals) - pad_bottom)
    ymax = min(100, max(vals) + pad_top)
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

# ─────────────────────────────────────────────────────────────
# Plot 01 — Accuracy Comparison
# ─────────────────────────────────────────────────────────────

def plot_accuracy_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Horizontal bar chart — Accuracy (%) for all models, ranked
    highest to lowest. Best model highlighted with a gold star.
    """
    col    = "Accuracy (%)"
    sorted_df = df.sort_values(col, ascending=True)   # ascending for barh
    models = [SHORT_NAMES.get(m, m) for m in sorted_df["Model"]]
    values = sorted_df[col].values
    colors = [MODEL_COLORS.get(m, "#555") for m in sorted_df["Model"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(models, values, color=colors, edgecolor="white",
                   linewidth=0.8, height=0.55)

    # Value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}%", va="center", fontsize=9, fontweight="bold",
                color="#2c3e50")

    # Star on best
    best_val = values[-1]
    ax.text(best_val - 1.5, len(models) - 1,
            "★ BEST", va="center", fontsize=9,
            fontweight="bold", color="white")

    ax.set_xlabel("Accuracy (%)", fontweight="bold")
    ax.set_title("Model Accuracy Comparison",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(0, 107)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.axvline(x=50, color="#e74c3c", linestyle=":", linewidth=1,
               alpha=0.6, label="Random baseline (50%)")
    ax.legend(loc="lower right", fontsize=8)

    # IEEE caption
    fig.text(0.5, -0.02,
             "Fig. 1 — Test accuracy on 7,718 held-out articles "
             "(TF-IDF, max_features=5000, random_state=42)",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 02 — Precision Comparison
# ─────────────────────────────────────────────────────────────

def plot_precision_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Vertical bar chart — Precision (%) for all models.
    Precision = TP / (TP + FP) — how many predicted REAL are actually REAL.
    """
    col    = "Precision (%)"
    sorted_df = df.sort_values(col, ascending=False).reset_index(drop=True)
    x      = np.arange(len(sorted_df))
    colors = [MODEL_COLORS.get(m, "#555") for m in sorted_df["Model"]]
    labels = [SHORT_NAMES.get(m, m) for m in sorted_df["Model"]]
    values = sorted_df[col].values

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(x, values, color=colors, edgecolor="white",
                  linewidth=0.8, width=0.55)
    _annotate_bars(ax, bars, values)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Precision (%)", fontweight="bold")
    ax.set_title("Model Precision Comparison\n"
                 "(Precision = TP / (TP + FP))",
                 fontsize=13, fontweight="bold", pad=10)
    _format_yaxis(ax, col, sorted_df, col)

    # Interpretation note
    ax.annotate(
        "KNN: 100% precision but\nnear-zero recall (predicts\nalmost everything as FAKE)",
        xy=(x[-1], values[-1]),
        xytext=(x[-1] - 1.4, values[-1] - 12),
        fontsize=7.5, color="#922b21",
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )

    fig.text(0.5, -0.02,
             "Fig. 2 — Precision scores on test set. "
             "High precision means few false positive detections.",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 03 — Recall Comparison
# ─────────────────────────────────────────────────────────────

def plot_recall_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Vertical bar chart — Recall (%) for all models.
    Recall = TP / (TP + FN) — how many actual REAL articles are caught.
    """
    col    = "Recall (%)"
    sorted_df = df.sort_values(col, ascending=False).reset_index(drop=True)
    x      = np.arange(len(sorted_df))
    colors = [MODEL_COLORS.get(m, "#555") for m in sorted_df["Model"]]
    labels = [SHORT_NAMES.get(m, m) for m in sorted_df["Model"]]
    values = sorted_df[col].values

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(x, values, color=colors, edgecolor="white",
                  linewidth=0.8, width=0.55)
    _annotate_bars(ax, bars, values)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Recall (%)", fontweight="bold")
    ax.set_title("Model Recall Comparison\n"
                 "(Recall = TP / (TP + FN))",
                 fontsize=13, fontweight="bold", pad=10)
    _format_yaxis(ax, col, sorted_df, col, pad_bottom=15)

    # KNN annotation
    knn_idx = list(sorted_df["Model"]).index("K-Nearest Neighbors")
    ax.annotate(
        f"KNN Recall:\n{values[knn_idx]:.2f}%\n(mostly predicts FAKE)",
        xy=(x[knn_idx], values[knn_idx]),
        xytext=(x[knn_idx] + 0.3, values[knn_idx] + 10),
        fontsize=7.5, color="#922b21",
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )

    fig.text(0.5, -0.02,
             "Fig. 3 — Recall scores on test set. "
             "High recall means few missed fake articles.",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────────
# Plot 04 — F1 Score Comparison
# ─────────────────────────────────────────────────────────────

def plot_f1_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Vertical bar chart — F1 Score (%) for all models.
    F1 = harmonic mean of Precision and Recall.
    Best overall metric for imbalanced classification tasks.
    """
    col    = "F1 Score (%)"
    sorted_df = df.sort_values(col, ascending=False).reset_index(drop=True)
    x      = np.arange(len(sorted_df))
    colors = [MODEL_COLORS.get(m, "#555") for m in sorted_df["Model"]]
    labels = [SHORT_NAMES.get(m, m) for m in sorted_df["Model"]]
    values = sorted_df[col].values

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(x, values, color=colors, edgecolor="white",
                  linewidth=0.8, width=0.55)
    _annotate_bars(ax, bars, values)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("F1 Score (%)", fontweight="bold")
    ax.set_title("Model F1 Score Comparison\n"
                 "(F1 = 2 × Precision × Recall / (Precision + Recall))",
                 fontsize=13, fontweight="bold", pad=10)
    _format_yaxis(ax, col, sorted_df, col, pad_bottom=15)

    # Best model badge
    ax.text(x[0], values[0] + 0.5, "🏆 BEST", ha="center",
            fontsize=9, fontweight="bold", color=colors[0])

    fig.text(0.5, -0.02,
             "Fig. 4 — F1 Score (harmonic mean of precision and recall). "
             "Primary metric for fake news detection tasks.",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 05 — All Metrics Grouped Bar Chart
# ─────────────────────────────────────────────────────────────

def plot_all_metrics_grouped(df: pd.DataFrame) -> plt.Figure:
    """
    Grouped bar chart showing Accuracy, Precision, Recall, and F1
    for all models side by side. KNN shown on a separate inset to
    handle its extreme outlier values cleanly.
    """
    metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]
    metric_short = ["Accuracy", "Precision", "Recall", "F1 Score"]
    metric_colors = ["#2471a3", "#1e8449", "#d35400", "#7d3c98"]

    # Exclude KNN from main chart (distorts scale), show separately
    main_df = df[df["Model"] != "K-Nearest Neighbors"].copy()
    knn_df  = df[df["Model"] == "K-Nearest Neighbors"].copy()

    fig, (ax_main, ax_knn) = plt.subplots(
        1, 2, figsize=(14, 6),
        gridspec_kw={"width_ratios": [3, 1]},
    )
    fig.suptitle("All Metrics Comparison Across Models",
                 fontsize=14, fontweight="bold", y=1.01)

    # ── Main chart (RF, LR, MLP) ─────────────────────────────
    n_models  = len(main_df)
    n_metrics = len(metrics)
    bar_width = 0.22
    x = np.arange(n_models)

    for i, (metric, mcolor, mshort) in enumerate(
            zip(metrics, metric_colors, metric_short)):
        offset = (i - n_metrics / 2 + 0.5) * bar_width
        vals   = main_df[metric].values
        bars   = ax_main.bar(
            x + offset, vals, bar_width,
            label=mshort, color=mcolor, alpha=0.85,
            edgecolor="white", linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            ax_main.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                f"{v:.1f}",
                ha="center", fontsize=6.5, fontweight="bold",
                color="#2c3e50", rotation=0,
            )

    ax_main.set_xticks(x)
    ax_main.set_xticklabels(
        [SHORT_NAMES.get(m, m) for m in main_df["Model"]], fontsize=9)
    ax_main.set_ylabel("Score (%)", fontweight="bold")
    ax_main.set_ylim(94, 101.5)
    ax_main.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_main.set_title("RF, Logistic Regression, MLP\n(y-axis: 94%–101%)",
                      fontsize=10, fontweight="bold")
    ax_main.legend(loc="lower right", ncol=2, fontsize=8)

    # ── KNN inset chart ───────────────────────────────────────
    knn_vals  = [knn_df[m].values[0] for m in metrics]
    knn_bars  = ax_knn.bar(
        metric_short, knn_vals,
        color=metric_colors, alpha=0.85,
        edgecolor="white", linewidth=0.6, width=0.55,
    )
    for bar, v in zip(knn_bars, knn_vals):
        ax_knn.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{v:.1f}%",
            ha="center", fontsize=8, fontweight="bold", color="#2c3e50",
        )
    ax_knn.set_ylim(0, 115)
    ax_knn.set_title("K-Nearest Neighbors\n(full 0–100% scale)",
                     fontsize=10, fontweight="bold")
    ax_knn.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_knn.tick_params(axis="x", labelsize=8)
    ax_knn.set_facecolor("#fff8f0")

    fig.text(0.5, -0.03,
             "Fig. 5 — Grouped metric comparison. KNN shown on a separate panel "
             "due to precision/recall imbalance (100% precision, ~11% recall).",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 06 — Radar / Spider Chart
# ─────────────────────────────────────────────────────────────

def plot_radar_chart(df: pd.DataFrame) -> plt.Figure:
    """
    Spider/radar chart overlaying all 4 models across 5 metrics.
    Ideal for a high-level at-a-glance comparison in a report.
    """
    metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)",
               "F1 Score (%)", "ROC-AUC (%)"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    N    = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]   # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8),
                           subplot_kw={"projection": "polar"})
    fig.suptitle("Model Performance Radar Chart\n(All Metrics)",
                 fontsize=13, fontweight="bold", y=1.01)

    # Normalise to [0, 1] for plotting
    # Use min-max of each metric across the 4 models
    col_min = df[metrics].min()
    col_max = df[metrics].max()

    for _, row in df.iterrows():
        model  = row["Model"]
        color  = MODEL_COLORS.get(model, "#555")
        vals   = [(row[m] - col_min[m]) / max(col_max[m] - col_min[m], 1e-9)
                  for m in metrics]
        vals  += vals[:1]

        ax.plot(angles, vals, color=color, linewidth=2, linestyle="solid",
                label=model)
        ax.fill(angles, vals, color=color, alpha=0.10)

    # Axis labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=10, fontweight="bold")
    ax.set_yticklabels([])
    ax.set_ylim(0, 1)

    # Concentric grid labels
    for r, label in zip([0.25, 0.5, 0.75, 1.0],
                        ["25%", "50%", "75%", "100%"]):
        ax.text(np.pi / 2, r, label, ha="center", va="bottom",
                fontsize=7, color="#888")

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              fontsize=9, frameon=True, shadow=True)

    fig.text(0.5, -0.02,
             "Fig. 6 — Radar chart: normalised per-metric scores. "
             "Larger area = better overall performance.",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────────
# Plot 07 — Metrics Heatmap Table
# ─────────────────────────────────────────────────────────────

def plot_metrics_heatmap(df: pd.DataFrame) -> plt.Figure:
    """
    Annotated heatmap table — all metrics × all models.
    Cell colour intensity encodes relative performance.
    Designed to slot directly into an IEEE results table.
    """
    metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)",
               "F1 Score (%)", "ROC-AUC (%)"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    heat_df = df.set_index("Model")[metrics].copy()
    heat_df.columns = metric_labels
    heat_df.index   = [SHORT_NAMES.get(m, m).replace("\n", " ")
                       for m in heat_df.index]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.suptitle("Evaluation Metrics Heatmap — All Models",
                 fontsize=13, fontweight="bold", y=1.02)

    sns.heatmap(
        heat_df,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        linewidths=1.5,
        linecolor="white",
        cbar_kws={"label": "Score (%)", "shrink": 0.75},
        annot_kws={"size": 11, "weight": "bold"},
        vmin=0, vmax=100,
    )
    ax.set_xlabel("Metric", fontweight="bold", labelpad=8)
    ax.set_ylabel("Model", fontweight="bold", labelpad=8)
    ax.tick_params(axis="x", rotation=0,  labelsize=10)
    ax.tick_params(axis="y", rotation=0,  labelsize=9)

    fig.text(0.5, -0.04,
             "Fig. 7 — Performance heatmap. Darker green = higher score. "
             "KNN shows 100% precision but only 10.85% recall, "
             "indicating near-complete class collapse.",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 08 — ROC-AUC Comparison
# ─────────────────────────────────────────────────────────────

def plot_roc_auc_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Lollipop / dot-stem chart for ROC-AUC scores.
    More readable than bars when all values are close to 100%.
    """
    col       = "ROC-AUC (%)"
    sorted_df = df.sort_values(col, ascending=False).reset_index(drop=True)
    y         = np.arange(len(sorted_df))
    values    = sorted_df[col].values
    colors    = [MODEL_COLORS.get(m, "#555") for m in sorted_df["Model"]]
    labels    = [SHORT_NAMES.get(m, m).replace("\n", " ")
                 for m in sorted_df["Model"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("ROC-AUC Score Comparison",
                 fontsize=13, fontweight="bold")

    # Stems
    for yi, val, col_c in zip(y, values, colors):
        ax.plot([85, val], [yi, yi], color=col_c, linewidth=2,
                alpha=0.6, linestyle="-")
        ax.scatter(val, yi, color=col_c, s=160, zorder=5,
                   edgecolors="white", linewidth=1.5)
        ax.text(val + 0.2, yi, f"{val:.4f}%",
                va="center", fontsize=9, fontweight="bold", color=col_c)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("ROC-AUC (%)", fontweight="bold")
    ax.set_xlim(82, 104)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    # Perfect AUC reference
    ax.axvline(x=100, color="#27ae60", linestyle="--",
               linewidth=1, alpha=0.5, label="Perfect AUC (100%)")
    ax.axvline(x=50, color="#e74c3c", linestyle=":",
               linewidth=1, alpha=0.4, label="Random classifier (50%)")
    ax.legend(fontsize=8, loc="lower right")

    fig.text(0.5, -0.03,
             "Fig. 8 — ROC-AUC scores. AUC = 1.0 is perfect; "
             "AUC = 0.5 is random. All models well above random baseline.",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 09 — Summary Dashboard (2×2)
# ─────────────────────────────────────────────────────────────

def plot_summary_dashboard(df: pd.DataFrame) -> plt.Figure:
    """
    2×2 dashboard — Accuracy, Precision, Recall, F1 in a single figure.
    Designed as a full-page IEEE paper figure.
    """
    metrics = [
        ("Accuracy (%)",  "Accuracy",  "Fig. a"),
        ("Precision (%)", "Precision", "Fig. b"),
        ("Recall (%)",    "Recall",    "Fig. c"),
        ("F1 Score (%)",  "F1 Score",  "Fig. d"),
    ]
    metric_colors_list = ["#2471a3", "#1e8449", "#d35400", "#7d3c98"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "AI-Powered Fake News Detection\n"
        "Comprehensive Model Evaluation — Four Core Metrics",
        fontsize=14, fontweight="bold", y=1.02,
    )

    for ax, (col, short, subfig), bar_color in zip(
            axes.flatten(), metrics, metric_colors_list):

        sorted_df = df.sort_values(col, ascending=False).reset_index(drop=True)
        x      = np.arange(len(sorted_df))
        values = sorted_df[col].values
        colors = [MODEL_COLORS.get(m, "#555") for m in sorted_df["Model"]]
        labels = [SHORT_NAMES.get(m, m) for m in sorted_df["Model"]]

        bars = ax.bar(x, values, color=colors, edgecolor="white",
                      linewidth=0.8, width=0.55, alpha=0.88)
        _annotate_bars(ax, bars, values, fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel(f"{short} (%)", fontweight="bold", fontsize=9)
        ax.set_title(f"({subfig[-1]}) {short} Comparison",
                     fontsize=11, fontweight="bold")

        # Dynamic y-axis
        ymin = max(0,   min(values) - 8)
        ymax = min(105, max(values) + 3)
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

        # Best model label
        ax.text(x[0], values[0] + (ymax - ymin) * 0.015,
                "★", ha="center", fontsize=11,
                color=colors[0], fontweight="bold")

    # Shared legend
    legend_patches = [
        mpatches.Patch(color=c, label=m)
        for m, c in MODEL_COLORS.items()
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=4, fontsize=9, frameon=True, shadow=True,
               bbox_to_anchor=(0.5, -0.02))

    fig.text(0.5, -0.055,
             "Fig. 9 — Dashboard: four core metrics across all models. "
             "★ = best performer per metric. "
             "Test set: 7,718 articles | Features: TF-IDF (5,000 terms) | "
             "Split: 80/20 stratified | random_state = 42.",
             ha="center", fontsize=8, style="italic", color="#555")

    fig.tight_layout()
    return fig

# ─────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────

def run_all_plots() -> None:
    """
    Load evaluation results and generate + save all 9 figures.
    No model retraining — reads only from reports/evaluation_report*.csv.
    """
    print("\n" + "═" * 60)
    print("  AI-Powered Fake News Detection")
    print("  Model Comparison Visualizations")
    print("═" * 60)

    # ── Load data ─────────────────────────────────────────────
    print("\n  Loading evaluation results …")
    df = load_evaluation_results()
    print(f"\n  Saving figures to: {OUTPUT_DIR}")
    print()

    # ── Generate and save each plot ───────────────────────────
    plots = [
        ("01_accuracy_comparison.png",    plot_accuracy_comparison),
        ("02_precision_comparison.png",   plot_precision_comparison),
        ("03_recall_comparison.png",      plot_recall_comparison),
        ("04_f1_comparison.png",          plot_f1_comparison),
        ("05_all_metrics_grouped.png",    plot_all_metrics_grouped),
        ("06_radar_chart.png",            plot_radar_chart),
        ("07_metrics_heatmap.png",        plot_metrics_heatmap),
        ("08_roc_auc_comparison.png",     plot_roc_auc_comparison),
        ("09_summary_dashboard.png",      plot_summary_dashboard),
    ]

    for filename, plot_fn in plots:
        fig = plot_fn(df)
        _save(fig, filename)

    # ── Summary ───────────────────────────────────────────────
    print()
    print("═" * 60)
    print(f"  ✔  {len(plots)} figures saved to:")
    print(f"     outputs/graphs/model_comparison/")
    print("═" * 60)
    print()

    # Print the final comparison table to console
    print("  Final Rankings (sorted by Accuracy):")
    print(f"  {'─' * 72}")
    print(f"  {'Rank':<5} {'Model':<28} {'Acc':>8} {'Prec':>8} "
          f"{'Recall':>8} {'F1':>8} {'AUC':>8}")
    print(f"  {'─' * 72}")
    for _, row in df.iterrows():
        print(f"  {row.name:<5} {row['Model']:<28} "
              f"{row['Accuracy (%)']:>7.2f}% "
              f"{row['Precision (%)']:>7.2f}% "
              f"{row['Recall (%)']:>7.2f}% "
              f"{row['F1 Score (%)']:>7.2f}% "
              f"{row['ROC-AUC (%)']:>7.2f}%")
    print(f"  {'─' * 72}")


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_all_plots()
