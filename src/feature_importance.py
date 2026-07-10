# =============================================================
# feature_importance.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Extract and visualise feature importances from the trained
#   Random Forest model without any retraining.
#
# Method:
#   RandomForestClassifier stores mean decrease in impurity (MDI)
#   across all 200 trees in  model.feature_importances_.
#   Feature names come from tfidf_vectorizer.get_feature_names_out().
#
# Outputs:
#   outputs/graphs/random_forest_feature_importance.png   (top-20 bar)
#   outputs/graphs/model_comparison/10_feature_importance_top20.png
#   outputs/graphs/model_comparison/11_feature_importance_full.png
#   reports/random_forest_feature_importance.csv          (all 5,000 terms)
#
# Standalone usage:
#   python src/feature_importance.py
#
# =============================================================

import sys
import warnings
from pathlib import Path

import joblib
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
MODELS_DIR    = _PROJECT_ROOT / "models"
GRAPHS_DIR    = _PROJECT_ROOT / "outputs" / "graphs"
MC_DIR        = _PROJECT_ROOT / "outputs" / "graphs" / "model_comparison"
REPORTS_DIR   = _PROJECT_ROOT / "reports"

FIGURE_DPI = 200

# ─────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.labelsize":    10,
    "axes.labelweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.facecolor":  "white",
    "axes.facecolor":    "#fafafa",
})


# ─────────────────────────────────────────────────────────────
# Step 1 — Load Model & Vectorizer
# ─────────────────────────────────────────────────────────────

def load_artifacts():
    """
    Load the saved Random Forest model and TF-IDF vectorizer.

    Returns:
        tuple: (RandomForestClassifier, TfidfVectorizer)

    Raises:
        FileNotFoundError: If either .pkl file is missing.
    """
    rf_path  = MODELS_DIR / "random_forest.pkl"
    vec_path = MODELS_DIR / "tfidf_vectorizer.pkl"

    for p in [rf_path, vec_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"  File not found: {p}\n"
                "  Run: python src/train_models.py and "
                "python src/feature_engineering.py first."
            )

    model      = joblib.load(rf_path)
    vectorizer = joblib.load(vec_path)

    print(f"  Model      : {type(model).__name__}  "
          f"({model.n_estimators} trees)")
    print(f"  Vectorizer : {type(vectorizer).__name__}  "
          f"(vocab size = {len(vectorizer.vocabulary_):,})")
    return model, vectorizer


# ─────────────────────────────────────────────────────────────
# Step 2 — Build Feature Importance DataFrame
# ─────────────────────────────────────────────────────────────

def build_importance_df(model, vectorizer) -> pd.DataFrame:
    """
    Combine feature names with their Mean Decrease Impurity (MDI)
    importance scores from the Random Forest.

    Columns in the returned DataFrame:
        rank         — 1-indexed importance rank
        feature      — TF-IDF term string
        importance   — raw MDI score (sums to 1.0 across all features)
        importance_% — percentage contribution
        cumulative_% — cumulative percentage (top-N coverage)

    Args:
        model:      Fitted RandomForestClassifier.
        vectorizer: Fitted TfidfVectorizer (provides feature names).

    Returns:
        pd.DataFrame: All 5,000 features sorted by importance descending.
    """
    feature_names   = vectorizer.get_feature_names_out()
    importances     = model.feature_importances_

    df = pd.DataFrame({
        "feature":    feature_names,
        "importance": importances,
    })

    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"]         = df.index + 1
    df["importance_%"] = (df["importance"] * 100).round(6)
    df["cumulative_%"] = df["importance_%"].cumsum().round(4)

    # Reorder columns
    df = df[["rank", "feature", "importance", "importance_%", "cumulative_%"]]

    print(f"\n  Total features     : {len(df):,}")
    print(f"  Max importance     : {df['importance'].iloc[0]:.6f}  "
          f"→  '{df['feature'].iloc[0]}'")
    print(f"  Top-10 coverage    : {df['cumulative_%'].iloc[9]:.2f}%")
    print(f"  Top-20 coverage    : {df['cumulative_%'].iloc[19]:.2f}%")
    print(f"  Top-50 coverage    : {df['cumulative_%'].iloc[49]:.2f}%")
    print(f"  Top-100 coverage   : {df['cumulative_%'].iloc[99]:.2f}%")

    return df


# ─────────────────────────────────────────────────────────────
# Step 3 — Export CSV
# ─────────────────────────────────────────────────────────────

def export_csv(df: pd.DataFrame) -> Path:
    """
    Save the complete feature importance table to reports/.

    Args:
        df (pd.DataFrame): Full importance DataFrame (all 5,000 features).

    Returns:
        Path: Absolute path of the saved CSV.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "random_forest_feature_importance.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    size_kb = path.stat().st_size / 1024
    print(f"\n  ✔  CSV saved  →  {path.name}  ({size_kb:.1f} KB)")
    print(f"     Rows: {len(df):,}  (all 5,000 TF-IDF features)")
    return path


# ─────────────────────────────────────────────────────────────
# Step 4 — Top-20 Horizontal Bar Chart
# ─────────────────────────────────────────────────────────────

def plot_top20_bar(df: pd.DataFrame) -> plt.Figure:
    """
    Professional horizontal bar chart of the top-20 most important
    TF-IDF features ranked by Mean Decrease Impurity.

    Saved to BOTH:
        outputs/graphs/random_forest_feature_importance.png
        outputs/graphs/model_comparison/10_feature_importance_top20.png

    Args:
        df (pd.DataFrame): Full importance DataFrame from build_importance_df().

    Returns:
        plt.Figure
    """
    top20   = df.head(20).copy()
    features = top20["feature"].values
    scores   = top20["importance_%"].values

    # Reverse so highest appears at top
    features = features[::-1]
    scores   = scores[::-1]

    # Colour gradient — darker = more important
    cmap   = plt.cm.Blues                          # type: ignore
    colors = [cmap(0.4 + 0.6 * (i / len(features)))
              for i in range(len(features))]

    fig, ax = plt.subplots(figsize=(11, 8))

    bars = ax.barh(features, scores, color=colors,
                   edgecolor="white", linewidth=0.6, height=0.72)

    # Value labels on bars
    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_width() + scores.max() * 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}%",
            va="center", fontsize=8.5, fontweight="bold", color="#1a5276",
        )

    # ── Formatting ────────────────────────────────────────────
    ax.set_xlabel("Feature Importance — Mean Decrease Impurity (%)",
                  fontweight="bold", labelpad=8)
    ax.set_title(
        "Random Forest — Top 20 Most Important Features\n"
        "(TF-IDF Vocabulary, 200 Trees, Mean Decrease Impurity)",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xlim(0, scores.max() * 1.18)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.3f}%"))
    ax.tick_params(axis="y", labelsize=9.5)
    ax.tick_params(axis="x", labelsize=8.5)

    # Rank labels on the left side
    for i, (feat, score) in enumerate(zip(features, scores)):
        rank = 20 - i
        ax.text(-scores.max() * 0.01, i,
                f"#{rank}", va="center", ha="right",
                fontsize=7.5, color="#7f8c8d")

    # Coverage annotation box
    top20_coverage = df["cumulative_%"].iloc[19]
    ax.text(
        scores.max() * 0.98, 1,
        f"Top 20 features\ncover {top20_coverage:.2f}%\nof total importance",
        va="bottom", ha="right", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eaf2ff",
                  edgecolor="#2471a3", alpha=0.9),
        color="#1a5276",
    )

    # IEEE caption
    fig.text(
        0.5, -0.02,
        "Fig. 10 — Top-20 features by Mean Decrease Impurity (MDI) from "
        "Random Forest (200 trees). "
        "Feature importance represents average reduction in node impurity "
        "weighted by the proportion of samples reaching each node.",
        ha="center", fontsize=8, style="italic", color="#555", wrap=True,
    )

    fig.tight_layout()

    # Save to primary location
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    primary = GRAPHS_DIR / "random_forest_feature_importance.png"
    fig.savefig(primary, dpi=FIGURE_DPI, bbox_inches="tight",
                facecolor="white")
    size_kb = primary.stat().st_size / 1024
    print(f"  ✔  Saved  →  {primary.name}  ({size_kb:.1f} KB)")

    # Save to model_comparison folder too
    MC_DIR.mkdir(parents=True, exist_ok=True)
    secondary = MC_DIR / "10_feature_importance_top20.png"
    fig.savefig(secondary, dpi=FIGURE_DPI, bbox_inches="tight",
                facecolor="white")
    print(f"  ✔  Saved  →  model_comparison/{secondary.name}  "
          f"({secondary.stat().st_size/1024:.1f} KB)")

    return fig


# ─────────────────────────────────────────────────────────────
# Step 5 — Cumulative Importance Curve
# ─────────────────────────────────────────────────────────────

def plot_cumulative_importance(df: pd.DataFrame) -> plt.Figure:
    """
    Line chart showing cumulative feature importance vs number
    of features included. Shows how many terms capture 80/90/95%
    of the model's decision weight.

    Saved to outputs/graphs/model_comparison/11_cumulative_importance.png

    Args:
        df (pd.DataFrame): Full importance DataFrame.

    Returns:
        plt.Figure
    """
    x = np.arange(1, len(df) + 1)
    y = df["cumulative_%"].values

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(x, y, color="#1a5276", linewidth=2, label="Cumulative importance")
    ax.fill_between(x, y, alpha=0.08, color="#1a5276")

    # Threshold lines
    thresholds = [(80, "#e74c3c"), (90, "#e67e22"), (95, "#27ae60")]
    for pct, color in thresholds:
        idx = int(np.searchsorted(y, pct))
        ax.axhline(y=pct, color=color, linestyle="--",
                   linewidth=1.2, alpha=0.8)
        ax.axvline(x=idx, color=color, linestyle="--",
                   linewidth=1.2, alpha=0.8)
        ax.annotate(
            f"{pct}% importance\n→ top {idx:,} features",
            xy=(idx, pct),
            xytext=(idx + 100, pct - 7),
            fontsize=8, color=color, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
        )

    # Mark top-20
    top20_y = df["cumulative_%"].iloc[19]
    ax.scatter([20], [top20_y], color="#c0392b", s=80, zorder=5)
    ax.annotate(
        f"Top 20 = {top20_y:.2f}%",
        xy=(20, top20_y),
        xytext=(80, top20_y - 8),
        fontsize=8, color="#c0392b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.8),
    )

    ax.set_xlabel("Number of Features (ranked by importance)",
                  fontweight="bold")
    ax.set_ylabel("Cumulative Importance (%)", fontweight="bold")
    ax.set_title(
        "Random Forest — Cumulative Feature Importance\n"
        "(How many features account for X% of total model weight)",
        fontsize=13, fontweight="bold", pad=10,
    )
    ax.set_xlim(0, len(df) + 20)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    fig.text(
        0.5, -0.03,
        "Fig. 11 — Cumulative feature importance curve for Random Forest. "
        "A steep initial rise indicates a small set of features "
        "drives most of the model's classification decisions.",
        ha="center", fontsize=8, style="italic", color="#555",
    )

    fig.tight_layout()

    MC_DIR.mkdir(parents=True, exist_ok=True)
    path = MC_DIR / "11_cumulative_importance.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    print(f"  ✔  Saved  →  model_comparison/{path.name}  "
          f"({path.stat().st_size/1024:.1f} KB)")

    return fig


# ─────────────────────────────────────────────────────────────
# Console Table
# ─────────────────────────────────────────────────────────────

def print_top20_table(df: pd.DataFrame) -> None:
    """Print a clean console table of the top-20 features."""
    print(f"\n  {'─' * 58}")
    print(f"  {'Rank':<6} {'Feature':<30} {'Importance':>12}  {'Cumul.':>8}")
    print(f"  {'─' * 58}")
    for _, row in df.head(20).iterrows():
        print(
            f"  {int(row['rank']):<6} "
            f"{row['feature']:<30} "
            f"{row['importance_%']:>11.4f}%  "
            f"{row['cumulative_%']:>7.2f}%"
        )
    print(f"  {'─' * 58}")
    print(f"  Top-20 total coverage: "
          f"{df['cumulative_%'].iloc[19]:.4f}%")
    print(f"  {'─' * 58}")


# ─────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────

def run_feature_importance() -> pd.DataFrame:
    """
    Full pipeline — no retraining:
      1. Load saved Random Forest + TF-IDF vectorizer
      2. Build importance DataFrame (all 5,000 features)
      3. Print top-20 table to console
      4. Export full CSV to reports/
      5. Plot top-20 horizontal bar chart (saved to outputs/graphs/)
      6. Plot cumulative importance curve (saved to model_comparison/)

    Returns:
        pd.DataFrame: Full feature importance table.
    """
    print("\n" + "═" * 60)
    print("  AI-Powered Fake News Detection")
    print("  Random Forest — Feature Importance Analysis")
    print("═" * 60)

    # ── 1. Load ───────────────────────────────────────────────
    print("\n  Loading saved artifacts (no retraining) …")
    model, vectorizer = load_artifacts()

    # ── 2. Build ──────────────────────────────────────────────
    print("\n  Computing feature importances …")
    df = build_importance_df(model, vectorizer)

    # ── 3. Console table ──────────────────────────────────────
    print("\n  Top-20 Most Important Features:")
    print_top20_table(df)

    # ── 4. CSV export ─────────────────────────────────────────
    print("\n  Exporting CSV …")
    export_csv(df)

    # ── 5. Bar chart ──────────────────────────────────────────
    print("\n  Generating top-20 bar chart …")
    plt.close("all")
    plot_top20_bar(df)
    plt.close("all")

    # ── 6. Cumulative curve ───────────────────────────────────
    print("\n  Generating cumulative importance curve …")
    plot_cumulative_importance(df)
    plt.close("all")

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Feature Importance Analysis Complete ✔")
    print("═" * 60)
    print(f"\n  Primary chart  → outputs/graphs/"
          f"random_forest_feature_importance.png")
    print(f"  Extra charts   → outputs/graphs/model_comparison/"
          f"10_feature_importance_top20.png")
    print(f"                   outputs/graphs/model_comparison/"
          f"11_cumulative_importance.png")
    print(f"  CSV report     → reports/"
          f"random_forest_feature_importance.csv")

    return df


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_feature_importance()
