# =============================================================
# eda.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Complete Exploratory Data Analysis on the NLP-processed
#   Fake News dataset. Generates and saves all charts as PNG
#   files to outputs/graphs/.
#
# Plots generated:
#   01 — Dataset summary table
#   02 — Missing values heatmap
#   03 — Duplicate analysis bar chart
#   04 — Label (class) distribution
#   05 — Word count distribution (FAKE vs REAL)
#   06 — Character count distribution (FAKE vs REAL)
#   07 — Most frequent words — FAKE (bar chart)
#   08 — Most frequent words — REAL (bar chart)
#   09 — Top 20 common words across full dataset
#   10 — WordCloud — FAKE news
#   11 — WordCloud — REAL news
#   12 — Correlation heatmap (numeric + derived features)
#
# Standalone usage:
#   python src/eda.py
#
# =============================================================

import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
GRAPHS_DIR    = _PROJECT_ROOT / "outputs" / "graphs"

LABEL_MAP    = {0: "FAKE", 1: "REAL"}
LABEL_COLORS = {0: "#e74c3c", 1: "#2ecc71"}   # red=fake, green=real
PALETTE      = ["#e74c3c", "#2ecc71"]

FIGURE_DPI  = 150
STYLE       = "whitegrid"
FONT_TITLE  = 14
FONT_AXIS   = 11

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _setup_style() -> None:
    """Apply consistent Seaborn + Matplotlib styling."""
    sns.set_theme(style=STYLE, palette="muted")
    plt.rcParams.update({
        "figure.dpi":        FIGURE_DPI,
        "axes.titlesize":    FONT_TITLE,
        "axes.labelsize":    FONT_AXIS,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "legend.fontsize":   9,
        "figure.facecolor":  "white",
        "axes.facecolor":    "#f9f9f9",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


def _save(fig: plt.Figure, filename: str) -> Path:
    """Save figure to outputs/graphs/ and print confirmation."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    path = GRAPHS_DIR / filename
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  ✔  Saved → {path.name}")
    return path


def _section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


# ─────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────

def load_latest_processed() -> pd.DataFrame:
    """
    Load the most recent NLP-processed CSV from data/processed/.

    Returns:
        pd.DataFrame: Dataset with columns
                      [title, text, subject, date, label, cleaned_text]

    Raises:
        FileNotFoundError: If no processed CSV exists yet.
    """
    files = sorted(PROCESSED_DIR.glob("nlp_processed*.csv"))
    if not files:
        raise FileNotFoundError(
            "No NLP-processed file found in data/processed/.\n"
            "Run: python src/data_preprocessing.py  first."
        )
    path = files[-1]
    print(f"  Loading: {path.name}")
    df = pd.read_csv(path)
    print(f"  Shape  : {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived numeric features used in EDA plots.

    Columns added:
        word_count       — word count of raw 'text'
        char_count       — character count of raw 'text'
        clean_word_count — word count of 'cleaned_text'
        avg_word_len     — average word length in raw 'text'
        label_name       — string label ("FAKE" / "REAL")

    Args:
        df (pd.DataFrame): Loaded processed dataframe.

    Returns:
        pd.DataFrame: Copy with extra feature columns.
    """
    df = df.copy()
    df["word_count"]       = df["text"].str.split().str.len().fillna(0).astype(int)
    df["char_count"]       = df["text"].str.len().fillna(0).astype(int)
    df["clean_word_count"] = df["cleaned_text"].str.split().str.len().fillna(0).astype(int)
    df["avg_word_len"]     = df["text"].apply(
        lambda t: np.mean([len(w) for w in str(t).split()]) if pd.notna(t) else 0
    )
    df["label_name"] = df["label"].map(LABEL_MAP)
    return df


# ─────────────────────────────────────────────────────────────
# Plot 01 — Dataset Summary Table
# ─────────────────────────────────────────────────────────────

def plot_dataset_summary(df: pd.DataFrame) -> plt.Figure:
    """
    Render a styled table showing shape, dtypes, non-null counts,
    unique values, and sample values for every column.

    Args:
        df (pd.DataFrame): Full dataframe.

    Returns:
        plt.Figure: Matplotlib figure object.
    """
    rows = []
    for col in df.columns:
        rows.append({
            "Column":       col,
            "Dtype":        str(df[col].dtype),
            "Non-Null":     f"{df[col].notna().sum():,}",
            "Null Count":   f"{df[col].isna().sum():,}",
            "Null %":       f"{df[col].isna().mean() * 100:.1f}%",
            "Unique":       f"{df[col].nunique():,}",
            "Sample Value": str(df[col].dropna().iloc[0])[:45] + "…"
                            if len(str(df[col].dropna().iloc[0])) > 45
                            else str(df[col].dropna().iloc[0]),
        })
    summary = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(16, 0.55 * len(rows) + 1.8))
    ax.axis("off")
    fig.suptitle("Dataset Summary", fontsize=FONT_TITLE + 2, fontweight="bold", y=0.98)

    tbl = ax.table(
        cellText=summary.values,
        colLabels=summary.columns,
        cellLoc="left",
        loc="center",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)

    # Style header row
    for j in range(len(summary.columns)):
        tbl[(0, j)].set_facecolor("#2c3e50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    # Alternate row shading
    for i in range(1, len(rows) + 1):
        color = "#ecf0f1" if i % 2 == 0 else "white"
        for j in range(len(summary.columns)):
            tbl[(i, j)].set_facecolor(color)

    fig.tight_layout()
    _save(fig, "01_dataset_summary.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 02 — Missing Values Heatmap
# ─────────────────────────────────────────────────────────────

def plot_missing_values(df: pd.DataFrame) -> plt.Figure:
    """
    Two-panel chart: bar chart of null counts per column
    and a heatmap of null patterns across a 500-row sample.

    Args:
        df (pd.DataFrame): Full dataframe.

    Returns:
        plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Missing Values Analysis", fontsize=FONT_TITLE + 1,
                 fontweight="bold")

    # ── Left: null counts bar chart ───────────────────────────
    null_counts = df.isnull().sum().sort_values(ascending=False)
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in null_counts.values]

    axes[0].barh(null_counts.index, null_counts.values, color=colors,
                 edgecolor="white", height=0.55)
    axes[0].set_title("Null Count per Column")
    axes[0].set_xlabel("Number of Null Values")
    for i, (col, val) in enumerate(null_counts.items()):
        axes[0].text(val + 0.5, i, str(val), va="center", fontsize=9)

    if null_counts.sum() == 0:
        axes[0].text(0.5, 0.5, "✔  No missing values",
                     ha="center", va="center", fontsize=13,
                     transform=axes[0].transAxes, color="#27ae60",
                     fontweight="bold")

    # ── Right: heatmap on 500-row sample ─────────────────────
    sample = df.sample(min(500, len(df)), random_state=42).isnull()
    sns.heatmap(sample.T, ax=axes[1], cbar=False,
                cmap=["#2ecc71", "#e74c3c"],
                yticklabels=sample.columns, xticklabels=False)
    axes[1].set_title("Null Pattern (500-row sample)\nGreen=present  Red=missing")
    axes[1].set_xlabel("Rows (sample)")

    fig.tight_layout()
    _save(fig, "02_missing_values.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 03 — Duplicate Analysis
# ─────────────────────────────────────────────────────────────

def plot_duplicate_analysis(df_raw: pd.DataFrame,
                             df_clean: pd.DataFrame) -> plt.Figure:
    """
    Bar chart comparing total rows, duplicate rows, and unique rows
    before and after deduplication.

    Args:
        df_raw (pd.DataFrame):   Original merged dataset (pre-dedup).
        df_clean (pd.DataFrame): Cleaned dataset (post-dedup).

    Returns:
        plt.Figure
    """
    raw_total  = len(df_raw)
    raw_dups   = int(df_raw.duplicated(subset=["text"]).sum())
    raw_unique = raw_total - raw_dups

    clean_total  = len(df_clean)
    clean_dups   = int(df_clean.duplicated(subset=["text"]).sum())
    clean_unique = clean_total - clean_dups

    categories  = ["Total Rows", "Duplicate Rows", "Unique Rows"]
    before_vals = [raw_total,   raw_dups,   raw_unique]
    after_vals  = [clean_total, clean_dups, clean_unique]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Duplicate Analysis: Before vs After Cleaning",
                 fontsize=FONT_TITLE + 1, fontweight="bold")

    bars1 = ax.bar(x - width / 2, before_vals, width, label="Before Cleaning",
                   color="#3498db", edgecolor="white", alpha=0.85)
    bars2 = ax.bar(x + width / 2, after_vals,  width, label="After Cleaning",
                   color="#2ecc71", edgecolor="white", alpha=0.85)

    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 150,
                f"{int(bar.get_height()):,}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylabel("Row Count")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{int(v):,}"))
    ax.legend()

    removed_pct = raw_dups / raw_total * 100
    ax.set_title(
        f"Removed {raw_dups:,} duplicate rows  ({removed_pct:.1f}% of dataset)",
        fontsize=10, pad=6)

    fig.tight_layout()
    _save(fig, "03_duplicate_analysis.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 04 — Label Distribution
# ─────────────────────────────────────────────────────────────

def plot_label_distribution(df: pd.DataFrame) -> plt.Figure:
    """
    Three-panel chart: count bar, percentage bar, and pie chart
    showing the FAKE/REAL class split.

    Args:
        df (pd.DataFrame): Dataset with 'label' and 'label_name' columns.

    Returns:
        plt.Figure
    """
    counts = df["label_name"].value_counts()
    total  = len(df)
    labels = counts.index.tolist()
    values = counts.values.tolist()
    colors = [LABEL_COLORS[0] if l == "FAKE" else LABEL_COLORS[1]
              for l in labels]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Label (Class) Distribution", fontsize=FONT_TITLE + 2,
                 fontweight="bold")

    # ── Count bar ─────────────────────────────────────────────
    bars = axes[0].bar(labels, values, color=colors,
                       edgecolor="white", width=0.45)
    axes[0].set_title("Article Count by Class")
    axes[0].set_ylabel("Count")
    axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    for bar, val in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 80,
                     f"{val:,}", ha="center", fontsize=10, fontweight="bold")

    # ── Percentage bar ────────────────────────────────────────
    pcts = [v / total * 100 for v in values]
    bars2 = axes[1].bar(labels, pcts, color=colors,
                        edgecolor="white", width=0.45)
    axes[1].set_title("Class Distribution (%)")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 100)
    for bar, pct in zip(bars2, pcts):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.8,
                     f"{pct:.1f}%", ha="center", fontsize=10, fontweight="bold")

    # ── Pie ───────────────────────────────────────────────────
    wedge_props = {"edgecolor": "white", "linewidth": 2}
    axes[2].pie(
        values,
        labels=[f"{l}\n{v:,}" for l, v in zip(labels, values)],
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        wedgeprops=wedge_props,
        textprops={"fontsize": 10},
    )
    axes[2].set_title("Class Split")

    fig.tight_layout()
    _save(fig, "04_label_distribution.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 05 — Word Count Distribution
# ─────────────────────────────────────────────────────────────

def plot_word_count_distribution(df: pd.DataFrame) -> plt.Figure:
    """
    Overlapping histogram + KDE of word counts per article,
    split by FAKE vs REAL, plus box-plot summary panel.

    Args:
        df (pd.DataFrame): Dataset with 'word_count' and 'label_name'.

    Returns:
        plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Word Count Distribution per Article",
                 fontsize=FONT_TITLE + 1, fontweight="bold")

    cap = 1500   # cap x-axis for readability

    for label_name, color in [("FAKE", LABEL_COLORS[0]),
                               ("REAL", LABEL_COLORS[1])]:
        data = df[df["label_name"] == label_name]["word_count"].clip(upper=cap)
        axes[0].hist(data, bins=60, alpha=0.55, color=color,
                     label=label_name, edgecolor="none", density=True)

    axes[0].set_title(f"Histogram + Overlap  (capped at {cap} words)")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # ── Box plot ──────────────────────────────────────────────
    box_data  = [df[df["label_name"] == l]["word_count"].clip(upper=cap).values
                 for l in ["FAKE", "REAL"]]
    bp = axes[1].boxplot(box_data, patch_artist=True,
                         tick_labels=["FAKE", "REAL"],
                         medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(bp["boxes"], [LABEL_COLORS[0], LABEL_COLORS[1]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    axes[1].set_title(f"Box Plot  (capped at {cap} words)")
    axes[1].set_ylabel("Word Count")

    # Annotate medians
    for i, label_name in enumerate(["FAKE", "REAL"]):
        med = int(df[df["label_name"] == label_name]["word_count"].median())
        axes[1].text(i + 1, med + 10, f"median={med}",
                     ha="center", fontsize=8, color="black")

    fig.tight_layout()
    _save(fig, "05_word_count_distribution.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 06 — Character Count Distribution
# ─────────────────────────────────────────────────────────────

def plot_char_count_distribution(df: pd.DataFrame) -> plt.Figure:
    """
    Histogram and box plot of character counts per article,
    split by class.

    Args:
        df (pd.DataFrame): Dataset with 'char_count' and 'label_name'.

    Returns:
        plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Character Count Distribution per Article",
                 fontsize=FONT_TITLE + 1, fontweight="bold")

    cap = 8000

    for label_name, color in [("FAKE", LABEL_COLORS[0]),
                               ("REAL", LABEL_COLORS[1])]:
        data = df[df["label_name"] == label_name]["char_count"].clip(upper=cap)
        axes[0].hist(data, bins=60, alpha=0.55, color=color,
                     label=label_name, edgecolor="none", density=True)

    axes[0].set_title(f"Histogram  (capped at {cap:,} chars)")
    axes[0].set_xlabel("Character Count")
    axes[0].set_ylabel("Density")
    axes[0].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    axes[0].legend()

    box_data  = [df[df["label_name"] == l]["char_count"].clip(upper=cap).values
                 for l in ["FAKE", "REAL"]]
    bp = axes[1].boxplot(box_data, patch_artist=True,
                         tick_labels=["FAKE", "REAL"],
                         medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(bp["boxes"], [LABEL_COLORS[0], LABEL_COLORS[1]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    axes[1].set_title(f"Box Plot  (capped at {cap:,} chars)")
    axes[1].set_ylabel("Character Count")
    axes[1].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    fig.tight_layout()
    _save(fig, "06_char_count_distribution.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Shared helper — token frequency counter
# ─────────────────────────────────────────────────────────────

def _get_top_words(text_series: pd.Series, n: int = 20) -> tuple[list, list]:
    """
    Count word frequencies in a Series of cleaned text and return
    the top-n words and their counts.

    Args:
        text_series (pd.Series): Series of cleaned, space-separated text.
        n (int): Number of top words to return.

    Returns:
        tuple: (words_list, counts_list) both of length n.
    """
    all_words = " ".join(text_series.dropna()).split()
    counter   = Counter(all_words)
    top       = counter.most_common(n)
    words, counts = zip(*top) if top else ([], [])
    return list(words), list(counts)


# ─────────────────────────────────────────────────────────────
# Plot 07 — Most Frequent Words in FAKE News
# ─────────────────────────────────────────────────────────────

def plot_top_words_fake(df: pd.DataFrame, n: int = 20) -> plt.Figure:
    """
    Horizontal bar chart of the top-n most frequent words
    in FAKE news articles (using cleaned_text).

    Args:
        df (pd.DataFrame): Dataset with 'cleaned_text' and 'label'.
        n (int): Number of top words to display.

    Returns:
        plt.Figure
    """
    fake_text = df[df["label"] == 0]["cleaned_text"]
    words, counts = _get_top_words(fake_text, n)

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = range(len(words))

    cmap   = plt.cm.Reds_r                        # type: ignore
    colors = [cmap(i / len(words)) for i in range(len(words))]

    bars = ax.barh(y_pos, counts[::-1], color=colors, edgecolor="white")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(words[::-1], fontsize=9)
    ax.set_xlabel("Frequency")
    ax.set_title(f"Top {n} Most Frequent Words — FAKE News",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    for bar, cnt in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + max(counts) * 0.005, bar.get_y() + 0.4,
                f"{cnt:,}", va="center", fontsize=7)

    fig.tight_layout()
    _save(fig, "07_top_words_fake.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 08 — Most Frequent Words in REAL News
# ─────────────────────────────────────────────────────────────

def plot_top_words_real(df: pd.DataFrame, n: int = 20) -> plt.Figure:
    """
    Horizontal bar chart of the top-n most frequent words
    in REAL news articles (using cleaned_text).

    Args:
        df (pd.DataFrame): Dataset with 'cleaned_text' and 'label'.
        n (int): Number of top words to display.

    Returns:
        plt.Figure
    """
    real_text = df[df["label"] == 1]["cleaned_text"]
    words, counts = _get_top_words(real_text, n)

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = range(len(words))

    cmap   = plt.cm.Greens_r                      # type: ignore
    colors = [cmap(i / len(words)) for i in range(len(words))]

    bars = ax.barh(y_pos, counts[::-1], color=colors, edgecolor="white")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(words[::-1], fontsize=9)
    ax.set_xlabel("Frequency")
    ax.set_title(f"Top {n} Most Frequent Words — REAL News",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    for bar, cnt in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + max(counts) * 0.005, bar.get_y() + 0.4,
                f"{cnt:,}", va="center", fontsize=7)

    fig.tight_layout()
    _save(fig, "08_top_words_real.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 09 — Top 20 Common Words (Full Dataset, Side by Side)
# ─────────────────────────────────────────────────────────────

def plot_top20_common_words(df: pd.DataFrame) -> plt.Figure:
    """
    Side-by-side horizontal bar charts comparing the top 20
    most common words in FAKE vs REAL news on the same figure,
    making overlap and divergence immediately visible.

    Args:
        df (pd.DataFrame): Dataset with 'cleaned_text' and 'label'.

    Returns:
        plt.Figure
    """
    fake_words, fake_counts = _get_top_words(
        df[df["label"] == 0]["cleaned_text"], 20)
    real_words, real_counts = _get_top_words(
        df[df["label"] == 1]["cleaned_text"], 20)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle("Top 20 Common Words: FAKE vs REAL News",
                 fontsize=FONT_TITLE + 2, fontweight="bold")

    for ax, words, counts, title, color in [
        (axes[0], fake_words, fake_counts, "FAKE News", LABEL_COLORS[0]),
        (axes[1], real_words, real_counts, "REAL News", LABEL_COLORS[1]),
    ]:
        y = range(len(words))
        bars = ax.barh(list(y), counts[::-1],
                       color=color, alpha=0.80, edgecolor="white")
        ax.set_yticks(list(y))
        ax.set_yticklabels(words[::-1], fontsize=9)
        ax.set_xlabel("Frequency")
        ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold",
                     color=color)
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
        for bar, cnt in zip(bars, counts[::-1]):
            ax.text(bar.get_width() + max(counts) * 0.005,
                    bar.get_y() + 0.4,
                    f"{cnt:,}", va="center", fontsize=7)

    fig.tight_layout()
    _save(fig, "09_top20_common_words.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 10 — WordCloud: FAKE News
# ─────────────────────────────────────────────────────────────

def plot_wordcloud_fake(df: pd.DataFrame) -> plt.Figure:
    """
    Generate and display a WordCloud for FAKE news articles
    using the cleaned_text corpus. Word size reflects frequency.

    Args:
        df (pd.DataFrame): Dataset with 'cleaned_text' and 'label'.

    Returns:
        plt.Figure
    """
    text = " ".join(df[df["label"] == 0]["cleaned_text"].dropna())

    wc = WordCloud(
        width=1200, height=600,
        background_color="white",
        colormap="Reds",
        max_words=200,
        collocations=False,
        contour_width=1,
        contour_color="#c0392b",
    ).generate(text)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("WordCloud — FAKE News", fontsize=FONT_TITLE + 4,
                 fontweight="bold", color="#c0392b", pad=14)
    fig.tight_layout(pad=0.5)
    _save(fig, "10_wordcloud_fake.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 11 — WordCloud: REAL News
# ─────────────────────────────────────────────────────────────

def plot_wordcloud_real(df: pd.DataFrame) -> plt.Figure:
    """
    Generate and display a WordCloud for REAL news articles
    using the cleaned_text corpus. Word size reflects frequency.

    Args:
        df (pd.DataFrame): Dataset with 'cleaned_text' and 'label'.

    Returns:
        plt.Figure
    """
    text = " ".join(df[df["label"] == 1]["cleaned_text"].dropna())

    wc = WordCloud(
        width=1200, height=600,
        background_color="white",
        colormap="Greens",
        max_words=200,
        collocations=False,
        contour_width=1,
        contour_color="#27ae60",
    ).generate(text)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("WordCloud — REAL News", fontsize=FONT_TITLE + 4,
                 fontweight="bold", color="#27ae60", pad=14)
    fig.tight_layout(pad=0.5)
    _save(fig, "11_wordcloud_real.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Plot 12 — Correlation Heatmap
# ─────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """
    Pearson correlation heatmap of all numeric and derived
    numeric features, including:
        label, word_count, char_count, clean_word_count, avg_word_len

    A second panel shows per-class mean feature values as a
    grouped bar chart for interpretability.

    Args:
        df (pd.DataFrame): Dataset with engineered numeric features.

    Returns:
        plt.Figure
    """
    num_cols = ["label", "word_count", "char_count",
                "clean_word_count", "avg_word_len"]
    num_cols = [c for c in num_cols if c in df.columns]
    corr = df[num_cols].corr()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Feature Correlation Analysis",
                 fontsize=FONT_TITLE + 2, fontweight="bold")

    # ── Heatmap ───────────────────────────────────────────────
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        ax=axes[0],
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        linecolor="white",
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Pearson Correlation Matrix", fontsize=FONT_TITLE)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].tick_params(axis="y", rotation=0)

    # ── Per-class mean features bar chart ─────────────────────
    feature_cols = [c for c in num_cols if c != "label"]
    means = df.groupby("label_name")[feature_cols].mean().T
    means.plot(kind="bar", ax=axes[1],
               color=[LABEL_COLORS[0], LABEL_COLORS[1]],
               edgecolor="white", alpha=0.85, width=0.6)
    axes[1].set_title("Mean Feature Values by Class", fontsize=FONT_TITLE)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Mean Value")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(title="Class")
    axes[1].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    fig.tight_layout()
    _save(fig, "12_correlation_heatmap.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Bonus: Plot 13 — News Subject Distribution
# ─────────────────────────────────────────────────────────────

def plot_subject_distribution(df: pd.DataFrame) -> plt.Figure:
    """
    Stacked bar chart showing article count per news subject,
    coloured by FAKE/REAL split within each subject category.

    Args:
        df (pd.DataFrame): Dataset with 'subject', 'label_name'.

    Returns:
        plt.Figure
    """
    pivot = (df.groupby(["subject", "label_name"])
               .size()
               .unstack(fill_value=0)
               .sort_values("FAKE", ascending=False))

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Article Count by Subject & Class",
                 fontsize=FONT_TITLE + 1, fontweight="bold")

    pivot.plot(
        kind="bar",
        ax=ax,
        color=[LABEL_COLORS[0], LABEL_COLORS[1]],
        edgecolor="white",
        alpha=0.85,
        width=0.65,
    )
    ax.set_xlabel("News Subject")
    ax.set_ylabel("Article Count")
    ax.tick_params(axis="x", rotation=30)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.legend(title="Class")

    fig.tight_layout()
    _save(fig, "13_subject_distribution.png")
    return fig


# ─────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────

def run_eda(show: bool = False) -> dict:
    """
    Run the complete EDA pipeline: load data, engineer features,
    generate and save all 13 plots.

    Args:
        show (bool): If True, call plt.show() after each plot
                     (useful inside a Jupyter notebook with
                     %matplotlib inline).

    Returns:
        dict: Mapping of plot name → plt.Figure object.
    """
    _setup_style()

    print("\n" + "═" * 60)
    print("  AI-Powered Fake News Detection")
    print("  Exploratory Data Analysis Pipeline")
    print("═" * 60)

    # ── Load & engineer ───────────────────────────────────────
    _section("Loading Data")
    df = load_latest_processed()
    df = engineer_features(df)

    # Load raw to compare duplicates
    sys.path.insert(0, str(_PROJECT_ROOT))
    from src.data_loader import load_raw_data
    df_raw = load_raw_data()

    figures = {}

    # ── 01: Dataset summary ───────────────────────────────────
    _section("Plot 01 — Dataset Summary Table")
    figures["01_summary"] = plot_dataset_summary(df)
    if show: plt.show()

    # ── 02: Missing values ────────────────────────────────────
    _section("Plot 02 — Missing Values")
    figures["02_missing"] = plot_missing_values(df)
    if show: plt.show()

    # ── 03: Duplicate analysis ────────────────────────────────
    _section("Plot 03 — Duplicate Analysis")
    figures["03_duplicates"] = plot_duplicate_analysis(df_raw, df)
    if show: plt.show()

    # ── 04: Label distribution ────────────────────────────────
    _section("Plot 04 — Label Distribution")
    figures["04_labels"] = plot_label_distribution(df)
    if show: plt.show()

    # ── 05: Word count distribution ───────────────────────────
    _section("Plot 05 — Word Count Distribution")
    figures["05_word_count"] = plot_word_count_distribution(df)
    if show: plt.show()

    # ── 06: Character count distribution ─────────────────────
    _section("Plot 06 — Character Count Distribution")
    figures["06_char_count"] = plot_char_count_distribution(df)
    if show: plt.show()

    # ── 07: Top words — FAKE ──────────────────────────────────
    _section("Plot 07 — Top Words (FAKE)")
    figures["07_top_fake"] = plot_top_words_fake(df, n=20)
    if show: plt.show()

    # ── 08: Top words — REAL ──────────────────────────────────
    _section("Plot 08 — Top Words (REAL)")
    figures["08_top_real"] = plot_top_words_real(df, n=20)
    if show: plt.show()

    # ── 09: Top 20 side by side ───────────────────────────────
    _section("Plot 09 — Top 20 Common Words Comparison")
    figures["09_top20"] = plot_top20_common_words(df)
    if show: plt.show()

    # ── 10: WordCloud FAKE ────────────────────────────────────
    _section("Plot 10 — WordCloud (FAKE)")
    figures["10_wc_fake"] = plot_wordcloud_fake(df)
    if show: plt.show()

    # ── 11: WordCloud REAL ────────────────────────────────────
    _section("Plot 11 — WordCloud (REAL)")
    figures["11_wc_real"] = plot_wordcloud_real(df)
    if show: plt.show()

    # ── 12: Correlation heatmap ───────────────────────────────
    _section("Plot 12 — Correlation Heatmap")
    figures["12_corr"] = plot_correlation_heatmap(df)
    if show: plt.show()

    # ── 13: Subject distribution ──────────────────────────────
    _section("Plot 13 — Subject Distribution")
    figures["13_subject"] = plot_subject_distribution(df)
    if show: plt.show()

    plt.close("all")

    # ── Final summary ─────────────────────────────────────────
    print(f"\n{'═' * 60}")
    print(f"  EDA Complete — {len(figures)} plots saved to outputs/graphs/")
    print(f"{'═' * 60}")
    saved = sorted(GRAPHS_DIR.glob("*.png"))
    for f in saved:
        size_kb = f.stat().st_size / 1024
        print(f"    {f.name:<45}  {size_kb:6.1f} KB")

    return figures


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, str(_PROJECT_ROOT))
    run_eda(show=False)
