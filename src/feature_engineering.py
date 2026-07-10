# =============================================================
# feature_engineering.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Convert the NLP-processed text corpus into dense numeric
#   feature matrices using two vectorization strategies:
#
#     Method 1 — Bag of Words  (CountVectorizer)
#     Method 2 — TF-IDF        (TfidfVectorizer)
#
#   Both methods share the same 80/20 stratified train/test
#   split so their results are directly comparable.
#
# Configuration (matches task requirements):
#   max_features  = 5,000
#   test_size     = 0.20
#   random_state  = 42
#   text_column   = 'cleaned_text'   (NLP-preprocessed)
#
# Public entry points:
#   split_data(df)                 — stratified 80/20 split
#   build_bow_features(...)        — CountVectorizer pipeline
#   build_tfidf_features(...)      — TfidfVectorizer pipeline
#   compare_methods(df)            — run both + print comparison
#   build_features(feature_type)   — single-method convenience wrapper
#   run_feature_engineering()      — full orchestrator
#
# Outputs saved to models/:
#   bow_vectorizer.pkl
#   tfidf_vectorizer.pkl
#
# Standalone usage:
#   python src/feature_engineering.py
#
# =============================================================

import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

_PROJECT_ROOT   = Path(__file__).resolve().parent.parent
PROCESSED_DIR   = _PROJECT_ROOT / "data" / "processed"
MODELS_DIR      = _PROJECT_ROOT / "models"
GRAPHS_DIR      = _PROJECT_ROOT / "outputs" / "graphs"

# ── Shared split config ───────────────────────────────────────
TEST_SIZE    = 0.20
RANDOM_STATE = 42

# ── Vectorizer config ─────────────────────────────────────────
MAX_FEATURES  = 5_000
NGRAM_RANGE   = (1, 2)       # unigrams + bigrams for richer features
MIN_DF        = 2            # ignore terms appearing in < 2 docs
TEXT_COLUMN   = "cleaned_text"
LABEL_COLUMN  = "label"

FIGURE_DPI = 150

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    """Print a visible section separator."""
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def _banner(title: str) -> None:
    """Print a top-level banner."""
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)


def _sparse_info(matrix: spmatrix, name: str) -> dict:
    """
    Print shape, density, memory, and non-zero stats for a sparse matrix.

    Args:
        matrix (spmatrix): Fitted/transformed sparse feature matrix.
        name (str):        Human-readable label for the matrix.

    Returns:
        dict: {"shape", "nnz", "density_pct", "memory_mb"}
    """
    shape      = matrix.shape
    nnz        = matrix.nnz
    total      = shape[0] * shape[1]
    density    = nnz / total * 100
    memory_mb  = (matrix.data.nbytes + matrix.indices.nbytes
                  + matrix.indptr.nbytes) / (1024 ** 2)

    print(f"\n  {name}")
    print(f"    Shape     : {shape[0]:,} rows  ×  {shape[1]:,} features")
    print(f"    Non-zeros : {nnz:,}  ({density:.3f}% dense)")
    print(f"    Memory    : {memory_mb:.2f} MB  (sparse CSR)")

    return {
        "shape":       shape,
        "nnz":         nnz,
        "density_pct": round(density, 4),
        "memory_mb":   round(memory_mb, 3),
    }


# ─────────────────────────────────────────────────────────────
# 1. Data Loading
# ─────────────────────────────────────────────────────────────

def load_processed_data(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """
    Load the most recent NLP-processed CSV from data/processed/.

    Looks for files matching ``nlp_processed*.csv`` and loads
    the lexicographically latest one (most recent timestamp).

    Args:
        processed_dir (Path): Directory to search for processed CSVs.

    Returns:
        pd.DataFrame: Dataset containing at minimum
                      ['cleaned_text', 'label'] columns.

    Raises:
        FileNotFoundError: If no processed CSV exists.
        KeyError:          If required columns are missing.
    """
    files = sorted(processed_dir.glob("nlp_processed*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No NLP-processed file found in {processed_dir}.\n"
            "  Run:  python src/data_preprocessing.py"
        )

    path = files[-1]
    print(f"  Loading : {path.name}")
    df = pd.read_csv(path)

    # Validate required columns exist
    required = {TEXT_COLUMN, LABEL_COLUMN}
    missing  = required - set(df.columns)
    if missing:
        raise KeyError(
            f"Required columns missing from processed data: {missing}\n"
            f"  Available columns: {list(df.columns)}"
        )

    # Drop the 56 empty cleaned_text rows produced during preprocessing
    before = len(df)
    df = df[df[TEXT_COLUMN].notna() & df[TEXT_COLUMN].str.strip().ne("")].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped:,} rows with empty/null cleaned_text.")

    print(f"  Shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Labels  : {dict(df[LABEL_COLUMN].value_counts().sort_index())}")
    return df


# ─────────────────────────────────────────────────────────────
# 2. Train / Test Split
# ─────────────────────────────────────────────────────────────

def split_data(
    df: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple:
    """
    Stratified 80/20 train/test split.

    Stratification ensures the FAKE/REAL ratio is preserved
    in both subsets, which is critical for fair evaluation.

    Args:
        df (pd.DataFrame):   NLP-processed dataframe.
        text_column (str):   Column with cleaned article text.
        label_column (str):  Column with binary labels (0/1).
        test_size (float):   Fraction reserved for test (default 0.20).
        random_state (int):  Reproducibility seed (default 42).

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
               X_* are pandas Series of text strings.
               y_* are pandas Series of integer labels.
    """
    X = df[text_column]
    y = df[label_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,          # preserve class ratio in both splits
    )

    print(f"\n  Train / Test Split  (random_state={random_state})")
    print(f"  {'─' * 44}")
    print(f"  {'Set':<12} {'Rows':>8}  {'FAKE':>7}  {'REAL':>7}  {'FAKE%':>7}")
    print(f"  {'─' * 44}")
    for name, X_s, y_s in [("Train (80%)", X_train, y_train),
                             ("Test  (20%)", X_test,  y_test)]:
        n_fake = int((y_s == 0).sum())
        n_real = int((y_s == 1).sum())
        pct    = n_fake / len(y_s) * 100
        print(f"  {name:<12} {len(y_s):>8,}  {n_fake:>7,}  {n_real:>7,}  {pct:>6.1f}%")
    print(f"  {'─' * 44}")

    return X_train, X_test, y_train, y_test

# ─────────────────────────────────────────────────────────────
# 3. Vectorizer Persistence
# ─────────────────────────────────────────────────────────────

def save_vectorizer(vectorizer, filename: str,
                    models_dir: Path = MODELS_DIR) -> Path:
    """
    Serialize a fitted vectorizer to disk using Joblib.

    Joblib is preferred over pickle for scikit-learn objects because
    it handles large numpy arrays efficiently via memory-mapped files.

    Args:
        vectorizer:          Fitted CountVectorizer or TfidfVectorizer.
        filename (str):      Output filename (e.g. 'bow_vectorizer.pkl').
        models_dir (Path):   Target directory (created if missing).

    Returns:
        Path: Absolute path to the saved .pkl file.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / filename
    joblib.dump(vectorizer, path, compress=3)
    size_kb = path.stat().st_size / 1024
    print(f"  ✔  Saved vectorizer → {path.name}  ({size_kb:.1f} KB)")
    return path


def load_vectorizer(filename: str,
                    models_dir: Path = MODELS_DIR):
    """
    Load a previously saved vectorizer from disk.

    Args:
        filename (str):    Filename of the saved .pkl (e.g. 'tfidf_vectorizer.pkl').
        models_dir (Path): Directory containing the file.

    Returns:
        Fitted vectorizer instance.

    Raises:
        FileNotFoundError: If the .pkl file does not exist.
    """
    path = models_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Vectorizer not found: {path}\n"
            "  Run feature_engineering.py first to build and save it."
        )
    vectorizer = joblib.load(path)
    print(f"  ✔  Loaded vectorizer ← {path.name}")
    return vectorizer


# ─────────────────────────────────────────────────────────────
# 4. Method 1 — Bag of Words (CountVectorizer)
# ─────────────────────────────────────────────────────────────

def build_bow_features(
    X_train: pd.Series,
    X_test:  pd.Series,
    max_features: int  = MAX_FEATURES,
    ngram_range:  tuple = NGRAM_RANGE,
    min_df:       int   = MIN_DF,
    save:         bool  = True,
) -> tuple:
    """
    Fit a Bag-of-Words (CountVectorizer) on the training corpus
    and transform both train and test sets.

    How it works
    ────────────
    CountVectorizer builds a vocabulary of the ``max_features`` most
    frequent terms. Each document becomes a row vector of raw term
    counts. This is simple but ignores how common a word is across
    the whole corpus — 'the' gets the same weight as 'hoax'.

    Args:
        X_train (pd.Series):  Training text (cleaned_text column).
        X_test  (pd.Series):  Test text.
        max_features (int):   Maximum vocabulary size (5,000).
        ngram_range (tuple):  (min_n, max_n) for n-gram extraction.
                              (1,2) = unigrams + bigrams.
        min_df (int):         Minimum document frequency to include a term.
        save (bool):          Persist the fitted vectorizer to disk.

    Returns:
        tuple: (X_train_bow, X_test_bow, vectorizer)
               X_* are scipy CSR sparse matrices.
    """
    _section("Method 1 — Bag of Words (CountVectorizer)")

    vectorizer = CountVectorizer(
        max_features = max_features,
        ngram_range  = ngram_range,
        min_df       = min_df,
        lowercase    = False,   # already lowercased during preprocessing
        strip_accents = None,   # already handled during preprocessing
    )

    print(f"\n  Config:")
    print(f"    max_features = {max_features:,}")
    print(f"    ngram_range  = {ngram_range}")
    print(f"    min_df       = {min_df}")

    # Fit on train only — never peek at test vocabulary
    print(f"\n  Fitting on {len(X_train):,} training documents …")
    X_train_bow = vectorizer.fit_transform(X_train.fillna(""))

    print(f"  Transforming {len(X_test):,} test documents …")
    X_test_bow  = vectorizer.transform(X_test.fillna(""))

    # Print vocabulary stats
    vocab = vectorizer.vocabulary_
    print(f"\n  Vocabulary size : {len(vocab):,} terms")
    sample_terms = list(vocab.keys())[:8]
    print(f"  Sample terms    : {sample_terms}")

    # Print matrix stats
    _sparse_info(X_train_bow, "Train matrix (BoW)")
    _sparse_info(X_test_bow,  "Test  matrix (BoW)")

    if save:
        save_vectorizer(vectorizer, "bow_vectorizer.pkl")

    return X_train_bow, X_test_bow, vectorizer


# ─────────────────────────────────────────────────────────────
# 5. Method 2 — TF-IDF (TfidfVectorizer)
# ─────────────────────────────────────────────────────────────

def build_tfidf_features(
    X_train: pd.Series,
    X_test:  pd.Series,
    max_features: int   = MAX_FEATURES,
    ngram_range:  tuple = NGRAM_RANGE,
    min_df:       int   = MIN_DF,
    sublinear_tf: bool  = True,
    save:         bool  = True,
) -> tuple:
    """
    Fit a TF-IDF vectorizer on the training corpus and transform
    both train and test sets.

    How it works
    ────────────
    TF-IDF = Term Frequency × Inverse Document Frequency.

    TF  counts how often a term appears in a single document.
    IDF down-weights terms that appear in many documents (e.g. 'said')
        and up-weights rare but discriminative terms (e.g. 'hoax').

    sublinear_tf=True applies log(1 + tf) which dampens the effect
    of extremely high term frequencies.

    Args:
        X_train (pd.Series):  Training text.
        X_test  (pd.Series):  Test text.
        max_features (int):   Maximum vocabulary size (5,000).
        ngram_range (tuple):  (1,2) = unigrams + bigrams.
        min_df (int):         Minimum document frequency.
        sublinear_tf (bool):  Apply log normalization to term frequency.
        save (bool):          Persist the fitted vectorizer to disk.

    Returns:
        tuple: (X_train_tfidf, X_test_tfidf, vectorizer)
               X_* are scipy CSR sparse matrices.
    """
    _section("Method 2 — TF-IDF (TfidfVectorizer)")

    vectorizer = TfidfVectorizer(
        max_features = max_features,
        ngram_range  = ngram_range,
        min_df       = min_df,
        sublinear_tf = sublinear_tf,
        lowercase    = False,
        strip_accents = None,
        norm         = "l2",    # L2-normalize each row vector
        smooth_idf   = True,    # add 1 to doc freq to avoid div-by-zero
    )

    print(f"\n  Config:")
    print(f"    max_features = {max_features:,}")
    print(f"    ngram_range  = {ngram_range}")
    print(f"    min_df       = {min_df}")
    print(f"    sublinear_tf = {sublinear_tf}")
    print(f"    norm         = l2")

    print(f"\n  Fitting on {len(X_train):,} training documents …")
    X_train_tfidf = vectorizer.fit_transform(X_train.fillna(""))

    print(f"  Transforming {len(X_test):,} test documents …")
    X_test_tfidf  = vectorizer.transform(X_test.fillna(""))

    # Print vocabulary stats
    vocab = vectorizer.vocabulary_
    print(f"\n  Vocabulary size : {len(vocab):,} terms")

    # Show top-10 terms by IDF weight (most discriminative)
    idf_scores = dict(zip(vectorizer.get_feature_names_out(),
                          vectorizer.idf_))
    top_idf = sorted(idf_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"  Top-10 terms by IDF weight (most discriminative):")
    for term, score in top_idf:
        print(f"    {term:<30}  idf = {score:.4f}")

    _sparse_info(X_train_tfidf, "Train matrix (TF-IDF)")
    _sparse_info(X_test_tfidf,  "Test  matrix (TF-IDF)")

    if save:
        save_vectorizer(vectorizer, "tfidf_vectorizer.pkl")

    return X_train_tfidf, X_test_tfidf, vectorizer

# ─────────────────────────────────────────────────────────────
# 6. Method Comparison
# ─────────────────────────────────────────────────────────────

def compare_methods(
    X_train: pd.Series,
    X_test:  pd.Series,
    y_train: pd.Series,
    y_test:  pd.Series,
) -> dict:
    """
    Run both vectorization methods, print a side-by-side comparison
    table, generate comparison plots, and return all artefacts.

    Comparison dimensions:
        - Vocabulary overlap (shared terms)
        - Matrix sparsity / density
        - Memory footprint
        - Top-10 highest-weighted terms per method
        - Feature value distribution (histogram plot)
        - Vocabulary overlap Venn diagram (bar chart approximation)

    Args:
        X_train (pd.Series): Training text.
        X_test  (pd.Series): Test text.
        y_train (pd.Series): Training labels (used for per-class analysis).
        y_test  (pd.Series): Test labels.

    Returns:
        dict: {
            "bow":   {"X_train", "X_test", "vectorizer", "info_train", "info_test"},
            "tfidf": {"X_train", "X_test", "vectorizer", "info_train", "info_test"},
            "comparison_df": pd.DataFrame of side-by-side metrics,
        }
    """
    _section("Building Both Feature Sets")

    # ── Build BoW ─────────────────────────────────────────────
    Xtr_bow, Xte_bow, vec_bow = build_bow_features(
        X_train, X_test, save=True)

    # ── Build TF-IDF ──────────────────────────────────────────
    Xtr_tfidf, Xte_tfidf, vec_tfidf = build_tfidf_features(
        X_train, X_test, save=True)

    # ── Vocabulary overlap ────────────────────────────────────
    bow_vocab   = set(vec_bow.vocabulary_.keys())
    tfidf_vocab = set(vec_tfidf.vocabulary_.keys())
    shared      = bow_vocab & tfidf_vocab
    only_bow    = bow_vocab - tfidf_vocab
    only_tfidf  = tfidf_vocab - bow_vocab

    # ── Comparison table ──────────────────────────────────────
    _section("Side-by-Side Comparison")

    bow_tr_info   = _sparse_info(Xtr_bow,   "BoW   — Train")
    bow_te_info   = _sparse_info(Xte_bow,   "BoW   — Test")
    tfidf_tr_info = _sparse_info(Xtr_tfidf, "TF-IDF — Train")
    tfidf_te_info = _sparse_info(Xte_tfidf, "TF-IDF — Test")

    comparison_data = {
        "Metric": [
            "Vectorizer type",
            "max_features",
            "ngram_range",
            "Vocabulary size",
            "Train matrix shape",
            "Test  matrix shape",
            "Train non-zeros",
            "Test  non-zeros",
            "Train density (%)",
            "Test  density (%)",
            "Train memory (MB)",
            "Test  memory (MB)",
            "Shared vocabulary",
            "Value range",
            "Weights meaning",
        ],
        "Bag of Words (CountVectorizer)": [
            "CountVectorizer",
            f"{MAX_FEATURES:,}",
            str(NGRAM_RANGE),
            f"{len(bow_vocab):,}",
            f"{Xtr_bow.shape[0]:,} × {Xtr_bow.shape[1]:,}",
            f"{Xte_bow.shape[0]:,} × {Xte_bow.shape[1]:,}",
            f"{Xtr_bow.nnz:,}",
            f"{Xte_bow.nnz:,}",
            f"{bow_tr_info['density_pct']:.4f}%",
            f"{bow_te_info['density_pct']:.4f}%",
            f"{bow_tr_info['memory_mb']:.2f} MB",
            f"{bow_te_info['memory_mb']:.2f} MB",
            f"{len(shared):,} / {MAX_FEATURES:,}",
            "Integer counts (≥ 0)",
            "Raw term frequency",
        ],
        "TF-IDF (TfidfVectorizer)": [
            "TfidfVectorizer",
            f"{MAX_FEATURES:,}",
            str(NGRAM_RANGE),
            f"{len(tfidf_vocab):,}",
            f"{Xtr_tfidf.shape[0]:,} × {Xtr_tfidf.shape[1]:,}",
            f"{Xte_tfidf.shape[0]:,} × {Xte_tfidf.shape[1]:,}",
            f"{Xtr_tfidf.nnz:,}",
            f"{Xte_tfidf.nnz:,}",
            f"{tfidf_tr_info['density_pct']:.4f}%",
            f"{tfidf_te_info['density_pct']:.4f}%",
            f"{tfidf_tr_info['memory_mb']:.2f} MB",
            f"{tfidf_te_info['memory_mb']:.2f} MB",
            f"{len(shared):,} / {MAX_FEATURES:,}",
            "Float scores [0.0, 1.0]",
            "TF × IDF (discriminative weight)",
        ],
    }
    comparison_df = pd.DataFrame(comparison_data)

    print(f"\n{'═' * 80}")
    print(comparison_df.to_string(index=False))
    print(f"{'═' * 80}")

    print(f"\n  Vocabulary analysis:")
    print(f"    Shared terms   : {len(shared):,}  (identical in both)")
    print(f"    Only in BoW    : {len(only_bow):,}")
    print(f"    Only in TF-IDF : {len(only_tfidf):,}")

    # ── Generate comparison plots ─────────────────────────────
    _plot_comparison(
        vec_bow, vec_tfidf,
        Xtr_bow, Xtr_tfidf,
        bow_tr_info, tfidf_tr_info,
        shared, only_bow, only_tfidf,
    )

    return {
        "bow": {
            "X_train":    Xtr_bow,
            "X_test":     Xte_bow,
            "vectorizer": vec_bow,
            "info_train": bow_tr_info,
            "info_test":  bow_te_info,
        },
        "tfidf": {
            "X_train":    Xtr_tfidf,
            "X_test":     Xte_tfidf,
            "vectorizer": vec_tfidf,
            "info_train": tfidf_tr_info,
            "info_test":  tfidf_te_info,
        },
        "comparison_df": comparison_df,
    }

# ─────────────────────────────────────────────────────────────
# 7. Comparison Plots
# ─────────────────────────────────────────────────────────────

def _plot_comparison(
    vec_bow,    vec_tfidf,
    Xtr_bow,    Xtr_tfidf,
    bow_info,   tfidf_info,
    shared:     set,
    only_bow:   set,
    only_tfidf: set,
) -> None:
    """
    Generate and save a 4-panel comparison figure to outputs/graphs/.

    Panels:
        [0] Vocabulary overlap bar chart
        [1] Matrix density comparison
        [2] Feature value distribution — BoW (sample of non-zero values)
        [3] Feature value distribution — TF-IDF (sample of non-zero values)

    Args:
        vec_bow, vec_tfidf:    Fitted vectorizers.
        Xtr_bow, Xtr_tfidf:   Training sparse matrices.
        bow_info, tfidf_info:  Info dicts from _sparse_info().
        shared, only_bow, only_tfidf: Vocabulary set diffs.
    """
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Feature Extraction Comparison: Bag of Words vs TF-IDF",
        fontsize=14, fontweight="bold",
    )

    # ── [0,0] Vocabulary overlap ──────────────────────────────
    ax = axes[0, 0]
    categories  = ["Shared", "BoW Only", "TF-IDF Only"]
    values      = [len(shared), len(only_bow), len(only_tfidf)]
    bar_colors  = ["#3498db", "#e74c3c", "#2ecc71"]
    bars = ax.bar(categories, values, color=bar_colors,
                  edgecolor="white", width=0.5)
    ax.set_title("Vocabulary Overlap (5,000 features each)")
    ax.set_ylabel("Term Count")
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                f"{val:,}", ha="center", fontsize=9, fontweight="bold")

    # ── [0,1] Density & memory comparison ────────────────────
    ax = axes[0, 1]
    methods  = ["BoW", "TF-IDF"]
    densities = [bow_info["density_pct"], tfidf_info["density_pct"]]
    memories  = [bow_info["memory_mb"],   tfidf_info["memory_mb"]]

    x     = np.arange(2)
    width = 0.35
    ax2   = ax.twinx()

    b1 = ax.bar(x - width / 2, densities, width, label="Density (%)",
                color="#3498db", alpha=0.8, edgecolor="white")
    b2 = ax2.bar(x + width / 2, memories, width, label="Memory (MB)",
                 color="#e67e22", alpha=0.8, edgecolor="white")

    ax.set_title("Matrix Density & Memory (Train Split)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Density (%)", color="#3498db")
    ax2.set_ylabel("Memory (MB)", color="#e67e22")

    lines = [b1, b2]
    labels = ["Density (%)", "Memory (MB)"]
    ax.legend(lines, labels, loc="upper left", fontsize=8)

    for bar, val in zip(b1, densities):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0002,
                f"{val:.3f}%", ha="center", fontsize=8)
    for bar, val in zip(b2, memories):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f"{val:.1f}", ha="center", fontsize=8)

    # ── [1,0] BoW feature value distribution ─────────────────
    ax = axes[1, 0]
    bow_vals = Xtr_bow.data[:50_000]   # sample up to 50k non-zeros
    ax.hist(bow_vals, bins=50, color="#e74c3c", alpha=0.75,
            edgecolor="none", log=True)
    ax.set_title("BoW — Non-Zero Feature Value Distribution\n(log scale, train set sample)")
    ax.set_xlabel("Term Count")
    ax.set_ylabel("Frequency (log scale)")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

    # ── [1,1] TF-IDF feature value distribution ───────────────
    ax = axes[1, 1]
    tfidf_vals = Xtr_tfidf.data[:50_000]
    ax.hist(tfidf_vals, bins=50, color="#2ecc71", alpha=0.75,
            edgecolor="none")
    ax.set_title("TF-IDF — Non-Zero Feature Value Distribution\n(train set sample)")
    ax.set_xlabel("TF-IDF Score")
    ax.set_ylabel("Frequency")

    plt.tight_layout()
    path = GRAPHS_DIR / "14_feature_extraction_comparison.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"\n  ✔  Saved → {path.name}")
    plt.close(fig)

    # ── Top-10 terms chart for each method ───────────────────
    _plot_top_terms(vec_bow,   Xtr_bow,   "BoW",    "15_bow_top_terms.png")
    _plot_top_terms(vec_tfidf, Xtr_tfidf, "TF-IDF", "16_tfidf_top_terms.png")


def _plot_top_terms(vectorizer, X_train, method_name: str,
                    filename: str) -> None:
    """
    Plot top-20 terms by mean feature weight across training docs.

    Args:
        vectorizer:       Fitted vectorizer.
        X_train:          Sparse training matrix.
        method_name (str): Label shown in the chart title.
        filename (str):    Output PNG filename.
    """
    feature_names = vectorizer.get_feature_names_out()
    mean_weights  = np.asarray(X_train.mean(axis=0)).flatten()
    top_idx       = np.argsort(mean_weights)[-20:][::-1]

    top_terms   = feature_names[top_idx]
    top_weights = mean_weights[top_idx]

    color = "#e74c3c" if method_name == "BoW" else "#2ecc71"

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = range(len(top_terms))
    ax.barh(list(y_pos), top_weights[::-1], color=color,
            alpha=0.80, edgecolor="white")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(top_terms[::-1], fontsize=9)
    ax.set_xlabel("Mean Feature Weight")
    ax.set_title(f"Top 20 Terms by Mean Weight — {method_name}",
                 fontsize=13, fontweight="bold")

    plt.tight_layout()
    path = GRAPHS_DIR / filename
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  ✔  Saved → {path.name}")
    plt.close(fig)

# ─────────────────────────────────────────────────────────────
# 8. Single-Method Convenience Wrapper
# ─────────────────────────────────────────────────────────────

def build_features(
    feature_type: str = "tfidf",
    df: pd.DataFrame | None = None,
) -> tuple:
    """
    End-to-end convenience wrapper: load → split → vectorize.

    Use this when you only need one feature type (e.g. for model
    training in train_models.py).

    Args:
        feature_type (str): ``"tfidf"`` or ``"bow"``.
        df (pd.DataFrame):  Pre-loaded dataframe. If None, the latest
                            processed CSV is loaded automatically.

    Returns:
        tuple: (X_train, X_test, y_train, y_test, vectorizer)
               X_* are scipy CSR sparse matrices.

    Raises:
        ValueError: If feature_type is not 'tfidf' or 'bow'.
    """
    if feature_type not in ("tfidf", "bow"):
        raise ValueError(
            f"feature_type must be 'tfidf' or 'bow', got '{feature_type}'")

    if df is None:
        df = load_processed_data()

    X_train, X_test, y_train, y_test = split_data(df)

    if feature_type == "tfidf":
        X_tr, X_te, vec = build_tfidf_features(X_train, X_test)
    else:
        X_tr, X_te, vec = build_bow_features(X_train, X_test)

    return X_tr, X_te, y_train, y_test, vec


# ─────────────────────────────────────────────────────────────
# 9. Full Orchestrator
# ─────────────────────────────────────────────────────────────

def run_feature_engineering() -> dict:
    """
    Complete feature engineering pipeline.

    Steps
    ─────
    1. Load the NLP-processed dataset.
    2. Perform stratified 80/20 train/test split.
    3. Build Bag-of-Words features  → save bow_vectorizer.pkl
    4. Build TF-IDF features        → save tfidf_vectorizer.pkl
    5. Compare both methods (table + plots).
    6. Print a final summary.

    Returns:
        dict: Full results from compare_methods(), plus split arrays:
              {"bow", "tfidf", "comparison_df",
               "X_train_text", "X_test_text", "y_train", "y_test"}
    """
    _banner("AI-Powered Fake News Detection\n  Feature Engineering Pipeline")

    # ── Step 1: Load ──────────────────────────────────────────
    _section("Step 1 — Loading NLP-Processed Data")
    df = load_processed_data()

    # ── Step 2: Split ─────────────────────────────────────────
    _section("Step 2 — Stratified Train / Test Split  (80% / 20%)")
    X_train, X_test, y_train, y_test = split_data(df)

    # ── Steps 3–5: Both methods + comparison ──────────────────
    results = compare_methods(X_train, X_test, y_train, y_test)

    # Attach split text arrays for downstream use
    results["X_train_text"] = X_train
    results["X_test_text"]  = X_test
    results["y_train"]      = y_train
    results["y_test"]       = y_test

    # ── Final summary ─────────────────────────────────────────
    _section("Summary")
    print(f"\n  Dataset       : {len(df):,} articles")
    print(f"  Train split   : {len(X_train):,} articles  (80%)")
    print(f"  Test split    : {len(X_test):,}  articles  (20%)")
    print(f"  max_features  : {MAX_FEATURES:,}")
    print(f"  ngram_range   : {NGRAM_RANGE}")
    print(f"  random_state  : {RANDOM_STATE}")
    print(f"\n  Saved to models/:")
    print(f"    bow_vectorizer.pkl")
    print(f"    tfidf_vectorizer.pkl")
    print(f"\n  Saved to outputs/graphs/:")
    print(f"    14_feature_extraction_comparison.png")
    print(f"    15_bow_top_terms.png")
    print(f"    16_tfidf_top_terms.png")

    print(f"\n{'═' * 60}")
    print("  Feature Engineering Complete ✔")
    print(f"{'═' * 60}")

    return results


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, str(_PROJECT_ROOT))
    run_feature_engineering()
