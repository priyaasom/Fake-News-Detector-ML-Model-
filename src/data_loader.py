# =============================================================
# data_loader.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Load the Kaggle Fake News dataset from CSV files, validate
#   data quality, remove duplicates, print diagnostic statistics,
#   and persist the cleaned dataset to data/processed/.
#
# Dataset expected layout (Kaggle "Fake and Real News Dataset"):
#   data/raw/
#       Fake.csv  — columns: title, text, subject, date
#       True.csv  — columns: title, text, subject, date
#
#   A binary label column is added automatically:
#       0 → FAKE   |   1 → REAL
#
# Public entry points:
#   load_and_prepare()   — full pipeline, returns cleaned DataFrame
#   load_raw_data()      — load + merge only
#   validate_data()      — print quality report for any DataFrame
#   save_processed()     — persist DataFrame to data/processed/
#
# Standalone usage:
#   python src/data_loader.py
#
# =============================================================

import os
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

# Resolve paths relative to the project root regardless of where
# the script is invoked from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH      = _PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_PATH = _PROJECT_ROOT / "data" / "processed"

# Default filenames expected inside data/raw/
FAKE_CSV_NAME = "Fake.csv"
TRUE_CSV_NAME = "True.csv"

# Label encoding
LABEL_FAKE = 0
LABEL_REAL = 1
LABEL_MAP  = {LABEL_FAKE: "FAKE", LABEL_REAL: "REAL"}

# Columns that must be present after loading
REQUIRED_COLUMNS = ["title", "text", "subject", "date", "label"]

# Column used to detect duplicate articles
DEDUP_COLUMN = "text"


# ─────────────────────────────────────────────────────────────
# Private Helpers
# ─────────────────────────────────────────────────────────────

def _separator(char: str = "─", width: int = 60) -> str:
    """Return a divider line for console output."""
    return char * width


def _section(title: str) -> None:
    """Print a clearly visible section header to stdout."""
    print(f"\n{_separator()}")
    print(f"  {title}")
    print(_separator())


# ─────────────────────────────────────────────────────────────
# 1. Loading
# ─────────────────────────────────────────────────────────────

def _load_single_csv(file_path: Path, label: int) -> pd.DataFrame:
    """
    Load one CSV file and attach a numeric label column.

    Args:
        file_path (Path): Absolute path to the CSV file.
        label (int):      0 for FAKE, 1 for REAL.

    Returns:
        pd.DataFrame: Loaded dataframe with a 'label' column appended.

    Raises:
        FileNotFoundError: If the CSV does not exist at file_path.
        ValueError:        If the file is empty or cannot be parsed.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}\n"
            "  → Download from https://www.kaggle.com/clmentbisaillon/"
            "fake-and-real-news-dataset and place both CSV files in data/raw/"
        )

    try:
        df = pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        # Fall back to latin-1 for files with non-UTF-8 characters
        df = pd.read_csv(file_path, encoding="latin-1")
    except pd.errors.EmptyDataError:
        raise ValueError(f"File is empty: {file_path}")
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV ({file_path}): {exc}") from exc

    if df.empty:
        raise ValueError(f"No rows found in: {file_path}")

    df["label"] = label
    print(f"  Loaded  {len(df):>7,} rows  ←  {file_path.name}  (label={LABEL_MAP[label]})")
    return df


def load_raw_data(
    raw_dir: Path = RAW_DATA_PATH,
    fake_csv: str = FAKE_CSV_NAME,
    true_csv: str = TRUE_CSV_NAME,
) -> pd.DataFrame:
    """
    Load Fake.csv and True.csv, assign labels, and merge into one DataFrame.

    The merged DataFrame is shuffled with a fixed random seed so that
    FAKE and REAL rows are interleaved, which prevents ordering bias
    during downstream train/test splitting.

    Args:
        raw_dir (Path): Directory containing the raw CSV files.
        fake_csv (str): Filename of the fake news CSV.
        true_csv (str): Filename of the real news CSV.

    Returns:
        pd.DataFrame: Merged and shuffled raw dataframe with columns:
                      [title, text, subject, date, label]

    Raises:
        FileNotFoundError: If either CSV is missing.
        ValueError:        If a file is empty or unparseable.
    """
    _section("Loading Raw Data")

    df_fake = _load_single_csv(raw_dir / fake_csv, label=LABEL_FAKE)
    df_real = _load_single_csv(raw_dir / true_csv, label=LABEL_REAL)

    df = pd.concat([df_fake, df_real], ignore_index=True)

    # Shuffle to mix fake and real rows
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n  ✔ Merged dataset  →  {len(df):,} total rows")
    return df


# ─────────────────────────────────────────────────────────────
# 2. Validation & Statistics
# ─────────────────────────────────────────────────────────────

def validate_data(df: pd.DataFrame, stage: str = "raw") -> dict:
    """
    Run a full data quality report and print results to stdout.

    Checks performed:
        - Shape (rows × columns)
        - Column names and dtypes
        - Missing values per column (count + percentage)
        - Duplicate rows (based on DEDUP_COLUMN)
        - Descriptive statistics for numeric columns
        - Character / word length distribution for the 'text' column

    Args:
        df (pd.DataFrame): Dataframe to validate (any stage).
        stage (str):       Label shown in the report header ("raw" or "clean").

    Returns:
        dict: Summary counts — {"shape", "missing_total",
              "missing_per_col", "duplicates"}
    """
    _section(f"Data Validation Report  [{stage.upper()}]")

    # ── Shape ─────────────────────────────────────────────────
    print(f"\n  Shape : {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

    # ── Columns & dtypes ──────────────────────────────────────
    print("\n  Columns & Data Types:")
    for col in df.columns:
        print(f"    {col:<15}  {str(df[col].dtype):<12}  "
              f"non-null: {df[col].notna().sum():,}")

    # ── Missing values ────────────────────────────────────────
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        "Missing Count": missing,
        "Missing %":     missing_pct
    })
    missing_total = int(missing.sum())

    print(f"\n  Missing Values (total: {missing_total:,}):")
    if missing_total == 0:
        print("    ✔ No missing values detected.")
    else:
        cols_with_missing = missing_df[missing_df["Missing Count"] > 0]
        print(cols_with_missing.to_string(index=True))

    # ── Duplicates ────────────────────────────────────────────
    n_dup = int(df.duplicated(subset=[DEDUP_COLUMN]).sum())
    print(f"\n  Duplicate rows (by '{DEDUP_COLUMN}'): {n_dup:,}")

    # ── Numeric stats ─────────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        print(f"\n  Descriptive Statistics ({', '.join(numeric_cols)}):")
        print(df[numeric_cols].describe().round(4).to_string())

    # ── Text length distribution ──────────────────────────────
    if "text" in df.columns:
        char_len  = df["text"].dropna().str.len()
        word_len  = df["text"].dropna().str.split().str.len()
        print("\n  'text' Column — Length Distribution:")
        print(f"    Char length  →  min: {char_len.min():,}  "
              f"median: {int(char_len.median()):,}  "
              f"max: {char_len.max():,}")
        print(f"    Word count   →  min: {word_len.min():,}  "
              f"median: {int(word_len.median()):,}  "
              f"max: {word_len.max():,}")

    return {
        "shape":           df.shape,
        "missing_total":   missing_total,
        "missing_per_col": missing.to_dict(),
        "duplicates":      n_dup,
    }


# ─────────────────────────────────────────────────────────────
# 3. Printing Dataset Statistics
# ─────────────────────────────────────────────────────────────

def print_dataset_info(df: pd.DataFrame) -> None:
    """
    Print concise dataset information: dtypes, memory usage, and
    a summary equivalent to df.info().

    Args:
        df (pd.DataFrame): Any stage dataframe.
    """
    _section("Dataset Info  (df.info)")
    # Capture df.info() output as a string
    import io
    buf = io.StringIO()
    df.info(buf=buf, memory_usage="deep", show_counts=True)
    print(buf.getvalue())


def print_dataset_statistics(df: pd.DataFrame) -> None:
    """
    Print descriptive statistics for all columns (numeric and object).

    Args:
        df (pd.DataFrame): Any stage dataframe.
    """
    _section("Dataset Statistics  (df.describe)")
    print("\n  Numeric columns:")
    print(df.describe(include=[np.number]).round(4).to_string())

    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if obj_cols:
        print(f"\n  Categorical / text columns: {obj_cols}")
        print(df[obj_cols].describe(include="all").to_string())


def print_head_tail(df: pd.DataFrame, n: int = 5) -> None:
    """
    Display the first and last n rows of the dataframe.

    Args:
        df (pd.DataFrame): Any stage dataframe.
        n (int):           Number of rows to show from each end.
    """
    _section(f"First {n} Rows")
    # Truncate the 'text' column for readable output
    display_df = df.copy()
    if "text" in display_df.columns:
        display_df["text"] = display_df["text"].str[:80] + "…"
    if "title" in display_df.columns:
        display_df["title"] = display_df["title"].str[:60] + "…"

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.max_colwidth", 80)

    print(display_df.head(n).to_string(index=True))

    _section(f"Last {n} Rows")
    print(display_df.tail(n).to_string(index=True))


def print_class_distribution(df: pd.DataFrame,
                              label_col: str = "label") -> None:
    """
    Print the count and percentage of each class in the label column.

    Args:
        df (pd.DataFrame): Dataframe containing the label column.
        label_col (str):   Name of the binary label column.
    """
    _section("Class Distribution")

    if label_col not in df.columns:
        print(f"  ✘ Column '{label_col}' not found in dataframe.")
        return

    counts = df[label_col].value_counts().sort_index()
    total  = len(df)

    print(f"\n  {'Label':<6}  {'Name':<8}  {'Count':>8}  {'Percentage':>10}")
    print(f"  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*10}")
    for label_val, count in counts.items():
        name = LABEL_MAP.get(label_val, str(label_val))
        pct  = count / total * 100
        print(f"  {label_val:<6}  {name:<8}  {count:>8,}  {pct:>9.2f}%")

    print(f"\n  {'Total':<6}  {'':8}  {total:>8,}  {'100.00%':>10}")

    # Balance check
    ratio = counts.max() / counts.min()
    if ratio > 1.5:
        print(f"\n  ⚠ Class imbalance detected  (ratio ≈ {ratio:.2f}x).")
        print("    Consider stratified splitting or resampling.")
    else:
        print(f"\n  ✔ Classes are roughly balanced  (ratio ≈ {ratio:.2f}x).")


# ─────────────────────────────────────────────────────────────
# 4. Cleaning
# ─────────────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame,
                           critical_cols: list[str] | None = None) -> pd.DataFrame:
    """
    Drop rows where any critical column contains a null or blank value.

    "Blank" means a string that is empty or contains only whitespace,
    which pd.isnull() would miss.

    Args:
        df (pd.DataFrame):      Input dataframe.
        critical_cols (list):   Columns to check. Defaults to
                                ['title', 'text', 'label'].

    Returns:
        pd.DataFrame: Cleaned copy with the index reset.
    """
    if critical_cols is None:
        critical_cols = ["title", "text", "label"]

    before = len(df)
    df = df.copy()

    for col in critical_cols:
        if col not in df.columns:
            continue
        if df[col].dtype == object:
            # Treat whitespace-only strings as missing
            df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

    df.dropna(subset=critical_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)

    removed = before - len(df)
    print(f"\n  Missing-value removal  →  dropped {removed:,} rows  "
          f"({removed / before * 100:.2f}%)")
    return df


def remove_duplicates(df: pd.DataFrame,
                      subset: str = DEDUP_COLUMN) -> pd.DataFrame:
    """
    Remove duplicate articles, keeping the first occurrence.

    Duplicates are identified by an exact match on the `subset` column
    after stripping leading/trailing whitespace.

    Args:
        df (pd.DataFrame): Input dataframe.
        subset (str):      Column name used to detect duplicates.

    Returns:
        pd.DataFrame: Deduplicated copy with the index reset.
    """
    before = len(df)
    df = df.copy()

    # Normalize whitespace before comparison
    if df[subset].dtype == object:
        df["_dedup_key"] = df[subset].str.strip()
        df.drop_duplicates(subset=["_dedup_key"], keep="first", inplace=True)
        df.drop(columns=["_dedup_key"], inplace=True)
    else:
        df.drop_duplicates(subset=[subset], keep="first", inplace=True)

    df.reset_index(drop=True, inplace=True)
    removed = before - len(df)
    print(f"  Duplicate removal      →  dropped {removed:,} rows  "
          f"({removed / before * 100:.2f}%)")
    return df


# ─────────────────────────────────────────────────────────────
# 5. Saving
# ─────────────────────────────────────────────────────────────

def save_processed(
    df: pd.DataFrame,
    output_dir: Path = PROCESSED_DATA_PATH,
    filename: str = "cleaned_dataset.csv",
) -> Path:
    """
    Persist the cleaned dataframe as a CSV file.

    The output directory is created automatically if it does not exist.
    An ISO-8601 timestamp is appended to the filename so that multiple
    runs never overwrite each other.

    Args:
        df (pd.DataFrame): Cleaned dataframe to save.
        output_dir (Path): Target directory (created if missing).
        filename (str):    Base filename; a timestamp is inserted before
                           the extension automatically.

    Returns:
        Path: Absolute path to the saved CSV file.
    """
    _section("Saving Processed Dataset")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Insert timestamp: "cleaned_dataset.csv" → "cleaned_dataset_20260708_153045.csv"
    stem, suffix = Path(filename).stem, Path(filename).suffix
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_name   = f"{stem}_{timestamp}{suffix}"
    output_path  = output_dir / final_name

    df.to_csv(output_path, index=False, encoding="utf-8")

    size_kb = output_path.stat().st_size / 1024
    print(f"\n  ✔ Saved  →  {output_path}")
    print(f"     Rows : {len(df):,}")
    print(f"     Size : {size_kb:,.1f} KB")

    return output_path


# ─────────────────────────────────────────────────────────────
# 6. Orchestrator — Public Entry Point
# ─────────────────────────────────────────────────────────────

def load_and_prepare(
    raw_dir: Path = RAW_DATA_PATH,
    processed_dir: Path = PROCESSED_DATA_PATH,
    fake_csv: str = FAKE_CSV_NAME,
    true_csv: str = TRUE_CSV_NAME,
    save: bool = True,
) -> pd.DataFrame:
    """
    End-to-end data loading pipeline.

    Steps
    ─────
    1. Load Fake.csv + True.csv, assign labels, shuffle and merge.
    2. Validate raw data  (missing values, duplicates, statistics).
    3. Print dataset info, statistics, head/tail, class distribution.
    4. Remove missing values.
    5. Remove duplicate rows.
    6. Re-validate cleaned data.
    7. Optionally save to data/processed/.

    Args:
        raw_dir (Path):       Directory containing raw CSV files.
        processed_dir (Path): Directory for the output CSV.
        fake_csv (str):       Fake news CSV filename.
        true_csv (str):       Real news CSV filename.
        save (bool):          Whether to persist the cleaned data.

    Returns:
        pd.DataFrame: Cleaned, validated, production-ready dataframe.
    """
    print("\n" + "═" * 60)
    print("  AI-Powered Fake News Detection")
    print("  Data Loading & Validation Pipeline")
    print("═" * 60)

    # ── Step 1: Load ──────────────────────────────────────────
    df = load_raw_data(raw_dir, fake_csv, true_csv)

    # ── Step 2: Validate raw ──────────────────────────────────
    validate_data(df, stage="raw")

    # ── Step 3: Statistics & display ──────────────────────────
    print_dataset_info(df)
    print_dataset_statistics(df)
    print_head_tail(df, n=5)
    print_class_distribution(df)

    # ── Step 4–5: Clean ───────────────────────────────────────
    _section("Cleaning Dataset")
    df = handle_missing_values(df)
    df = remove_duplicates(df)

    # ── Step 6: Validate clean ────────────────────────────────
    validate_data(df, stage="clean")
    print_class_distribution(df)

    # ── Step 7: Save ──────────────────────────────────────────
    if save:
        save_processed(df, output_dir=processed_dir)

    _section("Pipeline Complete")
    print(f"\n  Final dataset ready  →  {len(df):,} rows × {df.shape[1]} columns")
    print(f"  Columns: {list(df.columns)}")

    return df


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df_clean = load_and_prepare()
