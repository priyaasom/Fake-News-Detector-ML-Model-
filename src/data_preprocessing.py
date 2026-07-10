# =============================================================
# data_preprocessing.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Advanced NLP preprocessing pipeline that transforms raw
#   article text into a clean, tokenized, lemmatized corpus
#   ready for TF-IDF / BoW feature engineering.
#
# Pipeline steps (each is an independent, reusable function):
#   Step 1  — to_lowercase          : "News" → "news"
#   Step 2  — remove_html_tags      : "<b>text</b>" → "text"
#   Step 3  — remove_urls           : "http://x.com" → ""
#   Step 4  — remove_punctuation    : "hello!" → "hello"
#   Step 5  — remove_numbers        : "covid19" → "covid"
#   Step 6  — remove_special_chars  : "café" → "caf"
#   Step 7  — remove_extra_spaces   : "hello   world" → "hello world"
#   Step 8  — remove_stopwords      : "this is good" → "good"
#   Step 9  — tokenize              : "good news" → ["good", "news"]
#   Step 10 — lemmatize             : ["running"] → ["run"]
#   Step 11 — rejoin_tokens         : ["good", "news"] → "good news"
#
# Public entry points:
#   run_pipeline(text)         — apply all steps to a single string
#   apply_to_dataframe(df)     — apply pipeline to a full DataFrame
#   show_before_after(df, n)   — print before/after table for n samples
#   preprocess_data(save)      — end-to-end orchestrator
#
# Standalone usage:
#   python src/data_preprocessing.py
#
# =============================================================

import re
import string
import textwrap
from datetime import datetime
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

_PROJECT_ROOT       = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = _PROJECT_ROOT / "data" / "processed"

# Minimum token length kept after all cleaning steps.
# Tokens of length 1–2 are almost always noise (e.g. "a", "in", "s").
MIN_TOKEN_LENGTH = 3

# NLTK resources this module requires
_NLTK_RESOURCES = [
    ("corpora/stopwords",    "stopwords"),
    ("tokenizers/punkt",     "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/wordnet",      "wordnet"),
    ("corpora/omw-1.4",      "omw-1.4"),
]

# Display width for before/after console output
_DISPLAY_WIDTH = 110


# ─────────────────────────────────────────────────────────────
# NLTK Bootstrap
# ─────────────────────────────────────────────────────────────

def ensure_nltk_resources() -> None:
    """
    Silently download any missing NLTK corpora.

    Safe to call multiple times — skips resources that are already
    present so there is no network overhead on repeated runs.
    """
    for resource_path, resource_name in _NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            print(f"  [NLTK] Downloading: {resource_name}")
            nltk.download(resource_name, quiet=True)


# ─────────────────────────────────────────────────────────────
# Step-Level Cleaning Functions
# Each function accepts a string and returns a string.
# All are safe against non-string / NaN input.
# ─────────────────────────────────────────────────────────────

def to_lowercase(text: str) -> str:
    """
    Step 1 — Convert all characters to lowercase.

    Args:
        text (str): Raw input text.

    Returns:
        str: Lowercased text. Empty string for non-string input.

    Examples:
        >>> to_lowercase("Breaking NEWS: Scientists FIND Water on Mars!")
        'breaking news: scientists find water on mars!'
    """
    if not isinstance(text, str):
        return ""
    return text.lower()


def remove_html_tags(text: str) -> str:
    """
    Step 2 — Strip HTML / XML tags from text.

    Handles:
        - Standard tags        : <b>, </p>, <br/>
        - Tags with attributes : <a href="...">
        - Nested tags

    Args:
        text (str): Text that may contain HTML markup.

    Returns:
        str: Text with all HTML tags replaced by a single space.

    Examples:
        >>> remove_html_tags("<p>This is <b>fake</b> news.</p>")
        'This is  fake  news. '
    """
    if not isinstance(text, str):
        return ""
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text: str) -> str:
    """
    Step 3 — Remove hyperlinks and bare domain references.

    Patterns removed:
        - http:// and https:// URLs
        - www.domain.com references
        - ftp:// URLs

    Args:
        text (str): Text that may contain URLs.

    Returns:
        str: Text with all URL patterns replaced by a single space.

    Examples:
        >>> remove_urls("Visit https://example.com for more info.")
        'Visit  for more info.'
    """
    if not isinstance(text, str):
        return ""
    # Covers http/https/ftp URLs and bare www. references
    pattern = r"(https?://\S+|ftp://\S+|www\.\S+)"
    return re.sub(pattern, " ", text)


def remove_punctuation(text: str) -> str:
    """
    Step 4 — Remove all standard punctuation characters.

    Uses Python's string.punctuation set:
        !"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~

    Args:
        text (str): Text that may contain punctuation.

    Returns:
        str: Text with all punctuation replaced by a space.

    Examples:
        >>> remove_punctuation("Hello, World! It's a test.")
        'Hello  World  It s a test '
    """
    if not isinstance(text, str):
        return ""
    translator = str.maketrans(string.punctuation, " " * len(string.punctuation))
    return text.translate(translator)


def remove_numbers(text: str) -> str:
    """
    Step 5 — Remove all digit characters (0–9).

    Note:
        Alphanumeric tokens like "covid19" become "covid";
        purely numeric tokens like "2024" are removed entirely.

    Args:
        text (str): Text that may contain digits.

    Returns:
        str: Text with all digit characters replaced by a space.

    Examples:
        >>> remove_numbers("The year 2024 saw 1.5 million cases of covid19.")
        'The year      saw   . million cases of covid .'
    """
    if not isinstance(text, str):
        return ""
    return re.sub(r"\d+", " ", text)


def remove_special_chars(text: str) -> str:
    """
    Step 6 — Remove any remaining non-ASCII and non-alphanumeric characters.

    This catches characters not removed by earlier steps:
        - Unicode punctuation (e.g. curly quotes "…")
        - Emojis and symbols
        - Non-ASCII letters (accented characters, etc.)

    Only ASCII letters [a-zA-Z] and whitespace are preserved.

    Args:
        text (str): Text that may contain special / non-ASCII characters.

    Returns:
        str: Text containing only ASCII letters and spaces.

    Examples:
        >>> remove_special_chars("café résumé naïve 😊 #trending")
        'caf  r sum  na ve   trending'
    """
    if not isinstance(text, str):
        return ""
    return re.sub(r"[^a-zA-Z\s]", " ", text)


def remove_extra_spaces(text: str) -> str:
    """
    Step 7 — Collapse all consecutive whitespace into a single space.

    Cleans up the residual multiple-space artifacts left by earlier steps
    and strips leading/trailing whitespace.

    Args:
        text (str): Text that may contain multiple consecutive spaces,
                    tabs, or newlines.

    Returns:
        str: Normalised, stripped text.

    Examples:
        >>> remove_extra_spaces("  hello    world   ")
        'hello world'
    """
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def remove_stopwords(text: str,
                      stop_words: set | None = None) -> str:
    """
    Step 8 — Remove English stopwords from space-separated text.

    Stopwords are words that carry little semantic meaning in isolation:
    "the", "is", "at", "which", "on", etc.

    Args:
        text (str):            Space-separated word string (already cleaned).
        stop_words (set):      Pre-built stopword set. Loaded from NLTK
                               if not provided (slightly slower per-call).

    Returns:
        str: Text with stopword tokens removed, rejoined by spaces.

    Examples:
        >>> remove_stopwords("this is a very important piece of news")
        'important piece news'
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    if stop_words is None:
        stop_words = set(stopwords.words("english"))

    tokens = text.split()
    filtered = [w for w in tokens if w not in stop_words]
    return " ".join(filtered)


def tokenize(text: str) -> list[str]:
    """
    Step 9 — Split text into individual word tokens using NLTK.

    Uses word_tokenize which correctly handles contractions and
    edge cases better than a simple str.split().

    Args:
        text (str): Clean, stopword-free text string.

    Returns:
        list[str]: List of word tokens.

    Examples:
        >>> tokenize("fake news spread quickly")
        ['fake', 'news', 'spread', 'quickly']
    """
    if not isinstance(text, str) or not text.strip():
        return []
    return word_tokenize(text)


def lemmatize_tokens(tokens: list[str],
                      lemmatizer: WordNetLemmatizer | None = None,
                      min_length: int = MIN_TOKEN_LENGTH) -> list[str]:
    """
    Step 10 — Reduce each token to its dictionary base form (lemma).

    Lemmatization is preferred over stemming here because it produces
    real dictionary words: "running" → "run", "better" → "good".

    Short tokens (length < min_length) are discarded as they are
    almost always noise after all prior cleaning steps.

    Args:
        tokens (list[str]):         List of word tokens.
        lemmatizer:                 Reusable WordNetLemmatizer instance.
                                    Created fresh if not provided.
        min_length (int):           Minimum character length to keep a token.

    Returns:
        list[str]: List of lemmatized tokens meeting the length threshold.

    Examples:
        >>> lemmatize_tokens(["running", "dogs", "better", "at", "is"])
        ['running', 'dog', 'better']   # 'at' and 'is' are too short
    """
    if not tokens:
        return []
    if lemmatizer is None:
        lemmatizer = WordNetLemmatizer()

    return [
        lemmatizer.lemmatize(token)
        for token in tokens
        if len(token) >= min_length
    ]


def rejoin_tokens(tokens: list[str]) -> str:
    """
    Step 11 — Rejoin a list of tokens back into a single string.

    Args:
        tokens (list[str]): Processed token list.

    Returns:
        str: Space-joined string of tokens.

    Examples:
        >>> rejoin_tokens(["fake", "news", "spread"])
        'fake news spread'
    """
    return " ".join(tokens)


# ─────────────────────────────────────────────────────────────
# Full Pipeline (single string)
# ─────────────────────────────────────────────────────────────

def run_pipeline(
    text: str,
    stop_words: set | None = None,
    lemmatizer: WordNetLemmatizer | None = None,
) -> str:
    """
    Apply all 11 preprocessing steps to a single raw text string.

    Accepts pre-built ``stop_words`` and ``lemmatizer`` so that the
    caller can construct them once and reuse them across thousands of
    rows without per-call overhead.

    Pipeline
    ────────
    to_lowercase
        → remove_html_tags
        → remove_urls
        → remove_punctuation
        → remove_numbers
        → remove_special_chars
        → remove_extra_spaces
        → remove_stopwords
        → tokenize
        → lemmatize_tokens
        → rejoin_tokens

    Args:
        text (str):                  Raw article text.
        stop_words (set | None):     NLTK stopword set (created if None).
        lemmatizer (WordNetLemmatizer | None): Lemmatizer (created if None).

    Returns:
        str: Fully preprocessed, lemmatized, clean text string.
             Returns empty string for non-string or empty input.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    if stop_words is None:
        stop_words = set(stopwords.words("english"))
    if lemmatizer is None:
        lemmatizer = WordNetLemmatizer()

    text = to_lowercase(text)
    text = remove_html_tags(text)
    text = remove_urls(text)
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_special_chars(text)
    text = remove_extra_spaces(text)
    text = remove_stopwords(text, stop_words)
    tokens = tokenize(text)
    tokens = lemmatize_tokens(tokens, lemmatizer)
    return rejoin_tokens(tokens)


# ─────────────────────────────────────────────────────────────
# Step-by-Step Trace (debugging / reporting)
# ─────────────────────────────────────────────────────────────

def trace_pipeline(text: str) -> dict[str, str | list]:
    """
    Run the pipeline and capture the output of every individual step.

    Useful for debugging, reporting, and the before/after display.
    Returns a dict mapping step names to their intermediate outputs.

    Args:
        text (str): Raw article text.

    Returns:
        dict: Ordered mapping of step_name → output_value.
              Step 9 (tokenize) returns a list; all others return str.
    """
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    trace: dict[str, str | list] = {}

    trace["00_original"]           = text
    trace["01_lowercase"]          = to_lowercase(text)
    trace["02_no_html"]            = remove_html_tags(trace["01_lowercase"])
    trace["03_no_urls"]            = remove_urls(trace["02_no_html"])
    trace["04_no_punctuation"]     = remove_punctuation(trace["03_no_urls"])
    trace["05_no_numbers"]         = remove_numbers(trace["04_no_punctuation"])
    trace["06_no_special_chars"]   = remove_special_chars(trace["05_no_numbers"])
    trace["07_no_extra_spaces"]    = remove_extra_spaces(trace["06_no_special_chars"])
    trace["08_no_stopwords"]       = remove_stopwords(trace["07_no_extra_spaces"], stop_words)
    trace["09_tokens"]             = tokenize(trace["08_no_stopwords"])
    trace["10_lemmatized_tokens"]  = lemmatize_tokens(trace["09_tokens"], lemmatizer)
    trace["11_final"]              = rejoin_tokens(trace["10_lemmatized_tokens"])

    return trace


# ─────────────────────────────────────────────────────────────
# DataFrame-Level Pipeline
# ─────────────────────────────────────────────────────────────

def apply_to_dataframe(
    df: pd.DataFrame,
    source_col: str = "text",
    output_col: str = "cleaned_text",
    batch_size: int = 5_000,
) -> pd.DataFrame:
    """
    Apply the full NLP pipeline to every row of a DataFrame.

    Builds the NLTK stopword set and lemmatizer **once** before
    iterating, then processes rows in batches so that progress
    is visible for large datasets.

    Args:
        df (pd.DataFrame):  Input dataframe with a text column.
        source_col (str):   Column containing raw article text.
        output_col (str):   Name for the new preprocessed text column.
        batch_size (int):   Number of rows per progress-print batch.

    Returns:
        pd.DataFrame: Copy of df with ``output_col`` appended.

    Raises:
        KeyError: If ``source_col`` is not present in the dataframe.
    """
    if source_col not in df.columns:
        raise KeyError(
            f"Column '{source_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Build shared NLP objects — constructed once, reused for every row
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    df = df.copy()
    total = len(df)
    results = []

    print(f"\n  Preprocessing '{source_col}' column  ({total:,} rows) …")
    print(f"  Pipeline: lowercase → html → urls → punct → numbers "
          f"→ special → spaces → stopwords → tokenize → lemmatize → rejoin")

    for start in range(0, total, batch_size):
        end   = min(start + batch_size, total)
        batch = df[source_col].iloc[start:end]

        processed = batch.apply(
            lambda t: run_pipeline(t, stop_words, lemmatizer)
        )
        results.extend(processed.tolist())

        pct = end / total * 100
        print(f"    [{pct:5.1f}%]  Processed rows {start + 1:,} – {end:,}")

    df[output_col] = results

    # ── Post-processing stats ──────────────────────────────────
    empty_count  = (df[output_col].str.strip() == "").sum()
    avg_words_before = df[source_col].dropna().str.split().str.len().mean()
    avg_words_after  = df[output_col].str.split().str.len().mean()

    print(f"\n  ✔ Done.")
    print(f"     Empty results after cleaning : {empty_count:,} rows")
    print(f"     Avg words before             : {avg_words_before:.1f}")
    print(f"     Avg words after              : {avg_words_after:.1f}")
    print(f"     Vocabulary reduction         : "
          f"{(1 - avg_words_after / avg_words_before) * 100:.1f}%")

    return df


# ─────────────────────────────────────────────────────────────
# Before / After Display
# ─────────────────────────────────────────────────────────────

def show_before_after(
    df: pd.DataFrame,
    n: int = 10,
    source_col: str = "text",
    output_col: str = "cleaned_text",
    label_col: str = "label",
    max_chars: int = 260,
) -> None:
    """
    Print a formatted side-by-side before/after comparison for n samples.

    Selects rows evenly across both FAKE and REAL classes so the
    display is representative of the full dataset.

    Args:
        df (pd.DataFrame):  DataFrame that contains both source and output cols.
        n (int):            Total number of samples to show (split evenly
                            between FAKE and REAL when possible).
        source_col (str):   Column with original text.
        output_col (str):   Column with preprocessed text.
        label_col (str):    Column with class label (0=FAKE, 1=REAL).
        max_chars (int):    Maximum characters shown per text cell.
    """
    if output_col not in df.columns:
        raise KeyError(
            f"Column '{output_col}' not found. "
            "Run apply_to_dataframe() before calling show_before_after()."
        )

    label_map = {0: "FAKE", 1: "REAL"}
    half = n // 2

    # Sample half from FAKE, half from REAL (or all from one class if small)
    samples = []
    for label_val in [0, 1]:
        subset = df[df[label_col] == label_val] if label_col in df.columns else df
        k = min(half, len(subset))
        samples.append(subset.sample(n=k, random_state=42))

    sample_df = pd.concat(samples).sample(frac=1, random_state=42).reset_index(drop=True)

    # ── Header ────────────────────────────────────────────────
    print("\n" + "═" * _DISPLAY_WIDTH)
    print(f"  Before / After NLP Preprocessing  —  {len(sample_df)} samples")
    print("═" * _DISPLAY_WIDTH)

    wrap_width = (max_chars // 2) - 4

    for i, row in sample_df.iterrows():
        label_name = label_map.get(row.get(label_col, -1), "?")
        raw_text   = str(row[source_col]) if pd.notna(row[source_col]) else ""
        clean_text = str(row[output_col]) if pd.notna(row[output_col]) else ""

        # Wrap both columns to equal width
        raw_lines   = textwrap.wrap(raw_text[:max_chars],   width=wrap_width) or [""]
        clean_lines = textwrap.wrap(clean_text[:max_chars], width=wrap_width) or [""]
        max_lines   = max(len(raw_lines), len(clean_lines))

        # Pad shorter column with blank lines
        raw_lines   += [""] * (max_lines - len(raw_lines))
        clean_lines += [""] * (max_lines - len(clean_lines))

        print(f"\n  Sample #{i + 1:<3}  │  Label: {label_name}")
        print(f"  {'─' * 50}┬{'─' * (wrap_width + 3)}")
        print(f"  {'BEFORE':^{wrap_width}}  │  {'AFTER (cleaned)':^{wrap_width}}")
        print(f"  {'─' * wrap_width}  │  {'─' * wrap_width}")

        for raw_line, clean_line in zip(raw_lines, clean_lines):
            print(f"  {raw_line:<{wrap_width}}  │  {clean_line:<{wrap_width}}")

        word_before = len(raw_text.split())
        word_after  = len(clean_text.split())
        reduction   = (1 - word_after / word_before) * 100 if word_before else 0
        print(f"  {'─' * wrap_width}  │  {'─' * wrap_width}")
        print(f"  Words: {word_before:<6}                        │  "
              f"Words: {word_after:<6}  ({reduction:.0f}% reduction)")

    print("\n" + "═" * _DISPLAY_WIDTH)


# ─────────────────────────────────────────────────────────────
# Step-Trace Report (10 samples)
# ─────────────────────────────────────────────────────────────

def show_step_trace(df: pd.DataFrame, n: int = 2, source_col: str = "text") -> None:
    """
    Print a step-by-step trace of the pipeline for n random samples.

    Shows the exact text output after each of the 11 pipeline steps,
    making it easy to verify each transformation independently.

    Args:
        df (pd.DataFrame):  DataFrame with the source text column.
        n (int):            Number of rows to trace.
        source_col (str):   Column containing raw text.
    """
    ensure_nltk_resources()
    samples = df[source_col].dropna().sample(n=n, random_state=1).tolist()

    step_labels = {
        "00_original":          "Step  0  │  Original",
        "01_lowercase":         "Step  1  │  Lowercase",
        "02_no_html":           "Step  2  │  No HTML tags",
        "03_no_urls":           "Step  3  │  No URLs",
        "04_no_punctuation":    "Step  4  │  No Punctuation",
        "05_no_numbers":        "Step  5  │  No Numbers",
        "06_no_special_chars":  "Step  6  │  No Special Chars",
        "07_no_extra_spaces":   "Step  7  │  No Extra Spaces",
        "08_no_stopwords":      "Step  8  │  No Stopwords",
        "09_tokens":            "Step  9  │  Tokenized",
        "10_lemmatized_tokens": "Step 10  │  Lemmatized Tokens",
        "11_final":             "Step 11  │  Final Output",
    }

    for idx, text in enumerate(samples, start=1):
        trace = trace_pipeline(text)
        print(f"\n{'═' * _DISPLAY_WIDTH}")
        print(f"  Step-by-Step Trace  —  Sample {idx}")
        print(f"{'═' * _DISPLAY_WIDTH}")

        for key, label in step_labels.items():
            value = trace[key]
            if isinstance(value, list):
                display = str(value[:12]) + ("  …" if len(value) > 12 else "")
            else:
                display = str(value)[:280] + ("…" if len(str(value)) > 280 else "")
            print(f"\n  {label}")
            print(f"  {display}")

        print()


# ─────────────────────────────────────────────────────────────
# Orchestrator — Public Entry Point
# ─────────────────────────────────────────────────────────────

def preprocess_data(
    processed_dir: Path = PROCESSED_DATA_PATH,
    source_col: str = "text",
    output_col: str = "cleaned_text",
    n_samples: int = 10,
    save: bool = True,
) -> pd.DataFrame:
    """
    End-to-end NLP preprocessing pipeline.

    Steps
    ─────
    1. Ensure all required NLTK resources are present.
    2. Load the cleaned base dataset via data_loader.load_and_prepare().
    3. Display a step-by-step trace on 2 random samples (debugging aid).
    4. Apply the full pipeline to all rows → adds 'cleaned_text' column.
    5. Show before/after comparison for n_samples rows.
    6. Optionally save the NLP-processed dataset to data/processed/.

    Args:
        processed_dir (Path): Directory to save the output CSV.
        source_col (str):     Column with original text ('text').
        output_col (str):     Column name for preprocessed output.
        n_samples (int):      Number of rows shown in before/after table.
        save (bool):          Whether to persist the result to disk.

    Returns:
        pd.DataFrame: DataFrame with original columns + 'cleaned_text'.
    """
    import sys
    # Ensure project root is on sys.path so sibling src imports work
    sys.path.insert(0, str(_PROJECT_ROOT))
    from src.data_loader import load_and_prepare, save_processed

    print("\n" + "═" * 60)
    print("  AI-Powered Fake News Detection")
    print("  NLP Preprocessing Pipeline")
    print("═" * 60)

    # ── Step 1: NLTK resources ────────────────────────────────
    print("\n  Checking NLTK resources …")
    ensure_nltk_resources()
    print("  ✔ All NLTK resources ready.")

    # ── Step 2: Load base data ────────────────────────────────
    df = load_and_prepare(save=False)

    # ── Step 3: Step trace on 2 samples ──────────────────────
    show_step_trace(df, n=2, source_col=source_col)

    # ── Step 4: Apply pipeline to full DataFrame ──────────────
    df = apply_to_dataframe(df, source_col=source_col, output_col=output_col)

    # ── Step 5: Before / after comparison ─────────────────────
    show_before_after(df, n=n_samples, source_col=source_col,
                      output_col=output_col)

    # ── Step 6: Save ──────────────────────────────────────────
    if save:
        save_processed(
            df,
            output_dir=processed_dir,
            filename="nlp_processed_dataset.csv",
        )

    print("\n" + "═" * 60)
    print("  NLP Preprocessing Complete")
    print(f"  Shape : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  New column : '{output_col}'")
    print("═" * 60)

    return df


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(_PROJECT_ROOT))
    preprocess_data()
