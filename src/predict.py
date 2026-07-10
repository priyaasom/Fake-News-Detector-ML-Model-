# =============================================================
# predict.py
# AI-Powered Fake News Detection Using Text Classification
# =============================================================
#
# Purpose:
#   Load a trained model + TF-IDF vectorizer, apply the same
#   NLP preprocessing pipeline used during training, and classify
#   any raw news article as REAL or FAKE with a confidence score.
#
# Supports:
#   - Single article prediction  (string input)
#   - Batch prediction           (CSV file input)
#   - Interactive CLI demo       (python src/predict.py)
#   - Import as module           (from src.predict import predict_article)
#
# Default model: Random Forest (best test accuracy: 99.68%)
# Fallback model: Logistic Regression (fastest, 99.04% accuracy)
#
# Usage examples:
#   # As a module
#   from src.predict import predict_article
#   result = predict_article("Breaking: NASA confirms water on Moon")
#   # → {"label": "REAL", "confidence": 0.97, "cleaned_text": "..."}
#
#   # Batch prediction
#   from src.predict import predict_batch
#   df = predict_batch("data/raw/sample.csv", text_column="text")
#
#   # CLI demo
#   python src/predict.py
#
# =============================================================

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Path setup — works whether called as script or imported
# ─────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────
MODELS_DIR = _PROJECT_ROOT / "models"

# Best model from evaluation (99.68% test accuracy)
DEFAULT_MODEL      = "random_forest.pkl"
DEFAULT_VECTORIZER = "tfidf_vectorizer.pkl"

# Fallback if Random Forest is too slow for a use-case
FAST_MODEL = "logistic_regression.pkl"   # 99.04% accuracy, instant prediction

LABEL_MAP = {0: "FAKE", 1: "REAL"}
LABEL_EMOJI = {"FAKE": "🔴", "REAL": "🟢"}


# ─────────────────────────────────────────────────────────────
# 1. Model & Vectorizer Loading
# ─────────────────────────────────────────────────────────────

def load_model(model_filename: str = DEFAULT_MODEL,
               models_dir: Path = MODELS_DIR):
    """
    Load a trained scikit-learn model from disk using Joblib.

    Args:
        model_filename (str): Filename of the .pkl model file.
                              Default: 'random_forest.pkl'
        models_dir (Path):   Directory containing saved models.

    Returns:
        Fitted scikit-learn estimator ready for prediction.

    Raises:
        FileNotFoundError: Clear message if the .pkl is missing,
                           with instructions on how to create it.
    """
    path = Path(models_dir) / model_filename
    if not path.exists():
        raise FileNotFoundError(
            f"\n  Model not found: {path}\n"
            f"  Run:  python src/train_models.py   to train and save models."
        )
    model = joblib.load(path)
    return model


def load_vectorizer(vectorizer_filename: str = DEFAULT_VECTORIZER,
                    models_dir: Path = MODELS_DIR):
    """
    Load a fitted TF-IDF vectorizer from disk using Joblib.

    Args:
        vectorizer_filename (str): Filename of the .pkl vectorizer.
                                   Default: 'tfidf_vectorizer.pkl'
        models_dir (Path):        Directory containing saved vectorizers.

    Returns:
        Fitted TfidfVectorizer instance.

    Raises:
        FileNotFoundError: If the vectorizer file does not exist.
    """
    path = Path(models_dir) / vectorizer_filename
    if not path.exists():
        raise FileNotFoundError(
            f"\n  Vectorizer not found: {path}\n"
            f"  Run:  python src/feature_engineering.py   to build and save it."
        )
    vectorizer = joblib.load(path)
    return vectorizer


# ─────────────────────────────────────────────────────────────
# 2. Text Preprocessing
# ─────────────────────────────────────────────────────────────

def preprocess_input(text: str) -> str:
    """
    Apply the identical NLP preprocessing pipeline used during training.

    This calls the same functions from data_preprocessing.py to
    guarantee zero train/serve skew — the text seen at prediction
    time goes through exactly the same transformations as the
    training corpus.

    Pipeline applied:
        1. Lowercase
        2. Remove HTML tags
        3. Remove URLs
        4. Remove punctuation
        5. Remove numbers
        6. Remove special characters
        7. Remove extra spaces
        8. Remove stopwords (NLTK English)
        9. Tokenize (word_tokenize)
       10. Lemmatize (WordNetLemmatizer)
       11. Rejoin tokens

    Args:
        text (str): Raw news article text as entered by the user.

    Returns:
        str: Fully cleaned, lemmatized text string ready for
             TF-IDF vectorization. Returns "" if input is invalid.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    from src.data_preprocessing import (
        ensure_nltk_resources,
        run_pipeline,
    )

    ensure_nltk_resources()
    return run_pipeline(text)


# ─────────────────────────────────────────────────────────────
# 3. Single Article Prediction
# ─────────────────────────────────────────────────────────────

def predict_article(
    text: str,
    model=None,
    vectorizer=None,
    model_filename: str = DEFAULT_MODEL,
    vectorizer_filename: str = DEFAULT_VECTORIZER,
) -> dict:
    """
    Classify a single raw news article as REAL or FAKE.

    The full pipeline is:
        raw text → preprocess → TF-IDF vectorize → model.predict

    If model and vectorizer are not provided they are loaded from
    disk automatically, which adds ~0.5s overhead on first call.
    For repeated predictions, load them once and pass them in.

    Args:
        text (str):               Raw article text (title + body recommended).
        model:                    Pre-loaded estimator (optional).
        vectorizer:               Pre-loaded TfidfVectorizer (optional).
        model_filename (str):     Model .pkl filename to load if model=None.
        vectorizer_filename (str):Vectorizer .pkl filename to load if vec=None.

    Returns:
        dict: {
            "label":        "REAL" or "FAKE",
            "confidence":   float in [0, 1] — probability of predicted class,
                            or model decision score if proba unavailable.
            "label_index":  int  — 0 for FAKE, 1 for REAL,
            "cleaned_text": str  — preprocessed version of input,
            "raw_text":     str  — first 200 chars of original input,
        }

    Example:
        >>> result = predict_article("NASA finds water on the moon")
        >>> print(result["label"], result["confidence"])
        REAL 0.94
    """
    # ── Load if not provided ──────────────────────────────────
    if model is None:
        model = load_model(model_filename)
    if vectorizer is None:
        vectorizer = load_vectorizer(vectorizer_filename)

    # ── Preprocess ────────────────────────────────────────────
    cleaned = preprocess_input(text)

    if not cleaned.strip():
        return {
            "label":        "UNKNOWN",
            "confidence":   0.0,
            "label_index":  -1,
            "cleaned_text": cleaned,
            "raw_text":     text[:200],
        }

    # ── Vectorize ─────────────────────────────────────────────
    # vectorizer.transform expects an iterable — wrap in a list
    X = vectorizer.transform([cleaned])

    # Random Forest stores data densely internally; convert if needed
    import scipy.sparse as sp
    if hasattr(model, "estimators_") and sp.issparse(X):
        # RandomForest works fine with sparse in sklearn >= 1.0
        pass

    # ── Predict ───────────────────────────────────────────────
    label_index = int(model.predict(X)[0])
    label       = LABEL_MAP[label_index]

    # Confidence: use predict_proba if available, else decision_function
    if hasattr(model, "predict_proba"):
        proba      = model.predict_proba(X)[0]
        confidence = float(proba[label_index])
    elif hasattr(model, "decision_function"):
        score      = model.decision_function(X)[0]
        # Sigmoid-squash to [0, 1]
        confidence = float(1 / (1 + np.exp(-abs(score))))
    else:
        confidence = 1.0   # hard classifier with no probability output

    return {
        "label":        label,
        "confidence":   round(confidence, 6),
        "label_index":  label_index,
        "cleaned_text": cleaned,
        "raw_text":     text[:200],
    }


# ─────────────────────────────────────────────────────────────
# 4. Batch Prediction
# ─────────────────────────────────────────────────────────────

def predict_batch(
    input_csv: str,
    text_column: str = "text",
    output_csv: str = None,
    model_filename: str = DEFAULT_MODEL,
    vectorizer_filename: str = DEFAULT_VECTORIZER,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run predictions on a batch of articles loaded from a CSV file.

    Loads the model and vectorizer once, then predicts all rows
    efficiently. Progress is printed every 1,000 rows.

    Args:
        input_csv (str):          Path to input CSV file.
        text_column (str):        Column name containing article text.
        output_csv (str):         If given, save results CSV to this path.
        model_filename (str):     Model to use for prediction.
        vectorizer_filename (str):Vectorizer to use.
        verbose (bool):           Print progress messages.

    Returns:
        pd.DataFrame: Original dataframe with two extra columns added:
                      'predicted_label' ("REAL" / "FAKE")
                      'confidence'      (float 0-1)

    Raises:
        FileNotFoundError: If input_csv does not exist.
        KeyError:          If text_column is not found in the CSV.
    """
    input_path = Path(input_csv)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)

    if text_column not in df.columns:
        raise KeyError(
            f"Column '{text_column}' not found in {input_path.name}.\n"
            f"  Available columns: {list(df.columns)}"
        )

    if verbose:
        print(f"\n  Batch prediction on {len(df):,} articles …")
        print(f"  Text column : '{text_column}'")
        print(f"  Model       : {model_filename}")

    # Load once — avoid repeated disk I/O per row
    model      = load_model(model_filename)
    vectorizer = load_vectorizer(vectorizer_filename)

    labels      = []
    confidences = []
    total = len(df)

    for i, raw_text in enumerate(df[text_column]):
        result = predict_article(
            str(raw_text),
            model=model,
            vectorizer=vectorizer,
        )
        labels.append(result["label"])
        confidences.append(result["confidence"])

        if verbose and (i + 1) % 1000 == 0:
            print(f"    [{(i+1)/total*100:5.1f}%]  Processed {i+1:,} / {total:,}")

    df["predicted_label"] = labels
    df["confidence"]      = confidences

    if verbose:
        print(f"\n  ✔  Done. {total:,} predictions completed.")
        fake_count = (df["predicted_label"] == "FAKE").sum()
        real_count = (df["predicted_label"] == "REAL").sum()
        print(f"     FAKE: {fake_count:,}  ({fake_count/total*100:.1f}%)")
        print(f"     REAL: {real_count:,}  ({real_count/total*100:.1f}%)")

    if output_csv:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        if verbose:
            print(f"     Saved → {out_path}")

    return df


# ─────────────────────────────────────────────────────────────
# 5. Pretty Print Result
# ─────────────────────────────────────────────────────────────

def print_prediction(result: dict, article_num: int = None) -> None:
    """
    Print a single prediction result as a formatted console block.

    Args:
        result (dict): Output from predict_article().
        article_num (int): Optional article number for multi-article demos.
    """
    label      = result["label"]
    confidence = result["confidence"]
    emoji      = LABEL_EMOJI.get(label, "⚪")
    header     = f"Article #{article_num}" if article_num else "Prediction Result"

    bar_len  = 30
    filled   = int(confidence * bar_len)
    conf_bar = "█" * filled + "░" * (bar_len - filled)

    print(f"\n  ┌{'─' * 52}┐")
    print(f"  │  {header:<50}│")
    print(f"  ├{'─' * 52}┤")
    print(f"  │  Verdict     : {emoji}  {label:<34}│")
    print(f"  │  Confidence  : {confidence * 100:>6.2f}%                              │")
    print(f"  │  [{conf_bar}] {confidence * 100:.0f}%  │")
    print(f"  ├{'─' * 52}┤")
    print(f"  │  Raw text (preview):                             │")

    preview = result["raw_text"][:80].replace("\n", " ")
    # Wrap to 48 chars
    for i in range(0, len(preview), 48):
        chunk = preview[i:i+48]
        print(f"  │  {chunk:<50}│")

    print(f"  └{'─' * 52}┘")


# ─────────────────────────────────────────────────────────────
# 6. CLI Interactive Demo
# ─────────────────────────────────────────────────────────────

def run_demo() -> None:
    """
    Run an interactive prediction demo with 8 handcrafted test articles —
    4 clearly FAKE and 4 clearly REAL — to validate the full pipeline
    end-to-end after training.

    Also starts an interactive loop so you can type your own articles.
    """
    print("\n" + "═" * 56)
    print("  AI-Powered Fake News Detection")
    print("  Prediction Demo  —  Using Random Forest (99.68%)")
    print("═" * 56)

    # Load once for all predictions
    print("\n  Loading model and vectorizer …")
    model      = load_model(DEFAULT_MODEL)
    vectorizer = load_vectorizer(DEFAULT_VECTORIZER)
    print("  ✔  Ready.\n")

    # ── 8 test articles (4 FAKE, 4 REAL) ─────────────────────
    test_articles = [
        # ── REAL news ──────────────────────────────────────────
        {
            "text": (
                "WASHINGTON (Reuters) - The U.S. Federal Reserve raised interest "
                "rates by a quarter point on Wednesday, citing continued economic "
                "growth and a strong labour market. Fed Chair Jerome Powell stated "
                "the decision was unanimous among board members."
            ),
            "expected": "REAL",
        },
        {
            "text": (
                "NASA scientists confirmed on Thursday the successful landing of "
                "the Perseverance rover on Mars. The rover will collect rock samples "
                "and search for signs of ancient microbial life over the next two years."
            ),
            "expected": "REAL",
        },
        {
            "text": (
                "The World Health Organization declared the outbreak of a new "
                "respiratory illness in Southeast Asia a public health emergency "
                "of international concern, urging member states to strengthen "
                "surveillance and reporting systems."
            ),
            "expected": "REAL",
        },
        {
            "text": (
                "President Biden signed the bipartisan infrastructure bill into law "
                "Tuesday, allocating $1.2 trillion for roads, bridges, broadband "
                "internet, and clean energy initiatives across all 50 states."
            ),
            "expected": "REAL",
        },
        # ── FAKE news ──────────────────────────────────────────
        {
            "text": (
                "BREAKING: Hillary Clinton ARRESTED for treason! "
                "Sources inside the deep state confirm the globalist cabal is "
                "collapsing. Share this before it gets deleted! The mainstream "
                "media is hiding the truth from you RIGHT NOW."
            ),
            "expected": "FAKE",
        },
        {
            "text": (
                "SHOCKING: Scientists discover that 5G towers are secretly "
                "injecting mind-control chemicals into the air. Government "
                "whistleblower reveals the elite plan to vaccinate the entire "
                "population without consent. Wake up sheeple!"
            ),
            "expected": "FAKE",
        },
        {
            "text": (
                "Obama admits on live TV he was born in Kenya and apologises "
                "for lying to the American people for eight years. Liberal "
                "media immediately censors the footage but patriots saved it. "
                "Spread this viral truth before YouTube bans it forever!"
            ),
            "expected": "FAKE",
        },
        {
            "text": (
                "LEAKED documents prove that George Soros is funding antifa "
                "terrorists to burn down American cities and install a communist "
                "one world government. President Trump has the evidence and will "
                "release it very soon. Stay tuned patriots!"
            ),
            "expected": "FAKE",
        },
    ]

    # ── Run predictions ───────────────────────────────────────
    correct = 0
    print("  " + "─" * 54)
    print(f"  {'#':<4} {'Expected':<8} {'Predicted':<10} {'Confidence':>10}  {'✓/✗'}")
    print("  " + "─" * 54)

    detailed_results = []
    for i, article in enumerate(test_articles, 1):
        result = predict_article(
            article["text"],
            model=model,
            vectorizer=vectorizer,
        )
        match  = result["label"] == article["expected"]
        correct += int(match)
        tick   = "✓" if match else "✗"
        emoji  = LABEL_EMOJI[result["label"]]

        print(
            f"  {i:<4} {article['expected']:<8} "
            f"{emoji} {result['label']:<8} "
            f"{result['confidence']*100:>9.2f}%  {tick}"
        )
        detailed_results.append((i, article, result))

    print("  " + "─" * 54)
    demo_acc = correct / len(test_articles) * 100
    print(f"  Demo accuracy : {correct}/{len(test_articles)} correct  ({demo_acc:.1f}%)")
    print("  " + "─" * 54)

    # ── Detailed output for each article ─────────────────────
    print("\n  Detailed predictions:")
    for i, article, result in detailed_results:
        print_prediction(result, article_num=i)

    # ── Interactive input loop ────────────────────────────────
    print("\n" + "═" * 56)
    print("  Interactive Mode — Type your own article text")
    print("  (type 'quit' or 'exit' to stop)")
    print("═" * 56)

    while True:
        print()
        try:
            user_input = input("  Enter article text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting.")
            break

        if user_input.lower() in ("quit", "exit", "q", ""):
            print("  Goodbye!")
            break

        result = predict_article(user_input, model=model, vectorizer=vectorizer)
        print_prediction(result)


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_demo()
