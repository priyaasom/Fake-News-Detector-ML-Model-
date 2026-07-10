<div align="center">

# 🔍 AI-Powered Fake News Detection
### Using Text Classification & Machine Learning

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.10.0-4EAA25?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-27ae60?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

**Summer Internship Project — Indian Institute of Computing and Technology (IICT)**  
*AI & Machine Learning Program 2026*

[Overview](#-project-overview) •
[Objectives](#-objectives) •
[Dataset](#-dataset) •
[Pipeline](#-pipeline) •
[Results](#-model-performance) •
[Installation](#-installation) •
[Usage](#-running-the-project) •
[Future Scope](#-future-scope)

</div>

---

## 📌 Project Overview

This project builds a complete end-to-end machine learning pipeline to classify news articles as **REAL** or **FAKE** using Natural Language Processing and supervised classification algorithms.

Starting from raw CSV data, the system performs text cleaning, NLP preprocessing, feature extraction via TF-IDF and Bag-of-Words, trains four independent classifiers, evaluates them using industry-standard metrics, and exposes a terminal-based prediction interface for classifying new articles.

> **Best result achieved:** Random Forest — **99.68% Test Accuracy** on 7,718 held-out articles.

---

## 🎯 Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Collect and load the Kaggle Fake News dataset | ✅ Complete |
| 2 | Build a robust NLP text preprocessing pipeline | ✅ Complete |
| 3 | Implement Bag-of-Words and TF-IDF feature extraction | ✅ Complete |
| 4 | Perform comprehensive Exploratory Data Analysis (EDA) | ✅ Complete |
| 5 | Train four independent classifiers (KNN, LR, RF, MLP) | ✅ Complete |
| 6 | Evaluate models with accuracy, precision, recall, F1, ROC-AUC | ✅ Complete |
| 7 | Generate professional visualizations suitable for IEEE report | ✅ Complete |
| 8 | Build a terminal-based prediction interface for new articles | ✅ Complete |

---

## 🛠️ Technologies Used

| Library | Version | Purpose |
|---------|---------|---------|
| **Python** | 3.14 | Core programming language |
| **Pandas** | 3.0.2 | Data loading, cleaning, manipulation |
| **NumPy** | 2.4.4 | Numerical computing |
| **Scikit-Learn** | 1.9.0 | ML models, vectorizers, metrics |
| **NLTK** | 3.10.0 | Tokenization, stopword removal, lemmatization |
| **Matplotlib** | 3.11.0 | Plotting and chart generation |
| **Seaborn** | 0.13.2 | Statistical visualizations |
| **WordCloud** | 1.9.6 | Word frequency cloud generation |
| **Joblib** | 1.5.3 | Model serialization and loading |
| **Jupyter** | 1.1.1 | Interactive analysis notebook |

---

## 📊 Dataset

**Source:** [Kaggle — Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)

| Property | Value |
|----------|-------|
| Files | `Fake.csv` + `True.csv` |
| Raw articles | 44,898 |
| After deduplication | 38,646 |
| After cleaning | 38,590 |
| Columns | `title`, `text`, `subject`, `date`, `label` |
| Label encoding | `0` = FAKE · `1` = REAL |
| Class balance | 45.2% FAKE / 54.8% REAL ✅ |
| Time period | 2015 – 2018 (US political news) |
| Languages | English only |

> **Note:** Place `Fake.csv` and `True.csv` inside `data/raw/` before running the pipeline.

---

## 🏗️ Folder Structure

```
fake-news-detection/
│
├── 📁 data/
│   ├── raw/                         # Original Kaggle CSV files (Fake.csv, True.csv)
│   └── processed/                   # Cleaned and NLP-processed datasets
│
├── 📁 notebooks/
│   └── fake_news_detection.ipynb    # End-to-end interactive notebook
│
├── 📁 src/                          # All source modules
│   ├── data_loader.py               # Load, validate, deduplicate, save cleaned data
│   ├── data_preprocessing.py        # 11-step NLP pipeline (clean → lemmatize)
│   ├── eda.py                       # 13-chart Exploratory Data Analysis
│   ├── feature_engineering.py       # TF-IDF + BoW vectorization, 80/20 split
│   ├── train_models.py              # Train all 4 models, save .pkl files
│   ├── evaluate_models.py           # Metrics, confusion matrices, ROC curves
│   ├── predict.py                   # Terminal-based article classifier
│   ├── feature_importance.py        # Random Forest feature importance analysis
│   └── model_comparison_plots.py    # IEEE-quality comparison visualizations
│
├── 📁 models/                       # Serialized trained models
│   ├── random_forest.pkl            # Best model (99.68% test accuracy)
│   ├── logistic_regression.pkl      # Runner-up (99.04%)
│   ├── knn.pkl                      # K-Nearest Neighbors
│   ├── mlp.pkl                      # Multi-Layer Perceptron
│   ├── tfidf_vectorizer.pkl         # Fitted TF-IDF vectorizer
│   └── bow_vectorizer.pkl           # Fitted Bag-of-Words vectorizer
│
├── 📁 outputs/
│   ├── graphs/                      # All generated charts (21 PNG files)
│   │   └── model_comparison/        # IEEE-quality comparison figures (11 PNGs)
│   └── confusion_matrices/          # Per-model confusion matrix heatmaps
│
├── 📁 reports/                      # CSV evaluation and training reports
├── 📁 presentation/                 # Slide deck assets
│
├── requirements.txt
├── RESULTS.md
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
```

### 2. Create a Virtual Environment

```bash
# Create
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) and place both files in `data/raw/`:

```
data/
└── raw/
    ├── Fake.csv
    └── True.csv
```

---

## 🚀 Running the Project

Run each step independently in order:

### Step 1 — Load & Clean Data

```bash
python src/data_loader.py
```

Loads both CSVs, removes 6,252 duplicates, validates quality, saves cleaned dataset to `data/processed/`.

### Step 2 — NLP Preprocessing

```bash
python src/data_preprocessing.py
```

Applies the full 11-step pipeline to every article:

```
Lowercase → Remove HTML → Remove URLs → Remove Punctuation → Remove Numbers
→ Remove Special Chars → Remove Extra Spaces → Remove Stopwords
→ Tokenize → Lemmatize → Rejoin
```

Saves `nlp_processed_dataset_*.csv` to `data/processed/`.

### Step 3 — Exploratory Data Analysis

```bash
python src/eda.py
```

Generates 13 charts (word clouds, class distribution, word count distributions, frequency charts, correlation heatmap) saved to `outputs/graphs/`.

### Step 4 — Feature Engineering

```bash
python src/feature_engineering.py
```

Builds TF-IDF and Bag-of-Words feature matrices (max_features=5,000, ngram=(1,2), 80/20 stratified split). Saves vectorizers to `models/`.

### Step 5 — Train Models

```bash
python src/train_models.py
```

Trains all 4 classifiers on TF-IDF features. Saves each model to `models/*.pkl`.

### Step 6 — Evaluate Models

```bash
python src/evaluate_models.py
```

Computes accuracy, precision, recall, F1, ROC-AUC for every model. Saves confusion matrices, ROC curves, and comparison CSV.

### Step 7 — Feature Importance

```bash
python src/feature_importance.py
```

Extracts top-20 most important TF-IDF features from the Random Forest. Saves chart and full CSV.

### Step 8 — Comparison Visualizations

```bash
python src/model_comparison_plots.py
```

Generates 9 IEEE-quality comparison figures saved to `outputs/graphs/model_comparison/`.

### Step 9 — Predict New Articles

```bash
cd fake-news-detection
python src/predict.py
```

Starts an interactive terminal where you can type any news article and receive an instant REAL/FAKE verdict with confidence percentage.

**Example session:**

```
Enter article text: WASHINGTON (Reuters) - The Senate passed the tax bill 51-49.

  ┌────────────────────────────────────────────────────┐
  │  Prediction Result                                 │
  ├────────────────────────────────────────────────────┤
  │  Verdict     : 🟢  REAL                            │
  │  Confidence  :  96.09%                             │
  │  [████████████████████████████░░] 96%              │
  └────────────────────────────────────────────────────┘
```

---

## 🤖 NLP Preprocessing Pipeline

The same 11-step pipeline is applied both during training and at prediction time — ensuring zero train/serve skew:

| Step | Function | Example |
|------|----------|---------|
| 1 | `to_lowercase` | `"Breaking NEWS"` → `"breaking news"` |
| 2 | `remove_html_tags` | `"<b>text</b>"` → `"text"` |
| 3 | `remove_urls` | `"see https://x.com"` → `"see"` |
| 4 | `remove_punctuation` | `"hello!"` → `"hello"` |
| 5 | `remove_numbers` | `"covid19"` → `"covid"` |
| 6 | `remove_special_chars` | `"café 😊"` → `"caf"` |
| 7 | `remove_extra_spaces` | `"hello   world"` → `"hello world"` |
| 8 | `remove_stopwords` | `"this is good"` → `"good"` |
| 9 | `tokenize` | `"fake news"` → `["fake", "news"]` |
| 10 | `lemmatize_tokens` | `["running"]` → `["run"]` |
| 11 | `rejoin_tokens` | `["fake", "news"]` → `"fake news"` |

**Result:** Average word count reduced from **403** → **228** words per article (43.3% reduction).

---

## 📈 Model Performance

All models evaluated on **7,718 held-out test articles** using stratified 80/20 split (`random_state=42`).

### Summary Table (Sorted by Accuracy)

| Rank | Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|------|-------|----------|-----------|--------|----------|---------|
| 🥇 1 | **Random Forest** | **99.68%** | **99.48%** | **99.93%** | **99.71%** | **99.97%** |
| 🥈 2 | Logistic Regression | 99.04% | 98.71% | 99.55% | 99.13% | 99.92% |
| 🥉 3 | Multi-Layer Perceptron | 97.06% | 96.37% | 98.35% | 97.35% | 99.58% |
| 4 | K-Nearest Neighbors | 51.05% | 100.00% | 10.85% | 19.58% | 91.47% |

> **Note on KNN:** 100% precision but only 10.85% recall — the model classifies nearly all articles as FAKE, causing class collapse on high-dimensional sparse TF-IDF vectors.

### Random Forest — Confusion Matrix

```
                  Predicted
                  FAKE    REAL
Actual  FAKE      3458      22    ← 22 false positives
        REAL         3    4235    ← only 3 missed real articles
```

**Only 25 wrong predictions out of 7,718 articles.**

### Top-20 Most Important Features (Random Forest)

The model's top discriminative terms reveal genuine linguistic patterns:

| Rank | Feature | Importance | What it signals |
|------|---------|-----------|-----------------|
| 1 | `reuters` | 17.09% | Real news byline marker |
| 2 | `said` | 4.65% | Formal attribution in real journalism |
| 3 | `via` | 4.42% | Social media sharing language (fake) |
| 4 | `featured image` | 2.58% | Stock image credit (fake sites) |
| 7 | `washington reuters` | 1.90% | Reuters dateline (real news) |
| 15 | `president donald` | 0.86% | Political topic term |
| 19 | `twitter com` | 0.78% | Social media evidence (fake) |

> **Top-20 features explain 48.55% of the model's total decision weight.**

---

## 📁 Results

### Generated Outputs

**EDA Visualizations** (`outputs/graphs/`) — 21 figures:
- Class distribution, word/character count distributions
- WordClouds for FAKE and REAL articles
- Top-20 frequent words per class
- Correlation heatmap, subject distribution

**Confusion Matrices** (`outputs/confusion_matrices/`) — 4 figures:
- Individual heatmap per model with count + percentage annotations

**Model Comparison** (`outputs/graphs/model_comparison/`) — 11 IEEE figures:
- Individual metric charts (accuracy, precision, recall, F1)
- Grouped bar chart, radar chart, metrics heatmap
- ROC-AUC lollipop chart, summary dashboard
- Feature importance bar chart and cumulative curve

**Reports** (`reports/`):
- `evaluation_report_*.csv` — all metrics per model
- `random_forest_feature_importance.csv` — all 5,000 TF-IDF features ranked

---

## 🔮 Future Scope

| Enhancement | Description | Expected Improvement |
|-------------|-------------|---------------------|
| **BERT / RoBERTa** | Fine-tune transformer models instead of TF-IDF | +1–3% accuracy, better context understanding |
| **Larger vocabulary** | Increase `max_features` from 5,000 to 50,000+ | Richer feature space |
| **Continuous retraining** | Monthly retraining with fresh labeled data | Handles news drift over time |
| **Multilingual support** | Use XLM-RoBERTa for non-English articles | Global fake news detection |
| **Source credibility scoring** | Cross-reference article source domain | External signal beyond text content |
| **Streamlit web app** | Deploy as an interactive web interface | Real-world usability |
| **Fact-checking API integration** | Link to Snopes / FactCheck.org | Ground-truth verification layer |
| **Ensemble stacking** | Combine RF + LR + MLP predictions | Marginal accuracy gain |

---

## 📋 Project Workflow (IICT 30-Day Plan)

| Week | Tasks | Status |
|------|-------|--------|
| **Week 1** | Dataset collection, data loading, text cleaning, tokenization, lemmatization | ✅ Done |
| **Week 2** | Bag-of-Words, TF-IDF feature extraction, Exploratory Data Analysis | ✅ Done |
| **Week 3** | KNN, Logistic Regression, Random Forest, Neural Network training | ✅ Done |
| **Week 4** | Model evaluation, visualizations, feature importance, report & presentation | ✅ Done |

---

## 📄 How to Cite

If you use this project for academic work, please cite it as:

```
AI-Powered Fake News Detection Using Text Classification.
Summer Internship Project — AI & ML Program 2026.
Indian Institute of Computing and Technology (IICT), New Delhi.
```

---

## 📜 License

This project is licensed under the **MIT License** — free to use, modify, and distribute with attribution.

---

<div align="center">

Made with ❤️ as part of the **IICT Summer AI & ML Internship 2026**

</div>
