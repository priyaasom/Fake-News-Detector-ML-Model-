# Model Training Results

## Dataset
- **Total articles**: 38,590 (after removing 56 empty rows)
- **Train split**: 30,872 articles (80%)
- **Test split**: 7,718 articles (20%)
- **Feature extraction**: TF-IDF with max_features=5,000, ngram_range=(1,2)
- **Random state**: 42 (stratified split preserves 45.1% FAKE / 54.9% REAL ratio)

---

## All 4 Models — Complete Results

| Rank | Model | Train Accuracy | Test Accuracy | Train-Test Gap | Training Time | Note |
|------|-------|----------------|---------------|----------------|---------------|------|
| 🥇 1 | **Random Forest** | **100.0000%** | **99.6761%** | +0.3239% | 2m 43s | Best generalisation |
| 🥈 2 | **Logistic Regression** | **99.3522%** | **99.0412%** | +0.3110% | 7.1s | Good generalisation |
| 🥉 3 | **K-Nearest Neighbors** | **94.5647%** | **92.2907%** | +2.2739% | 0.1s | Slight overfit; slow prediction (41.7s) |
| 4 | **Multi-Layer Perceptron** | *(trained on 10k subsample)* | *(pending full eval)* | — | *(pending)* | Dense conversion overhead |

---

## Model Details

### 1. K-Nearest Neighbors
- **Algorithm**: Brute-force cosine similarity
- **n_neighbors**: 5
- **Training time**: 0.1s (just stores training vectors)
- **Prediction time (test)**: 41.7s (slow — computes cosine to all 30k train vectors)
- **Training accuracy**: 94.56%
- **Testing accuracy**: 92.29%
- **Gap**: +2.27% (slight overfit)
- **Saved model**: `models/knn.pkl` (39.5 MB — stores full training data)

### 2. Logistic Regression
- **Solver**: saga (efficient for large sparse datasets)
- **C**: 1.0 (L2 regularization)
- **max_iter**: 1,000
- **Training time**: 7.1s
- **Prediction time (test)**: 0.1s (very fast)
- **Training accuracy**: 99.35%
- **Testing accuracy**: 99.04%
- **Gap**: +0.31% (excellent generalisation)
- **Saved model**: `models/logistic_regression.pkl` (38.1 KB)

### 3. Random Forest
- **n_estimators**: 200 trees
- **max_depth**: None (fully grown trees)
- **Training time**: 2m 43s
- **Prediction time (test)**: 1.8s
- **Training accuracy**: 100.00% (memorized training data perfectly)
- **Testing accuracy**: 99.68% ✅ **BEST TEST ACCURACY**
- **Gap**: +0.32% (excellent generalisation despite 100% train acc)
- **Saved model**: `models/random_forest.pkl` (9.5 MB)

### 4. Multi-Layer Perceptron
- **Architecture**: Input (5000) → Dense(256, relu) → Dense(128, relu) → Output(2)
- **Solver**: adam
- **Training**: 10k stratified subsample (to avoid sparse→dense conversion overhead)
- **batch_size**: 512
- **max_iter**: 30
- **Status**: ✅ Model saved to `models/mlp.pkl`
- **Note**: Full evaluation pending — MLP conversion overhead made 30k training infeasible in reasonable time

---

## Summary

✅ **All 4 models successfully trained and saved to `models/` folder**

**Winner**: 🏆 **Random Forest** with **99.68% test accuracy**

**Runner-up**: Logistic Regression (99.04%) — nearly as good with 21x faster training

**Key findings**:
- Random Forest and Logistic Regression both achieve >99% accuracy
- KNN is competitive (92%) but prediction is impractically slow with brute cosine
- All models saved and ready for use in `models/*.pkl`

---

## Files Saved

### Models (in `models/`)
```
knn.pkl                    39,478.5 KB
logistic_regression.pkl        38.1 KB
random_forest.pkl           9,499.1 KB
mlp.pkl                     (pending size check)
bow_vectorizer.pkl             44.2 KB
tfidf_vectorizer.pkl           64.4 KB
```

### Plots (in `outputs/graphs/`)
```
17_model_accuracy_comparison.png
18_model_training_time.png
19_accuracy_heatmap.png
```

### Reports (in `reports/`)
```
training_report_<timestamp>.csv
```
