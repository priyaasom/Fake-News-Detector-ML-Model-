# Processed Data

Processed CSV files are generated automatically by running the pipeline.

## How to Generate

```bash
# Step 1 — Clean and load data
python src/data_loader.py

# Step 2 — Apply NLP preprocessing
python src/data_preprocessing.py
```

This will create:
- `cleaned_dataset_<timestamp>.csv`     — deduplicated dataset
- `nlp_processed_dataset_<timestamp>.csv` — fully preprocessed dataset
